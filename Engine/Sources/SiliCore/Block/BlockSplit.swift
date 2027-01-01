import Foundation

extension Stages {
    /// **A block's work at every share the ANE could take of it**: what its calls would execute, laid as `Block.run` orders
    /// them, for a client that times each operation (`Ceiling`) and asks which share could end first, and in what time at
    /// least. Shares are counted in units of `unit` rows, from none (`shares[0]`, the GPU alone, its steps grouped so); what B
    /// admits is not asked. Told with a traced block's work (`Work.split`), built at its close from its declaration, by the
    /// code that builds its functions: nothing of it runs beside the block's calls.
    public struct Split: Codable, Sendable, Equatable {
        /// An operation, and how many times a call's line runs it.
        struct Count: Codable, Sendable, Equatable {
            let operation: Ceiling.Operation
            let runs: Int
        }
        /// A group's calls of one function (`Block.Timed`).
        struct Line: Codable, Sendable, Equatable {
            let kind: Block.Timed.Kind
            let step: String
            let phase, rows: Int
            let first: Bool
            var operations: [Count]
        }
        /// A group over a pass, and how many times the block ran it.
        struct Turn: Codable, Sendable, Equatable {
            let runs: Int
            let lines: [Line]
        }

        /// The rows of a unit; the ANE's rows the block ended at.
        public let unit, rows: Int
        let shares: [[Turn]]
        /// What runs outside the passes (the edges), the same at every share.
        let apart: [Count]

        /// **The operations a floor needs**, each once: on a unit alone, or beside the other's (`Ceiling.Operation.beside`).
        public var operations: [Ceiling.Operation] {
            var seen = Set<String>()
            return (shares.flatMap { $0.flatMap { $0.lines.flatMap(\.operations) } } + apart).map(\.operation).filter { seen.insert($0.key).inserted }
        }

        /// **The least the block could take with `units` units the ANE's**, `alone` the seconds of each operation by its key:
        /// each call's operations summed, then the calls laid in phases as the share in flight lays them (`Block.predicted`).
        /// Nil where one is not timed.
        public func seconds(units: Int, alone: [String: Double]) -> Double? {
            func sum(_ counts: [Count]) -> Double? {
                counts.reduce(0.0) { s, c in s.flatMap { s in alone[c.operation.key].map { s + Double(c.runs) * $0 } } }
            }
            guard shares.indices.contains(units), var total = sum(apart) else { return nil }
            for t in shares[units] {
                var record: [Block.Timed] = []
                for l in t.lines {
                    guard let s = sum(l.operations) else { return nil }
                    record.append(Block.Timed(kind: l.kind, step: l.step, phase: l.phase, rows: l.rows, seconds: s, first: l.first))
                }
                total += Double(t.runs) * Block.predicted([record], measured: units * unit, rows: units * unit, unit: unit)
            }
            return total
        }

        /// **The share that could end first, its ANE rows and its seconds**: the fewest rows of equals. Nil where an operation
        /// is not timed: the least of some shares is not the least of all.
        public func best(alone: [String: Double]) -> (rows: Int, seconds: Double)? {
            var best: (rows: Int, seconds: Double)?
            for n in shares.indices {
                guard let s = seconds(units: n, alone: alone) else { return nil }
                if best.map({ s < $0.seconds }) ?? true { best = (n * unit, s) }
            }
            return best
        }

        /// **Each operation of a phase both units compute timed beside the other's**: the product of the same matrix where the
        /// other unit has it — the same product, shared —, else the other's heaviest there. A step of the GPU's stays alone.
        static func paired(_ lines: [Line]) -> [Line] {
            func all(_ kind: Block.Timed.Kind, _ phase: Int) -> [Ceiling.Operation] {
                lines.filter { $0.kind == kind && $0.phase == phase }.flatMap { $0.operations.map(\.operation) }
            }
            return lines.map { l in
                guard l.kind != .fixed else { return l }
                let others = all(l.kind == .neural ? .past : .neural, l.phase)
                guard let heaviest = others.max(by: { $0.flops < $1.flops }) else { return l }
                var l = l
                l.operations = l.operations.map { c in
                    let same = others.first { $0.kind == .product && c.operation.kind == .product && $0.shape.suffix(2) == c.operation.shape.suffix(2) }
                    return Count(operation: c.operation.beside(same ?? heaviest), runs: c.runs)
                }
                return l
            }
        }
    }
}

extension Block {
    /// A group's form over a pass (`run`): what the trace counts (`ranOver`).
    struct Turned: Hashable { let form: String, pass: String }

    /// **The block's work at every share** (`Stages.Split`); nil where the ANE could take no part of it.
    func split() -> Stages.Split? {
        guard share != .gpu, shareable / unit > 1, !ranOver.isEmpty else { return nil }
        let edges = signatures.filter { $0.key.hasPrefix(Self.edge("")) }
        guard let fusions = try? units > 0 ? fusions
                : Self.fusing(declaration, declaration.used, resolver: resolver, edges: Array(edges.values), ane: true).fusions else { return nil }
        let apart = Ceiling.counted(called.compactMap { name, c in edges[name].map { ($0.work, c.neural, c.calls) } })
        return Self.split(declaration, fusions: fusions, turns: ranOver, unit: unit, rows: units * unit, cut: cut, apart: apart)
    }

    /// The same, from what it is a function of. A share a core: seven of them, of a transformer of 4096 rows, take 0.3 s one
    /// after the other on the M5 Pro (`weighed`).
    static func split(_ d: Declaration, fusions: [String: Fusion], turns: [Turned: Int], unit: Int, rows: Int, cut: Int?,
                      apart: [Ceiling.Operation: Int]) -> Stages.Split? {
        let passes = Dictionary(uniqueKeysWithValues: d.passes.map { ($0.name, $0) }), forms = Dictionary(uniqueKeysWithValues: d.forms.map { ($0.name, $0) })
        let order = turns.sorted { ($0.key.form, $0.key.pass) < ($1.key.form, $1.key.pass) }
        // A share leaves the GPU rows of every pass that ran shared.
        let shared = order.compactMap { t in forms[t.key.form]!.shared ? passes[t.key.pass]!.shareable?.count : nil }
        guard let least = shared.min(), least > unit else { return nil }
        let count = (least + unit - 1) / unit
        nonisolated(unsafe) var shares = [[Stages.Split.Turn]?](repeating: nil, count: count)
        let lock = NSLock()
        DispatchQueue.concurrentPerform(iterations: count) { n in
            let turns = try? order.map { t in
                Stages.Split.Turn(runs: t.value, lines: try lines(d, forms[t.key.form]!, passes[t.key.pass]!, fusion: fusions[t.key.form]!,
                                                                  units: n, unit: unit, cut: cut))
            }
            lock.withLock { shares[n] = turns }
        }
        let whole = shares.compactMap { $0 }
        guard whole.count == count else { return nil }
        return Stages.Split(unit: unit, rows: rows, shares: whole, apart: counts(apart))
    }

    /// **Form `f` over pass `p` with `units` units the ANE's**: its calls as `pass` makes them and records them (`Timed`).
    private static func lines(_ d: Declaration, _ f: Form, _ p: Pass, fusion: Fusion, units: Int, unit: Int,
                              cut: Int?) throws -> [Stages.Split.Line] {
        let beside = units > 0 && f.shared && p.shareable != nil, neural = beside ? units * unit : 0
        var lines: [Stages.Split.Line] = []
        for s in fusion.segments(beside: beside) {
            let alone = !beside || Self.unit(f, s) == .gpu
            if !alone {
                for i in s {
                    let work = try f.module(f.steps[i].name, Build(rows: unit, neural: true)).work
                    lines.append(.init(kind: .neural, step: f.steps[i].name, phase: phase(f, i), rows: neural, first: false,
                                       operations: counts(Ceiling.counted([(work, true, units)]))))
                }
            }
            let split = first(d, f, s, p, neural: neural, unit: unit) != nil
            for (c, t) in calls(d, f, s, p, neural: neural, unit: unit, cut: cut).enumerated() {
                let spec = Spec(form: f, steps: s, rows: t.rows, tapped: false, fused: fusion.fused[s], emission: fusion.emission,
                                beside: Self.beside(d, f, s, p, neural: neural, tile: t))
                lines.append(.init(kind: alone ? .fixed : .past, step: f.steps[s].map(\.name).joined(separator: "+"),
                                   phase: alone ? phase(f, s.upperBound) - 1 : phase(f, s.lowerBound), rows: t.rows, first: split && c == 0,
                                   operations: counts(Ceiling.counted([(try module(spec).work, false, 1)]))))
            }
        }
        return Stages.Split.paired(lines)
    }

    private static func counts(_ all: [Ceiling.Operation: Int]) -> [Stages.Split.Count] {
        // One order; what asked for an operation is nothing to its seconds.
        all.reduce(into: [Ceiling.Operation: Int]()) { $0[$1.key.alone, default: 0] += $1.value }
            .map { Stages.Split.Count(operation: $0, runs: $1) }.sorted { $0.operation.key < $1.operation.key }
    }
}
