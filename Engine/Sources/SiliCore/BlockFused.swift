import CoreAI
import Foundation

/// **The steps of a form grouped into the GPU's functions, by the engine.** A client writes its steps as fine as their
/// sense goes; the engine fuses consecutive steps into one function wherever their data allow it, read on the
/// declarations alone, at any height:
///
///     a cut before a step that reads whole a per-row tensor written earlier in the function (every row must be written
///     before it is read), and, beside the ANE, where the unit changes; nothing else cuts, nothing is tried.
///
/// Why that rule (the boundaries' bench, `BoundaryBench`, 01/12/2026 on the Mac mini M5 Pro and the M1 Pro): a whole
/// transformer block cut so runs faster than its products alone with the glue apart (+0.6 to +5.6 % for the products alone);
/// Core AI loses fusing into a product anything but what applies element by element to its output, yet each cut that
/// would spare that loss costs the block more; on which side of a cut a per-row op lies is worth ±3 % on the mini, ±1 %
/// on the M1 Pro, the sign changing with the height and the reader: no second rule. A fused function compiles faster
/// than its pieces. On a transformer of 2 billion bf16 weights at 4096 rows on the GPU alone, its block's seven steps
/// apart cost 28 ms a cycle (3.5 %) against the two functions this rule gives back.
///
/// Two more cuts keep a function from reading what it should not (no form today meets them): before a step that reads,
/// at its rows, a tensor an earlier step of the function wrote in some call of the form but not as the same tensor in
/// every call (its value cannot be passed within in every call); before a step that writes a tensor an earlier step of
/// the function read from the arena (one function would read and write the same bytes).
///
/// **What a function passes within**: a per-row tensor one of its steps writes and a later one reads at its rows is
/// passed as a value, never through the arena; it is written out only where a function outside reads it from the arena
/// — another function of the GPU's, of any form and either grouping, before its own write; an ANE's function; an edge —,
/// never a stream's, never in a block declared tapped (a check reads what it likes). A per-row tensor no function binds
/// any more has no place in the arena, and the plan knows it. Judged on every call of the form — each group, each pass
/// that serves it —: a group's own tensors (`<group>.<name>`) and a pass's bindings make one name another tensor.
///
/// Only forms written in Flow fuse (`Form.flows`); a form a module a step is a function a step. The ANE's functions stay
/// a step each: beside the ANE, what an `either` function passes within loses the GPU's rows alone, the ANE writing its
/// own.
extension Block {
    /// A buffer of a per-row tensor: its own, or its stream's other.
    struct Buffer: Hashable, Sendable { let tensor: String, next: Bool }

    /// **What a step reads and writes**, by its names, in each call of its form (`Fusion.calls`): each name's target as
    /// the block binds it.
    struct Reach: Sendable {
        var inputs: [String: [Target]]
        var outputs: [String: [Target]]
        init(inputs: [String: [Target]], outputs: [String: [Target]]) { self.inputs = inputs; self.outputs = outputs }

        /// A per-row target's buffer, and whether it is read whole.
        static func buffer(_ t: Target) -> (Buffer, whole: Bool)? {
            if case .rows(let name, let next, let whole) = t { return (Buffer(tensor: name, next: next), whole) }
            return nil
        }
    }

    /// What a name is in every call: its targets, in order — two names of one identity bind the same thing in each call.
    static func identity(_ targets: [Target]) -> String {
        targets.map { t in
            switch t {
            case .weight(let w): "w \(w)"
            case .tensor(let n, let row): "t \(n)\(row.map { " \($0)" } ?? "")"
            case .rows(let n, let next, let whole): "r \(n)\(next ? " next" : "")\(whole ? " whole" : "")"
            }
        }.joined(separator: ", ")
    }
    /// A per-row name's identity as a value passed: its buffers, whole or not.
    static func passing(_ targets: [Target]) -> String? {
        let buffers = targets.compactMap { Reach.buffer($0)?.0 }
        guard buffers.count == targets.count else { return nil }
        return buffers.map { "\($0.tensor)\($0.next ? " next" : "")" }.joined(separator: ", ")
    }

    /// **The functions of a form's steps** (the rule above): ranges of its steps, from its units and what each step reads
    /// and writes in each call (`reach`); `beside`, beside the ANE.
    static func segments(_ units: [Unit], _ reach: [Reach], beside: Bool) -> [Range<Int>] {
        precondition(units.count == reach.count, "a reach a step")
        guard !units.isEmpty else { return [] }
        let calls = reach.lazy.flatMap { Array($0.inputs.values) + Array($0.outputs.values) }.first?.count ?? 1
        func cuts(before i: Int, from s: Int) -> Bool {
            if beside && units[i] != units[i - 1] { return true }
            for c in 0..<calls {
                var written: [Buffer: String] = [:], read = Set<Buffer>()
                for j in s..<i {
                    for targets in reach[j].inputs.values {
                        if let (b, _) = Reach.buffer(targets[c]), written[b] == nil { read.insert(b) }
                    }
                    for targets in reach[j].outputs.values {
                        if let (b, _) = Reach.buffer(targets[c]) { written[b] = passing(targets) }
                    }
                }
                for targets in reach[i].inputs.values {
                    guard let (b, whole) = Reach.buffer(targets[c]), let id = written[b] else { continue }
                    if whole || id != passing(targets) { return true }
                }
                for targets in reach[i].outputs.values {
                    if let (b, _) = Reach.buffer(targets[c]), read.contains(b) { return true }
                }
            }
            return false
        }
        var starts = [0]
        for i in 1..<units.count where cuts(before: i, from: starts.last!) { starts.append(i) }
        return starts.indices.map { k in starts[k]..<(k + 1 < starts.count ? starts[k + 1] : units.count) }
    }

    /// **A form's functions of the GPU's rows**, alone and beside the ANE (`segments`), and each fused function's names.
    struct Fusion: @unchecked Sendable {
        let alone: [Range<Int>], beside: [Range<Int>]
        /// The fused functions (a Flow form's), by their steps; none for a form a module a step.
        let fused: [Range<Int>: Fused]
        /// The GPU's emission of a Flow form's functions (`Declaration.emission`).
        let emission: Aicode.Flow.Emission?

        func segments(beside: Bool) -> [Range<Int>] { beside ? self.beside : alone }
        /// A form a module a step: a function a step.
        static func apart(_ f: Form) -> Fusion {
            let one = f.steps.indices.map { $0..<$0 + 1 }
            return Fusion(alone: one, beside: one, fused: [:], emission: nil)
        }

        /// A function's steps' names (`Aicode.Flow.Name`), a step each; its arguments and outputs, by the name the
        /// function gives them, each bound as its step binds it (`views`).
        struct Fused {
            let names: [[String: Aicode.Flow.Name]]
            let inputs: [String: Bound], outputs: [String: Bound]
        }
        /// A fused function's argument or output: the step it is bound as, its name there; an input of the name of one
        /// of that step's outputs (`Resolver.resolve`'s `shadowed`).
        struct Bound { let step: Int, local: String, shadowed: Bool }
    }

    /// **Every call of form `f`**: each group of its own over each pass that serves it.
    static func calls(_ d: Declaration, _ f: Form) -> [(group: Group, pass: Pass)] {
        d.groups.filter { $0.form == f.name }.flatMap { g in d.passes.filter { $0.serves(f) }.map { (g, $0) } }
    }

    /// **What each step of a Flow form reads and writes** in each of its calls: its function alone in the GPU's emission
    /// (tapped where the block is and it taps), its names resolved as `views` binds them.
    static func reach(_ d: Declaration, _ f: Form, resolver: Resolver) throws -> [Reach] {
        let calls = Self.calls(d, f)
        return try f.steps.map { s in
            let sig = Signature(try f.module(s.name, Build(rows: 64, tapped: d.tapped && s.taps)))
            let outputs = Set(sig.outputs.map(\.0))
            func targets(_ name: String, input: Bool) -> [Target] {
                calls.map { resolver.resolve(name, input: input, shadowed: input && outputs.contains(name), group: $0.group, pass: $0.pass, step: s, call: [:]) }
            }
            return Reach(inputs: Dictionary(uniqueKeysWithValues: sig.inputs.map { ($0.0, targets($0.0, input: true)) }),
                         outputs: Dictionary(uniqueKeysWithValues: sig.outputs.map { ($0.0, targets($0.0, input: false)) }))
        }
    }

    /// **The forms' functions, and the per-row tensors no function binds any more** (the rule above): every form used,
    /// its functions alone and — `ane`, the ANE's functions built — beside the ANE; `edges`, the edges' functions.
    /// Forms written in Flow and forms a module a step are not mixed in one block: what one passes within, the other's
    /// functions would not say they read.
    static func fusing(_ d: Declaration, _ used: [Form], resolver: Resolver, edges: [Signature], ane: Bool) throws
        -> (fusions: [String: Fusion], dropped: Set<String>) {
        guard used.contains(where: \.flows) else {
            return (Dictionary(uniqueKeysWithValues: used.map { ($0.name, Fusion.apart($0)) }), [])
        }
        guard used.allSatisfy(\.flows) else { throw Failure("\(d.name): forms written in Flow beside forms a module a step") }
        var reaches: [String: [Reach]] = [:], cuts: [String: (alone: [Range<Int>], beside: [Range<Int>])] = [:]
        for f in used {
            let r = try reach(d, f, resolver: resolver), units = f.steps.map(\.unit)
            reaches[f.name] = r
            cuts[f.name] = (segments(units, r, beside: false), ane && f.shared ? segments(units, r, beside: true) : [])
        }

        // What a fused function passes within, at each step: an input at its rows of what an earlier step wrote.
        func passes(_ r: [Reach], _ s: Range<Int>) -> [Set<String>] {
            var written = Set<String>()
            return s.map { j in
                let passed = Set(r[j].inputs.filter { _, t in
                    guard let id = passing(t), written.contains(id) else { return false }
                    return !t.contains { Reach.buffer($0)?.whole == true }
                }.keys)
                written.formUnion(r[j].outputs.values.compactMap(passing))
                return passed
            }
        }

        // The buffers read from the arena: every function's inputs it does not pass within (each form, each grouping),
        // the ANE's functions' inputs, the edges' arguments; and every buffer a function binds.
        let streams = Set(d.perRow.filter { $0.next != nil }.map(\.name))
        var read = Set<Buffer>(), bound = Set<Buffer>()
        func buffers(_ targets: [Target]) -> [Buffer] { targets.compactMap { Reach.buffer($0)?.0 } }
        for sig in edges {
            for (arg, _, _) in sig.inputs + sig.outputs {
                for g in [nil] + d.groups.map(Optional.some) {
                    if let (b, _) = resolver.resolved(arg, input: true, group: g, pass: nil, step: nil, call: [:]).flatMap(Reach.buffer) {
                        read.insert(b); bound.insert(b)
                    }
                }
            }
        }
        for f in used {
            let r = reaches[f.name]!
            for s in cuts[f.name]!.alone + cuts[f.name]!.beside {
                for (k, passed) in passes(r, s).enumerated() {
                    for (name, t) in r[s.lowerBound + k].inputs where !passed.contains(name) { read.formUnion(buffers(t)) }
                }
            }
            if ane {
                for (j, s) in f.steps.enumerated() where s.unit == .either {
                    for t in r[j].inputs.values { read.formUnion(buffers(t)); bound.formUnion(buffers(t)) }
                    for t in r[j].outputs.values { bound.formUnion(buffers(t)) }
                }
            }
        }
        bound.formUnion(read)

        // Each fused function's names: what it passes, what it writes out, its arguments' and outputs' own names.
        var fusions: [String: Fusion] = [:], mentioned = Set<String>()
        for f in used {
            let r = reaches[f.name]!
            var fused: [Range<Int>: Fusion.Fused] = [:]
            for s in Set(cuts[f.name]!.alone + cuts[f.name]!.beside) {
                let passed = passes(r, s)
                let later = Set(passed.indices.flatMap { k in passed[k].compactMap { passing(r[s.lowerBound + k].inputs[$0]!) } })
                var names: [[String: Aicode.Flow.Name]] = [], inputs: [String: Fusion.Bound] = [:], outputs: [String: Fusion.Bound] = [:]
                var given: [String: String] = [:], taken = Set<String>(), givenOut: [String: String] = [:], takenOut = Set<String>()
                func name(_ local: String, _ j: Int, _ id: String, _ given: inout [String: String], _ taken: inout Set<String>) -> (String, Bool) {
                    if let n = given[id] { return (n, false) }
                    let n = taken.contains(local) ? "\(local)@\(j)" : local
                    (given[id], taken) = (n, taken.union([n]))
                    return (n, true)
                }
                for (k, j) in s.enumerated() {
                    var step: [String: Aicode.Flow.Name] = [:]
                    let locals = Set(r[j].outputs.keys)
                    for (local, t) in r[j].inputs.sorted(by: { $0.key < $1.key }) {
                        if passed[k].contains(local) { step[local] = .init(argument: nil, identity: passing(t)); continue }
                        let (n, new) = name(local, j, identity(t), &given, &taken)
                        if new { inputs[n] = .init(step: j, local: local, shadowed: locals.contains(local)) }
                        step[local] = .init(argument: n)
                    }
                    for (local, t) in r[j].outputs.sorted(by: { $0.key < $1.key }) {
                        let id = passing(t)
                        let inner = !d.tapped && id.map(later.contains) == true
                            && !buffers(t).contains { read.contains($0) || streams.contains($0.tensor) }
                        if inner { mentioned.formUnion(buffers(t).map(\.tensor)); step[local] = .init(argument: nil, identity: id); continue }
                        let (n, new) = name(local, j, identity(t), &givenOut, &takenOut)
                        if new { outputs[n] = .init(step: j, local: local, shadowed: false) }
                        step[local] = .init(argument: n, identity: id)
                        bound.formUnion(buffers(t))
                    }
                    names.append(step)
                }
                fused[s] = .init(names: names, inputs: inputs, outputs: outputs)
            }
            for s in Set(cuts[f.name]!.alone + cuts[f.name]!.beside) {
                for (k, passed) in passes(r, s).enumerated() {
                    for (name, t) in r[s.lowerBound + k].inputs where !passed.contains(name) { bound.formUnion(buffers(t)) }
                }
            }
            fusions[f.name] = Fusion(alone: cuts[f.name]!.alone, beside: cuts[f.name]!.beside, fused: fused, emission: d.emission)
        }
        return (fusions, mentioned.subtracting(bound.map(\.tensor)).subtracting(streams))
    }

    /// **The module of a fused function**: its steps' bodies in order, each over its own context (`Form.contexts`), tapped
    /// where the build is and the step taps.
    static func fusedModule(_ f: Form, _ steps: Range<Int>, _ fused: Fusion.Fused, emission: Aicode.Flow.Emission, build: Build) throws -> Aicode.Module {
        try Aicode.Flow.fused(rows: build.rows, emission: emission, parts: steps.enumerated().map { k, j in
            let s = f.steps[j]
            let context = build.beside.flatMap { b in f.beside?(s.name, b) } ?? f.contexts[s.name]!
            return Aicode.Flow.Part(context: context, tapped: build.tapped && s.taps, names: fused.names[k]) { try s.body!($0) }
        })
    }
}
