import CoreAI
import Foundation

/// **The streams beside the ANE in another format** (`Declaration.beside`): a mixed stream's first rows lie as the ANE
/// reads them, f16 under the guard, its others in the GPU's format (`Rows.mixed`). What a pass leaves in its rows the next
/// one reads; so where the next pass shares other rows, or an edge (the client's own functions, in the GPU's format)
/// reads or writes the stream, the rows between are converted first, by the GPU in the stream's order: a function of
/// the ANE's unit each way, in place, a unit a call. The other mixed tensors live within a pass.
extension Block {
    /// The functions of a stream's conversion, `<stream>` in, `<stream>` out.
    static func conversion(_ stream: String, neural: Bool) -> String { edge("~ane.\(neural ? "in" : "out").\(stream)") }

    /// The streams converted: per-row tensors with an other buffer, mixed.
    static func converted(_ d: Declaration) -> [Rows] { d.beside ? d.perRow.filter { $0.mixed && $0.next != nil } : [] }

    /// **Each mixed stream's conversions at `unit` rows**, both on the GPU. In: its rows in its type, widened to f32, as t / F
    /// in f16 and F a row in f16, e = round(log₂ max|t| + ½) − 14 within [−14, 15] — the stream held as the ANE's steps hold
    /// it, its rows' largest in [2¹³, 2¹⁴] (`Aicode.Block.stream`), F among f16's normals (a row past 2²⁹ comes out past
    /// 2¹⁴, past f16 from 2³¹; one under 1, under 2¹³). Out: t · F in f32, rounded once to its type.
    static func conversions(_ d: Declaration, unit: Int) -> [String: (module: Aicode.Module, unit: ComputeUnitKind)] {
        var modules: [String: (module: Aicode.Module, unit: ComputeUnitKind)] = [:]
        for r in converted(d) {
            precondition(r.neuralFactor != nil, "\(r.name): a mixed stream with no factor on the ANE's rows")
            let e = Aicode.Flow.scalarElement(r.type), (n, f) = (Aicode.Flow.Beside.neural(r.name), Aicode.Flow.Beside.factor(r.name))
            var into = Aicode.Module(arguments: [(r.name, Aicode.tensor([1, unit, r.width], e))])
            let b = into.body
            let t = b.castUnlessSame(into.argument(r.name), to: .f32)
            let top = b.scale("maximum", b.reduceMax(b.primitive("abs", t), axes: [2]), 0x1p-14)
            var x = b.primitive("round", b.scale("add", b.scale("mul", b.primitive("log", top), 1 / Foundation.log(2.0)), 0.5))
            x = b.scale("minimum", b.scale("maximum", b.scale("sub", x, 14), -14), 15)
            func power(_ k: Int) -> Int { b.primitive("round", b.scale("pow", b.scale("maximum", k, 0), 2, scalarFirst: true)) }
            let factor = b.binary(.divide, power(x), power(b.scale("mul", x, -1)))
            into.outputs = [(n, b.cast(b.binary(.divide, t, factor), to: .f16)), (f, Aicode.Flow.laid(b.cast(factor, to: .f16), in: b))]
            modules[conversion(r.name, neural: true)] = (into, .gpu)

            var out = Aicode.Module(arguments: [(n, Aicode.tensor([1, unit, r.width], .f16)), (f, Aicode.tensor([1, unit, Aicode.Flow.factorColumns], .f16))])
            let o = out.body
            let v = o.binary(.mul, o.cast(out.argument(n), to: .f32), o.cast(o.slice(out.argument(f), axis: 2, start: 0, size: 1), to: .f32))
            out.outputs = [(r.name, o.castUnlessSame(v, to: e))]
            modules[conversion(r.name, neural: false)] = (out, .gpu)
        }
        return modules
    }

    /// **The tensors whose buffers turn after a pass that wrote `written`**: those, and each mixed stream's factor on the
    /// ANE's rows with its stream. A pass of the GPU alone (a prefix's) writes the stream and no factor: turned apart, an
    /// odd count of such passes left the ANE reading each row under the factor of the other buffer's.
    static func turned(_ written: Set<String>, _ d: Declaration) -> Set<String> {
        written.union(d.perRow.filter { written.contains($0.name) }.compactMap(\.neuralFactor))
    }

    /// **What each buffer of each mixed stream holds**, as the ANE's rows of it: its first `rows` rows in the ANE's format,
    /// the rest in the GPU's. A pass writes the stream's other buffer and swaps, so the two buffers hold what two different
    /// passes left; tracked apart, a conversion of one never stands for the other's.
    struct Held: Equatable {
        /// By stream, the rows of buffer 0 and of buffer 1 (the stream's `#0`, `#1`).
        var rows: [String: [Int]] = [:]

        /// Whether any buffer holds rows in the ANE's format.
        var any: Bool { rows.values.contains { $0.contains { $0 > 0 } } }

        /// **The conversions that bring both buffers of `streams` to `rows`**, in the stream's order, one per buffer that
        /// holds another count: both, since the pass about to run, or an edge, writes the one it swaps in over rows it
        /// may leave to the other's format. Recorded as made.
        mutating func plan(to rows: Int, streams: [String]) -> [(stream: String, buffer: Int, from: Int, to: Int)] {
            var steps: [(stream: String, buffer: Int, from: Int, to: Int)] = []
            for s in streams {
                var held = self.rows[s] ?? [0, 0]
                for b in held.indices where held[b] != rows { steps.append((s, b, held[b], rows)); held[b] = rows }
                self.rows[s] = held
            }
            return steps
        }
    }

    /// **The mixed streams' first `rows` rows brought to the ANE's format**, the rest to the GPU's, in each of their two
    /// buffers: the rows between those each holds now and `rows` converted, a unit a call, in the stream's order.
    func convert(to rows: Int) async throws {
        let streams = Self.converted(declaration)
        guard !streams.isEmpty else { return }
        let steps = besideHeld.plan(to: rows, streams: streams.map(\.name))
        for step in steps {
            precondition(rows % unit == 0 && step.from % unit == 0, "\(declaration.name): the ANE's rows not whole units")
            let r = streams.first { $0.name == step.stream }!
            let f = Self.conversion(r.name, neural: rows > step.from)
            // The conversion's views read the stream's current buffer: the one converted is made it for the calls.
            let names = [r.name] + (r.neuralFactor.map { [$0] } ?? [])
            let saved = names.map { current[$0] }
            for n in names where current[n] != nil { current[n] = step.buffer }
            defer { for (n, c) in zip(names, saved) { current[n] = c } }
            for start in stride(from: min(rows, step.from), to: max(rows, step.from), by: unit) {
                var written = Set<String>()
                _ = try await encode(f, views(f, start: start, group: nil, pass: nil, step: nil, call: [:], neural: false, written: &written), rows: unit, flops: 0)
            }
        }
    }

    /// Whether function `f` reads or writes a mixed stream's rows (an edge's: the client's, in the GPU's format).
    func touchesStream(_ f: String, group: Group?, call: [String: Bind]) -> Bool {
        guard besideHeld.any, let sig = signatures[f] else { return false }
        let streams = Set(Self.converted(declaration).map(\.name))
        return (sig.inputs + sig.outputs).contains { arg, _, _ in
            if case .rows(let t, _, _)? = resolver.resolved(arg, input: true, group: group, pass: nil, step: nil, call: call) { streams.contains(t) } else { false }
        }
    }

    /// The mixed streams in the GPU's format before the CPU reads or writes per-row tensor `name`.
    func plain(_ name: String) async {
        guard besideHeld.any, Self.converted(declaration).contains(where: { $0.name == name || $0.neuralFactor == name }) else { return }
        do { try await convert(to: 0) } catch { preconditionFailure("\(declaration.name): the streams not converted back: \(error)") }
    }
}
