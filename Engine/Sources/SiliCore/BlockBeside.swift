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
            into.outputs = [(n, b.cast(b.binary(.divide, t, factor), to: .f16)), (f, b.cast(factor, to: .f16))]
            modules[conversion(r.name, neural: true)] = (into, .gpu)

            var out = Aicode.Module(arguments: [(n, Aicode.tensor([1, unit, r.width], .f16)), (f, Aicode.tensor([1, unit, 1], .f16))])
            let o = out.body
            let v = o.binary(.mul, o.cast(out.argument(n), to: .f32), o.cast(out.argument(f), to: .f32))
            out.outputs = [(r.name, o.castUnlessSame(v, to: e))]
            modules[conversion(r.name, neural: false)] = (out, .gpu)
        }
        return modules
    }

    /// **The mixed streams' first `rows` rows brought to the ANE's format**, the rest to the GPU's: the rows between those
    /// they hold now (`besideRows`) and `rows` converted, a unit a call, in the stream's order.
    func convert(to rows: Int) async throws {
        guard rows != besideRows else { return }
        let streams = Self.converted(declaration)
        guard !streams.isEmpty else { besideRows = rows; return }
        precondition(rows % unit == 0 && besideRows % unit == 0, "\(declaration.name): the ANE's rows not whole units")
        let neural = rows > besideRows
        for r in streams {
            let f = Self.conversion(r.name, neural: neural)
            for start in stride(from: min(rows, besideRows), to: max(rows, besideRows), by: unit) {
                var written = Set<String>()
                _ = try await encode(f, views(f, start: start, group: nil, pass: nil, step: nil, call: [:], neural: false, written: &written), flops: 0)
            }
        }
        besideRows = rows
    }

    /// Whether function `f` reads or writes a mixed stream's rows (an edge's: the client's, in the GPU's format).
    func touchesStream(_ f: String, group: Group?, call: [String: Bind]) -> Bool {
        guard besideRows > 0, let sig = signatures[f] else { return false }
        let streams = Set(Self.converted(declaration).map(\.name))
        return (sig.inputs + sig.outputs).contains { arg, _, _ in
            if case .rows(let t, _, _)? = resolver.resolved(arg, input: true, group: group, pass: nil, step: nil, call: call) { streams.contains(t) } else { false }
        }
    }

    /// The mixed streams in the GPU's format before the CPU reads or writes per-row tensor `name`.
    func plain(_ name: String) async {
        guard besideRows > 0, Self.converted(declaration).contains(where: { $0.name == name || $0.neuralFactor == name }) else { return }
        do { try await convert(to: 0) } catch { preconditionFailure("\(declaration.name): the streams not converted back: \(error)") }
    }
}
