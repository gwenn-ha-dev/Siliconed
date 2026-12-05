import Foundation
@testable import SiliCore
import Testing

/// **A step written once, its two modules** (`Aicode.Flow`), built by hand without Metal: what each emission reads and
/// writes — the stream's factor and the products' target under the guard alone, a factor three products share written
/// once, the ANE's codes at their copy's layout.
@Suite struct Flows {
    typealias Argument = Aicode.Flow.Argument

    static func context(_ e: Aicode.Flow.Emission, codes: Bool = false) -> Aicode.Flow.Context {
        let el: Aicode.Element = e.isGuarded ? .f16 : .bf16, guarded = e.isGuarded
        var t: [String: Argument] = [
            "x": .rows(width: 256, element: el, count: 64, whole: false, factor: guarded ? "x_factor" : nil),
            "y": .rows(width: 256, element: el, count: 64, whole: false, factor: guarded ? "y_factor" : nil),
            "x_factor": .rows(width: 1, element: .f16, count: 64, whole: false, factor: nil),
            "y_factor": .rows(width: 1, element: .f16, count: 64, whole: false, factor: nil),
            "a": .rows(width: 256, element: el, count: 64, whole: false, factor: guarded ? "ab_factor" : nil),
            "b": .rows(width: 256, element: el, count: 64, whole: false, factor: guarded ? "ab_factor" : nil),
            "ab_factor": .rows(width: 1, element: .f16, count: 64, whole: false, factor: nil),
            "gate": .tensor(bytes: 512),
        ]
        for w in ["p", "q"] {
            t[w] = codes ? .weight(shape: [1, 256, 256], element: .si8, transposed: false) : .weight(shape: [256, 256], element: el, transposed: false)
        }
        return .table(t)
    }

    static func body(_ f: Aicode.Flow) {
        let x = f.rows("x")
        let pq = f.products(f.layerNorm(x, eps: 1e-6), ["p", "q"])
        f.write("a", pq[0]); f.write("b", pq[1])
        f.write("y", f.update(x, plus: pq[0], gate: f.tensor("gate", [1, 1, 256])))
    }

    static func arguments(_ m: Aicode.Module) -> [String: [Int]] {
        Dictionary(uniqueKeysWithValues: zip(m.argumentNames, m.body.arguments).map { ($0, Aicode.shape($1).shape) })
    }

    /// Plain: the stream, the weights as they lie (`[in, out]`), the gate; no factor, no target; the outputs as written.
    @Test func thePlainEmissionReadsWhatTheStepNames() {
        let m = Aicode.Flow.module(rows: 64, emission: .plain(.bf16), context: Self.context(.plain(.bf16)), Self.body)
        #expect(Set(m.argumentNames) == ["x", "p", "q", "gate"])
        #expect(Self.arguments(m)["p"] == [256, 256])
        #expect(m.outputs.map(\.name) == ["a", "b", "y"])
        #expect(Aicode.shape(m.body.types[m.argumentNames.firstIndex(of: "x")!]).element == .bf16)
    }

    /// Guarded: the stream's factor and the products' one target read; the factor the two products share written once.
    @Test func theGuardedEmissionCarriesTheFactors() {
        let m = Aicode.Flow.module(rows: 64, emission: .guarded(neural: false), context: Self.context(.guarded(neural: false)), Self.body)
        #expect(Set(m.argumentNames) == ["x", "x_factor", "p", "q", "p+q_target", "gate"])
        #expect(Self.arguments(m)["x_factor"] == [1, 64, 1] && Self.arguments(m)["p+q_target"] == [1, 1, 1])
        #expect(m.outputs.map(\.name) == ["a", "ab_factor", "b", "y", "y_factor"])
        #expect(Aicode.Flow.targeted("p+q_target") == ["p", "q"] && Aicode.Flow.targeted("x") == nil)
    }

    /// On codes, the GPU's at their layout `[p, out, in / p]`, the ANE's at its copy's `[1, in, out]`, each with its scales.
    @Test func theANEReadsItsCopyOfTheCodes() {
        let gpu = Aicode.Flow.module(rows: 64, emission: .guarded(neural: false), context: Self.context(.guarded(neural: false), codes: true), Self.body)
        let ane = Aicode.Flow.module(rows: 64, emission: .guarded(neural: true), context: Self.context(.guarded(neural: true), codes: true), Self.body)
        #expect(Self.arguments(gpu)["p"] == [1, 256, 256] && Self.arguments(gpu)["p_scale"] == [1, 1, 256])
        #expect(Self.arguments(ane)["p"] == [1, 256, 256] && Self.arguments(ane)["q_scale"] == [1, 1, 256])
        #expect(gpu.body.ops.contains { $0.name == "quantize_v2" } && !ane.body.ops.contains { $0.name == "quantize_v2" })
    }

    /// A head's norm reads a product's rows as heads (`[1, rows, heads · hd]`), its gain a head's; the rotation after it.
    @Test func aHeadNormReadsAProductsRowsAsHeads() {
        for e in [Aicode.Flow.Emission.plain(.bf16), .guarded(neural: false)] {
            var t: [String: Argument] = ["gain": .weight(shape: [128], element: e.isGuarded ? .f16 : .bf16, transposed: false),
                                         "cos": .rows(width: 64, element: .f32, count: 64, whole: false, factor: nil),
                                         "sin": .rows(width: 64, element: .f32, count: 64, whole: false, factor: nil),
                                         "q": .rows(width: 256, element: e.isGuarded ? .f16 : .bf16, count: 64, whole: false, factor: nil)]
            t["x"] = .rows(width: 256, element: e.isGuarded ? .f16 : .bf16, count: 64, whole: false, factor: e.isGuarded ? "x_factor" : nil)
            t["x_factor"] = .rows(width: 1, element: .f16, count: 64, whole: false, factor: nil)
            t["p"] = .weight(shape: [256, 256], element: e.isGuarded ? .f16 : .bf16, transposed: false)
            let m = Aicode.Flow.module(rows: 64, emission: e, context: .table(t)) { f in
                let q = f.product(f.layerNorm(f.rows("x"), eps: 1e-6), "p")
                let (c, s) = (f.rows("cos", shape: [64, 1, 64]), f.rows("sin", shape: [64, 1, 64]))
                f.write("q", f.reshape(f.rope(f.headNorm(q, heads: 2, eps: 1e-5, gain: .weight("gain")), cos: c, sin: s, .halves), [1, 64, 256]))
            }
            #expect(Aicode.shape(m.body.types[m.outputs[0].value]).shape == [1, 64, 256], "\(e)")
        }
    }

    /// **A low-rank path's factors are read in the flow's element** (`LowRank.write`): under the guard f16, `x · down` in
    /// f16; plain bf16, `x · down` in f32.
    @Test func aLowRankPathsFactorsAreTheFlowsElement() {
        for e in [Aicode.Flow.Emission.plain(.bf16), .guarded(neural: false)] {
            let el: Aicode.Element = e.isGuarded ? .f16 : .bf16
            var t: [String: Argument] = ["x": .rows(width: 256, element: el, count: 64, whole: false, factor: e.isGuarded ? "x_factor" : nil),
                                         "p": .weight(shape: [256, 256], element: el, transposed: false),
                                         "p_down": .tensor(bytes: 256 * 32 * 2), "p_up": .tensor(bytes: 32 * 256 * 2),
                                         "q": .rows(width: 256, element: el, count: 64, whole: false, factor: e.isGuarded ? "q_factor" : nil)]
            if e.isGuarded {
                t["x_factor"] = .rows(width: 1, element: .f16, count: 64, whole: false, factor: nil)
                t["q_factor"] = .rows(width: 1, element: .f16, count: 64, whole: false, factor: nil)
            }
            let m = Aicode.Flow.module(rows: 64, emission: e, context: .table(t)) { f in f.write("q", f.product(f.rows("x"), "p")) }
            let at = Dictionary(uniqueKeysWithValues: zip(m.argumentNames, m.body.arguments).map { ($0, Aicode.shape($1)) })
            #expect(at["p_down"]?.element == el && at["p_down"]?.shape == [256, 32] && at["p_up"]?.element == el, "\(e)")
            let inner = m.body.ops.filter { $0.name == "broadcasting_batch_matmul_v1" }.map { Aicode.shape($0.results[0]) }.filter { $0.shape == [64, 32] }
            #expect(inner.map(\.element) == [e.isGuarded ? .f16 : .f32], "\(e)")
        }
    }

    /// **A mixed value passed within a fused function** (`Flow.writeBeside`): two GPU steps beside the ANE, in the file's
    /// format on codes; the first writes `h`, its first 32 rows the ANE's in f16 under their factor, the rest the GPU's;
    /// the second reads `h` whole. It reads the value the first computed, all 64 rows — not the GPU's rows that `output`
    /// writes out, nor the arena's —, and the function still writes out both parts for the functions outside.
    @Test func aMixedValueWrittenBesideTheANEPassesWhole() throws {
        let rows: Int = 64, w: Int = 256, ane = Aicode.Flow.Beside(rows: 32, whole: 64, factored: true)
        let t: [String: Argument] = [
            "x": .rows(width: w, element: .bf16, count: rows, whole: false, factor: nil),
            "h": .rows(width: w, element: .bf16, count: rows, whole: false, factor: nil),
            "y": .rows(width: w, element: .bf16, count: rows, whole: false, factor: nil),
            "p": .weight(shape: [1, w, w], element: .si8, transposed: false),
        ]
        let context = Aicode.Flow.Context({ name, _ in t[name] }, beside: { $0 == "h" ? ane : nil })
        typealias Name = Aicode.Flow.Name
        let first = Aicode.Flow.Part(context: context, tapped: false,
                                     names: ["x": Name(argument: "x"), "p": Name(argument: "p"), "p_scale": Name(argument: "p_scale"),
                                             "h": Name(argument: "h", identity: "h")]) { f in f.write("h", f.product(f.rows("x"), "p")) }
        let second = Aicode.Flow.Part(context: context, tapped: false,
                                      names: ["h": Name(argument: nil, identity: "h"), "y": Name(argument: "y")]) { f in
            f.write("y", f.gelu(f.rows("h")))
        }
        let m = try Aicode.Flow.fused(rows: rows, emission: .plain(.bf16), parts: [first, second])
        #expect(Set(m.argumentNames) == ["x", "p", "p_scale"])
        let out = Dictionary(uniqueKeysWithValues: m.outputs.map { ($0.name, Aicode.shape(m.body.types[$0.value]).shape) })
        #expect(out == ["h@ane": [1, 32, w], "h@ane.factor": [1, 32, 1], "h": [1, 32, w], "y": [1, rows, w]])
    }

    /// **The plain emission on codes is the Compact's form C**: activations in bf16, int8 × int8 (`w8a8`), no target, no
    /// factor, the result in bf16.
    @Test func thePlainEmissionOnCodesQuantizesBF16Rows() {
        let m = Aicode.Flow.module(rows: 64, emission: .plain(.bf16), context: Self.context(.plain(.bf16), codes: true), Self.body)
        #expect(Set(m.argumentNames) == ["x", "p", "p_scale", "q", "q_scale", "gate"])
        #expect(m.body.ops.contains { $0.name == "quantize_v2" })
        #expect(m.outputs.allSatisfy { Aicode.shape(m.body.types[$0.value]).element == .bf16 })
    }
}
