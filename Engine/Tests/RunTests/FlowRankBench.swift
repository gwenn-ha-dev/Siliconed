import CoreAI
import Foundation
import Metal
import SiliCore
import Testing

/// **A block's second function in Flow, by the rank its values travel in** (`anima-post-flow-au-pas-de-main`): the
/// attention over every key from queries heads first, its output product and gated update, a modulated norm, a query
/// product normed by heads, an attention against a fixed context, its product and update, a GELU feed-forward and its
/// update — written once, its rows read `[1, rows, d]` (Flow's default) or `[rows, d]` (a hand-written function's), the
/// modulation's rows `[1, 1, d]` or `[1, d]`. At 4096 rows of 2048, 16 heads of 128, a context of 512, a feed-forward of
/// 8192: a transformer of 2 billion bf16 weights at 4096 rows, whose hand-written function runs 616 ms a step of 28
/// blocks against 634 for Flow's (01/12/2026, the Mac mini M5 Pro). The question: does the rank cost those 18 ms? Bar set
/// before: the rank is the gap if `[rows, d]` runs ≥ 2 % faster than `[1, rows, d]` (the gap is 2.9 %) — measured
/// 01/12, +0.1 %: it is not. Then the weights: Flow's plain product reads each weight as an argument `[1, in, out]` and
/// reshapes it to `[in, out]` inside the function, the hand-written one reads `[in, out]` as it lies (`direct`). Same
/// bar.
extension Runs {
    static func secondFunction(rows: Int, d: Int, context c: Int, hidden: Int) -> [String: Argument] {
        var t: [String: Argument] = [:]
        for n in ["x", "y", "q"] { t[n] = .rows(width: d, element: .bf16, count: rows, whole: false, factor: nil) }
        for n in ["K", "V"] { t[n] = .rows(width: d, element: .bf16, count: rows, whole: true, factor: nil) }
        for w in ["o", "cq", "co"] { t[w] = .weight(shape: [d, d], element: .bf16, transposed: false) }
        t["m1"] = .weight(shape: [d, hidden], element: .bf16, transposed: false)
        t["m2"] = .weight(shape: [hidden, d], element: .bf16, transposed: false)
        t["g"] = .weight(shape: [hd], element: .bf16, transposed: false)
        for g in ["gate1", "shift2", "scale2", "gate2", "shift3", "scale3", "gate3"] { t[g] = .tensor(bytes: d * 2) }
        t["mask"] = .tensor(bytes: rows * 2)
        for n in ["ctx_k", "ctx_v"] { t[n] = .tensor(bytes: c * d * 2) }
        t["ctx_mask"] = .tensor(bytes: c * 2)
        return t
    }

    /// The function's body; `flat`: its rows `[rows, d]`, its modulation's `[1, d]`; `direct`: its products on the weights
    /// read `[in, out]`, as a hand-written function reads them.
    static func second(_ f: Flow, d: Int, context c: Int, flat: Bool, direct: Bool = false) {
        let (r, heads, k) = (f.rows, d / hd, f.rows)
        let row = flat ? [r, d] : [1, r, d]
        func gain(_ n: String) -> Flow.Value { f.tensor(n, flat ? [1, d] : [1, 1, d]) }
        func modulated(_ x: Flow.Value, _ i: Int) -> Flow.Value {
            f.modulate(f.layerNorm(x, eps: 1e-6), scale: gain("scale\(i)"), shift: gain("shift\(i)"))
        }
        func rowsFirst(_ o: Flow.Value) -> Flow.Value { f.reshape(f.transpose(f.reshape(o, [heads, r, hd]), [1, 0, 2]), row) }
        func keys(_ t: String) -> Flow.Value { f.transpose(f.rows(t, shape: [1, k, heads, hd]), [0, 2, 1, 3]) }
        func product(_ x: Flow.Value, _ name: String) -> Flow.Value {
            guard direct else { return f.product(x, name) }
            let w = f.weight(name), (ws, xs) = (Aicode.shape(f.block.types[w.unit]).shape, Aicode.shape(f.block.types[x.unit]).shape)
            let m = xs.dropLast().reduce(1, *)
            let y = f.block.matmul(f.block.reshape(x.unit, [m, ws[0]]), w.unit, result: Aicode.tensor([m, ws[1]], .bf16))
            return Flow.Value(f.block.reshape(y, Array(xs.dropLast()) + [ws[1]]))
        }
        let scale = 1 / Double(hd).squareRoot()
        let o = f.attention(f.rows("q", shape: [1, heads, r, hd]), keys("K"), keys("V"), mask: f.tensor("mask", [1, k]), scale: scale, symbol: "sdpa_self")
        let x1 = f.update(f.rows("x", shape: row), plus: product(rowsFirst(o), "o"), gate: gain("gate1"))
        let cq = f.rounded(f.headNorm(product(modulated(x1, 2), "cq"), heads: heads, eps: 1e-5, gain: .weight("g")))
        let q2 = f.reshape(f.transpose(cq, [1, 0, 2]), [1, heads, r, hd])
        let o2 = f.attention(q2, f.tensor("ctx_k", [1, heads, c, hd]), f.tensor("ctx_v", [1, heads, c, hd]), mask: f.tensor("ctx_mask", [1, c]),
                             scale: scale, symbol: "sdpa_cross")
        let x2 = f.update(x1, plus: product(rowsFirst(o2), "co"), gate: gain("gate2"))
        let ff = product(f.gelu(product(modulated(x2, 3), "m1")), "m2")
        f.write("y", f.update(x2, plus: ff, gate: gain("gate3")))
    }

    @Test(.enabled(if: benchEnabled))
    func benchASecondFunctionByRank() async throws {
        let bench = try await Bench()
        try await Self.warm(bench)
        let (rows, d, c, hidden) = (4096, 2048, 512, 8192)
        let args = Self.secondFunction(rows: rows, d: d, context: c, hidden: hidden)
        let ranked = try await Chain(bench, rows: rows, args: args, layers: 28, sets: 4, label: "rank3") { Self.second($0, d: d, context: c, flat: false) }
        let flat = try await Chain(bench, rows: rows, args: args, layers: 28, sets: 4, label: "rank2") { Self.second($0, d: d, context: c, flat: true) }
        var a: [Double] = [], b: [Double] = []
        for _ in 0..<3 {
            a.append(try await Self.perLayer(bench, ranked))
            b.append(try await Self.perLayer(bench, flat))
        }
        let (ma, mb) = (a.sorted()[1], b.sorted()[1])
        Self.report(["bench": "second-function-by-rank", "rows": rows, "d": d, "rank3_ms": ma * 1e3, "rank2_ms": mb * 1e3,
                     "rank3_step_ms": ma * 28e3, "rank2_step_ms": mb * 28e3, "rank3_over_rank2": ma / mb - 1,
                     "rank3_tflops": Double(ranked.flops) / ma / 1e12, "rank2_tflops": Double(flat.flops) / mb / 1e12])
    }
}

extension Runs {
    @Test(.enabled(if: benchEnabled))
    func benchASecondFunctionByItsWeightsRead() async throws {
        let bench = try await Bench()
        try await Self.warm(bench)
        let (rows, d, c, hidden) = (4096, 2048, 512, 8192)
        let args = Self.secondFunction(rows: rows, d: d, context: c, hidden: hidden)
        let flow = try await Chain(bench, rows: rows, args: args, layers: 28, sets: 4, label: "w3") { Self.second($0, d: d, context: c, flat: false) }
        let direct = try await Chain(bench, rows: rows, args: args, layers: 28, sets: 4, label: "w2") {
            Self.second($0, d: d, context: c, flat: false, direct: true)
        }
        var a: [Double] = [], b: [Double] = []
        for _ in 0..<3 {
            a.append(try await Self.perLayer(bench, flow))
            b.append(try await Self.perLayer(bench, direct))
        }
        let (ma, mb) = (a.sorted()[1], b.sorted()[1])
        Self.report(["bench": "second-function-by-weights-read", "rows": rows, "d": d, "flow_step_ms": ma * 28e3, "direct_step_ms": mb * 28e3,
                     "flow_over_direct": ma / mb - 1, "flow_tflops": Double(flow.flops) / ma / 1e12, "direct_tflops": Double(direct.flops) / mb / 1e12])
    }
}
