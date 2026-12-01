import Foundation
import SiliCore

/// **An Anima block, written once** (`CosmosTransformerBlock`; `AnimaCosmosDiT` says the math), in the engine's
/// vocabulary (`Aicode.Flow`): the engine emits it plain in bf16 on the GPU alone (the Standard, its values rounded where
/// diffusers' bf16 rounds them: every op of bf16 operands is), or under the guard of f16 (the Compact's, the Standard's
/// beside the ANE). Seven steps, each what it means; the engine groups them into functions (`Block.fusing`): on the GPU
/// alone, `pre` + `heads`, then `attention` to `ffn`, cut where the attention reads every key (`whole`); beside the ANE,
/// where its steps and the GPU's alternate too:
///
///     pre        either  n₁ = LN(x) · (1 + s₁) + t₁ → q̂, k̂, v = the products of n₁
///     heads      GPU     q, k = RoPE(RMS_head(q̂, k̂) · γ), by halves, every key before any query reads it
///     attention  GPU     o = sdpa(q, K, V, mask) over every row
///     out        either  x₁ = x + g₁ · W_o(o); n₂ = LN(x₁) · (1 + s₂) + t₂ → ĉq = W_cq(n₂)
///     cross      GPU     RMS_head(cq) · γ, sdpa against the prompt's keys
///     crossout   either  x₂ = x₁ + g₂ · W_co(o)
///     ffn        either  y = x₂ + g₃ · W₂(GELU(W₁(LN(x₂) · (1 + s₃) + t₃)))
///
/// What Anima's block is: a LayerNorm without affine (`CosmosAdaLayerNormZero`, ε = 10⁻⁶) modulated by the rows the
/// modulation's edge writes (shift, 1 + scale, gate: a row each of `self`, `cross`, `mlp`); its gates unbounded (no tanh);
/// head norms RMS (ε = 10⁻⁵) with a gain; the RoPE by halves (`use_real_unbind_dim=-2`), in f32 rounded once; the exact
/// GELU (erf); no bias, no sandwich norm. `out` holds the cross-attention's query too, since `cross` reads across rows.
/// Block 0's branches (`attn1`, `attn2`, `ff`, each product's true value before its gate) are tapped in a check's run.
enum AnimaBlock {
    static let d = AnimaFunction.d, heads = AnimaFunction.heads, hd = AnimaFunction.hd

    typealias Value = Aicode.Flow.Value

    /// The products each step reads together, under one target (`Aicode.Flow.target`).
    static let products: [[String]] = [["q", "k", "v"], ["o"], ["cq"], ["co"], ["m1"], ["m2"]]

    /// A sublayer's row of the modulation (`AnimaFunction`'s `modulation`).
    static func row(_ f: Aicode.Flow, _ name: String) -> Value { f.tensor(name, [1, 1, d]) }
    /// LN(x) · (1 + s_k) + t_k.
    static func modulated(_ f: Aicode.Flow, _ x: Value, _ k: Int) -> Value {
        f.modulate(f.layerNorm(x, eps: 1e-6), scale: row(f, "scale\(k)"), shift: row(f, "shift\(k)"))
    }
    /// `[1, heads, rows, hd]` back to the rows `[1, rows, d]`.
    static func rowsFirst(_ f: Aicode.Flow, _ o: Value) -> Value {
        f.reshape(f.transpose(f.reshape(o, [heads, f.rows, hd]), [1, 0, 2]), [1, f.rows, d])
    }
    /// `[rows, heads, hd]` heads first, `[1, heads, rows, hd]`.
    static func headsFirst(_ f: Aicode.Flow, _ t: Value) -> Value { f.reshape(f.transpose(t, [1, 0, 2]), [1, heads, f.rows, hd]) }

    /// RMS_head(t) · γ, then the RoPE by halves at the call's rows.
    static func roped(_ f: Aicode.Flow, _ t: String, _ gain: String) -> Value {
        let (cos, sin) = (f.rows("cos", shape: [f.rows, 1, hd / 2]), f.rows("sin", shape: [f.rows, 1, hd / 2]))
        return f.rope(f.headNorm(f.rows(t), heads: heads, eps: 1e-5, gain: .weight(gain)), cos: cos, sin: sin, .halves)
    }

    /// The steps over `keys` rows of the self-attention, `context` rows of the cross-attention's; `taps`: the branches
    /// tapped (a check's).
    static func steps(keys k: Int, context c: Int, taps: Bool) -> [Block.Step] {
        let scale = 1 / Double(hd).squareRoot()
        return [
            // v written as its true value, as the attention reads it: q̂ and k̂ keep the factor they share, through their norms.
            .init("pre") { f in
                let qkv = f.products(modulated(f, f.rows("x"), 1), ["q", "k", "v"])
                f.write("qh", qkv[0])
                f.write("kh", qkv[1])
                f.write("v", qkv[2])
            },
            // k the rows first, `[1, rows, heads, hd]`: a call's rows a block of the sequence's, written whole, its heads taken
            // first inside the attention (measured 19/11 on Z: the same bits, the write twice faster). A step of its own, every
            // key written before the attention reads them all; q's norm and RoPE with k's, before the attention's whole read:
            // done inside the attention, they cost 16 ms a step at 1024² on the mini (01/12), the engine's cut before that
            // read leaving them on the attention's side, apart from the products'.
            .init("heads", on: .gpu) { f in
                f.write("q", headsFirst(f, roped(f, "qh", "q_norm")))
                f.write("k", f.reshape(roped(f, "kh", "k_norm"), [1, f.rows, heads, hd]))
            },
            // q bound: the block's product q would take the name first (a weight before a per-row tensor).
            .init("attention", on: .gpu, whole: ["k", "v"], bind: ["q": .rows("q"), "o": .rows("attended")]) { f in
                func keys(_ t: String) -> Value { f.transpose(f.rows(t, shape: [1, k, heads, hd]), [0, 2, 1, 3]) }
                let o = f.attention(f.rows("q", shape: [1, heads, f.rows, hd]), keys("k"), keys("v"), mask: f.tensor("mask", [1, k]),
                                    scale: scale, symbol: "sdpa_self")
                f.write("o", rowsFirst(f, o))
            },
            .init("out", bind: ["y": .rows("mid")], taps: taps) { f in
                let p = f.product(f.rows("attended"), "o")
                f.tap("attn1", p)
                let x1 = f.update(f.rows("x"), plus: p, gate: row(f, "gate1"))
                f.write("y", x1)
                f.write("cqh", f.product(modulated(f, x1, 2), "cq"))
            },
            .init("cross", on: .gpu, bind: ["o": .rows("attended")]) { f in
                let q = headsFirst(f, f.rounded(f.headNorm(f.rows("cqh"), heads: heads, eps: 1e-5, gain: .weight("cq_norm"))))
                let o = f.attention(q, f.tensor("ctx_k", [1, heads, c, hd]), f.tensor("ctx_v", [1, heads, c, hd]), mask: f.tensor("ctx_mask", [1, c]),
                                    scale: scale, symbol: "sdpa_cross")
                f.write("o", rowsFirst(f, o))
            },
            .init("crossout", bind: ["x": .rows("mid"), "y": .rows("mid2")], taps: taps) { f in
                let p = f.product(f.rows("attended"), "co")
                f.tap("attn2", p)
                f.write("y", f.update(f.rows("x"), plus: p, gate: row(f, "gate2")))
            },
            .init("ffn", bind: ["x": .rows("mid2")], taps: taps) { f in
                let x = f.rows("x")
                let p = f.product(f.gelu(f.product(modulated(f, x, 3), "m1")), "m2")
                f.tap("ff", p)
                f.write("y", f.update(x, plus: p, gate: row(f, "gate3")))
            },
        ]
    }
}
