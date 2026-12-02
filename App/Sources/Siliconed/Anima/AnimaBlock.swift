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
///
/// **The edges** (`edges`), written in Flow as the steps are and emitted by the engine in the same format, the GPU's; the
/// reference computes them in bf16 as the blocks (`type_as(hidden_states)`: the timestep too):
///
///     time         one row       temb = linear₂(SiLU(linear₁ t)), embedded = RMS(t) · γ; the final layer's shift and
///                                1 + scale = linear(linear(SiLU(embedded))) + temb[:2d]
///     embed        the keys      latent → patchify (the padding mask's channel, zeros) · x_embedder: the stream, zeros past
///                                the image's tokens
///     modulation   one row       a block's shift, 1 + scale, gate of each sublayer = linear(linear(SiLU(embedded))) + temb,
///                                a tensor `[1, 1, d]` each: what its steps read, the ANE's whole
///     context      the context   the conditioner's context → a block's cross keys (their head norm) and values, heads first,
///                                once a prompt, on the products its group holds (`Block.Group.held`)
///     final        the image     LN · (1 + scale) + shift → final_layer.linear → unpatchify → velocity, f32
///
/// The modulation and the context are a block's, an edge each form (their products' targets the form's groups'); a LoRA
/// lands on their products, its factors read beside them as a block's are.
package enum AnimaBlock {
    package static let d = 2048, heads = 16, hd = 128, hidden = 8192, low = 256, textDim = 1024, channels = 16, patch = 2
    /// The patch's values: the latent's channels and the padding mask's (zeros), `patch²` each.
    static let patchValues = (channels + 1) * patch * patch

    typealias Value = Aicode.Flow.Value

    /// A sublayer's row of the modulation (the modulation's edge writes it).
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

    /// The modulation's edge of a block of form `form`, and its context's.
    static func modulation(_ form: String) -> String { "modulation " + form }
    static func context(_ form: String) -> String { "context " + form }

    /// **The edges of a render at `g`** (above), the modulation's and the context's of each of `forms`.
    static func edges(_ g: AnimaEvaluation.Geometry, forms: [String]) -> [Block.Edge] {
        let (h, w, p, tokens, keys, c) = (g.height, g.width, patch, g.tokens, g.keys, g.context), (hp, wp) = (h / patch, w / patch)
        var edges = [
            Block.Edge("time", rows: 1) { f in
                let t = f.rounded(f.tensor("t_freq", [1, 1, d], .f32))
                let temb = f.product(f.silu(f.product(t, "t1")), "t2")
                let embedded = f.rmsNorm(t, eps: 1e-6, gain: .weight("t_norm"))
                f.write("temb", temb)
                f.write("embedded", embedded)
                let m = f.add(f.product(f.product(f.silu(embedded), "f1"), "f2"), f.slice(temb, axis: 2, start: 0, size: 2 * d))
                f.write("final_shift", f.slice(m, axis: 2, start: 0, size: d))
                f.write("final_scale", f.shifted(f.slice(m, axis: 2, start: d, size: d), by: 1))
            },
            Block.Edge("embed", rows: keys) { f in
                // `CosmosPatchEmbed`: "c (h ph) (w pw) → (h w) (c ph pw)", the padding mask's channel (zeros) appended.
                let latent = f.rounded(f.tensor("latent", [channels, h, w], .f32))
                let zeros = f.scaled(f.slice(latent, axis: 0, start: 0, size: 1), by: 0)
                var patches = f.reshape(f.transpose(f.reshape(f.concat([latent, zeros], axis: 0), [channels + 1, hp, p, wp, p]), [1, 3, 0, 2, 4]),
                                        [1, tokens, patchValues])
                // The rows past the image's tokens zeros: a block's call computes them (its rows rounded up to 64), never NaN.
                if keys > tokens {
                    let zero = f.reshape(f.scaled(f.slice(patches, axis: 1, start: 0, size: 1), by: 0), [1, patchValues])
                    patches = f.concat([patches, f.reshape(f.repeated(zero, keys - tokens), [1, keys - tokens, patchValues])], axis: 1)
                }
                f.write("x", f.product(patches, "xe"))
            },
            Block.Edge("final", rows: tokens) { f in
                let n = f.modulate(f.layerNorm(f.rows("x"), eps: 1e-6), scale: f.tensor("final_scale", [1, 1, d]), shift: f.tensor("final_shift", [1, 1, d]))
                // The rows `[h·w, p·p·c]` back to `[c, h·p, w·p]`: `(ph, pw, c)`-major.
                let y = f.reshape(f.product(n, "fl"), [hp, wp, p, p, channels])
                f.write("velocity", f.reshape(f.transpose(y, [4, 0, 2, 1, 3]), [channels, h, w]), as: .f32)
            },
        ]
        for form in forms {
            edges.append(Block.Edge(modulation(form), rows: 1, form: form) { f in
                // Each sublayer's [shift, scale, gate] = linear(linear(SiLU(embedded))) + temb.
                let (s, temb) = (f.silu(f.tensor("embedded", [1, 1, d])), f.tensor("temb", [1, 1, 3 * d]))
                for (k, m) in ["sa", "ca", "ml"].enumerated() {
                    let parts = f.add(f.product(f.product(s, m + "1"), m + "2"), temb)
                    f.write("shift\(k + 1)", f.slice(parts, axis: 2, start: 0, size: d))
                    f.write("scale\(k + 1)", f.shifted(f.slice(parts, axis: 2, start: d, size: d), by: 1))
                    f.write("gate\(k + 1)", f.slice(parts, axis: 2, start: 2 * d, size: d))
                }
            })
            edges.append(Block.Edge(context(form), rows: c, form: form) { f in
                let kv = f.products(f.tensor("context", [1, c, textDim]), ["ck", "cv"])
                f.write("ctx_k", headsFirst(f, f.rounded(f.headNorm(kv[0], heads: heads, eps: 1e-5, gain: .weight("ck_norm")))))
                f.write("ctx_v", headsFirst(f, f.reshape(kv[1], [c, heads, hd])))
            })
        }
        return edges
    }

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
                f.write("vh", qkv[2])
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
            .init("attention", on: .gpu, whole: ["k", "vh"], bind: ["q": .rows("q"), "o": .rows("attended")]) { f in
                func keys(_ t: String) -> Value { f.transpose(f.rows(t, shape: [1, k, heads, hd]), [0, 2, 1, 3]) }
                let o = f.attention(f.rows("q", shape: [1, heads, f.rows, hd]), keys("k"), keys("vh"), mask: f.tensor("mask", [1, k]),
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
