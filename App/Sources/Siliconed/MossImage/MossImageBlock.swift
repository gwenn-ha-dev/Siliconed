import Foundation
import SiliCore

/// **A MOSS-Image block and its edges, written once** (the reference's arithmetic: `pipeline_moss_image.py`), in the engine's vocabulary
/// (`Aicode.Flow`): the engine emits it as written in the file's format on the GPU alone (the Standard's bf16, every
/// elementwise chain in f32 between the products, rounded once where a product or the attention reads it; the Compact's
/// codes under bf16 activations), or under the guard of f16 (both units, or the ANE's beside a GPU in the file's format).
/// Five steps, the modulation's six rows written once an evaluation by an edge (`time`, a tensor `[1, 1, d]` each: the ANE
/// reads no row of a tensor):
///
///     pre        either  n = RMS₁(x) · γ₁ · (1 + s₁) + t₁ → qkv = n · Wqkv
///     heads      GPU     q, k: RoPE(RMS_head(·) · γ) on halves, in f32 rounded once; q heads first, k and v the rows first
///     attention  GPU     o = sdpa(q, K, V, mask) over every key
///     out        either  x₁ = x + g₁ · (o · Wo)
///     ffn        either  y = x₁ + g₂ · W_down(SITU(h, g)),  [h | g] = W_up_gate(RMS₂(x₁) · γ₂ · (1 + s₂) + t₂)
///
/// What MOSS's block is beyond Z's: **its gates are unbounded** (no tanh; 8.75 and 30.5 at σ = 1, the goldens'
/// `shared_modulation`) and no norm follows a branch, so that under the guard the stream's update holds each gate as
/// (ĝ, G) (`Aicode.Flow.update`); **the norm's input is modulated with a shift** and its gains reach 12.75 (`norm1`, the
/// 42 blocks' largest): the modulated value is not known bounded, a product brings it under 2¹⁰ before its rotation;
/// **SITU** (`_situ`: 4 tanh(g/4) σ(g) · 25 tanh(h/25)) reads its two halves true, clipped under the guard where each
/// is flat in f16 (h past ±128, g past ±32), its result within ±100 by construction.
///
/// In the file's format the reference keeps x₁ in f32 inside its block; out and ffn are two steps (the ANE fails to run
/// a block's post as one, code −19, measured 17/11 on the M1 Pro), so x₁ is rounded once to bf16 between them. Each
/// update is computed in f32 and rounded once (`update` on the stream widened).
///
/// `taps`: block 0's boundaries, true values in f32, written by a check's tapped run (the GPU's alone) — what
/// `siliconed check moss-image dit` reads.
///
/// **The edges** (`edges`), written in Flow as the steps are and emitted by the engine in the same format, the GPU's:
///
///     time          one row     time = mlp₂(SiLU(mlp₀ sinusoid)); the modulation time · W + b, its six rows; the head's two
///     embed-image   the image   tokens [HW, 128] · W + b: the stream's image rows
///     embed-text    the palier  text [Tp, 4096] · W + b: the text's stream, once a prompt
///     final         the image   RMS(x) · γ · (1 + scale) + shift · W: the velocity [128, h, w], f32
///
/// Each value rounded where the reference rounds it: a linear layer's output once, its bias in its sum
/// (`Aicode.Flow.products`); one modulation for all 42 blocks.
///
/// **The text blocks** (`textSteps`, once a prompt over the text's own rows, the GPU's): no modulation, no gate, a bias
/// after every product, `ffn_up` and `ffn_gate` apart — in the same GPU's format as the 42, their stream (`text-x`) as the
/// 42's is.
///
///     text-pre   GPU     n = RMS₁(x) · γ₁ → qkv = n · Wqkv + b; q, k: RoPE(RMS_head(·) · γ); heads first, the rows first
///     text-post  GPU     x₁ = x + sdpa(q, K, V, mask) · Wp + b;  y = x₁ + W_down(SITU(h, g)) + b,  h, g = W_up, W_gate(RMS₂(x₁) · γ₂) + b
enum MossImageBlock {
    /// The reference's dimensions (`pipeline_moss_image.py`, `MossImageDiTProgram`'s notes).
    static let d = 3072, heads = 24, hd = 128, hidden = 8192, timeDim = 256, textDim = 4096, channels = 128
    static let eps = 1e-6
    /// The modulation's six rows the steps read, by their names (the edge `time` writes them): shift, scale (its
    /// 1 + added here), gate of the attention's half, then of the feed-forward's.
    static let gains = ["shift1", "scale1", "gate1", "shift2", "scale2", "gate2"]
    /// The head's modulation the final edge reads, shift then scale (its 1 + added there).
    static let head = ["head_shift", "head_scale"]
    /// Block 0's boundaries a tapped run writes, by their per-row tensors and widths.
    static let taps: [(name: String, width: Int)] = [("qkv_out", 3 * d), ("q_norm_out", d), ("o_out", d), ("up_gate_out", 2 * hidden), ("down_out", d)]

    typealias Value = Aicode.Flow.Value

    /// A row of the modulation, widened (f32 in the file's format, as the reference reads it).
    static func row(_ f: Aicode.Flow, _ name: String) -> Value { f.wide(f.tensor(name, [1, 1, d])) }

    /// RMS(x) · γ, in f32 (the file's format).
    static func normed(_ f: Aicode.Flow, _ x: Value, _ gain: String) -> Value { f.rmsNorm(f.wide(x), eps: eps, gain: .weight(gain)) }

    /// n · (1 + scale) + shift, in f32 (the file's format), rounded once for the product that reads it; not known bounded
    /// (the norms' gains and the modulation are large).
    static func modulated(_ f: Aicode.Flow, _ n: Value, scale: String, shift: String) -> Value {
        f.rounded(f.add(f.mul(n, f.shifted(row(f, scale), by: 1)), row(f, shift)))
    }

    /// `_situ`: 4 tanh(g/4) σ(g) · 25 tanh(h/25), on its halves' true values — under the guard clipped where each is flat
    /// in f16 (h past ±128, g past ±32), its result within ±100 by construction —, rounded once for the product that reads it.
    static func situ(_ f: Aicode.Flow, _ h: Value, _ g: Value) -> Value {
        let (h, g) = (f.clipped(f.wide(h), at: 128), f.clipped(f.wide(g), at: 32))
        let gate = f.mul(f.scaled(f.tanh(f.scaled(g, by: 0.25)), by: 4), f.sigmoid(g))
        return f.rounded(f.mul(gate, f.scaled(f.tanh(f.scaled(h, by: 0.04)), by: 25)))
    }

    /// `x · W + b`, x rounded once for the product, the bias in its sum.
    static func linear(_ f: Aicode.Flow, _ x: Value, _ w: String) -> Value { f.product(f.rounded(x), w, bias: w + "_bias") }

    /// **The edges** of the DiT of geometry `g`: the time path from the sinusoid `t` (f32), the image's rows from `latent`
    /// (f32, `[128, h, w]`), the text's from `text` (f32, the palier's rows), the head into `velocity` (f32). `tapped`: the
    /// head's norm too (`final_norm_out`, a check's).
    static func edges(_ g: MossDiT.Geometry, tapped: Bool) -> [Block.Edge] {
        let (n, h, w, p, c) = (g.image, g.height, g.width, g.palier, channels)
        return [
            Block.Edge("time", rows: 1) { f in
                let time = linear(f, f.silu(f.wide(linear(f, f.tensor("t", [1, 1, timeDim], .f32), "t0"))), "t2")
                f.write("time", time)
                let modulation = linear(f, time, "mod"), head = linear(f, time, "head")
                for (i, name) in gains.enumerated() { f.write(name, f.slice(modulation, axis: 2, start: i * d, size: d)) }
                for (i, name) in Self.head.enumerated() { f.write(name, f.slice(head, axis: 2, start: i * d, size: d)) }
            },
            Block.Edge("embed-image", rows: n) { f in
                let tokens = f.reshape(f.transpose(f.tensor("latent", [c, h * w], .f32), [1, 0]), [1, n, c])
                f.write("x", linear(f, tokens, "video"))
            },
            Block.Edge("embed-text", rows: p) { f in
                f.write("text-x", linear(f, f.tensor("text", [1, p, textDim], .f32), "text_proj"))
            },
            Block.Edge("final", rows: n) { f in
                let normed = normed(f, f.rows("x"), "norm")
                if tapped { f.write("final_norm_out", normed) }
                let y = f.product(modulated(f, normed, scale: "head_scale", shift: "head_shift"), "final_linear")
                f.write("velocity", f.reshape(f.transpose(f.reshape(y, [n, c]), [1, 0]), [c, h, w]), as: .f32)
            },
        ]
    }

    /// The steps over `keys` rows of the attention's keys; `taps`: block 0's boundaries written (a check's).
    static func steps(keys k: Int, taps: Bool) -> [Block.Step] {
        [
            .init("pre", taps: taps) { f in
                let qkv = f.product(modulated(f, normed(f, f.rows("x"), "norm1"), scale: "scale1", shift: "shift1"), "qkv")
                f.tap("qkv_out", qkv)
                f.write("qkvh", qkv)
            },
            .init("heads", on: .gpu, taps: taps) { f in
                let qkv = f.rows("qkvh")
                let (cos, sin) = (f.rows("cos", shape: [f.rows, 1, hd / 2]), f.rows("sin", shape: [f.rows, 1, hd / 2]))
                func third(_ i: Int) -> Value { f.slice(qkv, axis: 2, start: i * d, size: d) }
                // The head's norm in f32, the RoPE on it in f32, rounded once (the reference's `normed` then `rope`).
                func normed(_ i: Int, _ gain: String) -> Value { f.headNorm(f.wide(third(i)), heads: heads, eps: eps, gain: .weight(gain)) }
                func roped(_ t: Value) -> Value { f.rounded(f.rope(t, cos: cos, sin: sin, .halves)) }
                let q = normed(0, "q_norm")
                f.tap("q_norm_out", f.reshape(q, [1, f.rows, d]))
                f.write("q", f.reshape(f.transpose(roped(q), [1, 0, 2]), [1, heads, f.rows, hd]))
                f.write("k", f.reshape(roped(normed(1, "k_norm")), [1, f.rows, heads, hd]))
                f.write("v", f.reshape(third(2), [1, f.rows, heads, hd]))
            },
            .init("attention", on: .gpu, whole: ["k", "v"]) { f in
                func keys(_ t: String) -> Value { f.transpose(f.rows(t, shape: [1, k, heads, hd]), [0, 2, 1, 3]) }
                let o = f.attention(f.rows("q", shape: [1, heads, f.rows, hd]), keys("k"), keys("v"), mask: f.tensor("mask", [1, k]),
                                    scale: 1 / Double(hd).squareRoot(), symbol: "sdpa_tile")
                f.write("attended", f.reshape(f.transpose(f.reshape(o, [heads, f.rows, hd]), [1, 0, 2]), [1, f.rows, d]))
            },
            .init("out", bind: ["y": .rows("mid")], taps: taps) { f in
                let p = f.product(f.rows("attended"), "o")
                f.tap("o_out", p)
                f.write("y", f.update(f.wide(f.rows("x")), plus: p, gate: row(f, "gate1")))
            },
            .init("ffn", bind: ["x": .rows("mid")], taps: taps) { f in
                let x = f.rows("x")
                let ug = f.product(modulated(f, normed(f, x, "norm2"), scale: "scale2", shift: "shift2"), "up_gate")
                f.tap("up_gate_out", ug)
                let p = f.product(situ(f, f.slice(ug, axis: 2, start: 0, size: hidden), f.slice(ug, axis: 2, start: hidden, size: hidden)), "down")
                f.tap("down_out", p)
                f.write("y", f.update(f.wide(x), plus: p, gate: row(f, "gate2")))
            },
        ]
    }

    /// **The text blocks' steps** over `keys` rows (the text's palier), their names the form's (`text-x`, `text-q`… bound
    /// by `MossDiT`'s text form); the keys past the text masked.
    static func textSteps(keys p: Int) -> [Block.Step] {
        [
            .init("text-pre", on: .gpu) { f in
                let n = f.rounded(f.rmsNorm(f.wide(f.rows("x")), eps: eps, gain: .weight("norm1")))
                let qkv = f.product(n, "qkv", bias: "qkv_bias")
                let (cos, sin) = (f.rows("cos", shape: [f.rows, 1, hd / 2]), f.rows("sin", shape: [f.rows, 1, hd / 2]))
                func third(_ i: Int) -> Value { f.slice(qkv, axis: 2, start: i * d, size: d) }
                func roped(_ i: Int, _ gain: String) -> Value {
                    f.rounded(f.rope(f.headNorm(f.wide(third(i)), heads: heads, eps: eps, gain: .weight(gain)), cos: cos, sin: sin, .halves))
                }
                f.write("q", f.reshape(f.transpose(roped(0, "q_norm"), [1, 0, 2]), [1, heads, f.rows, hd]))
                f.write("k", f.reshape(roped(1, "k_norm"), [1, f.rows, heads, hd]))
                f.write("v", f.reshape(third(2), [1, f.rows, heads, hd]))
            },
            .init("text-post", on: .gpu, bind: ["k": .whole("text-k"), "v": .whole("text-v")]) { f in
                func keys(_ t: String) -> Value { f.transpose(f.rows(t, shape: [1, p, heads, hd]), [0, 2, 1, 3]) }
                let o = f.attention(f.rows("q", shape: [1, heads, f.rows, hd]), keys("k"), keys("v"), mask: f.tensor("mask", [1, p]),
                                    scale: 1 / Double(hd).squareRoot(), symbol: "sdpa_tile")
                let rows = f.reshape(f.transpose(f.reshape(o, [heads, f.rows, hd]), [1, 0, 2]), [1, f.rows, d])
                let x1 = f.update(f.wide(f.rows("x")), plus: f.product(rows, "proj", bias: "proj_bias"))
                let z = f.products(f.rounded(f.rmsNorm(x1, eps: eps, gain: .weight("norm2"))), ["up", "gate"], biases: ["up_bias", "gate_bias"])
                f.write("y", f.update(x1, plus: f.product(situ(f, z[0], z[1]), "down", bias: "down_bias")))
            },
        ]
    }
}
