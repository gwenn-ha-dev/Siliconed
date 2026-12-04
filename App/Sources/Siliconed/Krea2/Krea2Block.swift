import Foundation
import SiliCore

/// **A Krea 2 block, written once** (`Krea2Transformer` says the math), in the engine's vocabulary (`Aicode.Flow`): the
/// engine emits it as written in the file's format on the GPU alone (the Standard's bf16, diffusers' arithmetic: every op
/// of bf16 operands rounded, a norm's statistics and its `1 + w` in f32 rounded once, the RoPE in f32 rounded once; the
/// Compact's codes under bf16 activations), or under the guard of f16 (both units, or the ANE's beside a GPU in the file's
/// format). Five steps, the modulation an edge before them (its six rows each a tensor `[1, 1, d]`: the ANE reads no row
/// of a tensor):
///
///     pre        either  h = (1 + s₁) · RMS₁(x) + t₁ → q k v g = h · Wq, Wk, Wv, Wg
///     heads      GPU     q, k: RoPE(RMS_head(·) · (1 + γ)) by adjacent pairs; q heads first, k and v the rows first
///     attention  GPU     o = sdpa(q, K, V, mask) · σ(g) over every key, the four query heads of a key head one of 4r rows
///     out        either  x₁ = x + g₁ · (o · Wo)
///     ffn        either  y = x₁ + g₂ · down(SiLU(gate h′) ⊙ up h′),  h′ = (1 + s₂) · RMS₂(x₁) + t₂
///
/// What Krea 2's block is: one RMS norm before each branch, its gain `1 + w` held in f32 (`Krea2RMSNorm`), no norm after;
/// gates the table's own values, unbounded (no `tanh`); GQA 48/12 with no key repeated (`repeat_interleave`: the four
/// query heads of a key head lie next to each other, q `[1, 48, r, 128]` is `[1, 12, 4r, 128]` as it lies); the
/// attention's output gated by a sigmoid before `wo`.
///
/// Out and ffn are two steps, as Z-Image's: the ANE fails to run a block's post as one (code −19, measured 17/11 on the
/// M1 Pro). The sigmoid gate is read in the attention's step, from the product the pre step writes: no tensor of its own.
///
/// **The keys and values the rows first**, `[1, rows, 12, 128]`: a call's a block of the sequence's, written whole, their
/// heads taken first inside the attention (measured 19/11 on Z: the same bits, the write twice faster). The keys past the
/// sequence's length are masked by an additive −10⁴ (`[1, keys]`).
///
/// **The edges** (`edges`), written in Flow as the steps are and emitted by the engine in the same format, the GPU's:
///
///     timestep    one row     temb = tmlp₂(GELU(tmlp₀ t_freq)), temb_mod = tproj(GELU(temb)) `[6, d]`, GELU's tanh form
///     embed       the image   first · patches + b: the stream's image rows
///     modulation  one row     a block's temb_mod + mod.lin: its six rows, 1 + scale, shift, gate, `[1, 1, d]` each
///     final       the image   (1 + scale) · RMS(x) · (1 + γ) + shift, last · + b: the velocity's patches, f32
///
/// What a port by analogy would miss: **the modulation is shared** — `temb_mod` once an evaluation, each block adding its
/// own table `mod.lin` `[6 · d]`. Every sum of an edge in the GPU's element, as the reference sums them: the file's tables
/// and biases in f32 (the Standard's) are read in f32 and cast to the value they are added to, the value first. A LoRA
/// lands on the timestep's three products, the embedding's and the final layer's (`Krea2Session.edgeProducts`), its
/// factors read beside them as a block's are.
///
/// `taps`: block 0's attention (`o · Wo`, before its gate) and feed-forward (`down`'s product), true values in f32,
/// written by a check's tapped run — what `siliconed check krea2 dit` reads.
package enum Krea2Block {
    /// The DiT's dimensions (`Krea2Transformer2DModel`'s configuration).
    package static let d = 6144, heads = 48, kvHeads = 12, hd = 128, hidden = 16384, timeDim = 256, patch = 64, eps = 1e-5
    /// A block's products: (argument, module), the module as the file and a LoRA name it — the DiT's blocks' and the fusion's.
    static let products = [("wq", "attn.wq"), ("wk", "attn.wk"), ("wv", "attn.wv"), ("gate", "attn.gate"), ("wo", "attn.wo"),
                           ("up", "mlp.up"), ("mgate", "mlp.gate"), ("down", "mlp.down")]

    /// A block's norms, `prefix` its own: the DiT's and the fusion's blocks name them alike.
    static func norms(_ prefix: String, _ recipe: Recipe = .float) -> [Weights.Entry] {
        [("prenorm", prefix + "prenorm.scale", recipe), ("postnorm", prefix + "postnorm.scale", recipe),
         ("qnorm", prefix + "attn.qknorm.qnorm.scale", recipe), ("knorm", prefix + "attn.qknorm.knorm.scale", recipe)]
    }

    /// The modulation's six rows the steps read, by their names (the modulation's edge writes them): 1 + prescale,
    /// preshift, pregate, 1 + postscale, postshift, postgate.
    static let gains = ["s1", "t1", "g1", "s2", "t2", "g2"]
    /// The per-row tensors a check's tapped run writes: block 0's attention and feed-forward.
    static let taps = ["attention", "feed"]

    typealias Value = Aicode.Flow.Value

    /// A row of the modulation, unbounded: the gates are the table's values as they are.
    static func row(_ f: Aicode.Flow, _ name: String) -> Value { f.tensor(name, [1, 1, d]) }

    /// `Krea2RMSNorm`: RMS(x) · (1 + γ) in f32, rounded once (the reference's `F.rms_norm(x.float(), weight = 1 + w)`).
    static func normed(_ f: Aicode.Flow, _ x: Value, _ gain: String) -> Value {
        f.rounded(f.rmsNorm(f.wide(x), eps: eps, gain: .onePlus(gain)))
    }

    /// `x · W + b`, the bias `<W>_bias`.
    static func linear(_ f: Aicode.Flow, _ x: Value, _ w: String) -> Value { f.product(x, w, bias: w + "_bias") }

    /// **The edges over `image` rows**: the timestep from `t_freq` (f32), the embedding from `patches` (f32), the
    /// modulation within a block's group (its table `mod`), the final layer into `velocity` (f32).
    static func edges(image n: Int) -> [Block.Edge] {
        [
            Block.Edge("timestep", rows: 1) { f in
                let t = f.rounded(f.tensor("t_freq", [1, 1, timeDim], .f32))
                let temb = linear(f, f.geluTanh(linear(f, t, "tmlp0")), "tmlp2")
                f.write("temb", temb)
                f.write("temb_mod", linear(f, f.geluTanh(temb), "tproj"))
            },
            Block.Edge("embed", rows: n) { f in
                f.write("x", linear(f, f.rounded(f.tensor("patches", [1, n, patch], .f32)), "first"))
            },
            Block.Edge("modulation", rows: 1, form: "block") { f in
                let parts = f.add(f.tensor("temb_mod", [6, d]), f.reshape(f.weight("mod"), [6, d]))
                for (i, name) in gains.enumerated() {
                    let p = f.reshape(f.slice(parts, axis: 0, start: i, size: 1), [1, 1, d])
                    f.write(name, i % 3 == 0 ? f.shifted(p, by: 1) : p)
                }
            },
            Block.Edge("final", rows: n) { f in
                let mod = f.add(f.tensor("temb", [1, d]), f.weight("last_mod"))
                let (scale, shift) = (f.slice(mod, axis: 0, start: 0, size: 1), f.slice(mod, axis: 0, start: 1, size: 1))
                let h = f.modulate(normed(f, f.rows("x"), "last_norm"), scale: f.shifted(scale, by: 1), shift: shift)
                f.write("velocity", linear(f, h, "last_linear"), as: .f32)
            },
        ]
    }

    /// The steps over `keys` rows of the attention's keys; `taps`: out and ffn tapped (a check's block 0).
    static func steps(keys k: Int, taps: Bool) -> [Block.Step] {
        [
            .init("pre") { f in
                let h = f.modulate(normed(f, f.rows("x"), "prenorm"), scale: row(f, "s1"), shift: row(f, "t1"))
                for (name, p) in zip(["qh", "kh", "vh", "gh"], f.products(h, ["wq", "wk", "wv", "gate"])) { f.write(name, p) }
            },
            .init("heads", on: .gpu) { f in
                let (cos, sin) = (f.rows("cos", shape: [f.rows, 1, hd / 2]), f.rows("sin", shape: [f.rows, 1, hd / 2]))
                // The head's norm in f32 rounded once, then the RoPE in f32 rounded once (the reference's two roundings).
                func roped(_ name: String, _ count: Int, _ gain: String) -> Value {
                    let n = f.rounded(f.headNorm(f.wide(f.rows(name)), heads: count, eps: eps, gain: .onePlus(gain), wide: false))
                    return f.rounded(f.rope(f.wide(n), cos: cos, sin: sin, .pairs, wide: false))
                }
                f.write("q", f.reshape(f.transpose(roped("qh", heads, "qnorm"), [1, 0, 2]), [1, heads, f.rows, hd]))
                f.write("k", f.reshape(roped("kh", kvHeads, "knorm"), [1, f.rows, kvHeads, hd]))
                f.write("v", f.reshape(f.rows("vh"), [1, f.rows, kvHeads, hd]))
            },
            .init("attention", on: .gpu, whole: ["k", "v"]) { f in
                func keys(_ t: String) -> Value { f.transpose(f.rows(t, shape: [1, k, kvHeads, hd]), [0, 2, 1, 3]) }
                let o = f.attention(f.rows("q", shape: [1, kvHeads, 4 * f.rows, hd]), keys("k"), keys("v"), mask: f.tensor("mask", [1, k]),
                                    scale: 1 / Double(hd).squareRoot(), symbol: "sdpa_tile")
                let rows = f.reshape(f.transpose(f.reshape(o, [heads, f.rows, hd]), [1, 0, 2]), [1, f.rows, d])
                f.write("o", f.mul(rows, f.sigmoid(f.rows("gh"))))
            },
            .init("out", bind: ["y": .rows("mid")], taps: taps) { f in
                let p = f.product(f.rows("o"), "wo")
                f.tap("attention", p)
                f.write("y", f.update(f.rows("x"), plus: p, gate: row(f, "g1")))
            },
            .init("ffn", bind: ["x": .rows("mid")], taps: taps) { f in
                let x = f.rows("x")
                let h = f.modulate(normed(f, x, "postnorm"), scale: row(f, "s2"), shift: row(f, "t2"))
                let w = f.products(h, ["mgate", "up"])
                let p = f.product(f.swiGLU(gate: w[0], up: w[1]), "down")
                f.tap("feed", p)
                f.write("y", f.update(x, plus: p, gate: row(f, "g2")))
            },
        ]
    }
}
