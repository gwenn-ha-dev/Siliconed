import Foundation
import SiliCore

/// **A Z-Image block, written once** (`ZImageDiT` says the math), in the engine's vocabulary (`Aicode.Flow`): the engine
/// emits it as written in bf16 on the GPU alone (the Standard: diffusers' arithmetic, every op of bf16 operands rounded,
/// the norms' statistics in f32 rounded once, the RoPE in f32 rounded once), or under the guard of f16 (the Compact's on
/// both units, the Standard's beside the ANE). Five steps, the modulation an edge before them (its four rows each a
/// tensor `[1, 1, d]`: the ANE read a view at an offset into one wrong, 17/11 on the M1 Pro):
///
///     pre        either  n₁ = RMS(x) · γ₁ · (1 + s₁) → qkv = n₁ · Wqkv
///     heads      GPU     q, k: RoPE(RMS_head(·) · γ) by adjacent pairs; v; q heads first, k and v the rows first
///     attention  GPU     o = sdpa(q, K, V, mask) over every key
///     out        either  x₁ = x + tanh g₁ · RMS(o · Wo) · γ₂
///     ffn        either  y = x₁ + tanh g₂ · RMS(W₂(SiLU(W₁ n₃) ⊙ W₃ n₃)) · γ₄,  n₃ = RMS(x₁) · γ₃ · (1 + s₂)
///
/// What Z's block is: RMS norms (ε = 10⁻⁵) with a gain, before and after each branch (the sandwich, which bounds what the
/// stream's update adds); gates `tanh m`, bounded by construction; one stream, the image's rows and the caption's
/// (`[image | pad | caption | pad]`); the context refiner unmodulated (its scales and gates the tensor `one`).
///
/// Out and ffn are two steps, not one post, because the ANE fails to run them as one (`ANE inference operation
/// failed`, code −19, at its first call, from 1152 to 3456 rows; measured 17/11 on the M1 Pro): the post runs whole with
/// w₂'s k = 10 240 in one product, not with it cut under 4096 — the cut the feed-forward half alone runs.
///
/// **The RoPE**: in f32 rounded once as written (diffusers' `apply_rotary_emb`, `x_in.float()`); under the guard in f16, on
/// values the head norm bounds (the norm on the f16 unit too): in f32, heads took 0.28 s of an evaluation at 1024², in
/// f16 0.18; the DiT at 512² 1.596e-3 from the fp64 witness against 1.578e-3 (the W8A8's 1.78e-2), measured 19/11 on the
/// mini. **The keys and values the rows first**, `[1, rows, 30, 128]`: a call's a block of the sequence's, written whole,
/// and the attention takes their heads first inside (measured 19/11, Z at 1024²: the write 1.41 → 0.64 ms through a view
/// with gaps, the attention 4.18 → 4.21, the same bits). The keys past the sequence's length are masked by an additive
/// −10⁴ (`[1, keys]`): queries against all keys cost what the real keys do (measured 17/11 on the M1 Pro: 1024 queries
/// against 4608 keys of which 4224 real, 21.8 ms; against the 4224 alone, 22.7).
///
/// **The edges** (`edges`), written in Flow as the steps are and emitted by the engine in the same format, the GPU's:
///
///     timestep        one row      adaln = mlp₂(SiLU(mlp₀ t_freq)), final_scale = 1 + adaLN_final(SiLU(adaln))
///     embed-image     the image    patchify · x_embedder + b, the pad token past the image's tokens: the stream
///     embed-caption   the palier   RMS · γ · cap_embedder + b, the pad token past the caption (`real`, 1 or 0 a row)
///     modulation      one row      a block's m = adaLN(adaln) + b: its rows s₁ g₁ s₂ g₂, 1 + m and tanh m, `[1, 1, d]` each
///     final           the image    LayerNorm (no affine, eps 10⁻⁶) · final_scale · linear + b, unpatchify: the velocity, f32
///
/// The reference computes them in bf16 as the blocks (`t_freq.to(weight_dtype)`: the timestep too). A LoRA lands on
/// their products (`ZImageDiT.loraProducts(nil)`) and on the modulation's `ada`, its factors read beside them as a
/// block's are.
///
/// `taps`: layer 0's inner boundaries (`ZImageDiT.BlockTap`), true values in f32, written by a check's tapped run — what
/// `siliconed check z-image block` and `block-lora` read.
enum ZImageBlock {
    static let c = ZImageDiT.Config.published
    static var d: Int { c.dim }
    static var heads: Int { c.heads }
    static var hd: Int { c.dim / c.heads }
    static var hidden: Int { c.hidden }
    static var adalnDim: Int { c.adalnDim }
    static var eps: Double { Double(c.eps) }
    /// The four rows of the modulation the steps read, by their names (the modulation's edge writes them).
    static let gains = ["scale1", "gate1", "scale2", "gate2"]
    /// The modulation's edge that writes m itself, f32 (`Tap.adaln`), for a check.
    static let tappedModulation = "modulation " + Tap.adaln.rawValue
    /// The steps the ANE takes beside the GPU (`either`).
    static var neural: [String] { steps(keys: 1, taps: false).filter { $0.unit == .either }.map(\.name) }

    typealias Value = Aicode.Flow.Value
    typealias Tap = ZImageDiT.BlockTap

    /// A row of the modulation; a gate `tanh m` bounded by construction (what the stream's update multiplies as it is).
    static func row(_ f: Aicode.Flow, _ name: String) -> Value { f.tensor(name, [1, 1, d], bounded: name.hasPrefix("gate")) }

    /// RMS(x) · γ, the block's every norm of a row.
    static func normed(_ f: Aicode.Flow, _ x: Value, _ gain: String) -> Value { f.rmsNorm(x, eps: eps, gain: .weight(gain)) }

    /// `v`'s true value into tap `t`'s per-row tensor, `[1, rows, width]` (a check's tapped run alone).
    static func tap(_ f: Aicode.Flow, _ t: Tap, _ v: Value) {
        guard f.tapped else { return }
        let s = Aicode.shape(f.block.types[v.unit]).shape
        f.tap(t.rawValue, s.count == 3 && s[0] == 1 && s[1] == f.rows ? v : f.reshape(v, [1, f.rows, s.reduce(1, *) / f.rows]))
    }

    /// `x · W + b`, the bias `<W>_bias`.
    static func linear(_ f: Aicode.Flow, _ x: Value, _ w: String) -> Value { f.add(f.product(x, w), f.weight(w + "_bias")) }

    /// **A block's modulation** (one row), within a block's group: m = adaln · ada + b `[1, 1, 4d]`, its rows s₁ g₁ s₂ g₂
    /// — the scales 1 + m, the gates tanh m. `tapped`: m itself into the tap's tensor, f32.
    static func modulation(_ f: Aicode.Flow, tapped: Bool) {
        let m = linear(f, f.tensor("adaln", [1, 1, adalnDim]), "ada")
        guard !tapped else { return f.write(Tap.adaln.rawValue, m, as: .f32) }
        for (i, name) in gains.enumerated() {
            let p = f.slice(m, axis: 2, start: i * d, size: d)
            f.write(name, i % 2 == 0 ? f.shifted(p, by: 1) : f.tanh(p))
        }
    }

    /// **The edges of a render at `g`** (above); `part` a check's layer 0 alone: its modulation's (`tapped`: and the
    /// modulation's tap besides).
    static func edges(_ g: ZImageTransformer.Geometry, part: ZImageTransformer.Part) -> [Block.Edge] {
        let modulation = Block.Edge("modulation", rows: 1, form: "block") { f in Self.modulation(f, tapped: false) }
        switch part {
        case .layer: return [modulation]
        case .tapped: return [modulation, Block.Edge(tappedModulation, rows: 1, form: "block") { f in Self.modulation(f, tapped: true) }]
        case .whole: break
        }
        let (c, h, w, tokens, image, caption) = (c, g.height, g.width, g.tokens, g.image, g.caption)
        let (patch, channels, p) = (c.patch, c.channels, c.patch * c.patch * c.channels), (hp, wp) = (h / patch, w / patch)
        return [
            Block.Edge("timestep", rows: 1) { f in
                let adaln = linear(f, f.silu(linear(f, f.rounded(f.tensor("t_freq", [1, 1, adalnDim], .f32)), "mlp0")), "mlp2")
                f.write("adaln", adaln)
                f.write("final_scale", f.shifted(linear(f, f.silu(adaln), "final_ada"), by: 1))
            },
            Block.Edge("embed-image", rows: image) { f in
                // "c (h ph) (w pw) → (h w) (ph pw c)"
                let latent = f.reshape(f.tensor("latent", [channels, h, w], .f32), [channels, hp, patch, wp, patch])
                var x = linear(f, f.rounded(f.reshape(f.transpose(latent, [1, 3, 2, 4, 0]), [1, tokens, p])), "x_embedder")
                if image > tokens { x = f.concat([x, f.reshape(f.repeated(f.weight("x_pad_token"), image - tokens), [1, image - tokens, d])], axis: 1) }
                f.write("x", x)
            },
            Block.Edge("embed-caption", rows: caption) { f in
                let n = f.rmsNorm(f.rounded(f.tensor("caps", [1, caption, c.capDim], .f32)), eps: eps, gain: .weight("cap_norm"))
                // The caption's rows, the pad token past them: real · x + (1 − real) · pad, `real` 1 or 0 a row.
                let real = f.tensor("real", [1, caption, 1], .f32)
                let pad = f.mul(f.shifted(f.scaled(real, by: -1), by: 1), f.weight("cap_pad_token"))
                f.write("x", f.add(f.mul(linear(f, n, "cap_embedder"), real), pad))
            },
            modulation,
            Block.Edge("final", rows: image) { f in
                let n = f.modulate(f.layerNorm(f.rows("x"), eps: 1e-6), scale: f.tensor("final_scale", [1, 1, d]), shift: nil)
                // "(h w) (ph pw c) → c (h ph) (w pw)", the padding dropped first.
                let y = f.reshape(f.slice(linear(f, n, "final_linear"), axis: 1, start: 0, size: tokens), [hp, wp, patch, patch, channels])
                f.write("velocity", f.reshape(f.transpose(y, [4, 0, 2, 1, 3]), [channels, h, w]), as: .f32)
            },
        ]
    }

    /// The steps over `keys` rows of the attention's keys; `taps`: the inner boundaries tapped (a check's layer 0).
    static func steps(keys k: Int, taps: Bool) -> [Block.Step] {
        [
            .init("pre", taps: taps) { f in
                let n1 = normed(f, f.rows("x"), "norm1")
                let n = f.modulate(n1, scale: row(f, "scale1"), shift: nil)
                let qkv = f.product(n, "qkv")
                tap(f, .norm1, n1); tap(f, .attentionIn, n)
                for (i, t) in [Tap.q, .k, .v].enumerated() { tap(f, t, f.slice(qkv, axis: 2, start: i * d, size: d)) }
                f.write("qkvh", qkv)
            },
            .init("heads", on: .gpu, taps: taps) { f in
                let qkv = f.rows("qkvh")
                let (cos, sin) = (f.rows("cos", shape: [f.rows, 1, hd / 2]), f.rows("sin", shape: [f.rows, 1, hd / 2]))
                func third(_ i: Int) -> Value { f.slice(qkv, axis: 2, start: i * d, size: d) }
                func headNormed(_ i: Int, _ gain: String) -> Value { f.headNorm(third(i), heads: heads, eps: eps, gain: .weight(gain), wide: false) }
                func roped(_ t: Value) -> Value { f.rounded(f.rope(f.wide(t), cos: cos, sin: sin, .pairs, wide: false)) }
                let (qn, kn) = (headNormed(0, "q_norm"), headNormed(1, "k_norm"))
                tap(f, .qNormed, qn); tap(f, .kNormed, kn)
                f.write("q", f.reshape(f.transpose(roped(qn), [1, 0, 2]), [1, heads, f.rows, hd]))
                f.write("k", f.reshape(roped(kn), [1, f.rows, heads, hd]))
                f.write("v", f.reshape(third(2), [1, f.rows, heads, hd]))
            },
            .init("attention", on: .gpu, whole: ["k", "v"], taps: taps) { f in
                func keys(_ t: String) -> Value { f.transpose(f.rows(t, shape: [1, k, heads, hd]), [0, 2, 1, 3]) }
                let o = f.attention(f.rows("q", shape: [1, heads, f.rows, hd]), keys("k"), keys("v"), mask: f.tensor("mask", [1, k]),
                                    scale: 1 / Double(hd).squareRoot(), symbol: "sdpa_tile")
                let rows = f.reshape(f.transpose(f.reshape(o, [heads, f.rows, hd]), [1, 0, 2]), [1, f.rows, d])
                tap(f, .sdpa, rows)
                f.write("o", rows)
            },
            .init("out", bind: ["y": .rows("mid")], taps: taps) { f in
                let p = f.product(f.rows("o"), "out")
                let n2 = normed(f, p, "norm2")
                tap(f, .attention, p); tap(f, .norm2, n2)
                f.write("y", f.update(f.rows("x"), plus: n2, gate: row(f, "gate1")))
            },
            .init("ffn", bind: ["x": .rows("mid")], taps: taps) { f in
                let x = f.rows("x")
                let n3 = normed(f, x, "ffn_norm1")
                let n = f.modulate(n3, scale: row(f, "scale2"), shift: nil)
                let w = f.products(n, ["w1", "w3"])
                let h = f.swiGLU(gate: w[0], up: w[1])
                let p = f.product(h, "w2")
                let n4 = normed(f, p, "ffn_norm2")
                tap(f, .ffnNorm1, n3); tap(f, .ffnIn, n); tap(f, .w1, w[0]); tap(f, .w3, w[1]); tap(f, .swiglu, h)
                tap(f, .feedForward, p); tap(f, .ffnNorm2, n4)
                f.write("y", f.update(x, plus: n4, gate: row(f, "gate2")))
            },
        ]
    }
}
