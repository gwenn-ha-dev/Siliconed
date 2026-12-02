import Foundation
import SiliCore

/// **A Qwen-Image-2.1 layer, written once** (`QwenImage21Functions` says the edges, `QwenImage21Loop` the passes), in
/// the engine's vocabulary (`Aicode.Flow`): the engine emits it as written in the file's format on the GPU alone (the
/// Standard's bf16 as diffusers computes it, every op of bf16 operands rounded, the norms' statistics and the RoPE in
/// f32 rounded once; the Compact's codes under bf16 activations), or under the guard of f16 (both units, or the ANE's
/// beside a GPU in the file's format). Five steps, the modulation's four rows an edge before them (each a tensor
/// `[1, 1, d]` of the target's pass: the ANE reads no row of a tensor):
///
///     pre        either  n = LN(x) · (1 + s₁) → q̂, k̂, v̂ = n · Wq, n · Wk, n · Wv
///     heads      GPU     q, k: RoPE(RMS_head(·) · γ) by adjacent pairs; q heads first, k and v the rows first, as the
///                        pass binds them
///     attention  GPU     o = sdpa(q, [kₚ | kₜ], [vₚ | vₜ], mask), the rows first
///     out        either  x₁ = x + tanh g₁ · (o · Wo)
///     ffn        either  y = x₁ + tanh g₂ · W_down(SiLU(gate) · up),  [gate | up] = W_gate_up(LN(x₁) · (1 + s₂))
///
/// What Qwen-Image-2.1's layer is: a LayerNorm without affine (ε = 10⁻⁶) scaled by 1 + s, no shift, no norm after a
/// branch; gates tanh, bounded by construction; one fused SwiGLU input, its halves products of their own under the guard
/// (`Aicode.Flow.parts`). Out and ffn are two steps: the ANE failed a post whole (code −19, measured 17/11 on the M1 Pro).
///
/// **The keys**: heads writes k and v where the pass binds them — the prefix's into the layer's own (`<layer>.kp`,
/// `.vp`, written once a render), the target's into `kt`, `vt` —; the attention reads both whole, each row under its
/// mask (the prefix's block-causal, the target's every real key; the target's keys zero and masked while the prefix runs).
enum QwenImage21Block {
    static let c = QwenImage21DiT.Config.published
    static var d: Int { c.dim }
    static var heads: Int { c.heads }
    static var hd: Int { c.headDim }
    static var hidden: Int { c.hidden }
    static var eps: Double { c.eps }
    /// The modulation's four rows the steps read, by their names (`QwenImage21Functions`' timestep writes them): 1 + s₁,
    /// tanh g₁, 1 + s₂, tanh g₂.
    static let gains = ["scale1", "gate1", "scale2", "gate2"]

    typealias Value = Aicode.Flow.Value

    /// A row of the modulation; a gate `tanh g` bounded by construction (what the stream's update multiplies as it is).
    static func row(_ f: Aicode.Flow, _ name: String) -> Value { f.tensor(name, [1, 1, d], bounded: name.hasPrefix("gate")) }

    /// LN(x) · (1 + s), the row holding 1 + s.
    static func modulated(_ f: Aicode.Flow, _ x: Value, _ scale: String) -> Value {
        f.modulate(f.layerNorm(x, eps: eps), scale: row(f, scale), shift: nil)
    }

    /// The steps over `prefix` keys of the prefix's and `target` of the target's.
    static func steps(prefix pk: Int, target tk: Int) -> [Block.Step] {
        [
            .init("pre") { f in
                let qkv = f.products(modulated(f, f.rows("x"), "scale1"), ["to_q", "to_k", "to_v"])
                f.write("qh", qkv[0]); f.write("kh", qkv[1]); f.write("vh", qkv[2])
            },
            .init("heads", on: .gpu) { f in
                let (cos, sin) = (f.rows("cos", shape: [f.rows, 1, hd / 2]), f.rows("sin", shape: [f.rows, 1, hd / 2]))
                func roped(_ t: String, _ gain: String) -> Value {
                    f.rope(f.headNorm(f.rows(t), heads: heads, eps: eps, gain: .weight(gain)), cos: cos, sin: sin, .pairs)
                }
                f.write("q", f.reshape(f.transpose(roped("qh", "norm_q"), [1, 0, 2]), [1, heads, f.rows, hd]))
                f.write("k", f.reshape(roped("kh", "norm_k"), [1, f.rows, heads, hd]))
                f.write("v", f.reshape(f.rows("vh"), [1, f.rows, heads, hd]))
            },
            .init("attention", on: .gpu, whole: ["kp", "vp", "kt", "vt"]) { f in
                func keys(_ prefix: String, _ target: String) -> Value {
                    f.transpose(f.concat([f.rows(prefix, shape: [1, pk, heads, hd]), f.rows(target, shape: [1, tk, heads, hd])], axis: 1), [0, 2, 1, 3])
                }
                let o = f.attention(f.rows("q", shape: [1, heads, f.rows, hd]), keys("kp", "kt"), keys("vp", "vt"),
                                    mask: f.rows("mask", shape: [f.rows, pk + tk]), scale: 1 / Double(hd).squareRoot(), symbol: "sdpa_tile")
                f.write("o", f.reshape(f.transpose(f.reshape(o, [heads, f.rows, hd]), [1, 0, 2]), [1, f.rows, d]))
            },
            .init("out", bind: ["y": .rows("mid")]) { f in
                f.write("y", f.update(f.rows("x"), plus: f.product(f.rows("o"), "to_out"), gate: row(f, "gate1")))
            },
            .init("ffn", bind: ["x": .rows("mid")]) { f in
                let x = f.rows("x")
                let halves = f.parts(modulated(f, x, "scale2"), "gate_up", [0..<hidden, hidden..<(2 * hidden)])
                let p = f.product(f.swiGLU(gate: halves[0], up: halves[1]), "down")
                f.write("y", f.update(x, plus: p, gate: row(f, "gate2")))
            },
        ]
    }
}
