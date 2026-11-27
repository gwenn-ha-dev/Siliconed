import Foundation
import SiliCore

/// **A MiniMax-H3-Image block as the GPU and the ANE share it** (Krea 2's design, `Krea2Shared`): the Compact's block cut
/// where the ANE can take it, written in the forms both units run (`Neural.swift`: f16 at every border and inside,
/// `[1, rows, n]`, products on the codes int8 × int8 on the GPU, q64 on the ANE's copy of them (`SharedWeights`), norms
/// by their peak, every factor a power of two `[1, rows, 1]` in f16); what reads across rows or computes in f32 is the
/// GPU's:
///
///     modulation   GPU    rows = W · e(t) + c in f32 (the block's rank-8 basis, `adaln_proj`), the image's and the
///                         text's: 1 + scale, shift, gate of each half, twelve rows `[1, 1, d]` (a surface each for the ANE)
///     pre          both   n = RMS(x̂ · X) · γ₁ · S₁ + T₁, rotated, brought under 2^e₀ by F: q̂, k̂, v̂ = the products, and F
///     heads        GPU    q, k: RMS_head(q̂, k̂) · γ (eps / F²), RoPE on 96 of 128 channels in f32, q heads first, k
///                         token first; v = v̂ · F
///     attention    GPU    o = sdpa(q, K, V, mask), rows first
///     out          both   x₁ = x + G₁ · (o R · Wo), the update under its factor, the stream kept as (x̂, X)
///     ffn          both   y = x₁ + G₂ · fc2(SiLU(gate h) · value h), h = RMS(x₁) · γ₂ · S₂ + T₂, the update under its factors
///
/// **Two modalities in one sequence**: a row of the image reads the table's modality 0, a row of the text modality 1
/// (`token_tags`). Each S, T, G above is a row's own: `image · (1 − tag) + text · tag`, the row's `tag` 0 or 1 in f16 —
/// exact, a product by 0 or 1 and a sum with 0. A call's rows may straddle the image's last row; the tag is a per-row
/// tensor like the stream's factor, so one function serves every call.
///
/// What a port by analogy would miss (read in diffusers 0.43's `transformer_minimax_h3_image.py` and ComfyUI's
/// `comfy/ldm/minimax/model.py`):
///   - **The norms are `nn.RMSNorm`**: the gain itself, not `1 + γ` (Krea 2's), on the block's, the heads' and the final
///     norm; the modulation's scale is `1 + scale`.
///   - **The RoPE is `rotate_half` on the first 96 channels** of a head (three axes of 16 frequencies, the 48 angles
///     twice), the last 32 passed through: the tables `[rows, 1, 128]` hold (cos, cos, 1) and (−sin, sin, 0), the
///     rotated head its halves swapped (`rope`).
///   - **The file fuses `[q; k; v]` stacked and `fc1` as `[gate; value]`** (the refiner's rule, `H3ImageRefiner`): each
///     part one product over its columns (`columns`), the ANE refusing a product of 21 504 or 28 672 columns cut after it.
///   - **No GQA**: 56 heads of 128 on 5376 wide, the attention 7168 wide.
///
/// **No sandwich norm bounds an update**: the text's rows of the last blocks reach 4 · 10⁶ in the reference (block 49 at
/// 512², the prompt's third token), a feed-forward's true value past f16. Each update enters the stream as (Δ̂, G),
/// its factors never multiplied out (`residual16(_:_:plus:factors:)`, Qwen-Image 2.1's and MOSS-Image's): measured
/// 26/11 on the mini, Krea 2's form (the true value added) made that row infinite at block 49.
enum H3ImageShared {
    typealias Argument = (name: String, shape: [Int], element: Aicode.Element)
    static let d = 5376, heads = 56, hd = 128, inner = 7168, hidden = 14336, patch = 96, eps = 1e-5
    /// The rank of the modulation's basis (`adaln_t_table`'s columns), the parts a block's rows hold.
    static let rank = H3ImageTables.rank, parts = H3ImageTables.parts
    /// The twelve rows the modulation writes: each half's 1 + scale, shift and gate, the image's then the text's.
    static let gains = ["s1", "t1", "g1", "s2", "t2", "g2"].flatMap { [$0 + "_image", $0 + "_text"] }

    /// Each product's target, an argument computed as the weights are read (`Recipe.target`, the ANE's lesson of 18/11),
    /// and the products whose codes it reads.
    static let targets: [(name: String, products: [String])] = [("qkv_target", ["qkv"]), ("out_target", ["out"]),
                                                                ("fc1_target", ["fc1"]), ("fc2_target", ["fc2"])]

    /// The arguments of `function` over `rows`, `keys` the attention's.
    static func arguments(_ function: String, rows: Int, keys: Int, weights: SharedWeights, neural: Bool = false) -> [Argument] {
        let one = [1, 1, 1]
        let x: [Argument] = [("x", [1, rows, d], .f16), ("x_factor", [1, rows, 1], .f16), ("tag", [1, rows, 1], .f16)]
        func gains(_ names: [String]) -> [Argument] { names.flatMap { [($0 + "_image", [1, 1, d], .f16), ($0 + "_text", [1, 1, d], .f16)] } }
        func product(_ name: String, _ inn: Int, _ out: Int) -> [Argument] { weights.arguments(name, inn: inn, out: out, neural: neural) }
        switch function {
        case "embed":
            return [("patches", [rows, patch], .f32), ("embed", [patch, d], .f32), ("embed_bias", [d], .f32)]
        case "final":
            return [("x", [1, rows, d], .f16), ("x_factor", [1, rows, 1], .f16), ("curve", [1, rank], .f32), ("final_ada", [rank, 2 * d], .f32),
                    ("final_ada_bias", [2 * d], .f32), ("final_norm", [d], .f32), ("head", [d, patch], .f32), ("head_bias", [patch], .f32)]
        case "modulation":
            return [("curve", [1, rank], .f32), ("ada", [rank, 3 * parts * d], .f32), ("ada_bias", [3 * parts * d], .f32)]
        case "pre":
            return x + gains(["s1", "t1"]) + [("norm1", [1, 1, d], .f16)] + product("qkv", d, 3 * inner) + [("qkv_target", one, .f16)]
        case "heads":
            return [("qh", [1, rows, inner], .f16), ("kh", [1, rows, inner], .f16), ("vh", [1, rows, inner], .f16),
                    ("pre_factor", [1, rows, 1], .f16), ("q_norm", [hd], .f32), ("k_norm", [hd], .f32),
                    ("cos", [rows, 1, hd], .f32), ("sin", [rows, 1, hd], .f32)]
        case "attention":
            return [("q", [1, heads, rows, hd], .f16), ("k", [1, keys, heads, hd], .f16), ("v", [1, keys, heads, hd], .f16),
                    ("mask", [1, keys], .f16)]
        case "out", "out-taps":
            return x + [("o", [1, rows, inner], .f16)] + gains(["g1"]) + product("out", inner, d) + [("out_target", one, .f16)]
        case "ffn", "ffn-taps":
            return x + gains(["s2", "t2", "g2"]) + [("norm2", [1, 1, d], .f16)] + product("fc1", d, 2 * hidden)
                + product("fc2", hidden, d) + [("fc1_target", one, .f16), ("fc2_target", one, .f16)]
        default: preconditionFailure("h3-image: no shared function \(function)")
        }
    }

    /// `function` written op by op; `out-taps` and `ffn-taps` (the GPU's, for a check's block 0) also give the attention's
    /// and the feed-forward's true values, `attention` and `feed` `[1, rows, d]` f16. `neural`: the ANE's function of a
    /// step both units take (`Block.Build.neural`).
    static func module(_ function: String, rows: Int, keys: Int, weights: SharedWeights, neural: Bool = false) -> Aicode.Module {
        var m = Aicode.Module(arguments: arguments(function, rows: rows, keys: keys, weights: weights, neural: neural).map { ($0.name, Aicode.tensor($0.shape, $0.element)) })
        let b = m.body
        let names = m.argumentNames
        func a(_ name: String) -> Int { names.firstIndex(of: name)! }
        var constants = Aicode.ScalingConstants()
        /// The product of `name` on x (rotated, under F) over `columns` of its outputs.
        func product(_ x: Int, _ name: String, columns: Range<Int>? = nil) -> Int {
            m.product(x, name, input: x, adapted: false, columns: columns, neural: neural, constants: &constants)
        }
        func rotation(_ t: Int) -> Int { b.rotation(t, of: weights) }
        /// A row's own value of gain `name`: the image's where its tag is 0, the text's where it is 1 (`[1, rows, d]`).
        func row(_ name: String) -> Int {
            let tag = a("tag"), image = b.scale("sub", tag, 1, scalarFirst: true)
            return b.binary(.add, b.binary(.mul, a(name + "_image"), image), b.binary(.mul, a(name + "_text"), tag))
        }
        /// `RMS(x̂ · X) · γ · S + T`, in f16.
        func modulated(_ gain: String, _ s: String, _ t: String) -> Int {
            let n = b.binary(.mul, b.norm(a("x"), eps: eps, factors: [a("x_factor")]), a(gain))
            return b.binary(.add, b.binary(.mul, n, row(s)), row(t))
        }

        switch function {
        case "embed":
            // `video_patch_proj` in f32 as the file keeps it, the stream then held as the shared forms hold it: under 2¹⁴.
            let x = b.binary(.add, b.matmul(a("patches"), a("embed"), result: Aicode.tensor([rows, d], .f32)), a("embed_bias"))
            let (u, f) = b.ranged16(b.reshape(b.cast(x, to: .f16), [1, rows, d]), under: 14)
            m.outputs = [("x", u), ("x_factor", f)]

        case "final":
            // `norm_out` then this step's head, in f32: the shift and scale from the final layer's basis at the step's
            // point, the image's modality (the only one it has); the head `[in, out]` as the step's own (`writeHead`).
            let wide = b.cast(b.reshape(a("x"), [rows, d]), to: .f32), f = b.cast(b.reshape(a("x_factor"), [rows, 1]), to: .f32)
            let n = b.binary(.mul, b.rmsNorm(wide, axes: [1], epsilon: b.epsilon(f, eps)), a("final_norm"))
            let mod = b.binary(.add, b.matmul(a("curve"), a("final_ada"), result: Aicode.tensor([1, 2 * d], .f32)), a("final_ada_bias"))
            let shift = b.slice(mod, axis: 1, start: 0, size: d), scale = b.slice(mod, axis: 1, start: d, size: d)
            let h = b.binary(.add, b.binary(.mul, n, b.scale("add", scale, 1)), shift)
            let y = b.binary(.add, b.matmul(h, a("head"), result: Aicode.tensor([rows, patch], .f32)), a("head_bias"))
            m.outputs = [("velocity", y)]

        case "modulation":
            // In f32 then f16 once (ComfyUI's `AdalnProj` on the curve form: no SiLU, float32), `[3 modalities, 6 parts, d]`;
            // the audio's modality (2) is no row of an image.
            let all = b.binary(.add, b.matmul(a("curve"), a("ada"), result: Aicode.tensor([1, 3 * parts * d], .f32)), a("ada_bias"))
            func part(_ modality: Int, _ i: Int, plusOne: Bool) -> Int {
                let p = b.reshape(b.slice(all, axis: 1, start: (modality * parts + i) * d, size: d), [1, 1, d])
                return b.cast(plusOne ? b.scale("add", p, 1) : p, to: .f16)
            }
            // `AdalnProj`'s order: shift, scale, gate of the attention, then of the feed-forward.
            m.outputs = [("s1", 1, true), ("t1", 0, false), ("g1", 2, false), ("s2", 4, true), ("t2", 3, false), ("g2", 5, false)].flatMap { g in
                [(g.0 + "_image", part(0, g.1, plusOne: g.2)), (g.0 + "_text", part(1, g.1, plusOne: g.2))]
            }

        case "pre":
            let n = modulated("norm1", "s1", "t1")
            let (unit, f) = b.ranged16(rotation(n), target: a("qkv_target"))
            func third(_ i: Int) -> Int { product(unit, "qkv", columns: (i * inner)..<((i + 1) * inner)) }
            m.outputs = [("qh", third(0)), ("kh", third(1)), ("vh", third(2)), ("pre_factor", f)]

        case "heads":
            // The f16 block's pre past its products: the GPU's, in f32.
            let f = b.cast(b.reshape(a("pre_factor"), [rows, 1]), to: .f32)
            let e = b.reshape(b.epsilon(f, eps), [rows, 1, 1])
            func headNormed(_ t: Int, _ gain: String) -> Int {
                b.binary(.mul, b.rmsNorm(b.cast(b.reshape(t, [rows, heads, hd]), to: .f32), axes: [2], epsilon: e), a(gain))
            }
            /// `_apply_rotary_emb`: x · cos + rotate_half(x) · sin on the first 96 channels, in f32, rounded once; the
            /// tables carry rotate_half's sign and pass the last 32 (cos 1, sin 0).
            func rope(_ t: Int) -> Int {
                func channels(_ start: Int, _ size: Int) -> Int { b.slice(t, axis: 2, start: start, size: size) }
                let swapped = b.concat([channels(48, 48), channels(0, 48), channels(96, 32)], axis: 2)
                return b.cast(b.binary(.add, b.binary(.mul, t, a("cos")), b.binary(.mul, swapped, a("sin"))), to: .f16)
            }
            func headsFirst(_ t: Int) -> Int { b.reshape(b.transpose(t, [1, 0, 2]), [1, heads, rows, hd]) }
            /// The keys and values token first, a call's a block of the sequence's (`ZImageBlock`).
            func tokenFirst(_ t: Int) -> Int { b.reshape(t, [1, rows, heads, hd]) }
            let v = b.binary(.mul, b.reshape(a("vh"), [rows, heads, hd]), b.reshape(a("pre_factor"), [rows, 1, 1]))
            m.outputs = [("q", headsFirst(rope(headNormed(a("qh"), "q_norm")))), ("k", tokenFirst(rope(headNormed(a("kh"), "k_norm")))),
                         ("v", tokenFirst(v))]

        case "attention":
            let o = b.attention([a("q"), b.transpose(a("k"), [0, 2, 1, 3]), b.transpose(a("v"), [0, 2, 1, 3]), a("mask")],
                                scale: 1 / Double(hd).squareRoot(), symbol: "sdpa_tile")
            m.outputs = [("o", b.reshape(b.transpose(b.reshape(o, [heads, rows, hd]), [1, 0, 2]), [1, rows, inner]))]

        case "out", "out-taps":
            let (u, f) = b.ranged16(rotation(a("o")), target: a("out_target"))
            let p = product(u, "out")
            let (y, yf) = b.residual16(a("x"), a("x_factor"), plus: b.binary(.mul, row("g1"), p), factors: [f])
            m.outputs = [("y", y), ("y_factor", yf)] + (function == "out-taps" ? [("attention", b.binary(.mul, p, f))] : [])

        default:
            let n = modulated("norm2", "s2", "t2")
            let (r, f2) = b.ranged16(rotation(n), target: a("fc1_target"))
            let gate = product(r, "fc1", columns: 0..<hidden), value = product(r, "fc1", columns: hidden..<(2 * hidden))
            // SiLU(gate F₂) · value F₂ = F₂² g₁ g₃ · (gate/g₁) σ(gate F₂) (value/g₃) (`gatedSiLU16`).
            let (swiglu, g1, g3) = b.gatedSiLU16(gate, value, factor: f2)
            let (h, g4) = b.ranged16(rotation(swiglu), target: a("fc2_target"))
            let p = product(h, "fc2")
            let (y, yf) = b.residual16(a("x"), a("x_factor"), plus: b.binary(.mul, row("g2"), p), factors: [f2, f2, g1, g3, g4])
            // The tap's true value (block 0's, within f16): p · (F₂ g₁) · (F₂ g₃) · g₄, each pair a small factor by a large one.
            let feed = { b.binary(.mul, b.binary(.mul, b.binary(.mul, p, b.binary(.mul, f2, g1)), b.binary(.mul, f2, g3)), g4) }
            m.outputs = [("y", y), ("y_factor", yf)] + (function == "ffn-taps" ? [("feed", feed())] : [])
        }
        return m
    }

    // MARK: - The weights

    /// A block's weights in the shared forms, `p` its prefix (`blocks.<i>.`): the codes (surfaces, as `weights` lays them)
    /// and their scales; the norms' gains in f16, the heads' in f32; the modulation's basis `[8, 96 768]` and its bias in
    /// f32 (f16 and bf16 in the file: exact); the targets after the products they read.
    static func block(_ p: String, weights: SharedWeights) -> [Weights.Entry] {
        [weights.entry("qkv", key: p + "attn.qkv_proj"), weights.entry("out", key: p + "attn.out_proj"),
         weights.entry("fc1", key: p + "mlp.fc1"), weights.entry("fc2", key: p + "mlp.fc2"),
         ("norm1", p + "norm1.weight", .half), ("norm2", p + "norm2.weight", .half),
         ("q_norm", p + "attn.q_norm.weight", .float), ("k_norm", p + "attn.k_norm.weight", .float),
         ("ada", p + "adaln_proj.linear.weight", .floatTransposed), ("ada_bias", p + "adaln_proj.linear.bias", .float)]
            + targets.map { ($0.name, "", Recipe.target($0.products)) }
    }

    /// The DiT's other weights, read once: the embedding's (f32 in the file), the final layer's norm and basis. The heads
    /// are the step's (`H3ImageSession.writeHead`).
    static let others: [Weights.Entry] = [
        ("embed", "video_patch_proj.weight", .floatTransposed), ("embed_bias", "video_patch_proj.bias", .float),
        ("final_ada", "final_layer.adaln_proj.linear.weight", .floatTransposed), ("final_ada_bias", "final_layer.adaln_proj.linear.bias", .float),
        ("final_norm", "final_layer.norm.weight", .float)]
}
