import Foundation
import SiliCore

/// **A MiniMax-H3 DiT's block as the GPU and the ANE share it**, H3-Image's and H3's (Krea 2's design before its Flow steps):
/// the Compact's block cut where the ANE can take it, written in the forms both units run (`Neural.swift`: f16 at every
/// border and inside, `[1, rows, n]`, products on the codes int8 × int8 on the GPU, q64 on the ANE's copy of them
/// (`SharedWeights`), norms by their peak, every factor a power of two `[1, rows, 1]` in f16); what reads across rows or
/// computes in f32 is the GPU's:
///
///     modulation   GPU    rows = W · e(t) + c in f32 (the block's low-rank basis, `adaln_proj`), each modality's from
///                         its stream's point on the curve: 1 + scale, shift, gate of each half, a row `[1, 1, d]` each
///                         (a surface each for the ANE)
///     pre          both   n = RMS(x̂ · X) · γ₁ · S₁ + T₁, rotated, brought under 2^e₀ by F: q̂, k̂, v̂ = the products, and F
///     heads        GPU    q, k: RMS_head(q̂, k̂) · γ (eps / F²), RoPE on 96 of 128 channels in f32, q heads first, k
///                         token first; v = v̂ · F
///     attention    GPU    o = sdpa(q, K, V, mask), rows first
///     out          both   x₁ = x + G₁ · (o R · Wo), the update under its factor, the stream kept as (x̂, X)
///     ffn          both   y = x₁ + G₂ · fc2(SiLU(gate h) · value h), h = RMS(x₁) · γ₂ · S₂ + T₂, the update under its factors
///
/// **Modalities in one sequence** (`Streams`): the table's modality 0 the visual rows (H3-Image's picture, H3's video),
/// 1 the text's, 2 the audio's (H3's alone). Each S, T, G above is a row's own, by its tags in f16: with the text's tag
/// alone, `visual · (1 − tag) + text · tag`; with the audio's too, `visual · (1 − tag − tag_audio) + text · tag + audio ·
/// tag_audio` — exact, products by 0 or 1 and sums with 0. A call's rows may straddle two modalities; the tags are
/// per-row tensors like the stream's factor, so one function serves every call. The text follows the visual stream's
/// time (ComfyUI's `seg_t`: "text/pad follow video"); the audio walks its own (`curve_audio`). H3's keyframes are a
/// fourth: the table's visual rows at their own point (`curve_condition`, t = 0.999 at every step), under `tag_condition`,
/// the visual's share `1 − tag − tag_audio − tag_condition` — the modality a sequence without them never declares.
///
/// What a port by analogy would miss (read in diffusers 0.43's `transformer_minimax_h3_image.py` and
/// `transformer_minimax_h3.py`, the same block, and ComfyUI's `comfy/ldm/minimax/model.py`):
///   - **The norms are `nn.RMSNorm`**: the gain itself, not `1 + γ` (Krea 2's), on the block's, the heads' and the final
///     norm; the modulation's scale is `1 + scale`.
///   - **The RoPE is `rotate_half` on the first 96 channels** of a head (three axes of 16 frequencies, the 48 angles
///     twice), the last 32 passed through: the tables `[rows, 1, 128]` hold (cos, cos, 1) and (−sin, sin, 0), the
///     rotated head its halves swapped (`rope`).
///   - **The file fuses `[q; k; v]` stacked and `fc1` as `[gate; value]`** (the refiner's rule, `MiniMaxH3Refiner`): each
///     part one product over its columns (`columns`), the ANE refusing a product of 21 504 or 28 672 columns cut after it.
///   - **No GQA**: 56 heads of 128 on 5376 wide, the attention 7168 wide.
///
/// **A LoRA beside the four products of every block** (`LoRA.swift`): `attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2`
/// under their published names (the trainers' for both DiTs: ai-toolkit's `diffusion_model.blocks.N.…`, musubi-tuner's
/// `lora_unet_blocks_N_…`, read 28/11 on one file of each), fused as the file fuses them, so a module's `up` lands on the
/// product whole and each part of it reads its own columns (`columns`). The low-rank path reads the input before the
/// rotation, under the product's factor. The `qkv` read is `[q; k; v]` stacked, the file's and every trainer's but
/// DiffSynth's, which keeps the original checkpoint's per-head interleave (`[head 0: q k v, head 1: …]`, de-interleaved by
/// diffusers 0.43's `_convert_non_diffusers_minimax_h3_lora_to_diffusers`, known by peft's `.default.` infix).
///
/// **No sandwich norm bounds an update**: the text's rows of the last blocks reach 4 · 10⁶ in the reference (block 49 at
/// 512², the prompt's third token), a feed-forward's true value past f16. Each update enters the stream as (Δ̂, G),
/// its factors never multiplied out (`residual16(_:_:plus:factors:)`, Qwen-Image 2.1's and MOSS-Image's): measured
/// 26/11 on the mini, Krea 2's form (the true value added) made that row infinite at block 49.
package enum MiniMaxH3Block {
    typealias Argument = (name: String, shape: [Int], element: Aicode.Element)
    static let d = 5376, heads = 56, hd = 128, inner = 7168, hidden = 14336, patch = 96, audioChannels = 32, eps = 1e-5
    static let layers = 50, parts = 6
    /// The blocks' groups; a block's weights are `<group>.attn.qkv_proj.weight`…
    static let blocks = (0..<layers).map { "blocks.\($0)" }
    /// A product of the DiT alone, by which its file is found under a checkpoint's prefix (`MapWeights.dit`) and its
    /// element says the Compact (`Arithmetic.codes`).
    static let marker = "blocks.0.attn.qkv_proj.weight"

    /// **The products a LoRA adapts**, by the functions' argument: its module under the block's prefix, `[in, out]`.
    static let adapted: [(name: String, module: String, inn: Int, out: Int)] = [
        ("qkv", "attn.qkv_proj", d, 3 * inner), ("out", "attn.out_proj", inner, d), ("fc1", "mlp.fc1", d, 2 * hidden), ("fc2", "mlp.fc2", hidden, d)]

    /// Block i's products as a LoRA adapts them.
    static func loraProducts(_ i: Int) -> [LoRAProduct] {
        adapted.map { LoRAProduct(name: $0.name, key: blocks[i] + "." + $0.module, inn: $0.inn, out: $0.out) }
    }

    /// **Every module of the blocks a LoRA may adapt**, by its published name.
    package static func loraModules() -> [String: LoRAStack.Shape] {
        Dictionary(uniqueKeysWithValues: blocks.indices.flatMap(loraProducts).map { ($0.key, LoRAStack.Shape(out: $0.out, inn: $0.inn)) })
    }

    /// The ranks the blocks' functions are written at, by argument (`LoRAStack.ranks`): none for an empty stack.
    static func ranks(_ loras: LoRAStack, on family: Family) -> [String: Int] {
        loras.ranks(blocks.indices.flatMap(loraProducts), on: family)
    }

    /// The LoRAs' factors written into every block's tensors (`<block>.<name>_down`, `_up`), at the ranks it was opened with.
    static func writeLowRank(_ loras: LoRAStack, on family: Family, ranks: [String: Int], into stage: SiliCore.Stage) throws {
        for (i, b) in blocks.enumerated() {
            try loras.write(loraProducts(i), on: family, ranks: ranks, element: .float16, prefix: b + ".", into: stage.pointer)
        }
    }

    /// The text's palier: 512, then by 512 (Krea 2's): no prompt up to it asks for a new shape.
    static func palier(_ text: Int) -> Int { max(512, (text + 511) / 512 * 512) }

    /// The t a condition's rows are noised to and held at, every step: H3's keyframes (`keyframe_noise_aug`, `max(t, 0.999)`:
    /// t never reaches it) and H3-Image's references (`reference_noise_aug`).
    package static let heldTime: Float = 0.999

    /// **A condition latent noised to `heldTime`** (`MiniMaxH3Scheduler.scale_noise` on a float32 tensor):
    /// `t · x + (1 − t) · noise`, each operation in f32.
    package static func noised(_ condition: [Float], noise: [Float]) -> [Float] {
        precondition(condition.count == noise.count)
        let t = heldTime, u = 1 - heldTime
        return (0..<condition.count).map { i in
            let (a, b) = (t * condition[i], u * noise[i])
            return a + b
        }
    }

    /// **What tells one DiT's functions from the other's**: the curve's rank (`MiniMaxH3Curve.rank`) and whether an
    /// audio stream walks beside the visual one.
    struct Streams: Sendable, Equatable {
        let rank: Int
        let audio: Bool
        /// Visual rows held at a point of their own (H3's keyframes, `keyframe_noise_aug`): the table's visual modality
        /// read at `curve_condition`, under a tag of their own. Only a sequence that has some: a sequence without them
        /// keeps its functions.
        var condition = false
        /// The modalities a row may read: the table's, in its order, then the condition's.
        var modalities: [String] { Self.modalities(audio: audio) + (condition ? ["condition"] : []) }
        static func modalities(audio: Bool) -> [String] { audio ? ["visual", "text", "audio"] : ["visual", "text"] }
        /// The per-row tags: the text's, then the audio's, then the condition's — every modality's but the visual one, whose
        /// rows are the rest (`row`).
        var tags: [String] { modalities.dropFirst().map(Self.tag) }
        static func tag(_ modality: String) -> String { modality == "text" ? "tag" : "tag_" + modality }
        /// The rows the modulation writes: each half's 1 + scale, shift and gate, each modality's in turn.
        var gains: [String] { Self.parts.flatMap { g in modalities.map { g + "_" + $0 } } }
        static func gains(audio: Bool) -> [String] { Streams(rank: 0, audio: audio).gains }
        static let parts = ["s1", "t1", "g1", "s2", "t2", "g2"]
        /// The points on the curve an evaluation reads: the visual stream's (the text's too), the audio's, the condition's.
        var curves: [String] { (audio ? ["curve", "curve_audio"] : ["curve"]) + (condition ? ["curve_condition"] : []) }
        /// Where a modality's rows lie: its index in the table, and the curve it is read at.
        func source(_ modality: String) -> (index: Int, curve: String) {
            switch modality {
            case "visual": (0, "curve")
            case "text": (1, "curve")
            case "audio": (2, "curve_audio")
            case "condition": (0, "curve_condition")
            default: preconditionFailure("MiniMax H3: no modality \"\(modality)\"")
            }
        }
    }

    /// Each product's target, an argument computed as the weights are read (`Recipe.target`, the ANE's lesson of 18/11),
    /// and the products whose codes it reads.
    static let targets: [(name: String, products: [String])] = [("qkv_target", ["qkv"]), ("out_target", ["out"]),
                                                                ("fc1_target", ["fc1"]), ("fc2_target", ["fc2"])]

    /// The arguments of `function` over `rows`, `keys` the attention's.
    static func arguments(_ function: String, _ s: Streams, rows: Int, keys: Int, weights: SharedWeights, ranks: [String: Int] = [:],
                          neural: Bool = false) -> [Argument] {
        let one = [1, 1, 1]
        let x: [Argument] = [("x", [1, rows, d], .f16), ("x_factor", [1, rows, 1], .f16)] + s.tags.map { ($0, [1, rows, 1], .f16) }
        func gains(_ names: [String]) -> [Argument] { names.flatMap { n in s.modalities.map { (n + "_" + $0, [1, 1, d], .f16) } } }
        func product(_ name: String, _ inn: Int, _ out: Int) -> [Argument] {
            weights.arguments(name, inn: inn, out: out, neural: neural)
                + (ranks[name].map { [(name + "_down", [inn, $0], .f16), (name + "_up", [$0, out], .f16)] } ?? [])
        }
        func final(_ curve: String, _ head: String, _ width: Int) -> [Argument] {
            [("x", [1, rows, d], .f16), ("x_factor", [1, rows, 1], .f16), (curve, [1, s.rank], .f32), ("final_ada", [s.rank, 2 * d], .f32),
             ("final_ada_bias", [2 * d], .f32), ("final_norm", [d], .f32), (head, [d, width], .f32), (head + "_bias", [width], .f32)]
        }
        switch function {
        case "embed":
            return [("patches", [rows, patch], .f32), ("embed", [patch, d], .f32), ("embed_bias", [d], .f32)]
        case "embed-audio":
            return [("audio_patches", [rows, audioChannels], .f32), ("audio_embed", [audioChannels, d], .f32), ("audio_embed_bias", [d], .f32)]
        case "final": return final("curve", "head", patch)
        case "final-audio": return final("curve_audio", "audio_head", audioChannels)
        case "modulation":
            return s.curves.map { ($0, [1, s.rank], .f32) } + [("ada", [s.rank, 3 * parts * d], .f32), ("ada_bias", [3 * parts * d], .f32)]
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
        default: preconditionFailure("MiniMax-H3: no shared function \(function)")
        }
    }

    /// `function` written op by op; `out-taps` and `ffn-taps` (the GPU's, for a check's block 0) also give the attention's
    /// and the feed-forward's true values, `attention` and `feed` `[1, rows, d]` f16. `neural`: the ANE's function of a
    /// step both units take (`Block.Build.neural`).
    static func module(_ function: String, _ s: Streams, rows: Int, keys: Int, weights: SharedWeights, ranks: [String: Int] = [:],
                       neural: Bool = false) -> Aicode.Module {
        var m = Aicode.Module(arguments: arguments(function, s, rows: rows, keys: keys, weights: weights, ranks: ranks, neural: neural).map { ($0.name, Aicode.tensor($0.shape, $0.element)) })
        let b = m.body
        let names = m.argumentNames
        func a(_ name: String) -> Int { names.firstIndex(of: name)! }
        var constants = Aicode.ScalingConstants()
        /// The product of `name` on x (rotated, under F) over `columns` of its outputs, its LoRA beside on `plain`, x
        /// before the rotation under F.
        func product(_ x: Int, _ name: String, plain: @autoclosure () -> Int, columns: Range<Int>? = nil) -> Int {
            m.product(x, name, input: plain(), adapted: (ranks[name] ?? 0) > 0, columns: columns, neural: neural, constants: &constants)
        }
        func rotation(_ t: Int) -> Int { b.rotation(t, of: weights) }
        /// A row's own value of gain `name`, by its tags (`[1, rows, d]`).
        func row(_ name: String) -> Int {
            let tagged = s.modalities.dropFirst().map { ($0, a(Streams.tag($0))) }
            let others = tagged.dropFirst().reduce(tagged[0].1) { b.binary(.add, $0, $1.1) }
            let visual = b.scale("sub", others, 1, scalarFirst: true)
            return tagged.reduce(b.binary(.mul, a(name + "_visual"), visual)) { b.binary(.add, $0, b.binary(.mul, a(name + "_" + $1.0), $1.1)) }
        }
        /// `RMS(x̂ · X) · γ · S + T`, in f16.
        func modulated(_ gain: String, _ s: String, _ t: String) -> Int {
            let n = b.binary(.mul, b.norm(a("x"), eps: eps, factors: [a("x_factor")]), a(gain))
            return b.binary(.add, b.binary(.mul, n, row(s)), row(t))
        }
        /// A stream's patches to the stream's form, in f32 as the file keeps the projection, then under 2¹⁴ as the shared
        /// forms hold it.
        func embedded(_ patches: String, _ weight: String, _ out: Int) {
            let x = b.binary(.add, b.matmul(a(patches), a(weight), result: Aicode.tensor([rows, d], .f32)), a(weight + "_bias"))
            let (u, f) = b.ranged16(b.reshape(b.cast(x, to: .f16), [1, rows, d]), under: 14)
            m.outputs = [("x", u), ("x_factor", f)]
        }
        /// `norm_out` then a stream's head, in f32: the shift and scale from the final layer's basis at the stream's
        /// point on the curve (one modality, the final layer's); the head `[in, out]`.
        func final(_ curve: String, _ head: String, _ width: Int, _ out: String) {
            let wide = b.cast(b.reshape(a("x"), [rows, d]), to: .f32), f = b.cast(b.reshape(a("x_factor"), [rows, 1]), to: .f32)
            let n = b.binary(.mul, b.rmsNorm(wide, axes: [1], epsilon: b.epsilon(f, eps)), a("final_norm"))
            let mod = b.binary(.add, b.matmul(a(curve), a("final_ada"), result: Aicode.tensor([1, 2 * d], .f32)), a("final_ada_bias"))
            let shift = b.slice(mod, axis: 1, start: 0, size: d), scale = b.slice(mod, axis: 1, start: d, size: d)
            let h = b.binary(.add, b.binary(.mul, n, b.scale("add", scale, 1)), shift)
            let y = b.binary(.add, b.matmul(h, a(head), result: Aicode.tensor([rows, width], .f32)), a(head + "_bias"))
            m.outputs = [(out, y)]
        }

        switch function {
        case "embed": embedded("patches", "embed", patch)
        case "embed-audio": embedded("audio_patches", "audio_embed", audioChannels)
        case "final": final("curve", "head", patch, "velocity")
        case "final-audio": final("curve_audio", "audio_head", audioChannels, "audio_velocity")

        case "modulation":
            // In f32 then f16 once (ComfyUI's `AdalnProj` on the curve form: no SiLU, float32), `[3 modalities, 6 parts, d]`;
            // the visual and the text modalities at the visual stream's point, the audio's at its own.
            func all(_ curve: String) -> Int {
                b.binary(.add, b.matmul(a(curve), a("ada"), result: Aicode.tensor([1, 3 * parts * d], .f32)), a("ada_bias"))
            }
            let rows = Dictionary(uniqueKeysWithValues: s.curves.map { ($0, all($0)) })
            func part(_ modality: String, _ i: Int, plusOne: Bool) -> Int {
                let (index, curve) = s.source(modality)
                let p = b.reshape(b.slice(rows[curve]!, axis: 1, start: (index * parts + i) * d, size: d), [1, 1, d])
                return b.cast(plusOne ? b.scale("add", p, 1) : p, to: .f16)
            }
            // `AdalnProj`'s order: shift, scale, gate of the attention, then of the feed-forward.
            m.outputs = [("s1", 1, true), ("t1", 0, false), ("g1", 2, false), ("s2", 4, true), ("t2", 3, false), ("g2", 5, false)].flatMap { g in
                s.modalities.map { (g.0 + "_" + $0, part($0, g.1, plusOne: g.2)) }
            }

        case "pre":
            let n = modulated("norm1", "s1", "t1")
            let (unit, f) = b.ranged16(rotation(n), target: a("qkv_target"))
            let plain = (ranks["qkv"] ?? 0) > 0 ? b.binary(.divide, n, f) : n
            func third(_ i: Int) -> Int { product(unit, "qkv", plain: plain, columns: (i * inner)..<((i + 1) * inner)) }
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
            let p = product(u, "out", plain: b.binary(.divide, a("o"), f))
            let (y, yf) = b.residual16(a("x"), a("x_factor"), plus: b.binary(.mul, row("g1"), p), factors: [f])
            m.outputs = [("y", y), ("y_factor", yf)] + (function == "out-taps" ? [("attention", b.binary(.mul, p, f))] : [])

        default:
            let n = modulated("norm2", "s2", "t2")
            let (r, f2) = b.ranged16(rotation(n), target: a("fc1_target"))
            let plain = (ranks["fc1"] ?? 0) > 0 ? b.binary(.divide, n, f2) : n
            let gate = product(r, "fc1", plain: plain, columns: 0..<hidden), value = product(r, "fc1", plain: plain, columns: hidden..<(2 * hidden))
            // SiLU(gate F₂) · value F₂ = F₂² g₁ g₃ · (gate/g₁) σ(gate F₂) (value/g₃) (`gatedSiLU16`).
            let (swiglu, g1, g3) = b.gatedSiLU16(gate, value, factor: f2)
            let (h, g4) = b.ranged16(rotation(swiglu), target: a("fc2_target"))
            let p = product(h, "fc2", plain: b.binary(.divide, swiglu, g4))
            let (y, yf) = b.residual16(a("x"), a("x_factor"), plus: b.binary(.mul, row("g2"), p), factors: [f2, f2, g1, g3, g4])
            // The tap's true value (block 0's, within f16): p · (F₂ g₁) · (F₂ g₃) · g₄, each pair a small factor by a large one.
            let feed = { b.binary(.mul, b.binary(.mul, b.binary(.mul, p, b.binary(.mul, f2, g1)), b.binary(.mul, f2, g3)), g4) }
            m.outputs = [("y", y), ("y_factor", yf)] + (function == "ffn-taps" ? [("feed", feed())] : [])
        }
        return m
    }

    // MARK: - The weights

    /// A block's weights in the shared forms, `p` its prefix (`blocks.<i>.`): the codes (surfaces, as `weights` lays them)
    /// and their scales; the norms' gains in f16, the heads' in f32; the modulation's basis `[rank, 96 768]` and its bias
    /// in f32 (f16, bf16 or f32 in the files: exact); the targets after the products they read.
    static func block(_ p: String, weights: SharedWeights) -> [Weights.Entry] {
        [weights.entry("qkv", key: p + "attn.qkv_proj"), weights.entry("out", key: p + "attn.out_proj"),
         weights.entry("fc1", key: p + "mlp.fc1"), weights.entry("fc2", key: p + "mlp.fc2"),
         ("norm1", p + "norm1.weight", .half), ("norm2", p + "norm2.weight", .half),
         ("q_norm", p + "attn.q_norm.weight", .float), ("k_norm", p + "attn.k_norm.weight", .float),
         ("ada", p + "adaln_proj.linear.weight", .floatTransposed), ("ada_bias", p + "adaln_proj.linear.bias", .float)]
            + targets.map { ($0.name, "", Recipe.target($0.products)) }
    }

    /// The DiT's other weights, read once: the embeddings' (f32 in the files), the final layer's norm and basis. The
    /// heads are the family's: H3-Image's the step's (a bank of PDD heads), H3's one a stream.
    static func others(_ s: Streams) -> [Weights.Entry] {
        [("embed", "video_patch_proj.weight", .floatTransposed), ("embed_bias", "video_patch_proj.bias", .float),
         ("final_ada", "final_layer.adaln_proj.linear.weight", .floatTransposed), ("final_ada_bias", "final_layer.adaln_proj.linear.bias", .float),
         ("final_norm", "final_layer.norm.weight", .float)]
            + (s.audio ? [("audio_embed", "audio_patch_proj.weight", .floatTransposed), ("audio_embed_bias", "audio_patch_proj.bias", .float)] : [])
    }

    // MARK: - The declaration

    /// **A DiT's declaration**: its per-row tensors (the stream and its factor, the tags, q k v, the RoPE tables, the
    /// steps' own), its other tensors (the family's `tensors`, the curves' points, the mask, the gains), the edges'
    /// weights read once (`residents` beside `others`), a group a block in the order the loop uses them, its form and
    /// its pass: the sequence's rows `0..<sequence`, the ANE's share among `0..<shareable` (the visual rows first),
    /// every row up to `keys` a key. `edges`: each edge's rows. `taps`: block 0's attention and feed-forward values too
    /// (a check's).
    static func declaration(_ name: String, _ s: Streams, _ a: Arithmetic, keys k: Int, sequence: Int, shareable n: Int,
                            tensors: [SiliCore.Stage.Tensor], residents: [Weights.Entry], edges: [String: Int], ranks: [String: Int] = [:],
                            taps: Bool) -> Block.Declaration {
        precondition(a.shared, "MiniMax-H3: the Compact's shared forms alone")
        var d = Block.Declaration(name, rows: k)
        d.perRow = [.init("x", width: Self.d, .float16, next: "y", factor: "x_factor"), .init("x_factor", width: 1, .float16, next: "y_factor")]
            + s.tags.map { .init($0, width: 1, .float16) }
            + [.init("qh", width: inner, .float16), .init("kh", width: inner, .float16), .init("vh", width: inner, .float16),
               .init("pre_factor", width: 1, .float16),
               .init("q", width: inner, .float16), .init("k", width: inner, .float16), .init("v", width: inner, .float16),
               .init("o", width: inner, .float16), .init("mid", width: Self.d, .float16, factor: "mid_factor"),
               .init("mid_factor", width: 1, .float16), .init("cos", width: hd, .float32), .init("sin", width: hd, .float32)]
        if taps { d.perRow += [.init("attention", width: Self.d, .float16), .init("feed", width: Self.d, .float16)] }
        d.tensors = tensors + s.curves.map { SiliCore.Stage.Tensor($0, bytes: s.rank * 4) } + [SiliCore.Stage.Tensor("mask", bytes: k * 2)]
            + s.gains.map { SiliCore.Stage.Tensor($0, bytes: Self.d * 2) }
        for (i, b) in blocks.enumerated() { d.tensors += LoRAStack.tensors(loraProducts(i), ranks: ranks, element: .float16, prefix: b + ".") }
        d.residents = others(s) + residents
        d.groups = blocks.map { Block.Group($0, form: "shared", weights: block($0 + ".", weights: a.weights)) }
        d.cycle = blocks
        d.tapped = taps
        d.forms = [Block.Form("shared", steps: [.init("pre"), .init("heads", on: .gpu), .init("attention", on: .gpu, whole: ["k", "v"]),
                                                .init("out", bind: ["y": .rows("mid"), "y_factor": .rows("mid_factor")], taps: true),
                                                .init("ffn", bind: ["x": .rows("mid"), "x_factor": .rows("mid_factor")], taps: true)]) { step, b in
            module(step + (b.tapped ? "-taps" : ""), s, rows: b.rows, keys: k, weights: a.weights, ranks: ranks, neural: b.neural)
        }]
        d.passes = [Block.Pass("sequence", rows: 0..<sequence, shareable: 0..<n)]
        for (f, rows) in edges.merging(["modulation": n], uniquingKeysWith: { kept, _ in kept }) {
            d.edges[f] = { _ in module(f, s, rows: rows, keys: k, weights: a.weights) }
        }
        return d
    }

    // MARK: - The tables a session writes

    /// **The RoPE tables** of `positions` `(t, h, w)`, one a row from row 0 (the rows past them at the origin: cos 1,
    /// sin 0). The angles as `MiniMaxH3RotaryPosEmbed` computes them: the position rounded to f32, times `inv_freq` (f32:
    /// `1 / θ^(2i/32)`, θ = 10⁴), the product in f32, `[t | h | w]` 16 each, the 48 twice; cos and sin of it (in f64,
    /// rounded to f32).
    static func writeRope(_ block: Block, _ positions: [(Double, Double, Double)]) async {
        let c = await block.rows("cos").assumingMemoryBound(to: Float.self), s = await block.rows("sin").assumingMemoryBound(to: Float.self)
        let inv = (0..<16).map { Float(1) / Foundation.pow(Float(1e4), Float(2 * $0) / 32) }
        for (r, (pt, ph, pw)) in positions.enumerated() {
            let p = [Float(pt), Float(ph), Float(pw)]
            for j in 0..<hd {
                guard j < 96 else { c[r * hd + j] = 1; s[r * hd + j] = 0; continue }
                let i = j % 48, angle = Double(p[i / 16] * inv[i % 16])
                let (cs, sn) = cosSin(angle)
                c[r * hd + j] = cs
                s[r * hd + j] = j < 48 ? -sn : sn
            }
        }
    }

    /// **The refined text's rows** `[T, d]` (bf16 values, `MiniMaxH3Refiner`) kept aside in the stream's form into
    /// `saved` and `saved-factors`: f16 beside a row's factor, its largest in (2¹³, 2¹⁴] (`ranged16`'s rule on the CPU; a
    /// bf16 under a power of two is exact in f16).
    static func setText(_ block: Block, _ text: [Float]) async {
        let x = await block.pointer("saved").assumingMemoryBound(to: Float16.self), factors = await block.pointer("saved-factors").assumingMemoryBound(to: Float16.self)
        for r in 0..<(text.count / d) {
            let (unit, factor) = RowExponent.split(text[(r * d)..<((r + 1) * d)], .ranged16)
            factors[r] = Float16(factor)
            for (c, v) in unit.enumerated() { x[r * d + c] = Float16(v) }
        }
    }

    /// The visual stream's position on one axis: `np.linspace(l, l + r, length / 2, endpoint=False) · 32`, r = the
    /// axis's latent length / √(latent area), l = (1 − r) / 2 — a square spans [0, 32) whatever its size —, as numpy
    /// computes it (start + i · step, step = (stop − start) / num).
    static func axis(_ length: Int, area: Double) -> [Double] {
        let ratio = Double(length) / area, left = (1 - ratio) / 2, num = length / 2
        let step = ((left + ratio) - left) / Double(num)
        return (0..<num).map { (Double($0) * step + left) * 32 }
    }
}
