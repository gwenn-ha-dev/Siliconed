import Foundation
import SiliCore

/// **A MiniMax-H3 DiT's block, written once**, H3-Image's and H3's, in the engine's vocabulary (`Aicode.Flow`): the engine
/// emits it as written in the file's format on the GPU alone (the Compact's codes under bf16 activations, every op of
/// bf16 operands rounded as the reference's W8A8 run computes it: a norm's statistics in f32 rounded once before its gain,
/// `1 + scale` in bf16, the RoPE in bf16), or under the guard of f16 (both units, or the ANE's beside a GPU in the file's
/// format). Five steps, the modulation an edge before them (its rows each a tensor `[1, 1, d]`: the ANE reads no row of a
/// tensor):
///
///     pre        either  n = RMS(x) · γ₁ · S₁ + T₁ → q̂, k̂, v̂ = the three parts of n · Wqkv
///     heads      GPU     q, k: RoPE(RMS_head(·) · γ), rotate_half on 96 of 128 channels; q heads first, k and v the rows first
///     attention  GPU     o = sdpa(q, K, V, mask), the rows first
///     out        either  x₁ = x + G₁ · (o · Wo)
///     ffn        either  y = x₁ + G₂ · fc2(SiLU(gate h) · value h),  [gate | value] = fc1(RMS(x₁) · γ₂ · S₂ + T₂)
///
/// The modulation (`modulation`, an edge): the block's low-rank basis at each stream's point on the curve, in f32 (ComfyUI's
/// `AdalnProj` on the curve form: no SiLU), each part rounded once to the GPU's element (the reference's `_mod_row`), 1 +
/// scale in that element.
///
/// **Modalities in one sequence** (`Streams`): the table's modality 0 the visual rows (H3-Image's picture, H3's video),
/// 1 the text's, 2 the audio's (H3's alone). Each S, T, G above is a row's own, by its tags (per-row tensors in f16,
/// `row`): with the text's tag alone, `visual · (1 − tag) + text · tag`; with the audio's too, `visual · (1 − tag − tag_audio) + text · tag + audio ·
/// tag_audio` — exact in either element, products by 0 or 1 and sums with 0. A call's rows may straddle two modalities;
/// the tags are per-row tensors, so one function serves every call. The text follows the visual stream's
/// time (ComfyUI's `seg_t`: "text/pad follow video"); the audio walks its own (`curve_audio`). H3's keyframes are a
/// fourth: the table's visual rows at their own point (`curve_condition`, t = 0.999 at every step), under `tag_condition`,
/// the visual's share `1 − tag − tag_audio − tag_condition` — the modality a sequence without them never declares.
///
/// What a port by analogy would miss (read in diffusers 0.43's `transformer_minimax_h3_image.py` and
/// `transformer_minimax_h3.py`, the same block, and ComfyUI's `comfy/ldm/minimax/model.py`):
///   - **The norms are `nn.RMSNorm`**: the gain itself, not `1 + γ` (Krea 2's), on the block's, the heads' and the final
///     norm; the modulation's scale is `1 + scale`.
///   - **The RoPE is `rotate_half` on the first 96 channels** of a head (three axes of 16 frequencies, the 48 angles
///     twice), the last 32 passed through: the tables `[rows, 1, 96]` hold (cos, cos) and (sin, sin)
///     (`Aicode.Flow.Rotary.rotateHalf`).
///   - **The file fuses `[q; k; v]` stacked and `fc1` as `[gate; value]`** (the refiner's rule, `MiniMaxH3Refiner`): each
///     part one product over its columns under the guard (`Aicode.Flow.parts`), the ANE refusing a product of 21 504 or
///     28 672 columns cut after it.
///   - **No GQA**: 56 heads of 128 on 5376 wide, the attention 7168 wide.
///
/// **A LoRA beside the four products of every block** (`LoRA.swift`): `attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2`
/// under their published names (the trainers' for both DiTs: ai-toolkit's `diffusion_model.blocks.N.…`, musubi-tuner's
/// `lora_unet_blocks_N_…`, read 28/11 on one file of each), fused as the file fuses them, so a module's `up` lands on the
/// product whole and each part of it reads its own columns. The low-rank path reads the input before the rotation. The `qkv` read is `[q; k; v]` stacked, the file's and every trainer's but
/// DiffSynth's, which keeps the original checkpoint's per-head interleave (`[head 0: q k v, head 1: …]`, de-interleaved by
/// diffusers 0.43's `_convert_non_diffusers_minimax_h3_lora_to_diffusers`, known by peft's `.default.` infix).
///
/// **No sandwich norm bounds an update**: the text's rows of the last blocks reach 4 · 10⁶ in the reference (block 49 at
/// 512², the prompt's third token), a feed-forward's true value past f16. Under the guard each update enters the stream
/// under its factors, never multiplied out, the unbounded gate held as (ĝ, G) (`Aicode.Flow.update`): measured 26/11 on
/// the mini, the true value added made that row infinite at block 49.
///
/// `taps`: block 0's attention (`o · Wo`, before its gate) and feed-forward (`fc2`'s product), true values in f32, written
/// by a check's tapped run — what `siliconed check h3 dit` and `check h3-image dit` read.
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

    /// The LoRAs' factors written into every block's tensors (`<block>.<name>_down`, `_up`), at the ranks it was opened with,
    /// in the stream's element (`Arithmetic.element`).
    static func writeLowRank(_ loras: LoRAStack, on family: Family, ranks: [String: Int], arithmetic: Arithmetic, into stage: SiliCore.Stage) throws {
        for (i, b) in blocks.enumerated() {
            try loras.write(loraProducts(i), on: family, ranks: ranks, element: arithmetic.element, prefix: b + ".", into: stage.pointer)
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

    /// The per-row tensors a check's tapped run writes: block 0's attention and feed-forward.
    static let taps = ["attention", "feed"]
    /// The channels of a head the RoPE turns (`rotate_half` on three axes of 16 frequencies, the 48 angles twice).
    static let rotary = 96

    typealias Value = Aicode.Flow.Value

    // MARK: - The steps

    /// **A row's own value of gain `name`** `[1, rows, d]`, by its tags: the visual modality's share the rest of the tags'.
    static func row(_ f: Aicode.Flow, _ s: Streams, _ name: String) -> Value {
        let tagged = s.modalities.dropFirst().map { ($0, f.rows(Streams.tag($0))) }
        let others = tagged.dropFirst().reduce(tagged[0].1) { f.add($0, $1.1) }
        let visual = f.shifted(f.scaled(others, by: -1), by: 1)
        func gain(_ modality: String) -> Value { f.tensor(name + "_" + modality, [1, 1, d]) }
        return tagged.reduce(f.mul(gain("visual"), visual)) { f.add($0, f.mul(gain($1.0), $1.1)) }
    }

    /// `RMS(x) · γ · S + T` (`nn.RMSNorm`, then the modulation).
    static func modulated(_ f: Aicode.Flow, _ s: Streams, _ x: Value, _ gain: String, _ scale: String, _ shift: String) -> Value {
        f.modulate(f.rmsNorm(x, eps: eps, gain: .weight(gain)), scale: row(f, s, scale), shift: row(f, s, shift))
    }

    /// The steps over `keys` rows of the attention's keys; `taps`: out and ffn tapped (a check's block 0).
    static func steps(_ s: Streams, keys k: Int, taps: Bool) -> [Block.Step] {
        [
            .init("pre") { f in
                let n = modulated(f, s, f.rows("x"), "norm1", "s1", "t1")
                let qkv = f.parts(n, "qkv", (0..<3).map { ($0 * inner)..<(($0 + 1) * inner) })
                f.write("qh", qkv[0]); f.write("kh", qkv[1]); f.write("vh", qkv[2])
            },
            .init("heads", on: .gpu) { f in
                let (cos, sin) = (f.rows("cos", shape: [f.rows, 1, rotary]), f.rows("sin", shape: [f.rows, 1, rotary]))
                // The head's norm then the RoPE in the norm's element (`_apply_rotary_emb` casts its tables to it): bf16
                // in the file's format, f32 under the guard, rounded once to f16.
                func roped(_ t: String, _ gain: String) -> Value {
                    f.rope(f.headNorm(f.rows(t), heads: heads, eps: eps, gain: .weight(gain)), cos: cos, sin: sin, .rotateHalf(dims: rotary), wide: false)
                }
                f.write("q", f.reshape(f.transpose(roped("qh", "q_norm"), [1, 0, 2]), [1, heads, f.rows, hd]))
                f.write("k", f.reshape(roped("kh", "k_norm"), [1, f.rows, heads, hd]))
                f.write("v", f.reshape(f.rows("vh"), [1, f.rows, heads, hd]))
            },
            .init("attention", on: .gpu, whole: ["k", "v"]) { f in
                func keys(_ t: String) -> Value { f.transpose(f.rows(t, shape: [1, k, heads, hd]), [0, 2, 1, 3]) }
                let o = f.attention(f.rows("q", shape: [1, heads, f.rows, hd]), keys("k"), keys("v"), mask: f.tensor("mask", [1, k]),
                                    scale: 1 / Double(hd).squareRoot(), symbol: "sdpa_tile")
                f.write("o", f.reshape(f.transpose(f.reshape(o, [heads, f.rows, hd]), [1, 0, 2]), [1, f.rows, inner]))
            },
            .init("out", bind: ["y": .rows("mid")], taps: taps) { f in
                let p = f.product(f.rows("o"), "out")
                f.tap("attention", p)
                f.write("y", f.update(f.rows("x"), plus: p, gate: row(f, s, "g1")))
            },
            .init("ffn", bind: ["x": .rows("mid")], taps: taps) { f in
                let x = f.rows("x")
                let halves = f.parts(modulated(f, s, x, "norm2", "s2", "t2"), "fc1", [0..<hidden, hidden..<(2 * hidden)])
                let p = f.product(f.swiGLU(gate: halves[0], up: halves[1]), "fc2")
                f.tap("feed", p)
                f.write("y", f.update(x, plus: p, gate: row(f, s, "g2")))
            },
        ]
    }

    // MARK: - The edges

    /// The arguments of edge `function` over `rows`; `guarded`: the stream as the guard holds it, (x̂, X).
    static func arguments(_ function: String, _ s: Streams, rows: Int, guarded: Bool) -> [Argument] {
        let x: [Argument] = guarded ? [("x", [1, rows, d], .f16), ("x_factor", [1, rows, 1], .f16)] : [("x", [rows, d], .bf16)]
        func final(_ curve: String, _ head: String, _ width: Int) -> [Argument] {
            x + [(curve, [1, s.rank], .f32), ("final_ada", [s.rank, 2 * d], .f32), ("final_ada_bias", [2 * d], .f32), ("final_norm", [d], .f32),
                 (head, [d, width], .f32), (head + "_bias", [width], .f32)]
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
        default: preconditionFailure("MiniMax-H3: no edge \(function)")
        }
    }

    /// **Edge `function` written op by op**, in the GPU's format the engine fixed (`guarded`: f16 under the guard; else the
    /// file's, the stream bf16).
    static func module(_ function: String, _ s: Streams, rows: Int, guarded: Bool) -> Aicode.Module {
        var m = Aicode.Module(arguments: arguments(function, s, rows: rows, guarded: guarded).map { ($0.name, Aicode.tensor($0.shape, $0.element)) })
        let b = m.body
        let names = m.argumentNames
        func a(_ name: String) -> Int { names.firstIndex(of: name)! }
        let element: Aicode.Element = guarded ? .f16 : .bf16
        /// A stream's patches to the stream's form, in f32 as the file keeps the projection, then once to the stream's
        /// element (the reference's `.to(text_embeds.dtype)`), under 2¹⁴ as the guard holds it.
        func embedded(_ patches: String, _ weight: String) {
            let x = b.cast(b.binary(.add, b.matmul(a(patches), a(weight), result: Aicode.tensor([rows, d], .f32)), a(weight + "_bias")), to: element)
            guard guarded else { m.outputs = [("x", x)]; return }
            let (u, f) = b.ranged16(b.reshape(x, [1, rows, d]), under: 14)
            m.outputs = [("x", u), ("x_factor", f)]
        }
        /// `norm_out` then a stream's head, in f32 past the norm: the shift and scale from the final layer's basis at the
        /// stream's point on the curve (one modality, the final layer's), kept in f32 as ComfyUI's `_modulate` reads them;
        /// the head `[in, out]`. In the file's format the norm as `nn.RMSNorm` on bf16 computes it (its statistics in f32,
        /// rounded once, the gain in bf16); under the guard on (x̂, X) in f32, eps over X².
        func final(_ curve: String, _ head: String, _ width: Int, _ out: String) {
            let n: Int
            if guarded {
                let wide = b.cast(b.reshape(a("x"), [rows, d]), to: .f32), f = b.cast(b.reshape(a("x_factor"), [rows, 1]), to: .f32)
                n = b.binary(.mul, b.rmsNorm(wide, axes: [1], epsilon: b.epsilon(f, eps)), a("final_norm"))
            } else {
                n = b.cast(b.binary(.mul, b.rmsNorm(a("x"), axes: [1], eps: eps), b.cast(a("final_norm"), to: .bf16)), to: .f32)
            }
            let mod = b.binary(.add, b.matmul(a(curve), a("final_ada"), result: Aicode.tensor([1, 2 * d], .f32)), a("final_ada_bias"))
            let shift = b.slice(mod, axis: 1, start: 0, size: d), scale = b.slice(mod, axis: 1, start: d, size: d)
            let h = b.binary(.add, b.binary(.mul, n, b.scale("add", scale, 1)), shift)
            m.outputs = [(out, b.binary(.add, b.matmul(h, a(head), result: Aicode.tensor([rows, width], .f32)), a(head + "_bias")))]
        }

        switch function {
        case "embed": embedded("patches", "embed")
        case "embed-audio": embedded("audio_patches", "audio_embed")
        case "final": final("curve", "head", patch, "velocity")
        case "final-audio": final("curve_audio", "audio_head", audioChannels, "audio_velocity")
        case "modulation":
            // `[3 modalities, 6 parts, d]` in f32 at each curve's point; the visual and the text modalities at the visual
            // stream's point, the audio's at its own.
            func all(_ curve: String) -> Int {
                b.binary(.add, b.matmul(a(curve), a("ada"), result: Aicode.tensor([1, 3 * parts * d], .f32)), a("ada_bias"))
            }
            let rows = Dictionary(uniqueKeysWithValues: s.curves.map { ($0, all($0)) })
            func part(_ modality: String, _ i: Int, plusOne: Bool) -> Int {
                let (index, curve) = s.source(modality)
                let p = b.cast(b.reshape(b.slice(rows[curve]!, axis: 1, start: (index * parts + i) * d, size: d), [1, 1, d]), to: element)
                return plusOne ? b.scale("add", p, 1) : p
            }
            // `AdalnProj`'s order: shift, scale, gate of the attention, then of the feed-forward.
            m.outputs = [("s1", 1, true), ("t1", 0, false), ("g1", 2, false), ("s2", 4, true), ("t2", 3, false), ("g2", 5, false)].flatMap { g in
                s.modalities.map { (g.0 + "_" + $0, part($0, g.1, plusOne: g.2)) }
            }
        default: preconditionFailure("MiniMax-H3: no edge \(function)")
        }
        return m
    }

    // MARK: - The weights

    /// A block's products: (argument, module), the module as the file and a LoRA name it.
    static let products = adapted.map { ($0.name, $0.module) }

    /// **A block's weights**, `p` its prefix (`blocks.<i>.`): its steps' products and norms by their file's keys, whose
    /// recipes the steps tell the engine by their use (`Recipe.used`); the modulation's basis `[rank, 96 768]` and its bias
    /// in f32, which its edge reads (f16, bf16 or f32 in the files: exact).
    static func block(_ p: String) -> [Weights.Entry] {
        products.map { ($0.0, p + $0.1 + ".weight", Recipe.used) }
            + [("norm1", "norm1"), ("norm2", "norm2"), ("q_norm", "attn.q_norm"), ("k_norm", "attn.k_norm")].map { ($0.0, p + $0.1 + ".weight", Recipe.used) }
            + [("ada", p + "adaln_proj.linear.weight", .floatTransposed), ("ada_bias", p + "adaln_proj.linear.bias", .float)]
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

    /// **A DiT's declaration**: its per-row tensors (the steps' values, whose element and factors the engine tells from
    /// the steps — the stream's `x_factor` the edges read and write under the guard —; the tags; the RoPE tables), its
    /// other tensors (the family's `tensors`, the curves' points, the mask, the gains), the edges' weights read once
    /// (`residents` beside `others`), a group a block in the order the loop uses them, one form of Flow steps in the GPU's
    /// format the engine fixed (`Arithmetic.format`), its pass: the sequence's rows `0..<sequence`, the ANE's share among
    /// `0..<shareable` (the visual rows first), every row up to `keys` a key. `edges`: each edge's rows. `taps`: block 0's
    /// attention and feed-forward values too (a check's).
    static func declaration(_ name: String, _ s: Streams, _ a: Arithmetic, keys k: Int, sequence: Int, shareable n: Int,
                            tensors: [SiliCore.Stage.Tensor], residents: [Weights.Entry], edges: [String: Int], ranks: [String: Int] = [:],
                            taps: Bool) -> Block.Declaration {
        var d = Block.Declaration(name, rows: k)
        d.emission = a.format.emission
        d.perRow = [.values("x", width: Self.d, next: "y"), .values("mid", width: Self.d)]
            + ["qh", "kh", "vh", "q", "k", "v", "o"].map { .values($0, width: inner) }
            + s.tags.map { .init($0, width: 1, .float16) }
            + [.init("cos", width: rotary, .float32), .init("sin", width: rotary, .float32)]
        if taps { d.perRow += Self.taps.map { .init($0, width: Self.d, .float32) } }
        d.tensors = tensors + s.curves.map { SiliCore.Stage.Tensor($0, bytes: s.rank * 4) } + [SiliCore.Stage.Tensor("mask", bytes: k * 2)]
            + s.gains.map { SiliCore.Stage.Tensor($0, bytes: Self.d * 2) }
        for (i, b) in blocks.enumerated() { d.tensors += LoRAStack.tensors(loraProducts(i), ranks: ranks, element: a.element, prefix: b + ".") }
        d.residents = others(s) + residents
        d.groups = blocks.map { Block.Group($0, form: "block", weights: block($0 + ".")) }
        d.cycle = blocks
        d.tapped = taps
        d.forms = [Block.Form("block", steps: steps(s, keys: k, taps: taps))]
        d.passes = [Block.Pass("sequence", rows: 0..<sequence, shareable: 0..<n)]
        for (f, rows) in edges.merging(["modulation": n], uniquingKeysWith: { kept, _ in kept }) {
            d.edges[f] = { _ in module(f, s, rows: rows, guarded: a.shared) }
        }
        return d
    }

    // MARK: - The tables a session writes

    /// **The RoPE tables** of `positions` `(t, h, w)`, one a row from row 0 (the rows past them at the origin: cos 1,
    /// sin 0), `[rows, 96]` each. The angles as `MiniMaxH3RotaryPosEmbed` computes them: the position rounded to f32, times
    /// `inv_freq` (f32: `1 / θ^(2i/32)`, θ = 10⁴), the product in f32, `[t | h | w]` 16 each, the 48 twice; cos and sin of
    /// it (in f64, rounded to f32).
    static func writeRope(_ block: Block, _ positions: [(Double, Double, Double)]) async {
        let c = await block.rows("cos").assumingMemoryBound(to: Float.self), s = await block.rows("sin").assumingMemoryBound(to: Float.self)
        let inv = (0..<16).map { Float(1) / Foundation.pow(Float(1e4), Float(2 * $0) / 32) }
        for (r, (pt, ph, pw)) in positions.enumerated() {
            let p = [Float(pt), Float(ph), Float(pw)]
            for j in 0..<rotary {
                let i = j % 48, angle = Double(p[i / 16] * inv[i % 16])
                (c[r * rotary + j], s[r * rotary + j]) = cosSin(angle)
            }
        }
    }

    /// **The keys' mask**: 0 on the sequence's, −10⁴ past it, in the GPU's element (`guarded`: f16, else bf16).
    static func writeMask(_ block: Block, keys: Int, sequence: Int, guarded: Bool) async {
        let m = await block.pointer("mask").assumingMemoryBound(to: UInt16.self)
        let masked = guarded ? Float16(-1e4).bitPattern : BFloat16Bits.rounded(-1e4)
        for j in 0..<keys { m[j] = j < sequence ? 0 : masked }
    }

    /// **The refined text's rows** `[T, d]` (bf16 values, `MiniMaxH3Refiner`) kept aside in the stream's form into `saved`:
    /// bf16, or under the guard (`guarded`) f16 beside a row's factor in `saved-factors`, its largest in (2¹³, 2¹⁴]
    /// (`ranged16`'s rule on the CPU; a bf16 under a power of two is exact in f16).
    static func setText(_ block: Block, _ text: [Float], guarded: Bool) async {
        let saved = await block.pointer("saved")
        guard guarded else {
            let x = saved.assumingMemoryBound(to: UInt16.self)
            for i in 0..<text.count { x[i] = BFloat16Bits.rounded(text[i]) }
            return
        }
        let x = saved.assumingMemoryBound(to: Float16.self), factors = await block.pointer("saved-factors").assumingMemoryBound(to: Float16.self)
        for r in 0..<(text.count / d) {
            let (unit, factor) = RowExponent.split(text[(r * d)..<((r + 1) * d)], .ranged16)
            factors[r] = Float16(factor)
            for (c, v) in unit.enumerated() { x[r * d + c] = Float16(v) }
        }
    }

    /// **The text put back** after `start`, the rows the refiner gave kept aside (`setText`), each evaluation: the stream's
    /// rows, and their factors under the guard.
    static func putText(_ block: Block, from start: Int, palier: Int, guarded: Bool) async {
        memcpy(await block.rows("x", from: start), await block.pointer("saved"), palier * d * 2)
        if guarded { memcpy(await block.rows("x_factor", from: start), await block.pointer("saved-factors"), palier * 2) }
    }

    /// **The modulation's rows as the last block's modulation wrote them**, in the gains' order (`Streams.gains`), into `out`
    /// (a check's): f16, or bf16 in the file's format.
    static func gainValues(_ block: Block, _ s: Streams, guarded: Bool, into out: UnsafeMutableBufferPointer<Float>) async {
        for (row, name) in s.gains.enumerated() {
            let p = await block.pointer(name).assumingMemoryBound(to: UInt16.self)
            for j in 0..<d { out[row * d + j] = guarded ? Float(Float16(bitPattern: p[j])) : Float(bitPattern: UInt32(p[j]) << 16) }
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
