import CoreAI
import Foundation
import Metal
import SiliCore

/// **MiniMax-H3's text refiner, once a prompt**, H3-Image's and H3's under the same names in both DiTs
/// (`context_embedder` and `token_refiner`, read in diffusers 0.43's `transformer_minimax_h3_image.py` and
/// `transformer_minimax_h3.py`, the same in ComfyUI's `comfy/ldm/minimax/model.py`): the encoder's hidden_states[50] to
/// the text's rows of the DiT's stream, in bf16 on the GPU — the Compact's files keep these weights in bf16, as the
/// reference runs them.
///
///     hidden [T, 5120] ─ condition_proj (+ bias) ─ block ×2 ─ RMS(x) γ ─ [T, 5376]
///     block   x₁ = x + o(sdpa(RMS_head(q) γ_q, RMS_head(k) γ_k, v))         q k v = RMS(x) γ₁ · Wqkv
///             y  = x₁ + fc2(SiLU(g) ⊙ u)                                     [g; u] = RMS(x₁) γ₂ · fc1
///
/// On the engine's `Layers`: the two blocks a group each, the projection and the final norm its edges. No modulation, no
/// RoPE, no causal mask: every token reads every other; the palier's rows past the text are keys masked (−10⁴), their
/// own rows read by nothing. It reads no latent and no time: once a prompt, its rows reused at every step.
///
/// **A LoRA on its two blocks' four products** (`token_refiner.blocks.N.attn.qkv_proj`…, H3-Image's trainers adapt them):
/// beside each product in bf16 as the Standard's (`Aicode.Block.lowRank`, f32 inside, rounded once), one rank for both
/// blocks, their factors a layer's own tensors (`refiner<i>.<name>_down`).
///
/// What a port by analogy would miss:
///   - **Every norm is `nn.RMSNorm`**: the statistics and the gain in f32, rounded once (torch's `rms_norm` upcasts a
///     bf16 input), the gain itself — not `1 + γ` as Krea 2's, nor transformers' Qwen3 rounding before the gain.
///   - **The file fuses `[q; k; v]` stacked** and **`fc1` as `[gate; value]`**, SiLU on the first half (diffusers'
///     converter swaps them for its SwiGLU, which reads `[value; gate]`).
///   - **No GQA**: 56 heads of 128 on 5376 wide, the attention 7168 wide.
package enum MiniMaxH3Refiner {
    package static let width = 5376, text = 5120, heads = 56, hd = 128, hidden = 14336
    static let eps = 1e-5
    static let blocks = ["token_refiner.blocks.0.", "token_refiner.blocks.1."]

    /// The products a LoRA adapts, by the block function's argument: its module under the block's prefix, `[in, out]`.
    static let adapted: [(name: String, module: String, inn: Int, out: Int)] = [
        ("qkv", "attn.qkv_proj", width, 3 * heads * hd), ("o", "attn.out_proj", heads * hd, width),
        ("fc1", "mlp.fc1", width, 2 * hidden), ("fc2", "mlp.fc2", hidden, width)]

    /// Block i's products as a LoRA adapts them.
    static func loraProducts(_ i: Int) -> [LoRAProduct] {
        adapted.map { LoRAProduct(name: $0.name, key: blocks[i] + $0.module, inn: $0.inn, out: $0.out) }
    }

    /// **Every module of the refiner a LoRA may adapt**, by its published name.
    package static func loraModules() -> [String: LoRAStack.Shape] {
        Dictionary(uniqueKeysWithValues: blocks.indices.flatMap(loraProducts).map { ($0.key, LoRAStack.Shape(out: $0.out, inn: $0.inn)) })
    }

    /// The ranks of the block function, by argument: none without a family's stack.
    static func ranks(_ loras: LoRAStack, on family: Family?) -> [String: LowRank.Layout] {
        family.map { loras.ranks(blocks.indices.flatMap(loraProducts), on: $0) } ?? [:]
    }

    /// The refined rows `[T, 5376]`; a check's, the projection's and block 0's too (empty otherwise). bf16 values.
    package struct Refined: Sendable {
        package let projected, block0, rows: [Float]
    }

    // MARK: - The functions

    typealias Argument = (name: String, shape: [Int], element: Aicode.Element)

    /// The arguments of `function` over `rows`, in the order it declares them.
    static func arguments(_ function: String, rows: Int, ranks: [String: LowRank.Layout] = [:]) -> [Argument] {
        let d = width, inner = heads * hd
        switch function {
        case "embed": return [("text", [rows, text], .bf16), ("condition", [d, text], .bf16), ("condition_bias", [d], .bf16)]
        case "block":
            return [("x", [rows, d], .bf16), ("mask", [1, rows], .bf16), ("norm1", [d], .f32), ("qkv", [3 * inner, d], .bf16),
                    ("q_norm", [hd], .f32), ("k_norm", [hd], .f32), ("o", [d, inner], .bf16), ("norm2", [d], .f32),
                    ("fc1", [2 * hidden, d], .bf16), ("fc2", [d, hidden], .bf16)]
                + adapted.flatMap { p in ranks[p.name].map { l in let s = l.shapes(inn: p.inn, out: p.out); return [(p.name + "_down", s.down, .bf16), (p.name + "_up", s.up, .bf16)] } ?? [] }
        case "final": return [("x", [rows, d], .bf16), ("final_norm", [d], .f32)]
        default: preconditionFailure("MiniMax-H3 refiner: no function \(function)")
        }
    }

    /// `function` written op by op over `rows`.
    static func module(_ function: String, rows: Int, ranks: [String: LowRank.Layout] = [:]) -> Aicode.Module {
        var m = Aicode.Module(arguments: arguments(function, rows: rows, ranks: ranks).map { ($0.name, Aicode.tensor($0.shape, $0.element)) })
        let b = m.body, names = m.argumentNames
        func a(_ name: String) -> Int { names.firstIndex(of: name)! }
        func bf16(_ x: Int) -> Int { b.castUnlessSame(x, to: .bf16) }
        /// `nn.RMSNorm` on a bf16 input: f32 statistics, × γ in f32, rounded once.
        func normed(_ x: Int, _ gain: String, axis: Int) -> Int {
            bf16(b.binary(.mul, b.rmsNorm(b.castUnlessSame(x, to: .f32), axes: [axis], eps: eps), a(gain)))
        }
        let inner = heads * hd
        /// `x · Wᵀ`, its LoRA beside where the stack adapts `name`.
        func linear(_ x: Int, _ name: String) -> Int {
            let y = b.linear(x, a(name))
            return ranks[name].map { b.lowRank(y, x, down: a(name + "_down"), up: a(name + "_up"), bands: $0.bands) } ?? y
        }
        switch function {
        case "embed":
            m.outputs = [("x", b.binary(.add, b.linear(a("text"), a("condition")), a("condition_bias")))]
        case "block":
            let all = linear(normed(a("x"), "norm1", axis: 1), "qkv")
            func part(_ i: Int) -> Int { b.reshape(b.slice(all, axis: 1, start: i * inner, size: inner), [rows, heads, hd]) }
            func headsFirst(_ t: Int) -> Int { b.reshape(b.transpose(t, [1, 0, 2]), [1, heads, rows, hd]) }
            let q = headsFirst(normed(part(0), "q_norm", axis: 2)), k = headsFirst(normed(part(1), "k_norm", axis: 2))
            let o = b.attention([q, k, headsFirst(part(2)), a("mask")], scale: 1 / Double(hd).squareRoot(), symbol: "sdpa_h3_text")
            let rowsFirst = b.reshape(b.transpose(b.reshape(o, [heads, rows, hd]), [1, 0, 2]), [rows, inner])
            let x1 = b.binary(.add, a("x"), linear(rowsFirst, "o"))
            let gu = linear(normed(x1, "norm2", axis: 1), "fc1")
            let gate = b.slice(gu, axis: 1, start: 0, size: hidden), up = b.slice(gu, axis: 1, start: hidden, size: hidden)
            // torch's SiLU on bf16: computed in f32, rounded once; the product in bf16.
            let h = b.binary(.mul, bf16(b.silu(b.cast(gate, to: .f32))), up)
            m.outputs = [("y", b.binary(.add, x1, linear(h, "fc2")))]
        case "final":
            m.outputs = [("refined", normed(a("x"), "final_norm", axis: 1))]
        default: preconditionFailure("MiniMax-H3 refiner: no function \(function)")
        }
        return m
    }

    // MARK: - The weights

    /// A block's, `p` its prefix: the products bf16 as the file lays them `[out, in]`, the gains widened to f32.
    static func entries(_ p: String) -> [Weights.Entry] {
        [("norm1", p + "norm1.weight", .float), ("qkv", p + "attn.qkv_proj.weight", .bfloat16(joined: [])),
         ("q_norm", p + "attn.q_norm.weight", .float), ("k_norm", p + "attn.k_norm.weight", .float),
         ("o", p + "attn.out_proj.weight", .bfloat16(joined: [])), ("norm2", p + "norm2.weight", .float),
         ("fc1", p + "mlp.fc1.weight", .bfloat16(joined: [])), ("fc2", p + "mlp.fc2.weight", .bfloat16(joined: []))]
    }

    static let edges: [Weights.Entry] = [
        ("condition", "condition_proj.weight", .bfloat16(joined: [])), ("condition_bias", "condition_proj.bias", .bfloat16(joined: [])),
        ("final_norm", "token_refiner.final_norm.weight", .float)]

    // MARK: - The declaration

    /// **What the refiner needs** over palier `p`: the text's rows and the stream's, the refined rows apart (what the
    /// stage's last call writes), the mask, a LoRA's factors at `ranks`; the two blocks a group each, the edges' weights
    /// resident.
    static func declaration(rows p: Int, ranks: [String: LowRank.Layout] = [:]) -> Layers.Declaration {
        var d = Layers.Declaration("MiniMax-H3's text refiner on \(p) rows", rows: p)
        d.perRow = [.init("text", width: text, .bfloat16), .init("x", width: width, .bfloat16, next: "y"),
                    .init("refined", width: width, .bfloat16, apart: true)]
        d.tensors = [.init("mask", bytes: p * 2)]
            + blocks.indices.flatMap { LoRAStack.tensors(loraProducts($0), ranks: ranks, element: .bfloat16, prefix: "refiner\($0).") }
        d.residents = edges
        d.layers = blocks.enumerated().map { Block.Group("refiner\($0.offset)", form: "block", weights: entries($0.element)) }
        d.kinds["block"] = { b in module("block", rows: b.rows, ranks: ranks) }
        d.edges["embed"] = { _ in module("embed", rows: p) }
        d.edges["final"] = { _ in module("final", rows: p) }
        return d
    }

    /// **What `refine` would specialize** for `t` text rows, nothing allocated (`Layers.prepare`).
    package static func prepare(rows t: Int, file: SafeTensors, loras: LoRAStack = .none, on family: Family? = nil) throws -> [Preparation] {
        try Layers.prepare(declaration(rows: try Qwen3Encoder.palier(t), ranks: ranks(loras, on: family)), files: [file],
                           budget: MemoryBudget.machineCeiling())
    }

    // MARK: - The run

    /// `hidden` `[T, 5120]` (the encoder's hidden_states[50]) to the text's rows `[T, 5376]`; `taps`: the projection and
    /// block 0's output too (a check's); `loras` on `family`'s modules. The stage planned under B, let go before
    /// returning; what it hands back is made before it, so that its floor counts it.
    package static func refine(_ hidden: HostTensor, file: SafeTensors, loras: LoRAStack = .none, on family: Family? = nil,
                               taps: Bool = false) async throws -> Refined {
        let n = hidden.shape[0]
        precondition(hidden.shape == [n, text], "MiniMax-H3 refiner: hidden \(hidden.shape)")
        let p = try Qwen3Encoder.palier(n)
        guard let device = MTLCreateSystemDefaultDevice() else { throw ProgramError("no Metal device") }
        var projected = [Float](repeating: 0, count: taps ? n * width : 0), block0 = projected
        var rows = [Float](repeating: 0, count: n * width)
        let ranks = ranks(loras, on: family)
        let layers = try await Layers.open(device, declaration(rows: p, ranks: ranks), files: [file], budget: MemoryBudget.machineCeiling())
        defer { await layers.close() }
        if let family {
            for i in blocks.indices {
                try loras.write(loraProducts(i), on: family, ranks: ranks, element: .bfloat16, prefix: "refiner\(i).", into: layers.stage.pointer)
            }
        }
        // The text's rows rounded once to bf16 (the reference's `.to(dtype)`), the palier's past them zeros.
        let x = await layers.rows("text").assumingMemoryBound(to: UInt16.self)
        for i in 0..<(p * text) { x[i] = i < hidden.floats.count ? BFloat16Bits.rounded(hidden.floats[i]) : 0 }
        let mask = await layers.pointer("mask").assumingMemoryBound(to: UInt16.self)
        for j in 0..<p { mask[j] = j < n ? 0 : BFloat16Bits.rounded(-1e4) }
        try await layers.call("embed")
        try await layers.forward(before: { i in
            if taps && i == 0 { await layers.values("x", rows: 0..<n, into: &projected) }
        }, after: { i in
            if taps && i == 0 { await layers.values("x", rows: 0..<n, into: &block0) }
        })
        try await layers.call("final")
        await layers.values("refined", rows: 0..<n, into: &rows)
        return Refined(projected: projected, block0: block0, rows: rows)
    }
}
