import Foundation
import Metal
import CoreAI
import SiliCore

/// **MOSS-Image's DiT entire, and its loop**: its edges' functions at fixed shapes (`MossFunctions`), its 42 blocks and its
/// two text blocks in Flow steps (`MossImageBlock`), declared to the engine as a block (`Block`: its stage under B, its calls
/// bound and put ahead, the ANE's share), the loop in Swift.
///
///     once a prompt     embed-text · text block ×2 over the text's own rows (its RoPE rows, its keys masked past its
///                       length); the RoPE tables and the mask of its length
///     an evaluation     time · gains · embed-image · the text's rows after the image's · 42 blocks on the sequence
///                       (one modulation for all) · final
///
/// **The rows**: `[image | text | its padding]`, as the reference's sequence (image then text); the keys' length is the
/// image's rows + a palier of the text's (`Geometry.palier`), so that no prompt up to it asks for a new shape, the keys
/// past the text masked (−1e4; the reference has no mask: every real row sees every other). The text blocks' per-row
/// tensors hold the palier's rows alone (`Geometry.textRows`).
///
/// **The residual stream** `x` is two buffers in turn: a block reads one and writes the other (`y`), as the text's
/// (`text-x`); under the guard each beside its rows' factors (the engine's `x_factor`, `text-x_factor`). The text's rows
/// are copied after the image's at every evaluation (the blocks overwrite them); under the guard embed-image's bf16 rows,
/// `e`, enter the stream by `enter`.
///
/// **The block** is one form of Flow steps (`MossImageBlock`), the text blocks another, emitted by the engine in the GPU's
/// format it fixed for the render (`Arithmetic.format`): the file's (the Standard's bf16, the Compact's codes under bf16 activations) or f16 under
/// the guard; with the Neural Engine on, the ANE takes units of the image's first rows (`Block.Share`: a control's rows,
/// or found in flight), f16 under the guard beside a GPU in either.
final class MossDiT {
    struct Geometry: Sendable {
        /// The latent's cells, the image's rows, the text's tokens and its palier (rows of the text's functions, and of
        /// the sequence's keys past the image).
        let height, width, image, text, palier: Int
        var keys: Int { image + palier }
        var sequence: Int { image + text }
        /// The text blocks' per-row tensors' rows: the palier's, rounded up to 64 as their calls are.
        var textRows: Int { (palier + 63) / 64 * 64 }

        init(height: Int, width: Int, text: Int) {
            (self.height, self.width, self.text) = (height, width, text)
            image = height * width
            palier = Self.palier(text, image: image)
        }

        /// The text's rows: 128, 512 or 1152 (a prompt of `Request.maximumPromptTokens` in its template), past that its
        /// multiple of 64; and as many more as bring the keys to a multiple of 64, so that a call over the sequence,
        /// rounded up to 64, never passes them.
        static func palier(_ text: Int, image: Int) -> Int {
            let step = [128, 512, 1152].first { $0 >= text } ?? (text + 63) / 64 * 64
            return step + (64 - image % 64) % 64
        }
    }

    static let d = MossFunctions.d, heads = MossFunctions.heads, hd = MossFunctions.hd, layers = 42
    static let allBlocks = (0..<layers).map { "layers.\($0)" }
    static let textBlocks = ["text0", "text1"]

    let g: Geometry
    let arithmetic: Arithmetic
    let block: Block
    /// Whether block 0's steps and the head write the check's boundaries, block 0 run on the GPU alone.
    let tapped: Bool
    var stage: SiliCore.Stage { block.stage }
    /// The boundaries a tapped evaluation read, by the reference's names.
    private(set) var boundaries: [String: [Float]] = [:]

    /// **The ranks of a stack's low-rank paths**, by product (`MossFunctions.adapted`): the largest any block's takes,
    /// so that one function serves the 42 (`LoRAStack.rank`); none for an empty stack.
    static func ranks(_ loras: LoRAStack) -> [String: Int] { loras.ranks((0..<layers).flatMap(MossFunctions.loraProducts), on: .mossImage) }

    /// **The DiT's file**, read under the prefix it keeps the DiT's names under (a checkpoint saved whole keeps
    /// `model.diffusion_model.`), found where it puts `final_norm_video.weight`, a tensor of the DiT alone (`MapWeights.dit`).
    static func file(_ path: String) throws -> SafeTensors { try MapWeights.dit(path, marker: "final_norm_video.weight") }

    // MARK: - What the DiT declares

    /// **The DiT's declaration**: its per-row tensors (the steps' values, whose element and factors the engine tells from
    /// the steps — the stream's `x_factor` the edges read and write under the guard —; the RoPE tables, the text blocks'
    /// own; under the guard the embedders' rows; tapped, block 0's boundaries), its other tensors, the weights read once, a
    /// group a block — the text blocks' used once a prompt, the 42 at every evaluation —, the text blocks' form and one
    /// form of Flow steps (`MossImageBlock`) in the GPU's format the engine fixed (`Arithmetic.format`), its two passes and
    /// its edges.
    static func declaration(_ g: Geometry, _ arithmetic: Arithmetic, tapped: Bool, ranks: [String: Int] = [:]) -> Block.Declaration {
        let (d, hd, k, p, tp) = (Self.d, Self.hd, g.keys, g.palier, g.textRows), guarded = arithmetic.shared
        let latent = MossFunctions.channels * g.image * 4
        var n = Block.Declaration("MOSS-Image's DiT (\(arithmetic), \(g.height)×\(g.width), \(k) keys)", rows: k)
        n.emission = arithmetic.format.emission
        n.perRow = [.values("x", width: d, next: "y"), .values("qkvh", width: 3 * d)] + ["q", "k", "v", "attended", "mid"].map { .values($0, width: d) }
            + [.init("cos", width: hd / 2, .float32), .init("sin", width: hd / 2, .float32)]
            + [("text-x", "text-y"), ("text-q", nil), ("text-k", nil), ("text-v", nil)].map { name, next in
                var r = Block.Rows.values(name, width: d, next: next)
                r.rows = tp
                return r
            }
            + ["text-cos", "text-sin"].map { Block.Rows($0, width: hd / 2, .float32, rows: tp) }
        if guarded { n.perRow.append(.init("e", width: d, .bfloat16)) }
        if tapped { n.perRow += MossImageBlock.taps.map { Block.Rows($0.name, width: $0.width, .float32) } }
        var t: [(String, Int)] = [("latent", latent), ("t", MossFunctions.timeDim * 4), ("time", d * 2), ("modulation", 6 * d * 2),
                                  ("head", 2 * d * 2), ("text", p * MossFunctions.textDim * 4), ("text-mask", p * 2), ("mask", k * 2)]
        // The modulation's six rows, a tensor each (the ANE reads them so).
        t += MossImageBlock.gains.map { ($0, d * 2) }
        if tapped { t.append(("final_norm_out", g.image * d * 2)) }
        n.tensors = t.map { SiliCore.Stage.Tensor($0.0, bytes: $0.1) } + [SiliCore.Stage.Tensor("velocity", bytes: latent, .apart)]
            + (0..<layers).flatMap { LoRAStack.tensors(MossFunctions.loraProducts($0), ranks: ranks, element: arithmetic.element, prefix: "layers.\($0).") }
        n.residents = MossFunctions.others
        n.groups = (0..<2).map { Block.Group(textBlocks[$0], form: "text", weights: MossFunctions.textBlock($0)) }
            + allBlocks.enumerated().map { i, b in Block.Group(b, form: "block", weights: MossFunctions.layer(i)) }
        (n.once, n.cycle) = (textBlocks, allBlocks)
        n.tapped = tapped

        // The text blocks over their own rows; their keys and values read whole.
        n.forms = [Block.Form("text", steps: MossImageBlock.textSteps(keys: p),
                              bind: ["x": .rows("text-x"), "y": .next("text-x"), "q": .rows("text-q"), "k": .rows("text-k"), "v": .rows("text-v"),
                                     "cos": .rows("text-cos"), "sin": .rows("text-sin"), "mask": .tensor("text-mask")]),
                   Block.Form("block", steps: MossImageBlock.steps(keys: k, taps: tapped))]
        n.passes = [Block.Pass("text", rows: 0..<p, forms: ["text"]),
                    Block.Pass("sequence", rows: 0..<g.sequence, shareable: 0..<g.image, forms: ["block"])]
        let (h, w) = (g.height, g.width)
        n.edges["time"] = { _ in MossFunctions.module("time", rows: 1, keys: 1) }
        n.edges["gains"] = { _ in MossFunctions.module("gains", rows: 1, keys: 1, guarded: guarded) }
        n.edges["embed-image"] = { _ in MossFunctions.module("embed-image", rows: g.image, keys: 1, height: h, width: w) }
        n.edges["embed-text"] = { _ in MossFunctions.module("embed-text", rows: p, keys: 1, guarded: guarded) }
        n.edges["final"] = { _ in MossFunctions.module("final", rows: g.image, keys: k, height: h, width: w, tapped: tapped, guarded: guarded) }
        if guarded { n.edges["enter"] = { _ in MossFunctions.module("enter", rows: g.image, keys: 1, guarded: true) } }
        return n
    }

    // MARK: - The block

    /// **The DiT of `file` under B** in the GPU's format the engine fixes for the map, the ANE's share under the Neural
    /// Engine switch (`Arithmetic.block`), opened from what `admit` judged (judged here where nothing was); the low-rank factors written.
    static func open(file: SafeTensors, geometry g: Geometry, budget: Int, pending: Int = 0, tapped: Bool = false, loras: LoRAStack = .none,
                     admitted: Arithmetic.Admitted? = nil) async throws -> MossDiT {
        let ranks = Self.ranks(loras)
        let (block, arithmetic) = try await Arithmetic.block(admitted ?? admit(file: file, geometry: g, budget: budget, pending: pending, tapped: tapped, loras: loras),
                                                             pending: pending)
        for i in 0..<layers where !ranks.isEmpty {
            try loras.write(MossFunctions.loraProducts(i), on: .mossImage, ranks: ranks, element: arithmetic.element, prefix: "layers.\(i).") {
                block.stage.pointer($0)
            }
        }
        return MossDiT(block, g, arithmetic, tapped: tapped)
    }

    /// **Whether `open` would hold** (`Arithmetic.admit`): the same declaration judged under `budget`, `pending` on the
    /// floor the process comes back to, nothing allocated nor read; what `open` opens.
    static func admit(file: SafeTensors, geometry g: Geometry, budget: Int, pending: Int = 0, tapped: Bool = false,
                      loras: LoRAStack = .none) throws -> Arithmetic.Admitted {
        let ranks = Self.ranks(loras)
        return try Arithmetic.admit(file: file, codes: marker, flow: true, budget: budget, pending: pending) { declaration(g, $0, tapped: tapped, ranks: ranks) }
    }

    /// **What `open` would specialize** (`Arithmetic.prepare`): the same declaration, nothing allocated.
    static func prepare(file: SafeTensors, geometry g: Geometry, budget: Int, loras: LoRAStack = .none) throws -> [Preparation] {
        let ranks = Self.ranks(loras)
        return try Arithmetic.prepare(file: file, codes: marker, flow: true, budget: budget) { declaration(g, $0, tapped: false, ranks: ranks) }
    }

    /// The product whose element says the Compact (`Arithmetic.codes`).
    private static let marker = "layers.0.proj.qkv.weight"

    private init(_ block: Block, _ g: Geometry, _ arithmetic: Arithmetic, tapped: Bool) {
        (self.block, self.g, self.arithmetic, self.tapped) = (block, g, arithmetic, tapped)
    }

    /// What the DiT is: its arithmetic and its plan under B.
    var described: String { "\(arithmetic), " + stage.plan.line }

    /// Everything let go, the footprint waited for.
    @discardableResult func close() async -> SiliCore.Stage.Settled { await block.close() }

    // MARK: - The loop

    /// The tables of the reference's RoPE (`MossImageDiTProgram.rope`, `[sin | cos]` of 64 each) as the functions read
    /// them, `[rows, 64]` each, a pair's angle a column (the halves paired, `Aicode.Flow.Rotary.halves`): rows `rows` of
    /// the table into `cos` and `sin` from their row 0.
    private func tables(_ table: [Float], rows: Range<Int>, into cos: UnsafeMutableRawPointer, _ sin: UnsafeMutableRawPointer) {
        let c = cos.assumingMemoryBound(to: Float.self), s = sin.assumingMemoryBound(to: Float.self), half = Self.hd / 2
        for (i, r) in rows.enumerated() {
            for j in 0..<half { (s[i * half + j], c[i * half + j]) = (table[r * Self.hd + j], table[r * Self.hd + half + j]) }
        }
    }

    /// **Once a prompt**: the text `[T, 4096]` (the encoder's last hidden state) projected and refined by the two text
    /// blocks over its own rows; the sequence's RoPE tables and mask, of its length.
    func prompt(_ text: [Float]) async throws {
        let (t, p, k) = (g.text, g.palier, g.keys)
        precondition(text.count == t * MossFunctions.textDim, "a text of \(text.count / MossFunctions.textDim) rows for \(t)")
        let input = await block.pointer("text").assumingMemoryBound(to: Float.self)
        for i in 0..<p * MossFunctions.textDim { input[i] = i < text.count ? text[i] : 0 }
        let table = MossImageDiTProgram(latentHeight: g.height, latentWidth: g.width, textLength: t).rope()
        tables(table, rows: 0..<g.sequence, into: await block.rows("cos"), await block.rows("sin"))
        tables(table, rows: g.image..<g.sequence, into: await block.rows("text-cos"), await block.rows("text-sin"))
        // The masks in the element the attention reads, the stream's.
        let mask = await block.pointer("mask").assumingMemoryBound(to: UInt16.self), textMask = await block.pointer("text-mask").assumingMemoryBound(to: UInt16.self)
        let masked = arithmetic.shared ? Float16(-1e4).bitPattern : MossDiT.bf16(-1e4)
        for j in 0..<k { mask[j] = j < g.sequence ? 0 : masked }
        for j in 0..<p { textMask[j] = j < t ? 0 : masked }
        try await block.call("embed-text", arithmetic.shared ? ["x": .rows("text-x"), "x_factor": .rows("text-x_factor")] : ["x": .rows("text-x")])
        if tapped { boundaries["text_proj_out"] = await block.values("text-x", rows: 0..<t) }
        for (i, b) in Self.textBlocks.enumerated() {
            try await block.run(b, "text")
            if tapped { boundaries["text_block\(i)_out"] = await block.values("text-x", rows: 0..<t) }
        }
    }

    /// **One evaluation**: the latent `[128, h, w]` at the told timestep (σ · 1000) to the velocity, `model_out` (not
    /// negated). Tapped, every boundary of the reference read into `boundaries`.
    func evaluate(_ latent: [Float], timestep: Float) async throws -> [Float] {
        let (image, guarded) = (g.image, arithmetic.shared)
        let s = MossImageDiTProgram.timeSinusoid(timestep), tp = await block.pointer("t").assumingMemoryBound(to: Float.self)
        for i in 0..<s.count { tp[i] = s[i] }
        let latentBytes = await block.pointer("latent")
        _ = latent.withUnsafeBytes { memcpy(latentBytes, $0.baseAddress!, $0.count) }
        // The text's rows after the image's, which the blocks overwrite in the stream.
        await block.copy("text-x", rows: 0..<g.palier, to: "x", at: image)
        if guarded { await block.copy("text-x_factor", rows: 0..<g.palier, to: "x_factor", at: image) }
        try await block.call("time")
        try await block.call("gains")
        try await block.call("embed-image", guarded ? ["x": .rows("e")] : [:])
        if tapped {
            boundaries["time_embedding_out"] = await floats("time", count: Self.d)
            boundaries["shared_modulation"] = await floats("modulation", count: 6 * Self.d)
            boundaries["head_modulation"] = await floats("head", count: 2 * Self.d)
            boundaries["video_embed"] = await block.values(guarded ? "e" : "x", rows: 0..<image)
        }
        if guarded { try await block.call("enter", ["x": .rows("e"), "y": .rows("x"), "y_factor": .rows("x_factor")]) }
        for (i, b) in Self.allBlocks.enumerated() {
            try await block.run(b, "sequence", tapped: tapped && i == 0)
            if tapped {
                if i == 0 { await tapBlock0() }
                if [0, 1, 13, 27, 41].contains(i) { boundaries["block\(i)_out"] = await block.values("x", rows: 0..<g.sequence) }
            }
        }
        // The head's modulation, a tensor where a weight has its name.
        try await block.call("final", ["head": .tensor("head")])
        if tapped { boundaries["final_norm_out"] = await floats("final_norm_out", count: image * Self.d) }
        return Array(UnsafeBufferPointer(start: await block.pointer("velocity").assumingMemoryBound(to: Float.self), count: latent.count))
    }

    /// Block 0's boundaries inside: its projections, q after its norm, the attention's out product, the feed-forward's two.
    private func tapBlock0() async {
        let (s, d) = (g.sequence, Self.d)
        let qkv = await block.values("qkv_out", rows: 0..<s)
        for (i, name) in ["block0_q_out", "block0_k_out", "block0_v_out"].enumerated() {
            boundaries[name] = (0..<s).flatMap { r in qkv[(r * 3 * d + i * d)..<(r * 3 * d + (i + 1) * d)] }
        }
        for (name, tensor) in [("block0_q_norm_out", "q_norm_out"), ("block0_o_out", "o_out"), ("block0_ffn_up_gate_out", "up_gate_out"),
                               ("block0_ffn_down_out", "down_out")] {
            boundaries[name] = await block.values(tensor, rows: 0..<s)
        }
    }

    /// The first `count` values of a bf16 tensor, widened.
    private func floats(_ name: String, count: Int) async -> [Float] {
        let p = await block.pointer(name).assumingMemoryBound(to: UInt16.self)
        return (0..<count).map { Float(bitPattern: UInt32(p[$0]) << 16) }
    }

    /// `x` rounded to nearest even in bf16, its bits.
    static func bf16(_ x: Float) -> UInt16 { let b = x.bitPattern; return UInt16(truncatingIfNeeded: (b &+ 0x7fff &+ ((b >> 16) & 1)) >> 16) }
}
