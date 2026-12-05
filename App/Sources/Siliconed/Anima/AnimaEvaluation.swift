import CoreAI
import Foundation
import Metal
import SiliCore

/// **Anima's DiT and its loop**: its block and its edges in Flow steps (`AnimaBlock`), declared to the engine as a block
/// (`Block`: its stage under memmax, its calls bound and put ahead, the ANE's share), the loop in Swift.
///
///     once a prompt      context ×N (28 published, the file's depth): each block's cross keys and values, on the products its group holds (`Block.Group.held`)
///     an evaluation      time · embed · blocks ×N (the modulation, then the block's form over the image's rows) · final
///
/// **The rows**: the image's tokens, padded to the keys' palier (`Geometry.palier`), the padding zeros, computed and
/// masked (−10⁴ on its keys), never read. The cross-attention's keys: the context's rows at a palier of 256, its padding
/// masked (the reference's 512 rows, zeros past the prompt, are all attended: a context of 512 rows has no padding).
///
/// **The residual stream** `x` is two buffers in turn (a step reads one and writes the other, `y`), the steps' values: its
/// element and its factors the engine's. The CPU writes and reads them through the engine (`Block.write`, `values`).
///
/// **The blocks**: one form of Flow steps a set of products on codes (`AnimaBlock`; the Compact's blocks 0 and 27 none,
/// 1 to 3 all but the MLP, the others all), emitted by the engine in the GPU's format it fixed for the render
/// (`Arithmetic.format`): the file's (the Standard's bf16, the Compact's codes under bf16 activations) or f16 under the
/// guard; with the Neural Engine on, the ANE takes pre, out, crossout and ffn on units of the image's first rows
/// (`Block.Share`: a control's rows, or found in flight), f16 under the guard beside a GPU in either.
package final class AnimaEvaluation {
    package struct Geometry: Equatable, Sendable {
        /// The latent's sides, the image's tokens and its rows padded (the self-attention's keys), the context's palier.
        package let height, width, tokens, keys, context: Int

        /// The keys' palier: every call over the image's rows, rounded up to 64 (`Block`), stays within them.
        static let palier = 256

        package init(height: Int, width: Int, context rows: Int) {
            (self.height, self.width) = (height, width)
            tokens = (height / AnimaBlock.patch) * (width / AnimaBlock.patch)
            keys = (tokens + Self.palier - 1) / Self.palier * Self.palier
            context = max(512, (rows + 255) / 256 * 256)
        }
    }

    static let d = AnimaBlock.d, heads = AnimaBlock.heads, hd = AnimaBlock.hd
    /// **The DiT's file**, read under the prefix it keeps the DiT's names under (`model.diffusion_model.` in the published
    /// file, `net.` in Cosmos-Predict2's own, none in some fine-tunes), found where it puts `t_embedding_norm.weight`, a
    /// tensor of the DiT alone (`MapWeights.dit`). The conditioner, in the same file, is read under it too.
    package static func file(_ path: String) throws -> SafeTensors { try MapWeights.dit(path, marker: "t_embedding_norm.weight") }
    static func block(_ i: Int) -> String { "blocks.\(i)" }
    /// The DiT's blocks, as many as its file holds (`MapWeights.depth`: 28 in the published model, more in a deeper fine-tune).
    static func blocks(_ file: SafeTensors) -> [String] { (0..<MapWeights.depth(file, stack: "blocks", tensor: "self_attn.q_proj.weight")).map(block) }

    let g: Geometry
    let arithmetic: Arithmetic
    let block: Block
    /// Its blocks, in order (`blocks(_:)`).
    let blocks: [String]
    /// Each block's form (`form`: its products on codes).
    let forms: [String]
    /// Block 0's branches written by its steps out, crossout and ffn in a tapped run (the oracle's boundaries; a check's alone).
    let taps: Bool
    /// What `evaluate` kept of its boundaries, by the oracle's names.
    package var tapped: [String: [Float]] = [:]

    // MARK: - Opening

    private init(_ block: Block, _ g: Geometry, _ arithmetic: Arithmetic, quantized: [Set<String>], taps: Bool) {
        (self.block, self.g, self.arithmetic, self.taps) = (block, g, arithmetic, taps)
        forms = quantized.map(Self.form)
        blocks = quantized.indices.map(Self.block)
    }

    /// **The DiT of the file at `path` under B** (`budget`), in the arithmetic the engine plans for it (`Arithmetic.planned`):
    /// the file's format on the GPU alone, or f16 under the guard with the ANE's share when the Neural Engine is on. Opened
    /// from what `admit` judged (judged here where nothing was).
    package static func open(_ path: String, geometry: Geometry, taps: Bool = false, loras: LoRAStack = .none, budget: Int, pending: Int = 0,
                             admitted: Arithmetic.Admitted? = nil) async throws -> AnimaEvaluation {
        let file = try Self.file(path)
        let quantized = blocks(file).indices.map { Self.quantized($0, in: file) }, ranks = ranks(loras, layers: quantized.count)
        let judged: Arithmetic.Admitted
        if let admitted { judged = admitted } else { judged = try await admit(path, geometry: geometry, taps: taps, loras: loras, budget: budget, pending: pending) }
        let (block, arithmetic) = try await Arithmetic.block(judged, pending: pending)
        let dit = AnimaEvaluation(block, geometry, arithmetic, quantized: quantized, taps: taps)
        for i in dit.blocks.indices {
            try loras.write(loraProducts(block: i), on: .anima, ranks: ranks, element: arithmetic.element, prefix: "\(Self.block(i)).") {
                block.stage.pointer($0)
            }
        }
        return dit
    }

    /// **Whether `open` would hold** (`Arithmetic.admit`): the same declaration judged under `budget`, `pending` on the
    /// floor the process comes back to, nothing allocated nor read; what `open` opens.
    package static func admit(_ path: String, geometry: Geometry, taps: Bool = false, loras: LoRAStack = .none, budget: Int,
                              pending: Int = 0) async throws -> Arithmetic.Admitted {
        let file = try Self.file(path)
        let quantized = blocks(file).indices.map { Self.quantized($0, in: file) }, ranks = ranks(loras, layers: quantized.count)
        return try await Arithmetic.admit(file: file, codes: codesMarker, budget: budget, pending: pending) {
            declaration(geometry, $0, quantized: quantized, taps: taps, ranks: ranks)
        }
    }

    /// **What `open` would specialize** (`Arithmetic.prepare`): the same declaration, nothing allocated.
    package static func prepare(_ path: String, geometry: Geometry, loras: LoRAStack = .none, budget: Int) throws -> [Preparation] {
        let file = try Self.file(path)
        let quantized = blocks(file).indices.map { Self.quantized($0, in: file) }, ranks = ranks(loras, layers: quantized.count)
        return try Arithmetic.prepare(file: file, codes: codesMarker, budget: budget) {
            declaration(geometry, $0, quantized: quantized, taps: false, ranks: ranks)
        }
    }

    /// What the DiT is: its arithmetic and its plan under B.
    package var described: String { "\(arithmetic), " + block.stage.plan.line }

    @discardableResult
    package func close() async -> SiliCore.Stage.Settled { await block.close() }

    // MARK: - The loop

    /// **Once a prompt**: the context `[rows, 1024]` (the conditioner's) at the palier, its padding masked, and each
    /// block's cross keys and values; the self-attention's mask and the RoPE tables of the image.
    package func prompt(_ context: [Float], rows: Int) async throws {
        precondition(context.count == rows * AnimaBlock.textDim && rows <= g.context, "a context of \(rows) rows past \(g.context)")
        await block.write(tensor: "context", values: context + [Float](repeating: 0, count: (g.context - rows) * AnimaBlock.textDim))
        await block.write(tensor: "ctx_mask", values: (0..<g.context).map { $0 < rows ? 0 : -1e4 })
        await block.write(tensor: "mask", values: (0..<g.keys).map { $0 < g.tokens ? 0 : -1e4 })
        let rope = AnimaCosmosDiT(config: .published, latentHeight: g.height, latentWidth: g.width).rope()
        await block.write("cos", values: rope.cos)
        await block.write("sin", values: rope.sin)
        for (i, b) in blocks.enumerated() { try await block.call(AnimaBlock.context(forms[i]), group: b) }
    }

    /// **One evaluation**: the latent `[16, h, w]` at the model's time `t` (`AnimaRender.modelTime`) to the velocity,
    /// diffusers' `model_out`. `taps`: the blocks whose output to keep (`tapped`), with the embedder's and block 0's
    /// branches when the DiT has taps.
    package func evaluate(_ latent: [Float], time t: Float, taps: Set<Int> = []) async throws -> [Float] {
        let (tf, l) = (await block.pointer("t_freq"), await block.pointer("latent"))
        _ = AnimaCosmosDiT.timestepFrequencies(t, config: .published).withUnsafeBytes { memcpy(tf, $0.baseAddress!, $0.count) }
        _ = latent.withUnsafeBytes { memcpy(l, $0.baseAddress!, $0.count) }
        try await block.call("time")
        try await block.call("embed")
        if !taps.isEmpty { tapped["patch_embed_out"] = await stream() }
        for i in blocks.indices {
            try await run(i)
            if taps.contains(i) { tapped["block\(i)_out"] = await stream() }
        }
        try await block.call("final")
        return Array(UnsafeBufferPointer(start: await block.pointer("velocity").assumingMemoryBound(to: Float.self), count: latent.count))
    }

    /// **One block** over the image's rows: its weights (kept, or the ring's next use), its modulation, then its form's
    /// steps; the stream from one buffer to the other.
    func run(_ i: Int) async throws {
        let modulation = AnimaBlock.modulation(forms[i])
        try await block.run(Self.block(i), "image", before: { try await self.block.call(modulation) }, tapped: taps && i == 0)
        if taps && i == 0 {
            for (name, tap) in [("attn1", "block0_attn1_out"), ("attn2", "block0_attn2_out"), ("ff", "block0_ff_out")] {
                tapped[tap] = await block.values(name, rows: 0..<g.tokens)
            }
        }
    }

    /// **Block 0 alone** from the oracle's own input: the stream `x` `[tokens, d]`, `temb` `[3d]`, `embedded` `[d]` (the
    /// prompt given before); its output and branches in `tapped`. The stage's cycle then goes on at block 1.
    package func blockZero(x: [Float], temb: [Float], embedded: [Float]) async throws {
        await block.write(tensor: "temb", values: temb)
        await block.write(tensor: "embedded", values: embedded)
        await block.write("x", values: x + [Float](repeating: 0, count: (g.keys - g.tokens) * Self.d))
        try await run(0)
        tapped["block0_out"] = await stream()
    }

    // MARK: - What a check reads

    /// The stream's true value on the image's rows `[tokens, d]` (`Block.values`).
    func stream() async -> [Float] { await block.values("x", rows: 0..<g.tokens) }

    /// `count` values of tensor `name` of the steps' values (the time's `temb`, `embedded`), widened to f32.
    package func values(tensor name: String, count: Int) async -> [Float] { await block.values(tensor: name, count: count) }
}
