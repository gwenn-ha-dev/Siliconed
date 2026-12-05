import CoreAI
import Foundation
import Metal
import SiliCore

/// **Z-Image's DiT entire, and its loop**: its block and its edges in Flow steps (`ZImageBlock`), declared to the engine
/// as a block (`Block`: its stage under memmax, its calls bound and put ahead, the ANE's share), the loop in Swift.
///
///     once a prompt     embed-caption · context_refiner ×2 (the block unmodulated: scales and gates 1), set aside
///     an evaluation     timestep · embed-image · noise_refiner ×2 on the image's rows · the caption put back ·
///                       layers ×30 on the sequence · final
///
/// **The rows**: `[image | its padding to 32 | caption | its padding to 32]`, every row a key at batch 1, the pad tokens
/// included; then up to the keys' palier, rows computed and masked (−10⁴). The palier is the image's rows + a caption's
/// palier (`captions`), so that no prompt up to it asks for a new shape. Each pass covers its rows (`Block`'s calls):
/// the noise refiner the image's, the context refiner the caption's, the layers the sequence's.
///
/// **The residual stream** `x` is two buffers in turn (a step reads one and writes the other, `y`), the steps' values: its
/// element and its factors the engine's. The CPU writes and reads them through the engine (`Block.write`, `values`).
///
/// **The block** is one form of Flow steps and its edges (`ZImageBlock`), emitted by the engine in the GPU's format it
/// fixed for the render (`Arithmetic.format`): the file's (the Standard's bf16, the Compact's codes under bf16
/// activations) or f16 under the guard; with the Neural Engine on, the ANE takes units of the image's first rows in the
/// noise refiner's and the layers' passes (`Block.Share`: a control's rows, or found in flight), f16 under the guard
/// beside a GPU in either.
///
/// Measured 17/11 on the M1 Pro (Z Compact at 1024², a caption of 48 tokens, tiles 1024 + 64, every weight kept): an
/// evaluation 17.21 s on the GPU alone (0.92 × the engine before); P = floor + arena + the functions' shares 1.04 × the
/// peak. Under B = 4, 11 blocks kept and 21 through a ring of 2, 1.003 × the time at B = 10, the velocities the same to
/// the bit.
final class ZImageTransformer {
    struct Geometry: Equatable, Sendable {
        /// The latent's, the image's rows (`h/2 · w/2`) and padded to 32, the caption's length and padded, the keys'.
        let height, width, tokens, image, capLength, capPadded, keys: Int
        /// The caption's palier: its rows in the arena, embed-caption's shape.
        var caption: Int { keys - image }
        var sequence: Int { image + capPadded }
        var dit: ZImageDiT { ZImageDiT(config: .published, latentHeight: height, latentWidth: width, capLength: capLength) }

        /// The keys: the image's rows and the first caption palier the caption fits (`captions`).
        init(latentHeight: Int, latentWidth: Int, capLength: Int) throws {
            let dit = ZImageDiT(config: .published, latentHeight: latentHeight, latentWidth: latentWidth, capLength: capLength)
            (height, width, tokens, image, self.capLength, capPadded) = (latentHeight, latentWidth, dit.imageTokens, dit.imagePadded, capLength, dit.capPadded)
            guard let palier = captions.first(where: { $0 >= dit.capPadded }) else { throw EngineError.promptTooLong(tokens: capLength, max: captions.last! - 32) }
            self.keys = image + palier
        }
    }

    /// **The caption's paliers**: 512 rows, and 1088 for the longest prompt a render admits (1024 tokens and the
    /// template's 8, padded to 1056): a multiple of 64, so that a call over the sequence, rounded up to 64, never passes
    /// the keys.
    static let captions = [512, 1088]

    static var d: Int { ZImageBlock.d }
    /// The family's widths (the published model's); an instance's depth is its file's (`c`).
    static var c: ZImageDiT.Config { .published }
    /// The published configuration at the file's depth (`ZImageDiT.layers`).
    let c: ZImageDiT.Config
    /// An evaluation's blocks in the order the loop runs them (`cycle(_:)`).
    let cycle: [String]

    let g: Geometry
    let arithmetic: Arithmetic
    let block: Block
    /// The ranks of the LoRAs' low-rank paths, by product (`ZImageDiT.loraRanks`); none without a LoRA.
    let ranks: [String: LowRank.Layout]
    var stage: SiliCore.Stage { block.stage }
    private var prompted = false

    /// An evaluation's blocks in the order the loop runs them, `layers` main blocks; the context refiner's run once a prompt, before.
    static func cycle(_ layers: Int) -> [String] { (0..<c.refiners).map { "noise_refiner.\($0)" } + (0..<layers).map { "layers.\($0)" } }
    static let captionBlocks = (0..<c.refiners).map { "context_refiner.\($0)" }

    // MARK: - The weights

    /// **A block's weights**, its steps' and its modulation's, by their file's keys, whose recipes the steps and the edge
    /// tell the engine by their use (`Recipe.used`).
    static func weights(_ block: String) -> [Weights.Entry] {
        let p = block + "."
        return ZImageDiT.products(block).map { ($0.name, p + $0.key + ".weight", Recipe.used) } + ZImageDiT.vectors(block).map { ($0.name, p + $0.key, Recipe.used) }
    }

    /// The DiT's other weights at `g`, resident: the edges' products and biases, the pad tokens, the caption's norm, by
    /// their file's keys, whose recipes the edges tell (`Recipe.used`). The image's pad token where the image has padding
    /// rows (none at 1024², 64 × 64 tokens): a weight no edge reads is refused.
    static func others(_ g: Geometry) -> [Weights.Entry] {
        ZImageDiT.edges().flatMap { [($0.name, $0.key + ".weight", Recipe.used), ($0.bias, $0.key + ".bias", .used)] }
            + [("cap_pad_token", "cap_pad_token", .used), ("cap_norm", "cap_embedder.0.weight", .used)]
            + (g.image > g.tokens ? [("x_pad_token", "x_pad_token", .used)] : [])
    }

    // MARK: - The low-rank paths

    /// **The factors' tensors**, in the stream's element: the edges', each of `blocks`' under its prefix (`<block>.`, the
    /// block's own: `Block`).
    static func lowRankTensors(_ ranks: [String: LowRank.Layout], _ a: Arithmetic, blocks: [String]) -> [SiliCore.Stage.Tensor] {
        guard !ranks.isEmpty else { return [] }
        return LoRAStack.tensors(ZImageDiT.loraProducts(nil), ranks: ranks, element: a.element)
            + blocks.flatMap { LoRAStack.tensors(ZImageDiT.loraProducts($0), ranks: ranks, element: a.element, prefix: "\($0).") }
    }

    /// **The stack's factors written into the stage's tensors** (`lowRankTensors`), before the first call.
    func writeLowRank(_ loras: LoRAStack) throws {
        guard !ranks.isEmpty else { return }
        try loras.write(ZImageDiT.loraProducts(nil), on: .zImage, ranks: ranks, element: arithmetic.element) { stage.pointer($0) }
        for block in ZImageDiT.blocks(c) {
            try loras.write(ZImageDiT.loraProducts(block), on: .zImage, ranks: ranks, element: arithmetic.element, prefix: "\(block).") { stage.pointer($0) }
        }
    }

    // MARK: - What the DiT needs

    /// **What a check opens of the DiT** (`declaration`'s `part`): the whole, a render's; or layer 0 alone over the
    /// sequence's pass, its modulation the one edge — in the render's form (`layer`), or that form whose steps also write
    /// the block's inner boundaries in a tapped run (`tapped`: `ZImageLayerZero.tap`, a run the GPU's alone). What
    /// `check z-image block` and `block-lora` judge is then the render's layer: its tensors, bindings, forms, rows, keys.
    enum Part { case whole, layer, tapped }

    /// **The DiT's declaration**: its per-row tensors (the steps' values, whose element and factors the engine tells from
    /// the steps, the caption set aside among them; the RoPE tables), its tensors (the steps' values: the timestep's, the
    /// modulation's rows and the context refiner's `one`, the masks; the loop's in f32), the edges' weights resident, a
    /// group a block, the order the loop uses them in (the context refiner's once a prompt, then the cycle at every
    /// evaluation), one form of Flow steps and the edges (`ZImageBlock`), its passes; its steps in the GPU's format the
    /// engine fixed (`Arithmetic.format`). `part`: a check's layer 0 alone (`Part`), what the whole declares less what
    /// layer 0's pass does not read. `layers`: the file's main blocks (`ZImageDiT.layers`).
    static func declaration(_ g: Geometry, _ arithmetic: Arithmetic, layers: Int, ranks: [String: LowRank.Layout] = [:], part: Part = .whole) -> Block.Declaration {
        let (d, cap) = (Self.d, g.caption), latent = c.channels * g.height * g.width * 4
        let whole = part == .whole, blocks = whole ? ZImageDiT.blocks(c.layered(layers)) : ["layers.0"]
        var n = Block.Declaration("Z-Image's DiT (\(arithmetic), \(g.height)×\(g.width), \(g.keys) keys)" + (whole ? "" : ", layer 0 \(part)"), rows: g.keys)
        n.emission = arithmetic.format.emission
        n.perRow = [.values("x", width: d, next: "y"), .values("qkvh", width: 3 * d)] + ["q", "k", "v", "o", "mid"].map { .values($0, width: d) }
            + [.values("saved", width: d, rows: cap), .init("cos", width: ZImageBlock.hd / 2, .float32), .init("sin", width: ZImageBlock.hd / 2, .float32)]
        // The modulation's four rows, a tensor each (the ANE reads them so), and the context refiner's in their place.
        let values = [("adaln", c.adalnDim), ("final_scale", d), ("mask-image", g.keys), ("mask-caption", g.keys), ("mask-sequence", g.keys), ("one", d)]
            + ZImageBlock.gains.map { ($0, d) }
        n.tensors = values.map { SiliCore.Stage.Tensor.values($0.0, count: $0.1) }
            + [("latent", latent), ("t_freq", c.adalnDim * 4), ("caps", cap * c.capDim * 4), ("real", cap * 4)].map { SiliCore.Stage.Tensor($0.0, bytes: $0.1) }
            + [SiliCore.Stage.Tensor("velocity", bytes: latent, .apart)] + lowRankTensors(ranks, arithmetic, blocks: blocks)
        // Layer 0's pass reads no edge's weights but its modulation's, which are its group's.
        n.residents = whole ? others(g) : []
        n.groups = blocks.map { Block.Group($0, form: "block", weights: weights($0)) }
        (n.once, n.cycle) = whole ? (captionBlocks, cycle(layers)) : ([], blocks)
        n.forms = [Block.Form("block", steps: ZImageBlock.steps(keys: g.keys, taps: part == .tapped))]
        let ones = Dictionary(uniqueKeysWithValues: ZImageBlock.gains.map { ($0, Block.Bind.tensor("one")) })
        n.passes = [Block.Pass("image", rows: 0..<g.image, shareable: 0..<g.image, bind: ["mask": .tensor("mask-image")]),
                    Block.Pass("caption", rows: g.image..<g.sequence, bind: ones.merging(["mask": .tensor("mask-caption")]) { a, _ in a }),
                    Block.Pass("sequence", rows: 0..<g.sequence, shareable: 0..<g.image, bind: ["mask": .tensor("mask-sequence")])]
        n.flowEdges = ZImageBlock.edges(g, part: part)
        if !whole { n.passes = n.passes.filter { $0.name == "sequence" } }
        if part == .tapped { ZImageLayerZero.tap(&n) }
        return n
    }

    // MARK: - The block

    /// **A render's DiT** of `file` at `geometry` under B, in the map's arithmetic under the Neural Engine switch
    /// (`Arithmetic.block`), opened from what `admit` judged (judged here where nothing was), the LoRAs' factors written
    /// into it.
    static func open(file: SafeTensors, geometry g: Geometry, loras: LoRAStack = .none,
                     budget: Int = MemoryBudget.machineCeiling(), pending: Int = 0, admitted: Arithmetic.Admitted? = nil) async throws -> ZImageTransformer {
        let layers = ZImageDiT.layers(file), ranks = ZImageDiT.loraRanks(loras, c.layered(layers))
        let judged: Arithmetic.Admitted
        if let admitted { judged = admitted } else { judged = try await admit(file: file, geometry: g, loras: loras, budget: budget, pending: pending) }
        let (block, arithmetic) = try await Arithmetic.block(judged, pending: pending)
        let dit = try await ZImageTransformer(block, g, arithmetic, layers: layers, ranks: ranks)
        try dit.writeLowRank(loras)
        return dit
    }

    /// **Whether `open` would hold** (`Arithmetic.admit`): the same declaration judged under `budget`, `pending` on the
    /// floor the process comes back to, nothing allocated nor read; what `open` opens.
    static func admit(file: SafeTensors, geometry g: Geometry, loras: LoRAStack = .none,
                      budget: Int = MemoryBudget.machineCeiling(), pending: Int = 0) async throws -> Arithmetic.Admitted {
        let layers = ZImageDiT.layers(file), ranks = ZImageDiT.loraRanks(loras, c.layered(layers))
        return try await Arithmetic.admit(file: file, codes: ZImageDiT.codesMarker, budget: budget, pending: pending) { declaration(g, $0, layers: layers, ranks: ranks) }
    }

    /// **What `open` would specialize** (`Arithmetic.prepare`): the same declaration, nothing allocated.
    static func prepare(file: SafeTensors, geometry g: Geometry, loras: LoRAStack = .none,
                        budget: Int = MemoryBudget.machineCeiling()) throws -> [Preparation] {
        let layers = ZImageDiT.layers(file), ranks = ZImageDiT.loraRanks(loras, c.layered(layers))
        return try Arithmetic.prepare(file: file, codes: ZImageDiT.codesMarker, budget: budget) { declaration(g, $0, layers: layers, ranks: ranks) }
    }

    private init(_ block: Block, _ g: Geometry, _ arithmetic: Arithmetic, layers: Int, ranks: [String: LowRank.Layout]) async throws {
        (self.block, self.g, self.arithmetic, self.ranks) = (block, g, arithmetic, ranks)
        (c, cycle) = (Self.c.layered(layers), Self.cycle(layers))
        // The context refiner's scales and gates, 1 (its steps read the modulation's rows so).
        await block.write(tensor: "one", values: [Float](repeating: 1, count: Self.d))
    }

    /// Everything let go, and the footprint waited for (`Stage.close`).
    @discardableResult
    func close() async -> SiliCore.Stage.Settled { await block.close() }

    // MARK: - The loop

    /// What a check reads of the loop: the oracle's boundaries, true values in f32, written as they pass into the
    /// check's own buffers (`tapCounts` values each) — made before the stage's plan, so that its floor counts them.
    typealias Taps = [ZImageDiT.Tap: UnsafeMutableBufferPointer<Float>]

    /// Each boundary's values at `g`.
    static func tapCounts(_ g: Geometry) -> [ZImageDiT.Tap: Int] {
        let d = Self.d
        var counts: [ZImageDiT.Tap: Int] = [.tEmbedder: c.adalnDim, .xEmbedder: g.tokens * d, .capEmbedder: g.capLength * d,
                                            .contextRefinerIn: (g.sequence - g.image) * d, .contextRefiner: (g.sequence - g.image) * d,
                                            .noiseRefiner: g.image * d, .unified: g.sequence * d, .finalLayer: g.tokens * 64,
                                            .freqs: g.sequence * ZImageBlock.hd]
        for tap in ZImageDiT.Tap.layers.values { counts[tap] = g.sequence * d }
        return counts
    }

    /// **Once a prompt**: the RoPE tables and masks of its length, its caption embedded and refined, set aside (`saved`).
    /// Under a ring once only: the context refiner's blocks ride it once, first (`Stage`'s order).
    func prompt(_ caps: [Float], taps: Taps? = nil) async throws {
        guard !prompted || stage.plan.depth == 0 else { throw Failure("a second prompt on a DiT whose weights pass through a ring") }
        prompted = true
        let (cap, n, k) = (g.caption, g.capLength, g.keys)
        precondition(caps.count == n * c.capDim, "caps of \(caps.count) values for \(n) tokens")
        let p = await block.pointer("caps").assumingMemoryBound(to: Float.self), real = await block.pointer("real").assumingMemoryBound(to: Float.self)
        for i in 0..<cap * c.capDim { p[i] = i < caps.count ? caps[i] : 0 }
        for i in 0..<cap { real[i] = i < n ? 1 : 0 }
        let rope = g.dit.rope(rows: k)
        await block.write("cos", values: rope.cos)
        await block.write("sin", values: rope.sin)
        for (name, keys) in [("mask-image", 0..<g.image), ("mask-caption", g.image..<g.sequence), ("mask-sequence", 0..<g.sequence)] {
            await block.write(tensor: name, values: (0..<k).map { keys.contains($0) ? 0 : -1e4 })
        }
        try await block.call("embed-caption", from: g.image)
        await stream(g.image..<g.image + n, into: taps?[.capEmbedder])
        await stream(g.image..<g.sequence, into: taps?[.contextRefinerIn])
        for b in Self.captionBlocks { try await block.run(b, "caption") }
        await stream(g.image..<g.sequence, into: taps?[.contextRefiner])
        await block.copy("x", rows: g.image..<g.image + cap, to: "saved", at: 0)
    }

    /// **One evaluation**: the latent `[16, h, w]` at the sampler's `time` (in [0, 1], × 1000 inside) to the velocity,
    /// diffusers' `model_out` (not negated).
    func evaluate(_ latent: [Float], time: Float, taps: Taps? = nil) async throws -> [Float] {
        let t = ZImageDiT.timestepFrequencies(time, config: c), tf = await block.pointer("t_freq").assumingMemoryBound(to: Float.self)
        for i in 0..<t.count { tf[i] = t[i] }
        let latentBytes = await block.pointer("latent")
        _ = latent.withUnsafeBytes { memcpy(latentBytes, $0.baseAddress!, $0.count) }
        try await block.call("timestep")
        if let t = taps?[.tEmbedder] { await block.values(tensor: "adaln", into: t) }
        try await block.call("embed-image")
        await stream(0..<g.tokens, into: taps?[.xEmbedder])
        let modulate: () async throws -> Void = { try await self.block.call("modulation") }
        for b in cycle.prefix(c.refiners) { try await block.run(b, "image", before: modulate) }
        await stream(0..<g.image, into: taps?[.noiseRefiner])
        await block.copy("saved", rows: 0..<g.caption, to: "x", at: g.image)
        await stream(0..<g.sequence, into: taps?[.unified])
        for (i, b) in cycle.dropFirst(c.refiners).enumerated() {
            try await block.run(b, "sequence", before: modulate)
            if let tap = ZImageDiT.Tap.layers[i] { await stream(0..<g.sequence, into: taps?[tap]) }
        }
        try await block.call("final")
        let velocity = Array(UnsafeBufferPointer(start: await block.pointer("velocity").assumingMemoryBound(to: Float.self), count: latent.count))
        if let t = taps?[.finalLayer] { Self.patchified(velocity, g, into: t) }
        if let t = taps?[.freqs] { await freqs(into: t) }
        return velocity
    }

    // MARK: - What a check reads

    /// Rows `range` of the residual stream, true values in f32 into `out` (`Block.values`).
    func stream(_ range: Range<Int>, into out: UnsafeMutableBufferPointer<Float>?) async {
        guard let out else { return }
        precondition(out.count == range.count * Self.d, "\(out.count) values for \(range.count) rows")
        let values = await block.values("x", rows: range)
        for i in values.indices { out[i] = values[i] }
    }

    /// The final layer's rows of the image's tokens `[tokens, 64]` from the velocity: the unpatchify undone.
    static func patchified(_ v: [Float], _ g: Geometry, into out: UnsafeMutableBufferPointer<Float>) {
        let (h, w, wp) = (g.height, g.width, g.width / 2)
        precondition(out.count == g.tokens * 64)
        for r in 0..<g.tokens {
            let (hi, wi) = (r / wp, r % wp)
            for j in 0..<64 { out[r * 64 + j] = v[(j % 16) * h * w + (2 * hi + j / 32) * w + 2 * wi + (j / 16) % 2] }
        }
    }

    /// The RoPE tables as the oracle writes them, `[sequence, 64, 2]`: each pair's cos and sin (the block's, a pair a column).
    func freqs(into out: UnsafeMutableBufferPointer<Float>) async {
        let cs = await block.rows("cos").assumingMemoryBound(to: Float.self), sn = await block.rows("sin").assumingMemoryBound(to: Float.self)
        let pairs = ZImageBlock.hd / 2
        precondition(out.count == g.sequence * 2 * pairs)
        for r in 0..<g.sequence {
            for j in 0..<pairs { out[(r * pairs + j) * 2] = cs[r * pairs + j]; out[(r * pairs + j) * 2 + 1] = sn[r * pairs + j] }
        }
    }
}
