import CoreAI
import Foundation
import Metal
import SiliCore

/// **Krea 2's DiT entire, and its loop**: its block and its edges in Flow steps (`Krea2Block`), declared to the engine as a
/// block (`Block`: its stage under memmax, its calls bound and put ahead, the ANE's share), the loop in Swift.
///
///     once a prompt     the fused text's rows (`Krea2Fusion`), set aside in `saved`, the steps' values
///     an evaluation     timestep · embed · the text put back · blocks ×28 (the file's depth) on the sequence · final
///
/// **The rows**: `[image | text | the text's palier]`, every row a key at batch 1. The reference orders them text first;
/// the attention reads its keys in any order and every other op is a row's, so only the RoPE tables (a row's position)
/// and the boundaries a check reads follow the rows. The keys are the image's rows and a palier of the text's (512, then
/// by 512): no prompt up to it asks for a new shape; the keys past the text are masked (−10⁴). A block is one pass over
/// the sequence (`Block`'s calls).
///
/// **The residual stream** `x` is two buffers in turn (a step reads one and writes the other, `y`), the steps' values: its
/// element and its factors the engine's. The CPU writes and reads them through the engine (`Block.write`, `values`).
///
/// **The block** is one form of Flow steps and its edges (`Krea2Block`), emitted by the engine in the GPU's format it fixed for the
/// render (`Arithmetic.format`): the file's (the Standard's bf16, the Compact's codes under bf16 activations) or f16 under
/// the guard; with the Neural Engine on, the ANE takes units of the image's first rows, f16 under the guard beside a GPU
/// in either.
///
/// **A LoRA** lands on each block's products (`ranks`, the same in every block): its factors held all along, block i's
/// `blocks.<i>.<argument>_down` and `_up` (`Block`: the group's own tensors) in the stream's element, written once the
/// block is open; and on the timestep's and the final layer's products, their factors `<argument>_down` and `_up`, in the
/// same element.
///
/// **A check listening inside block 0** (`taps`): its attention and feed-forward values, written by the steps that tap
/// (`Block.Step.taps`) in a run the GPU alone makes (`Block.run`'s `tapped`).
final class Krea2Session {
    struct Geometry: Equatable, Sendable {
        /// The latent's, the image's rows (`h/2 · w/2`), the text's rows and their palier.
        let height, width, image, text, palier: Int
        var keys: Int { image + palier }
        var sequence: Int { image + text }

        init(latentHeight: Int, latentWidth: Int, text: Int) {
            (height, width) = (latentHeight, latentWidth)
            image = (latentHeight / 2) * (latentWidth / 2)
            self.text = text
            palier = Self.palier(text)
        }

        /// The text's palier: 512, then by 512.
        static func palier(_ text: Int) -> Int { max(512, (text + 511) / 512 * 512) }
    }

    static let d = Krea2Block.d, hd = Krea2Block.hd, kvd = Krea2Block.kvHeads * Krea2Block.hd
    /// The blocks' groups, `layers` of them; a block's weights are `<group>.attn.wq.weight`…
    static func blocks(_ layers: Int) -> [String] { (0..<layers).map { "blocks.\($0)" } }
    /// The DiT's depth, its file's (`MapWeights.depth`: 28 in the published model, more in a deeper fine-tune).
    static func layers(_ file: SafeTensors) -> Int { MapWeights.depth(file, stack: "blocks", tensor: "attn.wq.weight") }

    let g: Geometry
    let arithmetic: Arithmetic
    let block: Block
    /// Its blocks, in order (`blocks(_:)`).
    let blocks: [String]
    /// The LoRAs' ranks by product (`ranks(_:)`): none, the functions as they are.
    let ranks: [String: LowRank.Layout]
    var stage: SiliCore.Stage { block.stage }

    // MARK: - What the DiT needs

    /// **The LoRAs' ranks by product** (`LoRAStack.ranks`): a block's, the same in every block, and each edge's own (their
    /// names apart from the blocks'), none where nothing lands; over the DiT's `layers` blocks.
    static func ranks(_ loras: LoRAStack, layers: Int) -> [String: LowRank.Layout] {
        loras.ranks((0..<layers).flatMap(loraProducts) + Self.edgeProducts.flatMap(\.products), on: .krea2)
    }

    /// **The DiT's declaration**: its per-row tensors (the steps' values, whose element and factors the engine tells from
    /// the steps, the text set aside among them; the RoPE tables), its tensors (the steps' values: the timestep's, the
    /// modulation's rows, the mask; the loop's in f32), the edges' weights resident, a group a block in the order the loop
    /// uses them, one form of Flow steps and the edges (`Krea2Block`) in the GPU's format the engine fixed
    /// (`Arithmetic.format`), its pass, its `layers` blocks. `taps`: block 0's attention and feed-forward values too (a check's).
    static func declaration(_ g: Geometry, _ a: Arithmetic, layers: Int, ranks: [String: LowRank.Layout], taps: Bool) -> Block.Declaration {
        let blocks = Self.blocks(layers)
        let (k, n, p, patch) = (g.keys, g.image, g.palier, Krea2Block.patch)
        var d = Block.Declaration("Krea 2's DiT (\(a), \(g.height)×\(g.width), \(g.keys) keys)", rows: k)
        d.emission = a.format.emission
        d.perRow = [.values("x", width: Self.d, next: "y")] + [("qh", Self.d), ("kh", kvd), ("vh", kvd), ("gh", Self.d), ("q", Self.d), ("k", kvd),
                                                              ("v", kvd), ("o", Self.d), ("mid", Self.d)].map { .values($0.0, width: $0.1) }
            + [.values("saved", width: Self.d, rows: p), .init("cos", width: hd / 2, .float32), .init("sin", width: hd / 2, .float32)]
        if taps { d.perRow += Krea2Block.taps.map { .init($0, width: Self.d, .float32) } }
        // The modulation's six rows, a tensor each (the ANE reads them so).
        let values = [("temb", Self.d), ("temb_mod", 6 * Self.d), ("mask", k)] + Krea2Block.gains.map { ($0, Self.d) }
        d.tensors = values.map { SiliCore.Stage.Tensor.values($0.0, count: $0.1) }
            + [SiliCore.Stage.Tensor("patches", bytes: n * patch * 4), SiliCore.Stage.Tensor("t_freq", bytes: Krea2Block.timeDim * 4),
               SiliCore.Stage.Tensor("velocity", bytes: n * patch * 4, .apart)]
        for (i, b) in blocks.enumerated() {
            d.tensors += LoRAStack.tensors(loraProducts(i), ranks: ranks, element: a.element, prefix: b + ".")
        }
        d.tensors += LoRAStack.tensors(Self.edgeProducts.flatMap(\.products), ranks: ranks, element: a.element)
        d.residents = others
        d.groups = blocks.map { Block.Group($0, form: "block", weights: weights($0 + ".")) }
        d.cycle = blocks
        d.tapped = taps
        d.forms = [Block.Form("block", steps: Krea2Block.steps(keys: k, taps: taps))]
        d.passes = [Block.Pass("sequence", rows: 0..<g.sequence, shareable: 0..<n)]
        d.flowEdges = Krea2Block.edges(image: n)
        return d
    }

    /// Block i's products as a LoRA adapts them (`LoRAProduct`).
    static func loraProducts(_ i: Int) -> [LoRAProduct] {
        Krea2Block.products.map { name, module in
            let (inn, out) = switch name {
            case "wk", "wv": (d, kvd)
            case "up", "mgate": (d, Krea2Block.hidden)
            case "down": (Krea2Block.hidden, d)
            default: (d, d)
            }
            return LoRAProduct(name: name, key: "blocks.\(i)." + module, inn: inn, out: out)
        }
    }

    // MARK: - Opening

    /// A product of the DiT alone, by which its file is found under a checkpoint's prefix (`MapWeights.dit`) and its
    /// element says the Compact (`Arithmetic.codes`).
    static let marker = "blocks.0.attn.wq.weight"

    /// **The DiT of `file` at `geometry` under `budget`**, in the GPU's format the engine fixes for the map, the ANE's share
    /// under the Neural Engine switch (`Arithmetic.block`), opened from what `admit` judged (judged here where nothing was),
    /// the LoRAs' factors and the tables written.
    static func open(file: SafeTensors, geometry: Geometry, loras: LoRAStack = .none, taps: Bool = false,
                     budget: Int, pending: Int = 0, admitted: Arithmetic.Admitted? = nil) async throws -> Krea2Session {
        let layers = Self.layers(file), ranks = Self.ranks(loras, layers: layers)
        let judged: Arithmetic.Admitted
        if let admitted { judged = admitted } else { judged = try await admit(file: file, geometry: geometry, loras: loras, taps: taps, budget: budget, pending: pending) }
        let (block, arithmetic) = try await Arithmetic.block(judged, pending: pending)
        let session = Krea2Session(block, geometry: geometry, arithmetic: arithmetic, layers: layers, ranks: ranks)
        try session.writeLowRank(loras)
        await session.writeTables()
        return session
    }

    /// **Whether `open` would hold** (`Arithmetic.admit`): the same declaration judged under `budget`, `pending` on the
    /// floor the process comes back to, nothing allocated nor read; what `open` opens.
    static func admit(file: SafeTensors, geometry: Geometry, loras: LoRAStack = .none, taps: Bool = false, budget: Int,
                      pending: Int = 0) async throws -> Arithmetic.Admitted {
        let layers = Self.layers(file), ranks = Self.ranks(loras, layers: layers)
        return try await Arithmetic.admit(file: file, codes: marker, budget: budget, pending: pending) { declaration(geometry, $0, layers: layers, ranks: ranks, taps: taps) }
    }

    /// **What `open` would specialize** (`Arithmetic.prepare`): the same declaration, nothing allocated.
    static func prepare(file: SafeTensors, geometry: Geometry, loras: LoRAStack = .none, budget: Int) throws -> [Preparation] {
        let layers = Self.layers(file), ranks = Self.ranks(loras, layers: layers)
        return try Arithmetic.prepare(file: file, codes: marker, budget: budget) { declaration(geometry, $0, layers: layers, ranks: ranks, taps: false) }
    }

    private init(_ block: Block, geometry: Geometry, arithmetic: Arithmetic, layers: Int, ranks: [String: LowRank.Layout]) {
        (self.block, g, self.arithmetic, self.ranks) = (block, geometry, arithmetic, ranks)
        blocks = Self.blocks(layers)
    }

    /// **The LoRAs' factors written** into every block's tensors and the edges' (`LoRAStack.write`), at the ranks the
    /// block was opened with.
    func writeLowRank(_ loras: LoRAStack) throws {
        for (i, b) in blocks.enumerated() {
            try loras.write(Self.loraProducts(i), on: .krea2, ranks: ranks, element: arithmetic.element, prefix: b + ".", into: stage.pointer)
        }
        try loras.write(Self.edgeProducts.flatMap(\.products), on: .krea2, ranks: ranks, element: arithmetic.element, into: stage.pointer)
    }

    /// Everything let go, and the footprint waited for (`Stage.close`).
    @discardableResult
    func close() async -> SiliCore.Stage.Settled { await block.close() }

    // MARK: - The tables

    /// The RoPE tables in the rows' order, `[keys, 64]` each, a pair's angle a column (the pairs adjacent,
    /// `Aicode.Flow.Rotary.pairs`); the image's rows at (0, row, column), the text's at (0, 0, 0) (`Krea2RotaryPosEmbed`'s
    /// positions and angles, f64 rounded to f32); the mask, the keys past the sequence at −10⁴.
    private func writeTables() async {
        let c = await block.rows("cos").assumingMemoryBound(to: Float.self), s = await block.rows("sin").assumingMemoryBound(to: Float.self)
        let (axes, theta) = (Krea2DiT.Config.published.axes, Krea2DiT.Config.published.theta)
        let freqs = axes.map { n in (0..<(n / 2)).map { 1 / Foundation.pow(theta, Double(2 * $0) / Double(n)) } }
        let w = g.width / 2, pairs = Self.hd / 2
        for r in 0..<g.keys {
            let position = r < g.image ? [0, r / w, r % w] : [0, 0, 0]
            var j = 0
            for (axis, p) in position.enumerated() {
                for f in freqs[axis] {
                    (c[r * pairs + j], s[r * pairs + j]) = cosSin(Double(p) * f)
                    j += 1
                }
            }
        }
        await block.write(tensor: "mask", values: (0..<g.keys).map { $0 < g.sequence ? 0 : -1e4 })
    }

    // MARK: - The text, once a prompt

    /// The fused text's rows `[T, d]` (bf16 values, `Krea2Fusion`) set aside, as the stream holds them (`Block.write`).
    func setText(_ text: [Float]) async {
        precondition(text.count == g.text * Self.d, "krea2: \(text.count) values of text for \(g.text) rows")
        await block.write("saved", values: text)
    }

    // MARK: - One evaluation

    /// Each boundary's values at `g` that the DiT writes (the fused text is the fusion's, `Krea2Fusion.Text`).
    static func tapCounts(_ g: Geometry) -> [Krea2Transformer.Tap: Int] {
        var counts: [Krea2Transformer.Tap: Int] = [.temb: d, .tembMod: 6 * d, .imgIn: g.image * d]
        for tap in [Krea2Transformer.Tap.block0, .block1, .block13, .block27, .block0Attention, .block0Feed] { counts[tap] = g.sequence * d }
        return counts
    }

    /// **One evaluation**: the latent `[16, h, w]` at the told time (`Krea2Transformer.modelTime`) to the velocity, the
    /// reference's `model_out`, into `velocity` (`latent.count` values). `taps`: the boundaries a check reads too (the
    /// session opened with `taps`).
    func evaluate(_ latent: [Float], time: Float, into velocity: inout [Float],
                  taps: Krea2Render.Denoiser.Taps? = nil) async throws {
        let (n, c) = (g.image, 16)
        precondition(latent.count == c * g.height * g.width && velocity.count == latent.count)
        let tf = Krea2Transformer.timestepFrequencies(time, config: .published), p = await block.pointer("t_freq").assumingMemoryBound(to: Float.self)
        for i in 0..<tf.count { p[i] = tf[i] }
        try await block.call("timestep")
        // "c (h p1) (w p2) → (h w) (c p1 p2)": `_pack_latents`, the channel slowest.
        let (h2, w2) = (g.height / 2, g.width / 2), patches = await block.pointer("patches").assumingMemoryBound(to: Float.self)
        for i in 0..<h2 { for j in 0..<w2 { for ch in 0..<c { for p1 in 0..<2 { for p2 in 0..<2 {
            patches[(i * w2 + j) * 64 + ch * 4 + p1 * 2 + p2] = latent[(ch * g.height + 2 * i + p1) * g.width + 2 * j + p2]
        } } } } }
        try await block.call("embed")
        if let taps {
            await block.values(tensor: "temb", into: taps[.temb]!)
            await block.values(tensor: "temb_mod", into: taps[.tembMod]!)
            await block.values("x", rows: 0..<n, into: taps[.imgIn]!)
        }
        await block.copy("saved", rows: 0..<g.palier, to: "x", at: n)
        for (i, b) in blocks.enumerated() {
            let listening = taps != nil && i == 0
            try await block.run(b, "sequence", before: { try await self.block.call("modulation") }, tapped: listening)
            guard let taps else { continue }
            if let tap = [0: Krea2Transformer.Tap.block0, 1: .block1, 13: .block13, 27: .block27][i] { await referenceOrder("x", into: taps[tap]!) }
            if listening {
                await referenceOrder("attention", into: taps[.block0Attention]!)
                await referenceOrder("feed", into: taps[.block0Feed]!)
            }
        }
        try await block.call("final")
        // `_unpack_latents`: the image rows `[h·w, c·4]` back to `[c, h·2, w·2]`.
        let y = await block.pointer("velocity").assumingMemoryBound(to: Float.self)
        velocity.withUnsafeMutableBufferPointer { v in
            for i in 0..<h2 { for j in 0..<w2 { for ch in 0..<c { for p1 in 0..<2 { for p2 in 0..<2 {
                v[(ch * g.height + 2 * i + p1) * g.width + 2 * j + p2] = y[(i * w2 + j) * 64 + ch * 4 + p1 * 2 + p2]
            } } } } }
        }
    }

    // MARK: - Reading back

    /// Per-row tensor `name`'s `[image | text]` rows as the reference orders them, `[text | image]`.
    private func referenceOrder(_ name: String, into out: UnsafeMutableBufferPointer<Float>) async {
        let split = (g.sequence - g.image) * Self.d
        await block.values(name, rows: g.image..<g.sequence, into: UnsafeMutableBufferPointer(rebasing: out[..<split]))
        await block.values(name, rows: 0..<g.image, into: UnsafeMutableBufferPointer(rebasing: out[split...]))
    }
}
