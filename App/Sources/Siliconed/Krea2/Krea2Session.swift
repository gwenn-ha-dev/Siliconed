import CoreAI
import Foundation
import Metal
import SiliCore

/// **Krea 2's DiT entire, and its loop**: its edges' functions at fixed shapes (`Krea2Functions`), its block in Flow steps
/// (`Krea2Block`), declared to the engine as a block (`Block`: its stage under B, its calls bound and put ahead, the ANE's
/// share), the loop in Swift.
///
///     once a prompt     the fused text's rows (`Krea2Fusion`), kept aside in the stream's form
///     an evaluation     timestep · embed · the text put back · blocks ×28 on the sequence · final
///
/// **The rows**: `[image | text | the text's palier]`, every row a key at batch 1. The reference orders them text first;
/// the attention reads its keys in any order and every other op is a row's, so only the RoPE tables (a row's position)
/// and the boundaries a check reads follow the rows. The keys are the image's rows and a palier of the text's (512, then
/// by 512): no prompt up to it asks for a new shape; the keys past the text are masked (−10⁴). A block is one pass over
/// the sequence (`Block`'s calls).
///
/// **The residual stream** `x` is two buffers in turn (a step reads one and writes the other, `y`): in the file's format
/// bf16, or under the guard f16 beside a power of two a row (the engine's `x_factor`, which the edges read and write).
///
/// **The block** is one form of Flow steps (`Krea2Block`), emitted by the engine in the GPU's format it fixed for the
/// render (`Arithmetic.format`): the file's (the Standard's bf16, the Compact's codes under bf16 activations) or f16 under
/// the guard; with the Neural Engine on, the ANE takes units of the image's first rows, f16 under the guard beside a GPU
/// in either.
///
/// **A LoRA** lands on each block's products (`ranks`, the same in every block): its factors held all along, block i's
/// `blocks.<i>.<argument>_down` and `_up` (`Block`: the group's own tensors) in the stream's element, written once the
/// block is open; and on the timestep's and the final layer's products, their factors `<argument>_down` and `_up`, bf16
/// in both formats.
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

    static let d = Krea2Functions.d, hd = Krea2Functions.hd, kvd = Krea2Functions.kvHeads * Krea2Functions.hd, layers = 28
    /// The blocks' groups; a block's weights are `<group>.attn.wq.weight`…
    static let blocks = (0..<layers).map { "blocks.\($0)" }

    let g: Geometry
    let arithmetic: Arithmetic
    let block: Block
    /// The LoRAs' ranks by product (`ranks(_:)`): none, the functions as they are.
    let ranks: [String: Int]
    /// Under the guard of f16: the stream beside its row factors.
    var guarded: Bool { arithmetic.shared }
    var stage: SiliCore.Stage { block.stage }

    // MARK: - What the DiT needs

    /// **The LoRAs' ranks by product** (`LoRAStack.ranks`): a block's, the same in every block, and each edge's own (their
    /// names apart from the blocks'), none where nothing lands.
    static func ranks(_ loras: LoRAStack) -> [String: Int] {
        loras.ranks(blocks.indices.flatMap(loraProducts) + Krea2Functions.edgeProducts.flatMap(\.products), on: .krea2)
    }

    /// An edge's function, the edge taking its own ranks of the stack's (`ranks(_:)`): the timestep's bf16 in both formats;
    /// the others meet the stream or the steps, under the guard as they read them (`Krea2Functions.module`'s `guarded`).
    static func module(_ f: String, _ g: Geometry, _ a: Arithmetic, ranks: [String: Int] = [:]) -> Aicode.Module {
        Krea2Functions.module(f, rows: g.image, keys: g.keys, ranks: Krea2Functions.edgeRanks(f, ranks), guarded: a.shared && f != "timestep")
    }

    /// **The DiT's declaration**: its per-row tensors (the steps' values, whose element and factors the engine tells from
    /// the steps — the stream's `x_factor` the edges read and write under the guard —; the RoPE tables), its other tensors,
    /// the edges' weights read once, a group a block in the order the loop uses them, one form of Flow steps
    /// (`Krea2Block`) in the GPU's format the engine fixed (`Arithmetic.format`), its pass. `taps`: block 0's attention and
    /// feed-forward values too (a check's).
    static func declaration(_ g: Geometry, _ a: Arithmetic, ranks: [String: Int], taps: Bool) -> Block.Declaration {
        let (k, n, p, patch) = (g.keys, g.image, g.palier, Krea2Functions.patch)
        var d = Block.Declaration("Krea 2's DiT (\(a), \(g.height)×\(g.width), \(g.keys) keys)", rows: k)
        d.emission = a.format.emission
        d.perRow = [.values("x", width: Self.d, next: "y")] + [("qh", Self.d), ("kh", kvd), ("vh", kvd), ("gh", Self.d), ("q", Self.d), ("k", kvd),
                                                              ("v", kvd), ("o", Self.d), ("mid", Self.d)].map { .values($0.0, width: $0.1) }
            + [.init("cos", width: hd / 2, .float32), .init("sin", width: hd / 2, .float32)]
        if taps { d.perRow += Krea2Block.taps.map { .init($0, width: Self.d, .float32) } }
        let t: [(String, Int)] = [("patches", n * patch * 4), ("t_freq", Krea2Functions.timeDim * 4), ("temb", Self.d * 2), ("temb_mod", 6 * Self.d * 2),
                                  ("mask", k * 2), ("saved", p * Self.d * 2), ("saved-factors", p * 2)]
        // The modulation's six rows, a tensor each (the ANE reads them so).
        d.tensors = (t + Krea2Block.gains.map { ($0, Self.d * 2) }).map { SiliCore.Stage.Tensor($0.0, bytes: $0.1) }
            + [SiliCore.Stage.Tensor("velocity", bytes: n * patch * 4, .apart)]
        for (i, b) in blocks.enumerated() {
            d.tensors += LoRAStack.tensors(loraProducts(i), ranks: ranks, element: a.element, prefix: b + ".")
        }
        d.tensors += LoRAStack.tensors(Krea2Functions.edgeProducts.flatMap(\.products), ranks: ranks, element: .bfloat16)
        d.residents = Krea2Functions.others
        d.groups = blocks.map { Block.Group($0, form: "block", weights: Krea2Functions.block($0 + ".")) }
        d.cycle = blocks
        d.tapped = taps
        d.forms = [Block.Form("block", steps: Krea2Block.steps(keys: k, taps: taps))]
        d.passes = [Block.Pass("sequence", rows: 0..<g.sequence, shareable: 0..<n)]
        for f in ["timestep", "embed", "modulation", "final"] {
            d.edges[f] = { _ in module(f, g, a, ranks: ranks) }
        }
        return d
    }

    /// Block i's products as a LoRA adapts them (`LoRAProduct`).
    static func loraProducts(_ i: Int) -> [LoRAProduct] {
        Krea2Functions.products.map { name, module in
            let (inn, out) = switch name {
            case "wk", "wv": (d, kvd)
            case "up", "mgate": (d, Krea2Functions.hidden)
            case "down": (Krea2Functions.hidden, d)
            default: (d, d)
            }
            return LoRAProduct(name: name, key: blocks[i] + "." + module, inn: inn, out: out)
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
        let ranks = Self.ranks(loras)
        let (block, arithmetic) = try await Arithmetic.block(admitted ?? admit(file: file, geometry: geometry, loras: loras, taps: taps, budget: budget, pending: pending),
                                                             pending: pending)
        let session = Krea2Session(block, geometry: geometry, arithmetic: arithmetic, ranks: ranks)
        try session.writeLowRank(loras)
        await session.writeTables()
        return session
    }

    /// **Whether `open` would hold** (`Arithmetic.admit`): the same declaration judged under `budget`, `pending` on the
    /// floor the process comes back to, nothing allocated nor read; what `open` opens.
    static func admit(file: SafeTensors, geometry: Geometry, loras: LoRAStack = .none, taps: Bool = false, budget: Int,
                      pending: Int = 0) throws -> Arithmetic.Admitted {
        let ranks = Self.ranks(loras)
        return try Arithmetic.admit(file: file, codes: marker, flow: true, budget: budget, pending: pending) { declaration(geometry, $0, ranks: ranks, taps: taps) }
    }

    /// **What `open` would specialize** (`Arithmetic.prepare`): the same declaration, nothing allocated.
    static func prepare(file: SafeTensors, geometry: Geometry, loras: LoRAStack = .none, budget: Int) throws -> [Preparation] {
        let ranks = Self.ranks(loras)
        return try Arithmetic.prepare(file: file, codes: marker, flow: true, budget: budget) { declaration(geometry, $0, ranks: ranks, taps: false) }
    }

    private init(_ block: Block, geometry: Geometry, arithmetic: Arithmetic, ranks: [String: Int]) {
        (self.block, g, self.arithmetic, self.ranks) = (block, geometry, arithmetic, ranks)
    }

    /// **The LoRAs' factors written** into every block's tensors and the edges' (`LoRAStack.write`), at the ranks the
    /// block was opened with.
    func writeLowRank(_ loras: LoRAStack) throws {
        for (i, b) in Self.blocks.enumerated() {
            try loras.write(Self.loraProducts(i), on: .krea2, ranks: ranks, element: arithmetic.element, prefix: b + ".", into: stage.pointer)
        }
        try loras.write(Krea2Functions.edgeProducts.flatMap(\.products), on: .krea2, ranks: ranks, element: .bfloat16, into: stage.pointer)
    }

    /// Everything let go, and the footprint waited for (`Stage.close`).
    @discardableResult
    func close() async -> SiliCore.Stage.Settled { await block.close() }

    // MARK: - The tables

    /// The RoPE tables in the rows' order, `[keys, 64]` each, a pair's angle a column (the pairs adjacent,
    /// `Aicode.Flow.Rotary.pairs`); the image's rows at (0, row, column), the text's at (0, 0, 0) (`Krea2RotaryPosEmbed`'s
    /// positions and angles, f64 rounded to f32); the mask.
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
        let m = await block.pointer("mask").assumingMemoryBound(to: UInt16.self)
        let masked = guarded ? Float16(-1e4).bitPattern : BFloat16Bits.rounded(-1e4)
        for j in 0..<g.keys { m[j] = j < g.sequence ? 0 : masked }
    }

    // MARK: - The text, once a prompt

    /// The fused text's rows `[T, d]` (bf16 values, `Krea2Fusion`) kept aside in the stream's form: bf16, or under the guard
    /// f16 beside a row's factor, its largest in (2¹³, 2¹⁴] (`ranged16`'s rule on the CPU; a bf16 under a power of two is
    /// exact in f16), the factor f16 within [2⁻¹³, 2¹⁵].
    func setText(_ text: [Float]) async {
        precondition(text.count == g.text * Self.d, "krea2: \(text.count) values of text for \(g.text) rows")
        let d = Self.d
        let saved = await block.pointer("saved")
        guard guarded else {
            let x = saved.assumingMemoryBound(to: UInt16.self)
            for i in 0..<text.count { x[i] = BFloat16Bits.rounded(text[i]) }
            return
        }
        let x = saved.assumingMemoryBound(to: Float16.self), factors = await block.pointer("saved-factors").assumingMemoryBound(to: Float16.self)
        for r in 0..<g.text {
            // The guard's rule (`ranged16`): p in (2^m, 2^(m+1)] to (2¹³, 2¹⁴], e = m + 1 − 14.
            let (unit, factor) = RowExponent.split(text[(r * d)..<((r + 1) * d)], .ranged16)
            factors[r] = Float16(factor)
            for (c, v) in unit.enumerated() { x[r * d + c] = Float16(v) }
        }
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
        let (n, d, c) = (g.image, Self.d, 16)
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
            await bfloats("temb", into: taps[.temb]!)
            await bfloats("temb_mod", into: taps[.tembMod]!)
            await block.values("x", rows: 0..<n, into: taps[.imgIn]!)
        }
        memcpy(await block.rows("x", from: n), await block.pointer("saved"), g.palier * d * 2)
        if guarded { memcpy(await block.rows("x_factor", from: n), await block.pointer("saved-factors"), g.palier * 2) }
        for (i, b) in Self.blocks.enumerated() {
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

    private func bfloats(_ name: String, into out: UnsafeMutableBufferPointer<Float>) async {
        let p = await block.pointer(name).assumingMemoryBound(to: UInt16.self)
        for i in 0..<out.count { out[i] = Float(bitPattern: UInt32(p[i]) << 16) }
    }

    /// Per-row tensor `name`'s `[image | text]` rows as the reference orders them, `[text | image]`.
    private func referenceOrder(_ name: String, into out: UnsafeMutableBufferPointer<Float>) async {
        let split = (g.sequence - g.image) * Self.d
        await block.values(name, rows: g.image..<g.sequence, into: UnsafeMutableBufferPointer(rebasing: out[..<split]))
        await block.values(name, rows: 0..<g.image, into: UnsafeMutableBufferPointer(rebasing: out[split...]))
    }
}
