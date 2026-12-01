import CoreAI
import Foundation
import Metal
import SiliCore

/// **MiniMax-H3-Image's DiT entire, and its loop**: its functions at fixed shapes (`MiniMaxH3Block`), declared to the
/// engine as a block (`Block`: its stage under B, its calls bound and put ahead, the ANE's share), the loop in Swift.
///
///     once a prompt     the refined text's rows (`MiniMaxH3Refiner`), kept aside in the stream's form
///     an evaluation     embed · the text put back · (modulation · block) ×50 on the sequence · final with the step's head
///
/// **The Compact alone** (`H3ImagePublished`): the shared forms whatever the switch, on the GPU alone or beside the ANE.
///
/// **The rows**: `[references | image | text | the text's palier]`, every row a key at batch 1. The reference orders them
/// text first (`build_image_packed_sequence`: `[text | references | image]`); the attention reads its keys in any order
/// and every other op is a row's, so only the RoPE tables (a row's position), the tags (a row's modality) and the
/// boundaries a check reads follow the rows. The keys past the text are masked (−10⁴).
///
/// **The positions** (diffusers' `build_image_packed_sequence`, in float64): the text's row j at (j, 0, 0); each image one
/// frame on the rotary clock after the text — reference k at T + k, the generated image at T + K, T the text's length —,
/// each on its own grid: h and w each axis's `np.linspace(l, l + r, n, endpoint=False) · 32`, r = the axis's latent length
/// / √(that image's latent area), l = (1 − r) / 2: a square spans [0, 32) whatever its size.
///
/// **An edit's references** (`MiniMaxH3ImageEditPrepareLatentsStep`): their condition latents noised to 0.999 and held
/// there every step (`MiniMaxH3ImageSetTimestepsStep`'s row plan), tagged image as the generated rows are — the table's
/// visual rows read at `curve_condition` (`Streams.condition`) —, never written again; the velocity read on the generated
/// rows alone. A text with pictures tags their vision blocks image too (`MiniMaxH3ImageEditTextEncoderStep`).
///
/// **A step's head** (PDD, ComfyUI's `_pdd_head` on the fused bank `final_layer.video_out` `[6 · 96, 5376]`): step 0's is
/// the bank's first block, step i's the first plus the i-th, in f32 — written on the CPU into the head the final layer
/// reads, before the evaluation's first call.
///
/// **A check listening inside block 0** (`taps`): its attention and feed-forward values, written by the steps that tap
/// (`Block.Step.taps`) in a run the GPU alone makes (`Block.run`'s `tapped`).
final class H3ImageSession {
    struct Geometry: Equatable, Sendable {
        /// The generated latent's sides; the references' rows (`condition`), and every image row, theirs and the generated
        /// image's (`image`); the text's rows and their palier.
        let height, width, condition, image, text, palier: Int
        /// Each reference's latent `(h, w)` (even sides), in packed order.
        let references: [Grid]
        /// The rows of the text's pictures' vision blocks (tagged image), counted from the text's first.
        let pictures: [Range<Int>]
        var keys: Int { image + palier }
        var sequence: Int { image + text }

        struct Grid: Equatable, Sendable {
            let height, width: Int
            var rows: Int { (height / 2) * (width / 2) }
        }

        /// The rows' positions `(t, h, w)` in the rows' order (above), `[keys]`; the palier's at the origin.
        func positions() -> [(Double, Double, Double)] {
            let images = references + [Grid(height: height, width: width)], clock = Double(text)
            var out: [(Double, Double, Double)] = []
            out.reserveCapacity(keys)
            for (k, grid) in images.enumerated() {
                let area = (Double(grid.height * grid.width)).squareRoot(), w = grid.width / 2
                let (hs, ws) = (MiniMaxH3Block.axis(grid.height, area: area), MiniMaxH3Block.axis(grid.width, area: area))
                for i in 0..<grid.rows { out.append((clock + Double(k), hs[i / w], ws[i % w])) }
            }
            for r in image..<keys { out.append(r < sequence ? (Double(r - image), 0, 0) : (0, 0, 0)) }
            return out
        }

        init(latentHeight: Int, latentWidth: Int, text: Int, references: [Grid] = [], pictures: [Range<Int>] = []) {
            precondition(references.allSatisfy { $0.height % 2 == 0 && $0.width % 2 == 0 }, "h3-image: a reference's latent cut to patches")
            (height, width, self.references, self.pictures) = (latentHeight, latentWidth, references, pictures)
            condition = references.reduce(0) { $0 + $1.rows }
            image = condition + (latentHeight / 2) * (latentWidth / 2)
            self.text = text
            palier = MiniMaxH3Block.palier(text)
        }
    }

    static let d = MiniMaxH3Block.d, patch = MiniMaxH3Block.patch
    static let channels = 24, heads = 6

    let g: Geometry
    let streams: MiniMaxH3Block.Streams
    let arithmetic: Arithmetic
    let block: Block
    /// The bank of the steps' heads (`final_layer.video_out`), f32 `[6 · 96, 5376]` and `[6 · 96]`, read once.
    private let bank: (weight: [Float], bias: [Float])
    var stage: SiliCore.Stage { block.stage }

    // MARK: - What the DiT needs

    /// **The DiT's declaration** (`MiniMaxH3Block.declaration`): the image's patches, the step's head and the text kept
    /// aside besides the shared tensors; the image's rows the ANE's share. `taps`: block 0's attention and feed-forward
    /// values too (a check's).
    static func declaration(_ g: Geometry, _ a: Arithmetic, rank: Int, ranks: [String: Int] = [:], taps: Bool) -> Block.Declaration {
        let (n, p) = (g.image, g.palier)
        let t: [(String, Int)] = [("patches", n * patch * 4), ("head", Self.d * patch * 4), ("head_bias", patch * 4),
                                  ("saved", p * Self.d * 2), ("saved-factors", p * 2)]
        let held = g.references.isEmpty ? "" : ", \(g.references.count) reference\(g.references.count > 1 ? "s" : "")"
        return MiniMaxH3Block.declaration("MiniMax-H3-Image's DiT (\(a), \(g.height)×\(g.width)\(held), \(g.keys) keys)", streams(rank, g), a,
                                          keys: g.keys, sequence: g.sequence, shareable: n,
                                          tensors: t.map { SiliCore.Stage.Tensor($0.0, bytes: $0.1) } + [SiliCore.Stage.Tensor("velocity", bytes: n * patch * 4, .apart)],
                                          residents: [], edges: ["embed": n, "final": n], ranks: ranks, taps: taps)
    }

    /// The image's DiT: its file's rank, no audio; the references' stream where it holds some.
    static func streams(_ rank: Int, _ g: Geometry) -> MiniMaxH3Block.Streams { .init(rank: rank, audio: false, condition: g.condition > 0) }

    // MARK: - Opening

    static let marker = MiniMaxH3Block.marker

    /// **The DiT of `file` at `geometry` under `budget`**, in the shared forms under the Neural Engine switch
    /// (`Arithmetic.block`), opened from what `admit` judged (judged here where nothing was), the LoRAs' factors and its
    /// tables written.
    static func open(file: SafeTensors, geometry: Geometry, loras: LoRAStack = .none, taps: Bool = false, budget: Int, pending: Int = 0,
                     admitted: Arithmetic.Admitted? = nil) async throws -> H3ImageSession {
        let rank = try MiniMaxH3Curve.rank(file)
        // The heads' bank read before the block is planned, so that the floor it plans over holds it.
        let bank = (try file.floats("final_layer.video_out.weight"), try file.floats("final_layer.video_out.bias"))
        guard bank.0.count == heads * patch * d, bank.1.count == heads * patch else {
            throw ProgramError("h3-image: final_layer.video_out holds \(bank.1.count) outputs, not \(heads) heads of \(patch)")
        }
        let ranks = MiniMaxH3Block.ranks(loras, on: .h3Image)
        let (block, arithmetic) = try await Arithmetic.block(admitted ?? admit(file: file, geometry: geometry, loras: loras, taps: taps, budget: budget, pending: pending),
                                                             pending: pending)
        let session = H3ImageSession(block, geometry: geometry, streams: streams(rank, geometry), arithmetic: arithmetic, bank: bank)
        try MiniMaxH3Block.writeLowRank(loras, on: .h3Image, ranks: ranks, into: block.stage)
        await session.writeTables()
        return session
    }

    /// **Whether `open` would hold** (`Arithmetic.admit`): the same declaration judged under `budget`, `pending` on the
    /// floor the process comes back to, nothing allocated nor read; what `open` opens. The Compact alone.
    static func admit(file: SafeTensors, geometry: Geometry, loras: LoRAStack = .none, taps: Bool = false, budget: Int,
                      pending: Int = 0) throws -> Arithmetic.Admitted {
        guard Arithmetic.codes(file, marker: marker) else { throw ProgramError("h3-image: \(marker) is not int8: the Compact alone") }
        let rank = try MiniMaxH3Curve.rank(file), ranks = MiniMaxH3Block.ranks(loras, on: .h3Image)
        return try Arithmetic.admit(file: file, codes: marker, budget: budget, pending: pending) { declaration(geometry, $0, rank: rank, ranks: ranks, taps: taps) }
    }

    /// **What `open` would specialize** (`Arithmetic.prepare`): the same declaration, nothing allocated.
    static func prepare(file: SafeTensors, geometry: Geometry, loras: LoRAStack = .none, budget: Int) throws -> [Preparation] {
        let rank = try MiniMaxH3Curve.rank(file), ranks = MiniMaxH3Block.ranks(loras, on: .h3Image)
        return try Arithmetic.prepare(file: file, codes: marker, budget: budget) { declaration(geometry, $0, rank: rank, ranks: ranks, taps: false) }
    }

    private init(_ block: Block, geometry: Geometry, streams: MiniMaxH3Block.Streams, arithmetic: Arithmetic, bank: (weight: [Float], bias: [Float])) {
        (self.block, g, self.streams, self.arithmetic, self.bank) = (block, geometry, streams, arithmetic, bank)
    }

    /// Everything let go, and the footprint waited for (`Stage.close`).
    @discardableResult
    func close() async -> SiliCore.Stage.Settled { await block.close() }

    // MARK: - The tables

    /// The rows' positions (`Geometry.positions`).
    func positions() -> [(Double, Double, Double)] { g.positions() }

    /// **The RoPE tables, the tags, the mask** (`MiniMaxH3Block.writeRope`).
    private func writeTables() async {
        await MiniMaxH3Block.writeRope(block, positions())
        let tag = await block.rows("tag").assumingMemoryBound(to: Float16.self)
        for r in 0..<g.keys { tag[r] = r < g.image || g.pictures.contains(where: { $0.contains(r - g.image) }) ? 0 : 1 }
        if streams.condition {
            let condition = await block.rows("tag_condition").assumingMemoryBound(to: Float16.self)
            for r in 0..<g.keys { condition[r] = r < g.condition ? 1 : 0 }
        }
        let m = await block.pointer("mask").assumingMemoryBound(to: Float16.self)
        for j in 0..<g.keys { m[j] = j < g.sequence ? 0 : -1e4 }
    }

    /// **Step `step`'s head** into `head` `[5376, 96]` (as the final layer reads it, `[in, out]`) and `head_bias`: the
    /// bank's first block, plus its `step`-th past step 0 (`_pdd_head` at weight 1), in f32.
    private func writeHead(_ step: Int) async {
        let (d, p) = (Self.d, Self.patch)
        let w = await block.pointer("head").assumingMemoryBound(to: Float.self), b = await block.pointer("head_bias").assumingMemoryBound(to: Float.self)
        for o in 0..<p {
            for i in 0..<d {
                let first = bank.weight[o * d + i]
                w[i * p + o] = step == 0 ? first : first + bank.weight[(step * p + o) * d + i]
            }
            b[o] = step == 0 ? bank.bias[o] : bank.bias[o] + bank.bias[step * p + o]
        }
    }

    // MARK: - The text, once a prompt

    /// The refined text's rows `[T, d]` kept aside in the stream's form (`MiniMaxH3Block.setText`).
    func setText(_ text: [Float]) async {
        precondition(text.count == g.text * Self.d, "h3-image: \(text.count) values of text for \(g.text) rows")
        await MiniMaxH3Block.setText(block, text)
    }

    // MARK: - The references, once a session

    /// **The references' rows**: each condition latent `[24, h, w]` in packed order, noised to 0.999
    /// (`MiniMaxH3Block.noised`), patched on its own grid into the first rows, which no evaluation writes again.
    func setConditions(_ latents: [[Float]]) async {
        precondition(latents.count == g.references.count && zip(latents, g.references).allSatisfy { $0.count == Self.channels * $1.height * $1.width },
                     "h3-image: \(latents.count) conditions for \(g.references.count) references")
        let patches = await block.pointer("patches").assumingMemoryBound(to: Float.self)
        var row = 0
        for (latent, grid) in zip(latents, g.references) {
            Self.patchify(latent, height: grid.height, width: grid.width, into: patches + row * Self.patch)
            row += grid.rows
        }
    }

    /// The references' point on the curve (`curve_condition`), once a session: t = 0.999 at every step.
    func setCurve(condition curve: [Float]) async {
        precondition(streams.condition && curve.count == streams.rank)
        let e = await block.pointer("curve_condition").assumingMemoryBound(to: Float.self)
        for i in 0..<curve.count { e[i] = curve[i] }
    }

    /// `patchify_video_latents` at one frame: "c (h p1) (w p2) → (h w) (c p1 p2)", the channel slowest.
    static func patchify(_ latent: [Float], height: Int, width: Int, into patches: UnsafeMutablePointer<Float>) {
        let (h2, w2) = (height / 2, width / 2)
        for i in 0..<h2 { for j in 0..<w2 { for ch in 0..<channels { for p1 in 0..<2 { for p2 in 0..<2 {
            patches[(i * w2 + j) * patch + ch * 4 + p1 * 2 + p2] = latent[(ch * height + 2 * i + p1) * width + 2 * j + p2]
        } } } } }
    }

    // MARK: - One evaluation

    /// What a check reads of an evaluation (`H3ImageDenoiser.Taps`), in the reference's rows, text first.
    typealias Taps = H3ImageDenoiser.Taps

    /// Each boundary's values at `g` that the DiT writes.
    static func tapCounts(_ g: Geometry) -> [H3ImageDiT.Tap: Int] {
        var counts: [H3ImageDiT.Tap: Int] = [.imgIn: g.image * d, .modulation: streams(0, g).gains.count * d]
        for tap in [H3ImageDiT.Tap.block0Attention, .block0Feed, .block0, .block1, .block25, .block49] { counts[tap] = g.sequence * d }
        return counts
    }

    /// **One evaluation of step `step`**: the latent `[24, h, w]` at the step's point of the curve (`curve`, the step's
    /// `MiniMaxH3Curve.curve`) to the step head's output, the reference's `model_out` (the velocity toward the data,
    /// diffusers' sense), into `velocity` (`latent.count` values). `taps`: the boundaries a check reads too (the session
    /// opened with `taps`).
    func evaluate(_ latent: [Float], step: Int, curve: [Float], into velocity: inout [Float], taps: Taps? = nil) async throws {
        let (n, d, c) = (g.image, Self.d, Self.channels)
        precondition(latent.count == c * g.height * g.width && velocity.count == latent.count && curve.count == streams.rank)
        precondition((0..<Self.heads).contains(step), "h3-image: step \(step) has no head")
        let e = await block.pointer("curve").assumingMemoryBound(to: Float.self)
        for i in 0..<curve.count { e[i] = curve[i] }
        await writeHead(step)
        // The generated rows after the references'.
        let (h2, w2) = (g.height / 2, g.width / 2), patches = await block.pointer("patches").assumingMemoryBound(to: Float.self)
        Self.patchify(latent, height: g.height, width: g.width, into: patches + g.condition * Self.patch)
        try await block.call("embed")
        if let taps { await block.values("x", rows: 0..<n, into: taps[.imgIn]!) }
        memcpy(await block.rows("x", from: n), await block.pointer("saved"), g.palier * d * 2)
        memcpy(await block.rows("x_factor", from: n), await block.pointer("saved-factors"), g.palier * 2)
        let modulate: () async throws -> Void = { try await self.block.call("modulation") }
        for (i, b) in MiniMaxH3Block.blocks.enumerated() {
            let listening = taps != nil && i == 0
            try await block.run(b, "sequence", before: modulate, tapped: listening)
            guard let taps else { continue }
            if let tap = [0: H3ImageDiT.Tap.block0, 1: .block1, 25: .block25, 49: .block49][i] { await referenceOrder("x", into: taps[tap]!) }
            if listening {
                await referenceOrder("attention", into: taps[.block0Attention]!)
                await referenceOrder("feed", into: taps[.block0Feed]!)
            }
        }
        if let out = taps?[.modulation] {
            // The last block's rows, as its modulation wrote them, in the gains' order.
            for (r, name) in streams.gains.enumerated() {
                let p = await block.pointer(name).assumingMemoryBound(to: Float16.self)
                for j in 0..<d { out[r * d + j] = Float(p[j]) }
            }
        }
        try await block.call("final")
        // The generated rows `[h·w, c·4]` back to `[c, h·2, w·2]`; the references' are never read.
        let y = await block.pointer("velocity").assumingMemoryBound(to: Float.self) + g.condition * Self.patch
        velocity.withUnsafeMutableBufferPointer { v in
            for i in 0..<h2 { for j in 0..<w2 { for ch in 0..<c { for p1 in 0..<2 { for p2 in 0..<2 {
                v[(ch * g.height + 2 * i + p1) * g.width + 2 * j + p2] = y[(i * w2 + j) * Self.patch + ch * 4 + p1 * 2 + p2]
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

/// **The DiT's boundaries a check reads** (`check h3-image dit`), by the oracle's names.
package enum H3ImageDiT {
    package enum Tap: String, CaseIterable, Sendable {
        case imgIn = "img_in_out", modulation = "block49_modulation"
        case block0Attention = "block0_attn_out", block0Feed = "block0_ff_out", block0 = "block0_out"
        case block1 = "block1_out", block25 = "block25_out", block49 = "block49_out"
    }
}
