import CoreAI
import Foundation
import Metal
import SiliCore

/// **Where a keyframe is anchored** (`build_packed_sequence`'s `keyframe_anchors`): the first latent frame or the last.
package enum H3Anchor: String, Equatable, Sendable, CaseIterable { case first, last }

/// **MiniMax H3's DiT entire** (Wuli's 8-step turbo in sandpies' int8 file): its functions at fixed shapes
/// (`MiniMaxH3Block`, the three modalities), declared to the engine as a block, the loop in Swift.
///
///     once a prompt     the refined text's rows (`MiniMaxH3Refiner`), kept aside in the stream's form
///     an evaluation     embed (video, audio) · the text put back · (modulation · block) ×50 · final (video, audio)
///
/// **The rows**: `[keyframe | video | audio | text | the text's palier]`, every row a key at batch 1. The reference orders
/// them `[text | keyframe | audio | video]` (`MiniMaxH3PrepareLayoutStep.build_packed_sequence`); the attention
/// reads its keys in any order and every other op is a row's, so only the RoPE tables (a row's position), the tags (a
/// row's modality) and the boundaries a check reads follow the rows. The video's rows first, the ANE's share among them
/// (`Block.Pass.shareable`); the keys past the text masked (−10⁴).
///
/// **The positions** (diffusers' `build_packed_sequence`, in float64, the same as ComfyUI's `PackedLayout`): the text's
/// row j at (j, 0, 0); the video's latent frame k at t = T + Σ_{i<k} 5/3 · (1, 4, 4, 4, 4)[i mod 5] (the first latent
/// frame of each clip of the VAE is one frame, the others four), (h, w) the picture's as H3-Image's
/// (`MiniMaxH3Block.axis`); the audio's latent i of each channel at (T + i, 0, w), w the width grid's first point on the
/// left channel, its last on the right — one rotary unit a latent at 40 a second is one of 24 frames a second · 5/3.
///
/// **Two streams, two times** (`MiniMaxH3Block.Streams.audio`): the video's rows and the text's read the curve at the
/// video's t, the audio's at its own (the audio scheduler's shift 3 against the video's 12, `H3DenoisingModule`).
///
/// **A first and/or a last frame (fl2va)**: one latent frame of condition a keyframe before the video's, in packed order
/// `[first?, last?]` (`MiniMaxH3FL2VAPrepareLatentsStep`, `H3Anchor`), held at t = 0.999 at every step
/// (`keyframe_noise_aug`: the table's visual rows at that point, `Streams.condition`), its velocity never read: the
/// scheduler writes the generated rows alone. A first frame's rows at (T, h, w), the first generated frame's own
/// positions; a last frame's at (T + Σ spans − 5/3, h, w), the spans summed as numpy sums them (`anchorSpan`) — not the
/// last generated frame's time (T + Σ − 20/3 at 37 latents). In the text, each picture's vision block is tagged visual,
/// not text (`MiniMaxH3FL2VATextEncoderStep`: "what the transformer's AdaLN modulation keys off"), at the video's t as
/// the text.
///
/// **The packed forms**: the video latent `[24, F, h, w]` (the VAE's, planar) patched into rows (t, h/2, w/2) ×
/// (c, 2, 2) (`patchify_video_latents`, a patch of one latent frame); the audio latent is the pipeline's own rows
/// `[2 · A, 32]`, channel-major (`randn_tensor` draws it so), as the DiT reads and writes it.
///
/// **One head a stream** (`final_layer.video_out` `[96, 5376]`, `audio_out` `[32, 5376]`): the turbo's file holds no
/// bank of PDD heads, unlike H3-Image's.
final class H3Session {

    struct Geometry: Equatable, Sendable {
        /// The latent's frames, height and width; the video's rows (`F · h/2 · w/2`), the audio's latents a channel
        /// (`A`, two channels: `2A` rows), the text's rows and their palier.
        let frames, height, width, video, audio, text, palier: Int
        /// The keyframes' anchors in packed order, their rows the video's first (one latent frame each), and the text's
        /// rows tagged visual (the pictures' vision blocks, from the text's first row).
        let anchors: [H3Anchor]
        let condition: Int
        let pictures: [Range<Int>]
        var audioRows: Int { 2 * audio }
        var keys: Int { video + audioRows + palier }
        var sequence: Int { video + audioRows + text }
        /// The text's first row.
        var textStart: Int { video + audioRows }

        init(frames: Int, latentHeight: Int, latentWidth: Int, audio: Int, text: Int, anchors: [H3Anchor] = [], pictures: [Range<Int>] = []) {
            precondition(anchors.count <= 2 && Set(anchors).count == anchors.count && anchors.first != .last || anchors == [.last],
                         "h3: keyframes \(anchors), the pipeline packs [first?, last?]")
            (self.frames, height, width, self.audio, self.text, self.anchors, self.pictures) = (frames, latentHeight, latentWidth, audio, text, anchors, pictures)
            condition = anchors.count * (latentHeight / 2) * (latentWidth / 2)
            video = condition + frames * (latentHeight / 2) * (latentWidth / 2)
            palier = MiniMaxH3Block.palier(text)
        }
    }

    static let d = MiniMaxH3Block.d, patch = MiniMaxH3Block.patch, audioChannels = MiniMaxH3Block.audioChannels
    static let channels = MiniMaxH3ViT.latentChannels

    let g: Geometry
    let streams: MiniMaxH3Block.Streams
    let arithmetic: Arithmetic
    let block: Block
    var stage: SiliCore.Stage { block.stage }

    // MARK: - What the DiT needs

    /// **The DiT's declaration** (`MiniMaxH3Block.declaration`): the two streams' patches and velocities and the text
    /// kept aside besides the shared tensors, the two heads resident; the video's rows the ANE's share. `taps`: block 0's
    /// attention and feed-forward values too (a check's).
    static func declaration(_ g: Geometry, _ a: Arithmetic, rank: Int, ranks: [String: Int] = [:], taps: Bool) -> Block.Declaration {
        let (n, r, p) = (g.video, g.audioRows, g.palier)
        let t: [(String, Int)] = [("patches", n * patch * 4), ("audio_patches", r * audioChannels * 4),
                                  ("saved", p * Self.d * 2), ("saved-factors", p * 2)]
        let heads: [Weights.Entry] = [("head", "final_layer.video_out.weight", .floatTransposed), ("head_bias", "final_layer.video_out.bias", .float),
                                      ("audio_head", "final_layer.audio_out.weight", .floatTransposed),
                                      ("audio_head_bias", "final_layer.audio_out.bias", .float)]
        return MiniMaxH3Block.declaration("MiniMax H3's DiT (\(a), \(g.frames)×\(g.height)×\(g.width), \(g.audio) audio latents, \(g.keys) keys)",
                                          streams(rank, g), a, keys: g.keys, sequence: g.sequence, shareable: n,
                                          tensors: t.map { SiliCore.Stage.Tensor($0.0, bytes: $0.1) }
                                            + [SiliCore.Stage.Tensor("velocity", bytes: n * patch * 4, .apart),
                                               SiliCore.Stage.Tensor("audio_velocity", bytes: r * audioChannels * 4, .apart)],
                                          residents: heads, edges: ["embed": n, "embed-audio": r, "final": n, "final-audio": r], ranks: ranks, taps: taps)
    }

    /// The video's DiT: its file's rank, the audio beside, the keyframes' point where it has some.
    static func streams(_ rank: Int, _ g: Geometry) -> MiniMaxH3Block.Streams { .init(rank: rank, audio: true, condition: g.condition > 0) }

    // MARK: - Opening

    static let marker = MiniMaxH3Block.marker

    /// **The DiT of `file` at `geometry` under `budget`**, in the shared forms under the Neural Engine switch
    /// (`Arithmetic.block`), opened from what `admit` judged (judged here where nothing was), the LoRAs' factors and its
    /// tables written.
    static func open(file: SafeTensors, geometry: Geometry, loras: LoRAStack = .none, taps: Bool = false, budget: Int, pending: Int = 0,
                     admitted: Arithmetic.Admitted? = nil) async throws -> H3Session {
        let rank = try MiniMaxH3Curve.rank(file)
        for (key, rows) in [("final_layer.video_out.weight", patch), ("final_layer.audio_out.weight", audioChannels)] where file.tensors[key]?.shape != [rows, d] {
            throw ProgramError("h3: \(key) is not one head [\(rows), \(d)]")
        }
        let ranks = MiniMaxH3Block.ranks(loras, on: .h3)
        let (block, arithmetic) = try await Arithmetic.block(admitted ?? admit(file: file, geometry: geometry, loras: loras, taps: taps, budget: budget, pending: pending),
                                                             pending: pending)
        let session = H3Session(block, geometry: geometry, streams: streams(rank, geometry), arithmetic: arithmetic)
        try MiniMaxH3Block.writeLowRank(loras, on: .h3, ranks: ranks, into: block.stage)
        await session.writeTables()
        return session
    }

    /// **Whether `open` would hold** (`Arithmetic.admit`): the same declaration judged under `budget`, `pending` on the
    /// floor the process comes back to, nothing allocated nor read; what `open` opens. The Compact alone.
    static func admit(file: SafeTensors, geometry: Geometry, loras: LoRAStack = .none, taps: Bool = false, budget: Int,
                      pending: Int = 0) throws -> Arithmetic.Admitted {
        guard Arithmetic.codes(file, marker: marker) else { throw ProgramError("h3: \(marker) is not int8: the Compact alone") }
        let rank = try MiniMaxH3Curve.rank(file), ranks = MiniMaxH3Block.ranks(loras, on: .h3)
        return try Arithmetic.admit(file: file, codes: marker, budget: budget, pending: pending) { declaration(geometry, $0, rank: rank, ranks: ranks, taps: taps) }
    }

    /// **What `open` would specialize** (`Arithmetic.prepare`): the same declaration, nothing allocated.
    static func prepare(file: SafeTensors, geometry: Geometry, loras: LoRAStack = .none, budget: Int) throws -> [Preparation] {
        let rank = try MiniMaxH3Curve.rank(file), ranks = MiniMaxH3Block.ranks(loras, on: .h3)
        return try Arithmetic.prepare(file: file, codes: marker, budget: budget) { declaration(geometry, $0, rank: rank, ranks: ranks, taps: false) }
    }

    private init(_ block: Block, geometry: Geometry, streams: MiniMaxH3Block.Streams, arithmetic: Arithmetic) {
        (self.block, g, self.streams, self.arithmetic) = (block, geometry, streams, arithmetic)
    }

    /// Everything let go, and the footprint waited for (`Stage.close`).
    @discardableResult
    func close() -> SiliCore.Stage.Settled { block.close() }

    // MARK: - The tables

    /// The rotary time of each latent frame from `origin`: the exclusive running sum of 5/3 · (1, 4, 4, 4, 4)[k mod 5],
    /// summed in float64 one after the other as torch's `cumsum` does, then added to the origin
    /// (`_temporal_position_grid`).
    static func frameTimes(_ frames: Int, origin: Double) -> [Double] {
        let per: [Double] = [1, 4, 4, 4, 4]
        var sum = 0.0, out: [Double] = []
        for k in 0..<frames {
            out.append(origin + sum)
            sum += (5.0 / 3.0) * per[k % 5]
        }
        return out
    }

    /// **The rotary time the generated frames span**, Σ 5/3 · (1, 4, 4, 4, 4)[k mod 5] over `frames`, summed as numpy's
    /// `sum` sums a float64 array (`pairwise_sum`): sequential under 8, eight accumulators up to 128 folded
    /// `((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7))` and the rest added after, halves (a multiple of 8) beyond — what the
    /// reference's `"last"` anchor reads. Checked against numpy from 1 to 400 latent frames (27/11); the running sum of
    /// `frameTimes` differs from it in the last ulp from 7 on.
    static func anchorSpan(_ frames: Int) -> Double {
        let per: [Double] = [1, 4, 4, 4, 4]
        let spans = (0..<frames).map { (5.0 / 3.0) * per[$0 % 5] }
        func pairwise(_ a: ArraySlice<Double>) -> Double {
            let n = a.count, s = a.startIndex
            if n < 8 { return a.reduce(0, +) }
            if n <= 128 {
                var r = Array(a[s..<(s + 8)]), i = 8
                while i < n - n % 8 {
                    for k in 0..<8 { r[k] += a[s + i + k] }
                    i += 8
                }
                var sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
                for x in a[(s + i)...] { sum += x }
                return sum
            }
            let half = n / 2 - (n / 2) % 8
            return pairwise(a[s..<(s + half)]) + pairwise(a[(s + half)...])
        }
        return pairwise(spans[...])
    }

    /// The rotary time of a keyframe anchored `anchor`, the text `text` rows long, before `frames` generated latent frames.
    static func anchorTime(_ anchor: H3Anchor, text: Int, frames: Int) -> Double {
        switch anchor {
        case .first: return Double(text)
        case .last: return Double(text) + anchorSpan(frames) - 5.0 / 3.0
        }
    }

    /// The rows' positions `(t, h, w)` in the rows' order (above), `[keys]`; the palier's at the origin.
    func positions() -> [(Double, Double, Double)] {
        let area = (Double(g.height * g.width)).squareRoot()
        let (hs, ws) = (MiniMaxH3Block.axis(g.height, area: area), MiniMaxH3Block.axis(g.width, area: area))
        let w = g.width / 2, frame = (g.height / 2) * w, clock = Double(g.text), times = Self.frameTimes(g.frames, origin: clock)
        return (0..<g.keys).map { r in
            // A keyframe's anchor: the first's the generated first frame's own time, the last's past the generated span.
            if r < g.condition {
                let i = r % frame
                return (Self.anchorTime(g.anchors[r / frame], text: g.text, frames: g.frames), hs[i / w], ws[i % w])
            }
            if r < g.video { let v = r - g.condition, i = v % frame; return (times[v / frame], hs[i / w], ws[i % w]) }
            if r < g.textStart {
                let i = r - g.video, channel = i / g.audio
                return (clock + Double(i % g.audio), 0, channel == 0 ? ws.first! : ws.last!)
            }
            return r < g.sequence ? (Double(r - g.textStart), 0, 0) : (0, 0, 0)
        }
    }

    /// **The RoPE tables, the tags, the mask** (`MiniMaxH3Block.writeRope`): the text's tag on the text and the palier
    /// but its pictures' vision blocks, the audio's on its rows, the condition's on the keyframes'.
    private func writeTables() async {
        await MiniMaxH3Block.writeRope(block, positions())
        let tag = await block.rows("tag").assumingMemoryBound(to: Float16.self), audio = await block.rows("tag_audio").assumingMemoryBound(to: Float16.self)
        for r in 0..<g.keys {
            let picture = g.pictures.contains { $0.contains(r - g.textStart) }
            tag[r] = r >= g.textStart && !picture ? 1 : 0
            audio[r] = r >= g.video && r < g.textStart ? 1 : 0
        }
        if streams.condition {
            let condition = await block.rows("tag_condition").assumingMemoryBound(to: Float16.self)
            for r in 0..<g.keys { condition[r] = r < g.condition ? 1 : 0 }
        }
        let m = await block.pointer("mask").assumingMemoryBound(to: Float16.self)
        for j in 0..<g.keys { m[j] = j < g.sequence ? 0 : -1e4 }
    }

    // MARK: - The text, once a prompt

    /// The refined text's rows `[T, d]` kept aside in the stream's form (`MiniMaxH3Block.setText`).
    func setText(_ text: [Float]) async {
        precondition(text.count == g.text * Self.d, "h3: \(text.count) values of text for \(g.text) rows")
        await MiniMaxH3Block.setText(block, text)
    }

    /// **The keyframes' rows, once an image**: each keyframe's condition latent `[24, 1, h, w]` in packed order
    /// (`MiniMaxH3VAEEncoder.condition`, noised to t = 0.999: `MiniMaxH3Block.noised`), patched on its own into the video's first
    /// rows (`MiniMaxH3PrepareConditionLatentsStep` packs each alone), which no evaluation writes again.
    func setConditions(_ latents: [[Float]]) async {
        let (c, hl, wl) = (Self.channels, g.height, g.width), frame = (hl / 2) * (wl / 2)
        precondition(streams.condition && latents.count == g.anchors.count && latents.allSatisfy { $0.count == c * hl * wl },
                     "h3: \(latents.count) conditions for \(g.anchors.count) keyframes")
        let patches = await block.pointer("patches").assumingMemoryBound(to: Float.self)
        for (k, latent) in latents.enumerated() { Self.patchify(latent, frames: 1, height: hl, width: wl, into: patches + k * frame * Self.patch) }
    }

    /// The keyframes' point on the curve (`curve_condition`), once a session: t = 0.999 at every step.
    func setCurve(condition curve: [Float]) async {
        precondition(streams.condition && curve.count == streams.rank)
        let e = await block.pointer("curve_condition").assumingMemoryBound(to: Float.self)
        for i in 0..<curve.count { e[i] = curve[i] }
    }

    /// `patchify_video_latents`: "c t (h p1) (w p2) → (t h w) (c p1 p2)", the channel slowest.
    static func patchify<Latent: RandomAccessCollection<Float>>(_ latent: Latent, frames fr: Int, height hl: Int, width wl: Int,
                                                                 into patches: UnsafeMutablePointer<Float>) where Latent.Index == Int {
        let (c, h2, w2) = (channels, hl / 2, wl / 2)
        for t in 0..<fr { for i in 0..<h2 { for j in 0..<w2 { for ch in 0..<c { for p1 in 0..<2 { for p2 in 0..<2 {
            patches[((t * h2 + i) * w2 + j) * patch + ch * 4 + p1 * 2 + p2] = latent[((ch * fr + t) * hl + 2 * i + p1) * wl + 2 * j + p2]
        } } } } } }
    }

    // MARK: - One evaluation

    /// What a check reads of an evaluation (`H3Tap`), in the reference's rows `[text | audio | video]`.
    typealias Taps = [H3Tap: UnsafeMutableBufferPointer<Float>]

    /// Each boundary's values at `g` that the DiT writes.
    static func tapCounts(_ g: Geometry) -> [H3Tap: Int] {
        var counts: [H3Tap: Int] = [.videoIn: g.video * d, .audioIn: g.audioRows * d,
                                    .modulation: streams(0, g).gains.count * d]
        for tap in [H3Tap.block0Attention, .block0Feed, .block0, .block1, .block25, .block49] { counts[tap] = g.sequence * d }
        return counts
    }

    /// **One evaluation**: the video latent `[24, F, h, w]` and the audio's rows `[2A, 32]`, the video's and the text's
    /// rows at their point of the curve `curve`, the audio's at `audioCurve` (the step's `MiniMaxH3Curve.curve` of each
    /// stream's t), to each stream's velocity toward the data (diffusers' sense), into `velocity` and `audioVelocity`.
    /// `taps`: the boundaries a check reads too (the session opened with `taps`).
    func evaluate(_ latent: UnsafeBufferPointer<Float>, audio: UnsafeBufferPointer<Float>, curve: [Float], audioCurve: [Float],
                  into velocity: UnsafeMutableBufferPointer<Float>, audioVelocity: UnsafeMutableBufferPointer<Float>, taps: Taps? = nil) async throws {
        let (n, r, d, c) = (g.video, g.audioRows, Self.d, Self.channels)
        let (fr, hl, wl) = (g.frames, g.height, g.width)
        precondition(latent.count == c * fr * hl * wl && velocity.count == latent.count && audio.count == r * Self.audioChannels
                     && audioVelocity.count == audio.count && curve.count == streams.rank && audioCurve.count == streams.rank)
        for (name, point) in [("curve", curve), ("curve_audio", audioCurve)] {
            let e = await block.pointer(name).assumingMemoryBound(to: Float.self)
            for i in 0..<point.count { e[i] = point[i] }
        }
        // The generated frames after the keyframes' rows (`setCondition`).
        let (h2, w2) = (hl / 2, wl / 2), patches = await block.pointer("patches").assumingMemoryBound(to: Float.self)
        Self.patchify(latent, frames: fr, height: hl, width: wl, into: patches + g.condition * Self.patch)
        let sound = await block.pointer("audio_patches").assumingMemoryBound(to: Float.self)
        for i in 0..<audio.count { sound[i] = audio[i] }
        try await block.call("embed")
        try await block.call("embed-audio", from: n)
        if let taps {
            await block.values("x", rows: 0..<n, into: taps[.videoIn]!)
            await block.values("x", rows: n..<(n + r), into: taps[.audioIn]!)
        }
        memcpy(await block.rows("x", from: g.textStart), await block.pointer("saved"), g.palier * d * 2)
        memcpy(await block.rows("x_factor", from: g.textStart), await block.pointer("saved-factors"), g.palier * 2)
        let modulate: () async throws -> Void = { try await self.block.call("modulation") }
        for (i, b) in MiniMaxH3Block.blocks.enumerated() {
            let listening = taps != nil && i == 0
            try await block.run(b, "sequence", before: modulate, tapped: listening)
            guard let taps else { continue }
            if let tap = [0: H3Tap.block0, 1: .block1, 25: .block25, 49: .block49][i] { await referenceOrder("x", into: taps[tap]!) }
            if listening {
                await referenceOrder("attention", into: taps[.block0Attention]!)
                await referenceOrder("feed", into: taps[.block0Feed]!)
            }
        }
        if let out = taps?[.modulation] {
            // The last block's rows, as its modulation wrote them, in the gains' order.
            for (row, name) in streams.gains.enumerated() {
                let p = await block.pointer(name).assumingMemoryBound(to: Float16.self)
                for j in 0..<d { out[row * d + j] = Float(p[j]) }
            }
        }
        try await block.call("final")
        try await block.call("final-audio", from: n)
        // The video rows `[(t h w), (c p1 p2)]` back to `[c, t, h·2, w·2]`; the audio's as they are.
        let y = await block.pointer("velocity").assumingMemoryBound(to: Float.self) + g.condition * Self.patch
        for t in 0..<fr { for i in 0..<h2 { for j in 0..<w2 { for ch in 0..<c { for p1 in 0..<2 { for p2 in 0..<2 {
            velocity[((ch * fr + t) * hl + 2 * i + p1) * wl + 2 * j + p2] = y[((t * h2 + i) * w2 + j) * Self.patch + ch * 4 + p1 * 2 + p2]
        } } } } } }
        let ya = await block.pointer("audio_velocity").assumingMemoryBound(to: Float.self)
        for i in 0..<audioVelocity.count { audioVelocity[i] = ya[i] }
    }

    // MARK: - Reading back

    /// Per-row tensor `name`'s `[keyframe | video | audio | text]` rows as the reference orders them,
    /// `[text | keyframe | audio | video]`.
    private func referenceOrder(_ name: String, into out: UnsafeMutableBufferPointer<Float>) async {
        let (d, t, k, r) = (Self.d, g.text, g.condition, g.audioRows)
        await block.values(name, rows: g.textStart..<g.sequence, into: UnsafeMutableBufferPointer(rebasing: out[..<(t * d)]))
        await block.values(name, rows: 0..<k, into: UnsafeMutableBufferPointer(rebasing: out[(t * d)..<((t + k) * d)]))
        await block.values(name, rows: g.video..<g.textStart, into: UnsafeMutableBufferPointer(rebasing: out[((t + k) * d)..<((t + k + r) * d)]))
        await block.values(name, rows: k..<g.video, into: UnsafeMutableBufferPointer(rebasing: out[((t + k + r) * d)...]))
    }
}

/// **The DiT's boundaries a check reads** (`check h3 dit`), by the oracle's names.
package enum H3Tap: String, CaseIterable, Sendable {
    case videoIn = "video_in_out", audioIn = "audio_in_out", modulation = "block49_modulation"
    case block0Attention = "block0_attn_out", block0Feed = "block0_ff_out", block0 = "block0_out"
    case block1 = "block1_out", block25 = "block25_out", block49 = "block49_out"
}

/// **MiniMax H3's denoiser**: the refined text once a prompt (`MiniMaxH3Refiner`, its stage let go before the DiT
/// opens), then the DiT's session (`H3Session`), one evaluation a step at that step's two points of the curve.
package final class H3Denoiser {
    let session: H3Session
    /// The eight steps' points on the curve, the video's and the audio's (`MiniMaxH3Curve.curve`), read once.
    let curve, audioCurve: [[Float]]
    /// The refined text's rows (`refined`): a check's (`boundaries`), nil otherwise.
    package let text: [Float]?
    /// The velocities, the video's then the audio's in one storage made before the stage is planned, so that its floor
    /// counts it: each evaluation writes them in place, the render's derivative is them negated there, and its caller
    /// holds none past the next — no latent of a step is copied outside the plan.
    package private(set) var velocities: [Float]
    /// The video's values of the latent, before the audio's rows.
    let videoValues: Int

    /// `hidden`: the encoder's hidden_states[50] `[T, 5120]`; `frames`, `latentHeight`, `latentWidth`: the video latent's;
    /// `audio`: the audio's latents a channel. `anchors`: the keyframes it holds, in packed order (`hold` gives each
    /// image's before its first step), `pictures` the text's rows of their vision blocks; `loras`, on the refiner's and the
    /// DiT's products. `boundaries`: the functions that write
    /// block 0's inner boundaries loaded too, and the refined text kept (a check's).
    package init(map path: String, hidden: HostTensor, frames: Int, latentHeight: Int, latentWidth: Int, audio: Int,
                 anchors: [H3Anchor] = [], pictures: [Range<Int>] = [], loras: LoRAStack = .none, boundaries: Bool = false, pending: Int = 0, admitted: Arithmetic.Admitted? = nil) throws {
        let file = try MapWeights.dit(path, marker: H3Session.marker)
        curve = try MiniMaxH3Curve.curve(file, times: MiniMaxH3Curve.times(H3DenoisingModule.schedule))
        audioCurve = try MiniMaxH3Curve.curve(file, times: MiniMaxH3Curve.times(H3DenoisingModule.audioSchedule))
        let budget = MemoryBudget.machineCeiling()
        let rows = try blocking { try await MiniMaxH3Refiner.refine(hidden, file: file, loras: loras, on: .h3) }.rows
        text = boundaries ? rows : nil
        videoValues = H3Session.channels * frames * latentHeight * latentWidth
        velocities = [Float](repeating: 0, count: videoValues + 2 * audio * H3Session.audioChannels)
        let geometry = H3Session.Geometry(frames: frames, latentHeight: latentHeight, latentWidth: latentWidth, audio: audio, text: hidden.shape[0],
                                          anchors: anchors, pictures: pictures)
        let curve = !anchors.isEmpty ? try MiniMaxH3Curve.curve(file, times: [MiniMaxH3Block.heldTime])[0] : nil
        session = try blocking {
            let session = try await H3Session.open(file: file, geometry: geometry, loras: loras, taps: boundaries, budget: budget, pending: pending, admitted: admitted)
            await session.setText(rows)
            if let curve { await session.setCurve(condition: curve) }
            return session
        }
    }

    /// **An image's keyframes**, each condition latent `[24, 1, h, w]` in packed order noised by that image's seed
    /// (`noised`): held for every evaluation until the next.
    package func hold(_ conditions: [[Float]]) throws {
        let s = UncheckedSendable(session)
        try blocking { await s.value.setConditions(conditions) }
    }

    /// What the DiT is: its arithmetic and its plan under B.
    package var described: String { "\(session.arithmetic), " + session.stage.plan.line }

    /// What a check reads of an evaluation (`H3Tap`), true values in f32 written into the check's own buffers
    /// (`tapCounts` values each) — made before the DiT is planned, so that its floor counts them.
    package typealias Taps = [H3Tap: UnsafeMutableBufferPointer<Float>]

    package static func tapCounts(frames: Int, latentHeight: Int, latentWidth: Int, audio: Int, text: Int, anchors: [H3Anchor] = []) -> [H3Tap: Int] {
        H3Session.tapCounts(H3Session.Geometry(frames: frames, latentHeight: latentHeight, latentWidth: latentWidth, audio: audio, text: text,
                                               anchors: anchors))
    }

    /// Step `step`'s velocities for the video latent `[24, F, h, w]` and the audio's rows `[2A, 32]`; `taps`, the
    /// boundaries a check reads too.
    package func velocity(_ latent: [Float], audio: [Float], step: Int, taps: Taps? = nil) throws -> (video: [Float], audio: [Float]) {
        precondition(latent.count == videoValues && audio.count == velocities.count - videoValues)
        try (latent + audio).withUnsafeBufferPointer { try evaluate($0, step: step, taps: taps) }
        return (Array(velocities[..<videoValues]), Array(velocities[videoValues...]))
    }

    /// **Step `step`'s velocities into `velocities`**, of the render's latent as it is, the video's values then the
    /// audio's rows: what `derivative` negates in place, and the memory check runs as the render does.
    package func evaluate(_ joint: UnsafeBufferPointer<Float>, step: Int, taps: Taps?) throws {
        precondition(joint.count == velocities.count, "h3: \(joint.count) values for the video and its sound")
        let s = UncheckedSendable(session), t = UncheckedSendable(taps), (e, ea) = (curve[step], audioCurve[step]), n = videoValues
        let (latent, audio) = (UncheckedSendable(UnsafeBufferPointer(rebasing: joint[..<n])), UncheckedSendable(UnsafeBufferPointer(rebasing: joint[n...])))
        try velocities.withUnsafeMutableBufferPointer { v in
            let (out, outAudio) = (UncheckedSendable(UnsafeMutableBufferPointer(rebasing: v[..<n])), UncheckedSendable(UnsafeMutableBufferPointer(rebasing: v[n...])))
            try blocking { try await s.value.evaluate(latent.value, audio: audio.value, curve: e, audioCurve: ea, into: out.value,
                                                      audioVelocity: outAudio.value, taps: t.value) }
        }
    }

    /// The velocities negated where they are: the render's derivative, held by its caller until the next step.
    func negated() -> [Float] {
        velocities.withUnsafeMutableBufferPointer { v in for i in v.indices { v[i] = -v[i] } }
        return velocities
    }

    package var block: Block { session.block }

    /// Everything let go.
    package func close() { session.close() }
}
