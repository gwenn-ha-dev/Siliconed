import CoreAI
import Foundation
import Metal
import SiliCore

/// **MiniMax H3's DiT entire** (Wuli's 8-step turbo in sandpies' int8 file): its functions at fixed shapes
/// (`MiniMaxH3Block`, the three modalities), declared to the engine as a block, the loop in Swift.
///
///     once a prompt     the refined text's rows (`MiniMaxH3Refiner`), kept aside in the stream's form
///     an evaluation     embed (video, audio) · the text put back · (modulation · block) ×50 · final (video, audio)
///
/// **The rows**: `[video | audio | text | the text's palier]`, every row a key at batch 1. The reference orders them
/// `[text | audio | video]` (`MiniMaxH3PrepareLayoutStep.build_packed_sequence`, t2va: no keyframe); the attention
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
        var audioRows: Int { 2 * audio }
        var keys: Int { video + audioRows + palier }
        var sequence: Int { video + audioRows + text }
        /// The text's first row.
        var textStart: Int { video + audioRows }

        init(frames: Int, latentHeight: Int, latentWidth: Int, audio: Int, text: Int) {
            (self.frames, height, width, self.audio, self.text) = (frames, latentHeight, latentWidth, audio, text)
            video = frames * (latentHeight / 2) * (latentWidth / 2)
            palier = MiniMaxH3Block.palier(text)
        }
    }

    static let d = MiniMaxH3Block.d, patch = MiniMaxH3Block.patch, audioChannels = MiniMaxH3Block.audioChannels
    static let channels = 24

    let g: Geometry
    let streams: MiniMaxH3Block.Streams
    let arithmetic: Arithmetic
    let block: Block
    var stage: SiliCore.Stage { block.stage }

    // MARK: - What the DiT needs

    /// **The DiT's declaration** (`MiniMaxH3Block.declaration`): the two streams' patches and velocities and the text
    /// kept aside besides the shared tensors, the two heads resident; the video's rows the ANE's share. `taps`: block 0's
    /// attention and feed-forward values too (a check's).
    static func declaration(_ g: Geometry, _ a: Arithmetic, rank: Int, taps: Bool) -> Block.Declaration {
        let (n, r, p) = (g.video, g.audioRows, g.palier)
        let t: [(String, Int)] = [("patches", n * patch * 4), ("audio_patches", r * audioChannels * 4),
                                  ("saved", p * Self.d * 2), ("saved-factors", p * 2)]
        let heads: [Weights.Entry] = [("head", "final_layer.video_out.weight", .floatTransposed), ("head_bias", "final_layer.video_out.bias", .float),
                                      ("audio_head", "final_layer.audio_out.weight", .floatTransposed),
                                      ("audio_head_bias", "final_layer.audio_out.bias", .float)]
        return MiniMaxH3Block.declaration("MiniMax H3's DiT (\(a), \(g.frames)×\(g.height)×\(g.width), \(g.audio) audio latents, \(g.keys) keys)",
                                          streams(rank), a, keys: g.keys, sequence: g.sequence, shareable: n,
                                          tensors: t.map { SiliCore.Stage.Tensor($0.0, bytes: $0.1) }
                                            + [SiliCore.Stage.Tensor("velocity", bytes: n * patch * 4, .apart),
                                               SiliCore.Stage.Tensor("audio_velocity", bytes: r * audioChannels * 4, .apart)],
                                          residents: heads, edges: ["embed": n, "embed-audio": r, "final": n, "final-audio": r], taps: taps)
    }

    /// The video's DiT: its file's rank, the audio beside.
    static func streams(_ rank: Int) -> MiniMaxH3Block.Streams { .init(rank: rank, audio: true) }

    // MARK: - Opening

    static let marker = MiniMaxH3Block.marker

    /// **The DiT of `file` at `geometry` under `budget`**, in the shared forms under the Neural Engine switch
    /// (`Arithmetic.block`), its tables written.
    static func open(file: SafeTensors, geometry: Geometry, taps: Bool = false, budget: Int) async throws -> H3Session {
        guard Arithmetic.codes(file, marker: marker) else { throw ProgramError("h3: \(marker) is not int8: the Compact alone") }
        let rank = try MiniMaxH3Curve.rank(file)
        for (key, rows) in [("final_layer.video_out.weight", patch), ("final_layer.audio_out.weight", audioChannels)] where file.tensors[key]?.shape != [rows, d] {
            throw ProgramError("h3: \(key) is not one head [\(rows), \(d)]")
        }
        let (block, arithmetic) = try await Arithmetic.block(file: file, codes: marker, budget: budget) { declaration(geometry, $0, rank: rank, taps: taps) }
        let session = H3Session(block, geometry: geometry, streams: streams(rank), arithmetic: arithmetic)
        await session.writeTables()
        return session
    }

    /// **What `open` would specialize** (`Arithmetic.prepare`): the same declaration, nothing allocated.
    static func prepare(file: SafeTensors, geometry: Geometry, budget: Int) throws -> [Preparation] {
        let rank = try MiniMaxH3Curve.rank(file)
        return try Arithmetic.prepare(file: file, codes: marker, budget: budget) { declaration(geometry, $0, rank: rank, taps: false) }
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

    /// The rows' positions `(t, h, w)` in the rows' order (above), `[keys]`; the palier's at the origin.
    func positions() -> [(Double, Double, Double)] {
        let area = (Double(g.height * g.width)).squareRoot()
        let (hs, ws) = (MiniMaxH3Block.axis(g.height, area: area), MiniMaxH3Block.axis(g.width, area: area))
        let w = g.width / 2, frame = (g.height / 2) * w, clock = Double(g.text), times = Self.frameTimes(g.frames, origin: clock)
        return (0..<g.keys).map { r in
            if r < g.video { let i = r % frame; return (times[r / frame], hs[i / w], ws[i % w]) }
            if r < g.textStart {
                let i = r - g.video, channel = i / g.audio
                return (clock + Double(i % g.audio), 0, channel == 0 ? ws.first! : ws.last!)
            }
            return r < g.sequence ? (Double(r - g.textStart), 0, 0) : (0, 0, 0)
        }
    }

    /// **The RoPE tables, the tags, the mask** (`MiniMaxH3Block.writeRope`): the text's tag on the text and the palier,
    /// the audio's on its rows.
    private func writeTables() async {
        await MiniMaxH3Block.writeRope(block, positions())
        let tag = await block.rows("tag").assumingMemoryBound(to: Float16.self), audio = await block.rows("tag_audio").assumingMemoryBound(to: Float16.self)
        for r in 0..<g.keys {
            tag[r] = r >= g.textStart ? 1 : 0
            audio[r] = r >= g.video && r < g.textStart ? 1 : 0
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

    // MARK: - One evaluation

    /// What a check reads of an evaluation (`H3Tap`), in the reference's rows `[text | audio | video]`.
    typealias Taps = [H3Tap: UnsafeMutableBufferPointer<Float>]

    /// Each boundary's values at `g` that the DiT writes.
    static func tapCounts(_ g: Geometry) -> [H3Tap: Int] {
        var counts: [H3Tap: Int] = [.videoIn: g.video * d, .audioIn: g.audioRows * d,
                                    .modulation: MiniMaxH3Block.Streams.gains(audio: true).count * d]
        for tap in [H3Tap.block0Attention, .block0Feed, .block0, .block1, .block25, .block49] { counts[tap] = g.sequence * d }
        return counts
    }

    /// **One evaluation**: the video latent `[24, F, h, w]` and the audio's rows `[2A, 32]`, the video's and the text's
    /// rows at their point of the curve `curve`, the audio's at `audioCurve` (the step's `MiniMaxH3Curve.curve` of each
    /// stream's t), to each stream's velocity toward the data (diffusers' sense), into `velocity` and `audioVelocity`.
    /// `taps`: the boundaries a check reads too (the session opened with `taps`).
    func evaluate(_ latent: [Float], audio: [Float], curve: [Float], audioCurve: [Float],
                  into velocity: UnsafeMutableBufferPointer<Float>, audioVelocity: UnsafeMutableBufferPointer<Float>, taps: Taps? = nil) async throws {
        let (n, r, d, c) = (g.video, g.audioRows, Self.d, Self.channels)
        let (fr, hl, wl) = (g.frames, g.height, g.width)
        precondition(latent.count == c * fr * hl * wl && velocity.count == latent.count && audio.count == r * Self.audioChannels
                     && audioVelocity.count == audio.count && curve.count == streams.rank && audioCurve.count == streams.rank)
        for (name, point) in [("curve", curve), ("curve_audio", audioCurve)] {
            let e = await block.pointer(name).assumingMemoryBound(to: Float.self)
            for i in 0..<point.count { e[i] = point[i] }
        }
        // `patchify_video_latents`: "c t (h p1) (w p2) → (t h w) (c p1 p2)", the channel slowest.
        let (h2, w2) = (hl / 2, wl / 2), patches = await block.pointer("patches").assumingMemoryBound(to: Float.self)
        for t in 0..<fr { for i in 0..<h2 { for j in 0..<w2 { for ch in 0..<c { for p1 in 0..<2 { for p2 in 0..<2 {
            patches[((t * h2 + i) * w2 + j) * Self.patch + ch * 4 + p1 * 2 + p2] = latent[((ch * fr + t) * hl + 2 * i + p1) * wl + 2 * j + p2]
        } } } } } }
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
        let y = await block.pointer("velocity").assumingMemoryBound(to: Float.self)
        for t in 0..<fr { for i in 0..<h2 { for j in 0..<w2 { for ch in 0..<c { for p1 in 0..<2 { for p2 in 0..<2 {
            velocity[((ch * fr + t) * hl + 2 * i + p1) * wl + 2 * j + p2] = y[((t * h2 + i) * w2 + j) * Self.patch + ch * 4 + p1 * 2 + p2]
        } } } } } }
        let ya = await block.pointer("audio_velocity").assumingMemoryBound(to: Float.self)
        for i in 0..<audioVelocity.count { audioVelocity[i] = ya[i] }
    }

    // MARK: - Reading back

    /// Per-row tensor `name`'s `[video | audio | text]` rows as the reference orders them, `[text | audio | video]`.
    private func referenceOrder(_ name: String, into out: UnsafeMutableBufferPointer<Float>) async {
        let (d, t, r) = (Self.d, g.text, g.audioRows)
        await block.values(name, rows: g.textStart..<g.sequence, into: UnsafeMutableBufferPointer(rebasing: out[..<(t * d)]))
        await block.values(name, rows: g.video..<g.textStart, into: UnsafeMutableBufferPointer(rebasing: out[(t * d)..<((t + r) * d)]))
        await block.values(name, rows: 0..<g.video, into: UnsafeMutableBufferPointer(rebasing: out[((t + r) * d)...]))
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
    /// The velocities, their storage made before the stage is planned, so that its floor counts it: each evaluation
    /// writes them in place, and its caller holds none past the next.
    private var velocities, audioVelocities: [Float]

    /// `hidden`: the encoder's hidden_states[50] `[T, 5120]`; `frames`, `latentHeight`, `latentWidth`: the video latent's;
    /// `audio`: the audio's latents a channel. `boundaries`: the functions that write block 0's inner boundaries loaded
    /// too, and the refined text kept (a check's).
    package init(map path: String, hidden: HostTensor, frames: Int, latentHeight: Int, latentWidth: Int, audio: Int,
                 boundaries: Bool = false) throws {
        let file = try MapWeights.dit(path, marker: H3Session.marker)
        curve = try MiniMaxH3Curve.curve(file, times: MiniMaxH3Curve.times(H3DenoisingModule.schedule))
        audioCurve = try MiniMaxH3Curve.curve(file, times: MiniMaxH3Curve.times(H3DenoisingModule.audioSchedule))
        let budget = MemoryBudget.machineCeiling()
        let rows = try blocking { try await MiniMaxH3Refiner.refine(hidden, file: file) }.rows
        text = boundaries ? rows : nil
        velocities = [Float](repeating: 0, count: H3Session.channels * frames * latentHeight * latentWidth)
        audioVelocities = [Float](repeating: 0, count: 2 * audio * H3Session.audioChannels)
        let geometry = H3Session.Geometry(frames: frames, latentHeight: latentHeight, latentWidth: latentWidth, audio: audio, text: hidden.shape[0])
        session = try blocking {
            let session = try await H3Session.open(file: file, geometry: geometry, taps: boundaries, budget: budget)
            await session.setText(rows)
            return session
        }
    }

    /// What the DiT is: its arithmetic and its plan under B.
    package var described: String { "\(session.arithmetic), " + session.stage.plan.line }

    /// The video's values of the latent, before the audio's rows.
    var videoValues: Int { velocities.count }

    /// What a check reads of an evaluation (`H3Tap`), true values in f32 written into the check's own buffers
    /// (`tapCounts` values each) — made before the DiT is planned, so that its floor counts them.
    package typealias Taps = [H3Tap: UnsafeMutableBufferPointer<Float>]

    package static func tapCounts(frames: Int, latentHeight: Int, latentWidth: Int, audio: Int, text: Int) -> [H3Tap: Int] {
        H3Session.tapCounts(H3Session.Geometry(frames: frames, latentHeight: latentHeight, latentWidth: latentWidth, audio: audio, text: text))
    }

    /// Step `step`'s velocities for the video latent `[24, F, h, w]` and the audio's rows `[2A, 32]`; `taps`, the
    /// boundaries a check reads too.
    package func velocity(_ latent: [Float], audio: [Float], step: Int, taps: Taps? = nil) throws -> (video: [Float], audio: [Float]) {
        let s = UncheckedSendable(session), t = UncheckedSendable(taps), (e, ea) = (curve[step], audioCurve[step])
        try velocities.withUnsafeMutableBufferPointer { v in
            try audioVelocities.withUnsafeMutableBufferPointer { va in
                let (out, outAudio) = (UncheckedSendable(v), UncheckedSendable(va))
                try blocking { try await s.value.evaluate(latent, audio: audio, curve: e, audioCurve: ea, into: out.value,
                                                          audioVelocity: outAudio.value, taps: t.value) }
            }
        }
        return (velocities, audioVelocities)
    }

    /// One cycle of its block an evaluation.
    package func expect(evaluations: Int) { session.block.expect(cycles: evaluations) }

    /// Everything let go.
    package func close() { session.close() }
}
