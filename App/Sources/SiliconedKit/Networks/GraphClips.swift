import Foundation
import SiliCore

/// **A video VAE's decoder drawn from its graph, its latent cut in clips as published** (diffusers' `_decode`): each clip
/// of the latent `[C, count, h, w]` normalized as the pipeline (`PublishedPipeline.Latent.decoded`), decoded in tiles
/// (`GraphTiles`, a tile `[C, Fᵢ, s, s]` to `[3, Fₒ, s′, s′]`), its halves cut and the clips cross-faded, then each frame
/// as the pipeline's step leaves it (`Latent.picture`). Nothing in it names a model: the clips are its manifest's data
/// (`ModelManifest.VAE.Clips`), the frames its graph's.
///
///     clip i: latent frames step·i ..< step·i + Fᵢ ─ tiles ─ Fₒ frames ─ [leading ..< half) kept, [half + leading ..< Fₒ) the overlap
///     frames: clip 0's kept, then each next clip's first `overlap` cross-faded with the overlap before it, …, the last overlap
///
/// What a port by analogy would miss:
///   - **A clip reads past its step**: its decoder's Fᵢ latent frames, the next clip's first ones too (`token_overlap`),
///     each half of `step` latent frames (`half` = step · Fₒ / Fᵢ pixel frames) dropping its `leading` first
///     (`frame_pre_padding`: the encoder's clips are not a whole number of latent frames).
///   - **The cross-fade is linear over the overlap**, weights `k / overlap` toward the new clip, in f32 as the tiles'
///     blend, before the pipeline's scale: never a fade of clamped values.
///   - **The lengths it takes need no padding**: `step · n + Fᵢ − step` latent frames, the only ones the pipeline makes, so
///     `_decode`'s repetition of the last latent frame (`pad_tokens`) is never reached and not written.
///
/// The frames go to the sink one by one as they are final, `[3, H, W]`: a clip and an overlap held, never the whole video.
package final class GraphClips {
    /// **The clips' arithmetic** for a decoder whose tiles read `framesIn` latent frames and give `framesOut`.
    package struct Geometry: Sendable {
        package let step, leading, framesIn, framesOut: Int
        /// A half's pixel frames, `step` latent frames' (`chunk_num_frames`).
        package var half: Int { step * framesOut / framesIn }
        /// The pixel frames of a clip kept before its overlap.
        package var kept: Int { half - leading }
        /// The pixel frames a clip cross-fades into the next (`frame_overlap`).
        package var overlap: Int { framesOut - half - leading }

        package init(_ clips: ModelManifest.VAE.Clips, tiles: GraphTiles) {
            (step, leading, framesIn, framesOut) = (clips.step, clips.leading, tiles.framesIn, tiles.framesOut)
        }

        /// The clips of `latentFrames` latent frames; nil, a length the pipeline does not make.
        package func clips(latentFrames: Int) -> Int? {
            let past = latentFrames - (framesIn - step)
            return latentFrames >= framesIn && past % step == 0 ? past / step : nil
        }

        /// **The frames of `latentFrames` latent frames**: each clip's kept, then the last overlap; nil, a length the
        /// pipeline does not make.
        package func frames(latentFrames: Int) -> Int? { clips(latentFrames: latentFrames).map { $0 * kept + overlap } }

        /// The latent frames that decode to `frames` frames; nil, a length the pipeline does not make.
        package func latentFrames(of frames: Int) -> Int? {
            let past = frames - overlap
            return past >= kept && past % kept == 0 ? past / kept * step + framesIn - step : nil
        }
    }

    /// What a render judged: the decoder's graph at the tiles a call the frame's tiling shares, under B, over `pending`
    /// bytes its caller will hold beside it; the latent's normalization and the clips.
    package struct Admitted: Sendable {
        let traced: GraphTiles.Traced
        let tiling: Tiling
        let budget, pending: Int
        let latent: PublishedPipeline.Latent
        package let geometry: Geometry
    }

    private let pass: GraphTiles.Pass
    private let latent: PublishedPipeline.Latent
    package let geometry: Geometry
    /// The clip's latent frames as the decoder reads them, the overlap of the clip before, one frame as the sink reads it:
    /// made before the stage's plan, counted in its floor (`GraphVAE.admitClips`).
    private var clip: [Float], tail: [Float], frame: [Float]

    private init(_ pass: GraphTiles.Pass, _ a: Admitted, buffers: (clip: [Float], tail: [Float], frame: [Float])) {
        (self.pass, latent, geometry) = (pass, a.latent, a.geometry)
        (clip, tail, frame) = buffers
    }

    /// What the CPU holds beside the tiles' pass for frames of `pixels` values: the overlap and one frame, in floats; the
    /// clip's latent is the pass's plane in (`GraphTiles.held`).
    static func held(_ geometry: Geometry, pixels: Int) -> Int { (geometry.overlap + 1) * pixels }

    /// **The decoder opened**: its buffers made, then its pass's stage planned over them and `pending`.
    package static func open(_ a: Admitted) async throws -> GraphClips {
        let tiles = a.traced.tiles, inCell = tiles.tile / tiles.sideIn
        let pixels = 3 * a.tiling.height * a.tiling.width
        let buffers = ([Float](repeating: 0, count: tiles.planesIn * a.tiling.height * a.tiling.width / (inCell * inCell)),
                       [Float](repeating: 0, count: a.geometry.overlap * pixels), [Float](repeating: 0, count: pixels))
        let pass = try await tiles.open(a.traced, a.tiling, budget: a.budget, pending: a.pending)
        return GraphClips(pass, a, buffers: buffers)
    }

    /// What the decoder is: its plan under B.
    package var described: String { pass.stage.plan.line }

    /// **The DiT's latent `[C, count, h, w]` to its frames**, each handed to `sink` in order as `[3, H, W]` as the
    /// pipeline's step leaves it (`Latent.picture`: in [0, 1] before the 8-bit rounding, a decoder in ImageNet's scale).
    package func frames(_ latentIn: [Float], count: Int, sink: (Int, [Float]) async throws -> Void) async throws {
        let g = geometry, tiles = pass.t.tiles, tiling = pass.tiling, inCell = tiles.tile / tiles.sideIn
        let plane = tiling.height * tiling.width / (inCell * inCell), channels = tiles.planesIn / g.framesIn
        guard let clips = g.clips(latentFrames: count), latentIn.count == channels * count * plane else {
            throw ProgramError("\(tiles.program): \(latentIn.count) values for [\(channels), \(count), \(plane)] latents, no length of clips")
        }
        let pixels = frame.count, area = pixels / 3
        var written = 0
        for i in 0..<clips {
            // Latent frames step·i ..< step·i + Fᵢ of each channel, normalized as the pipeline (by channel).
            for c in 0..<channels {
                for t in 0..<g.framesIn {
                    let from = (c * count + i * g.step + t) * plane, into = (c * g.framesIn + t) * plane
                    for p in 0..<plane { clip[into + p] = latentIn[from + p] }
                }
            }
            let decoded = try await pass.run(latent.decoded(clip, width: tiling.width / inCell))
            // The clip's frames are laid [3, Fₒ, H, W]: frame f of channel c at (c · Fₒ + f) · area.
            for k in 0..<g.kept {
                let f = g.leading + k
                let fade = i > 0 && k < g.overlap ? Float(k) / Float(g.overlap) : 1
                for c in 0..<3 {
                    let from = (c * g.framesOut + f) * area, into = c * area
                    if fade < 1 {
                        let before = k * pixels + into
                        for p in 0..<area { frame[into + p] = tail[before + p] * (1 - fade) + decoded[from + p] * fade }
                    } else {
                        for p in 0..<area { frame[into + p] = decoded[from + p] }
                    }
                }
                try await emit(written, sink)
                written += 1
            }
            // The next clip's overlap: frames [half + leading, Fₒ) of this one, kept as decoded.
            for k in 0..<g.overlap {
                let f = g.half + g.leading + k
                for c in 0..<3 {
                    let from = (c * g.framesOut + f) * area, into = k * pixels + c * area
                    for p in 0..<area { tail[into + p] = decoded[from + p] }
                }
            }
        }
        for k in 0..<g.overlap {
            for i in 0..<pixels { frame[i] = tail[k * pixels + i] }
            try await emit(written, sink)
            written += 1
        }
    }

    /// `frame` as the pipeline's step leaves it (`GraphVAEDecoder.finish`), handed to `sink` as frame `index`.
    private func emit(_ index: Int, _ sink: (Int, [Float]) async throws -> Void) async throws {
        try GraphVAEDecoder.finish(&frame, latent, truncated: false)
        try await sink(index, frame)
    }

    /// Everything let go.
    package func close() async { await pass.stage.close() }
}

extension GraphVAE {
    /// **Its clips' arithmetic**, a video's VAE (`clips`); a VAE without clips is a broken build here.
    package var geometry: GraphClips.Geometry {
        guard let clips, let tiles = tiled?.decoder else { preconditionFailure("\(decoder.name): no clips") }
        return GraphClips.Geometry(clips, tiles: tiles)
    }

    /// The tiled decoder for frames `height × width` (pixels), at the tiles a call they share.
    private func clipTiles(path: String, height: Int, width: Int) throws -> (GraphTiles, GraphTiles.Traced, Tiling) {
        guard clips != nil, let tiles = tiled?.decoder else { throw ProgramError("\(decoder.name): a VAE without clips") }
        guard latent.cell == (1, 1) else { throw ProgramError("\(decoder.name): clips of a latent laid out again") }
        let tiling = tiles.tiling(height: height, width: width)
        return (tiles, try tiles.traced(path: path, batch: tiling.batch(tiles.most)), tiling)
    }

    /// **Whether the decoder of frames `height × width` (pixels) holds under `budget`**, nothing allocated, over
    /// `pending` bytes its caller will hold beside it: `OverBudget` otherwise. What `GraphClips.open` opens.
    package func admitClips(path: String, height: Int, width: Int, budget: Int, pending: Int = 0) throws -> GraphClips.Admitted {
        let (tiles, traced, tiling) = try clipTiles(path: path, height: height, width: width)
        try tiles.admit(traced, tiling, budget: budget, beside: 4 * GraphClips.held(geometry, pixels: 3 * height * width) + pending)
        return GraphClips.Admitted(traced: traced, tiling: tiling, budget: budget, pending: pending, latent: latent, geometry: geometry)
    }

    /// What `GraphClips.open` would specialize for frames `height × width` under `budget`, nothing allocated.
    package func prepareClips(path: String, height: Int, width: Int, budget: Int) throws -> [Preparation] {
        let (tiles, traced, _) = try clipTiles(path: path, height: height, width: width)
        return try tiles.prepare(traced, budget: budget)
    }
}
