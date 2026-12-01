import Foundation
import SiliCore

/// **MiniMax-H3's video VAE decoder, cut in clips and tiled as published**: the DiT's latent `[24, 5n + 2, h, w]` to
/// its 17n + 5 frames, as diffusers 0.43 runs `AutoencoderKLMiniMaxH3._decode` and the pipeline's decode step around it
/// (`autoencoder_kl_minimax_h3.py`, `modular_pipelines/minimax_h3/decoders.py`): the ViT decoder the image's shares
/// (`MiniMaxH3ViTDecoder`) on clips of 7 latent frames, then `· pixel_std + pixel_mean`, clamped to [0, 1].
///
///     clip i: latent frames 5i ..< 5i + 7 ─ the ViT, tiled ─ 28 frames ─ [3 ..< 20] kept, [23 ..< 28] the overlap
///     frames: clip 0's 17, then each next clip's first 5 cross-faded with the overlap before it, …, the last overlap
///
/// What a port by analogy would miss:
///   - **The encoder's clips are 17 frames, 5 latent frames, 3 of them dropped** (`clip_length` 17, `token_drop` 3):
///     the decoder reads 7 latent frames a clip (5 + the 2 the next clip also reads), starting every 5, and drops the 3
///     leading pixel frames of each half (`frame_pre_padding`, 17 not being a multiple of 4).
///   - **The cross-fade is linear over 5 frames** (`frame_overlap`), weights `k / 5` toward the new clip in f32, before
///     the pixels' scale; the clamp comes after it, so the fade is never of clamped values.
///   - **5n + 2 latent frames need no padding**: the pipeline's tail repetition (`pad_tokens`) is never reached by the
///     lengths it accepts (17n + 5 frames), so it is not written.
///
/// The frames go to `sink` one by one as they are final, `[3, H, W]` in [0, 1] before the 8-bit rounding: a clip and
/// an overlap held, never the whole video (124 frames of 768 × 1344 would be 1.5 GB in f32).
package final class H3VAEDecoder {
    /// The clip: 7 latent frames of 4 pixel frames (`vae/config.json`: 36 blocks of 2048, 32 heads, a SwiGLU of 8192,
    /// the RoPE on (t, h, w) over 48 of 64 channels); at most 5 tiles a call, 8 985 rows. The landscapes and portraits H3
    /// offers tile a clip in 15 (5 × 3): three full calls of 5, where 4 a call made four with a slot computed and not
    /// read, 1/16 of the decoder (27/11, 1024 × 512 × 124: 28 calls of 1.94 s, 54.3 s); its squares in 16, four calls of 4
    /// (`MiniMaxH3ViT.batch(tiles:)`).
    package static let vit = MiniMaxH3ViT(name: "MiniMax-H3's video VAE decoder", width: 2048, heads: 32, hidden: 8192,
                                          depth: 36, frames: 7, patchT: 4, rotated: 48, batch: 5)
    /// `tokens_chunk_size`: a clip starts every 5 latent frames; `frame_pre_padding`, `frame_overlap`.
    static let step = 5, leading = 3, overlap = 5
    /// A clip's pixel frames kept before its overlap: `5 · 4 − 3`.
    static let kept = step * 4 - leading

    private let decoder: MiniMaxH3ViTDecoder
    /// The clip as decoded, the overlap of the clip before, one frame as the sink reads it: made before the stage's
    /// plan and counted in its floor (`held`).
    private var clip: [Float], tail: [Float], frame: [Float]

    private init(_ decoder: MiniMaxH3ViTDecoder, buffers: (clip: [Float], tail: [Float], frame: [Float])) {
        self.decoder = decoder
        (clip, tail, frame) = buffers
    }

    /// The frames of `latentFrames` latent frames (5n + 2): 17n + 5.
    package static func frames(latentFrames: Int) -> Int {
        precondition(latentFrames >= 7 && latentFrames % step == 2, "h3 vae: \(latentFrames) latent frames are not 5n + 2")
        return (latentFrames - 2) / step * 17 + 5
    }

    /// What the CPU holds beside the stage at `latentHeight × latentWidth`, in floats: the shared decoder's, the overlap
    /// and one frame.
    static func held(latentHeight: Int, latentWidth: Int) -> Int {
        let pixels = 3 * latentHeight * MiniMaxH3ViT.factor * latentWidth * MiniMaxH3ViT.factor
        return vit.held(latentHeight: latentHeight, latentWidth: latentWidth) + (overlap + 1) * pixels
    }

    /// The decoder of latents `latentHeight × latentWidth` from the VAE at `path`, its stage planned under `budget` over
    /// `pending` bytes the caller will hold beside it, not allocated yet (the movie its frames go to, `Movie.held`).
    package static func open(path: String, latentHeight: Int, latentWidth: Int, budget: Int, pending: Int) async throws -> H3VAEDecoder {
        let pixels = 3 * latentHeight * MiniMaxH3ViT.factor * latentWidth * MiniMaxH3ViT.factor
        let buffers = ([Float](repeating: 0, count: vit.clipValues(latentHeight: latentHeight, latentWidth: latentWidth)),
                       [Float](repeating: 0, count: overlap * pixels), [Float](repeating: 0, count: pixels))
        let decoder = try await MiniMaxH3ViTDecoder.open(vit, path: path, latentHeight: latentHeight, latentWidth: latentWidth, budget: budget,
                                                         pending: pending)
        return H3VAEDecoder(decoder, buffers: buffers)
    }

    /// Whether the decoder holds under `budget` over the floor the render gives back (`Layers.admit`), `pending` bytes
    /// beside it as `open` counts them.
    package static func admit(path: String, latentHeight: Int, latentWidth: Int, budget: Int, pending: Int) throws {
        let extra = held(latentHeight: latentHeight, latentWidth: latentWidth) - vit.held(latentHeight: latentHeight, latentWidth: latentWidth)
        try vit.admit(path: path, latentHeight: latentHeight, latentWidth: latentWidth, budget: budget,
                      floor: Stage.restingFloor() + 4 * extra + pending)
    }

    /// What `open` would specialize at latents `latentHeight × latentWidth` under `budget` (`MiniMaxH3ViT.prepare`).
    package static func prepare(path: String, latentHeight: Int, latentWidth: Int, budget: Int) throws -> [Preparation] {
        try vit.prepare(path: path, latentHeight: latentHeight, latentWidth: latentWidth, budget: budget)
    }

    /// What the decoder is: its plan under B.
    package var described: String { decoder.described }
    package var stage: SiliCore.Stage { decoder.stage }

    /// **The DiT's latent `[24, count, h, w]` to its frames**, each handed to `sink` in order as `[3, 16h, 16w]` in
    /// [0, 1], before the pipeline's 8-bit rounding: what the check judges and the movie writes.
    package func frames(_ latent: [Float], count: Int, sink: (Int, [Float]) async throws -> Void) async throws {
        let clips = (count - 2) / Self.step, pixels = frame.count
        precondition(Self.frames(latentFrames: count) == clips * Self.kept + Self.overlap)
        var written = 0
        for i in 0..<clips {
            try await decoder.clip(latent, count: count, start: i * Self.step, into: &clip)
            // The clip's frames are laid [3, 28, H, W]: frame f of channel c at (c · 28 + f) · pixels.
            let perChannel = Self.vit.pixelFrames * pixels / 3, plane = pixels / 3
            for k in 0..<Self.kept {
                let f = Self.leading + k
                let fade = i > 0 && k < Self.overlap ? Float(k) / Float(Self.overlap) : 1
                for c in 0..<3 {
                    let from = c * perChannel + f * plane, into = c * plane
                    if fade < 1 {
                        let before = (k * 3 + c) * plane
                        for p in 0..<plane { frame[into + p] = tail[before + p] * (1 - fade) + clip[from + p] * fade }
                    } else {
                        for p in 0..<plane { frame[into + p] = clip[from + p] }
                    }
                }
                try await emit(written, sink)
                written += 1
            }
            // The next clip's overlap: frames [23, 28) of this one, kept as decoded.
            for k in 0..<Self.overlap {
                let f = Self.step * 4 + Self.leading + k
                for c in 0..<3 {
                    let from = c * perChannel + f * plane, into = (k * 3 + c) * plane
                    for p in 0..<plane { tail[into + p] = clip[from + p] }
                }
            }
        }
        for k in 0..<Self.overlap {
            for i in 0..<pixels { frame[i] = tail[k * pixels + i] }
            try await emit(written, sink)
            written += 1
        }
    }

    /// `frame` scaled to the pixels (`· pixel_std + pixel_mean`, clamped), handed to `sink` as frame `index`.
    private func emit(_ index: Int, _ sink: (Int, [Float]) async throws -> Void) async throws {
        let plane = frame.count / 3
        frame.withUnsafeMutableBufferPointer { p in
            for c in 0..<3 {
                let (s, m) = (MiniMaxH3ViT.pixelStd[c], MiniMaxH3ViT.pixelMean[c])
                for i in 0..<plane { p[c * plane + i] = min(max(p[c * plane + i] * s + m, 0), 1) }
            }
        }
        try await sink(index, frame)
    }

    /// Everything let go.
    package func close() async { await decoder.close() }
}
