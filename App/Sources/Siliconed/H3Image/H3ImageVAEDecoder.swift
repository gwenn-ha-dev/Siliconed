import CoreAI
import Foundation
import Metal
import SiliCore

/// **MiniMax-H3-Image's VAE decoder, tiled as published**: the DiT's latent to the picture, as diffusers 0.43 runs
/// `AutoencoderKLMiniMaxH3Image._decode` and the pipeline's decode step around it (`autoencoder_kl_minimax_h3_image.py`,
/// `modular_pipelines/minimax_h3_image/decoders.py`): the ViT decoder the video's shares (`MiniMaxH3ViTDecoder`) on one
/// frame, then `· pixel_std + pixel_mean`, clamped to [0, 1].
///
/// What only the image's has: **the pipeline truncates to 8 bits** where the image processor rounds (`decoders.py`):
/// `pixels` hands values that the app's rounding brings back to the truncated bytes.
package final class H3ImageVAEDecoder {
    private let decoder: MiniMaxH3ViTDecoder
    /// The picture, made before the stage's plan and counted in its floor (`MiniMaxH3ViT.held`).
    private var picture: [Float]

    private init(_ decoder: MiniMaxH3ViTDecoder, picture: [Float]) { (self.decoder, self.picture) = (decoder, picture) }

    /// The decoder of latents `latentHeight × latentWidth` from the VAE at `path`, its stage planned under `budget`.
    package static func open(path: String, latentHeight: Int, latentWidth: Int, budget: Int) async throws -> H3ImageVAEDecoder {
        let picture = [Float](repeating: 0, count: MiniMaxH3ViT.h3Image.clipValues(latentHeight: latentHeight, latentWidth: latentWidth))
        let decoder = try await MiniMaxH3ViTDecoder.open(.h3Image, path: path, latentHeight: latentHeight, latentWidth: latentWidth, budget: budget)
        return H3ImageVAEDecoder(decoder, picture: picture)
    }

    /// What the decoder is: its plan under B.
    package var described: String { decoder.described }
    package var stage: SiliCore.Stage { decoder.stage }

    /// **The DiT's latent `[24, h, w]` to the picture `[3, 16h, 16w]` in [0, 1]**, before the pipeline's 8-bit
    /// truncation: what the check judges.
    package func picture(_ latent: [Float]) async throws -> [Float] {
        try await decoder.clip(latent, count: 1, start: 0, into: &picture)
        // `· pixel_std + pixel_mean`, clamped.
        let pixels = picture.count / 3
        picture.withUnsafeMutableBufferPointer { p in
            for ch in 0..<3 {
                let (s, m) = (MiniMaxH3ViT.pixelStd[ch], MiniMaxH3ViT.pixelMean[ch])
                for i in 0..<pixels { p[ch * pixels + i] = min(max(p[ch * pixels + i] * s + m, 0), 1) }
            }
        }
        return picture
    }

    /// **The picture as the app writes it**: `picture`'s values truncated to 8 bits as the pipeline truncates them, in
    /// [−1, 1], so that the PNG's rounding (`ImagePNG`) gives back the truncated bytes.
    /// In place in the one picture the stage's plan counts (`MiniMaxH3ViT.held`): a mapped copy would be a second one,
    /// 201 MB at 4096².
    package func pixels(_ latent: [Float]) async throws -> [Float] {
        _ = try await picture(latent)
        picture.withUnsafeMutableBufferPointer { p in
            for i in p.indices { p[i] = 2 * (Float(UInt8(min(max(p[i], 0), 1) * 255)) / 255) - 1 }
        }
        return picture
    }

    /// Everything let go.
    package func close() async { await decoder.close() }
}

extension MiniMaxH3ViT {
    /// **The image's decoder** (`vae/config.json`'s `decoder`): 24 blocks of 1024 (16 heads, a SwiGLU of 4096), the
    /// RoPE on (h, w) over 32 of each head's 64 channels, one frame a tile; at most 16 tiles a call, 4 176 rows.
    package static let h3Image = MiniMaxH3ViT(name: "MiniMax-H3-Image's VAE decoder", width: 1024, heads: 16, hidden: 4096,
                                              depth: 24, frames: 1, patchT: 1, rotated: 32, batch: 16)
}

// MARK: - The render's decoder

/// **The decoder as a render opens it** (`RenderLoop`): judged before the DiT, opened beside its last evaluation. The
/// render's grid is the DiT's, a cell of 32 px (`LatentSpace.h3Image`); the VAE's latent is twice as fine, `[24, 2h, 2w]`,
/// the layout the DiT writes and reads.
extension H3ImageVAEDecoder: LatentDecoder {
    package struct Admitted: Sendable {
        let path: String, latentHeight: Int, latentWidth: Int, budget: Int
    }

    /// The VAE's latent of the DiT's grid `height × width`: what admission, opening and preparation all decode.
    static func latent(height: Int, width: Int) -> (height: Int, width: Int) { (2 * height, 2 * width) }

    package static func admit(path: String, latentHeight: Int, latentWidth: Int, budget: Int) throws -> Admitted {
        let (h, w) = latent(height: latentHeight, width: latentWidth)
        // Over the floor the DiT gives back, plus what the CPU holds beside the stage: made before its plan.
        try MiniMaxH3ViT.h3Image.admit(path: path, latentHeight: h, latentWidth: w, budget: budget, floor: Stage.restingFloor())
        return Admitted(path: path, latentHeight: h, latentWidth: w, budget: budget)
    }

    package static func open(_ a: Admitted) async throws -> H3ImageVAEDecoder {
        try await open(path: a.path, latentHeight: a.latentHeight, latentWidth: a.latentWidth, budget: a.budget)
    }

    /// The same at every size whose tiles share alike (`MiniMaxH3ViT.prepare`): one batch of tiles, of the latent `admit`
    /// decodes — prepared on the DiT's grid, half as fine, the render compiled its batch (`h3-image prepared`, 05/12/2026).
    package static func prepare(path: String, latentHeight: Int, latentWidth: Int, budget: Int) throws -> [Preparation] {
        let (h, w) = latent(height: latentHeight, width: latentWidth)
        return try MiniMaxH3ViT.h3Image.prepare(path: path, latentHeight: h, latentWidth: w, budget: budget)
    }
}
