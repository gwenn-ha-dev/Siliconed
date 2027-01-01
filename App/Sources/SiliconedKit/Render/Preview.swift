import CoreGraphics
import Foundation

extension Engine {
    /// **A step's preview: a tiny image of the latent, without a decoder.**
    ///
    /// The principle of ComfyUI and Draw Things: a linear projection of the latent's channels to
    /// RGB, one pixel per latent cell — 64×64 at 512², 128×128 at 1024² (half that in a space
    /// whose cell is 16×16 pixels) — enlarged on display. Two
    /// choices make it useful from the first steps:
    ///
    /// 1. **We show x̂₀, not x_t** — the prediction of the final image, not the noised state. In
    ///    flow matching (`x = (1 − σ)·x₀ + σ·ε`), the derivative `v = dx/dσ = ε − x₀` gives
    ///    `x̂₀ = x − σ·v`. Computed **after** the step's update, it is `x̂₀ = x_{i+1} − σ_{i+1}·v`
    ///    (same value: `x_{i+1} = x_i + (σ_{i+1} − σ_i)·v`) — at the last step, σ = 0 and the
    ///    preview is exactly the final latent. The projection is handed `dx/dσ`, the derivative the
    ///    render's `SolverWalk` steps with: a DiT that returns `−v` has it negated first. Under a
    ///    rule that keeps its own estimate (`SolverWalk.estimate`), that estimate is projected as is.
    ///    Check: the last step's preview against the decoded image (a developer check).
    /// 2. **The coefficients are fitted on our golden tensors**, by least squares, and not copied
    ///    (see `PreviewProjection`).
    ///
    /// **Cost: C × H × W multiply-adds** (262 k at 1024², 16 or 64 channels alike) and a byte array,
    /// against 10 to 38 s of evaluation. **Off by default** (`Request.previews`): without it, nothing is computed or
    /// copied. It works on a read of the latent, never on the latent itself: the denoising's fp32
    /// computation is untouched.
    package struct Preview: Sendable {
        /// The batch image (0 outside a batch) and the evaluation, from 1 to `total`.
        package let image: Int
        package let index: Int
        package let total: Int
        /// The latent grid: one pixel per cell.
        package let height: Int
        package let width: Int
        /// 8-bit RGBA, row by row, opaque alpha, **sRGB** — like `ImageRGB.rgba8()`.
        package let rgba: [UInt8]

        /// The preview as an sRGB `CGImage`, to be enlarged on display (nearest neighbor, or smoothed).
        package func cgImage() -> CGImage { PNG.cgImage(rgba: rgba, height: height, width: width) }
    }
}

/// **The C → RGB projection of a latent space** (the spaces families still declare here; a VAE drawn from its manifest
/// carries its own there, `ModelManifest.VAE.space`, Flux's and Qwen-Image's among them):
/// `rgb = Wᵀ·z + b`, in `[-1, 1]`, then the post-processing of `ImageRGB.rgba8` (`x/2 + 0.5`,
/// clamped, ×255, rounded).
///
/// ## Where the numbers come from — the fitting script
///
/// Least squares C → 3 plus bias, on the (latent, decoded image) pairs of our golden tensors —
/// the image reduced by averaging blocks of the space's factor (8×8, 16×16), one latent cell
/// against one pixel. The latents
/// are in the **model's space** (what the DiT sees): for Flux, *before* `/0.3611 + 0.1159`; for
/// Qwen-Image, *before* `×std + mean`. The script reports the fit's error and that of ComfyUI's
/// coefficients (`latent_formats.py`, `Flux` and `Wan21`) on the same pairs, without copying them.
/// In cross-validation (one pair held out, judged on it), ours reach 26.1 to 30.8 dB on
/// Flux against 25.3 to 28.7 for ComfyUI, and 24.5 to 27.0 dB on Qwen-Image against 23.8 to 26.5
/// — better on nine pairs out of ten, worse by a third of a dB on `krea2-vae-512`. A modest but
/// measured gain; note that the 1024² and 768×512 pairs of a same model are crops of the same
/// image, hence not independent.
package struct PreviewProjection: Sendable, Hashable, Decodable {
    /// `[channel][r, g, b]`, C × 3, one row per channel.
    package let weights: [Float]
    package let bias: [Float]
    /// **Its pixels a side per latent cell**: 1 where the latent is laid out as the space's cells, 2 where the render's
    /// latent is a VAE's grid twice as fine under a 2×2 patch (MiniMax-H3-Image: 24 channels at ×16 under 96 at ×32) — the
    /// preview projects the VAE's channels over its own grid, `cell`² finer than the step's.
    package let cell: Int

    package init(weights: [Float], bias: [Float], cell: Int = 1) {
        precondition(weights.count % 3 == 0 && bias.count == 3, "projection: 3 columns and 3 biases")
        self.weights = weights; self.bias = bias; self.cell = cell
    }

    private enum Keys: String, CodingKey { case weights, bias, cell }

    /// A manifest's (`LatentSpace`): `cell` 1 where it says none; a projection without its three columns refused.
    package init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: Keys.self)
        let weights = try c.decode([Float].self, forKey: .weights), bias = try c.decode([Float].self, forKey: .bias)
        guard weights.count % 3 == 0, bias.count == 3 else {
            throw DecodingError.dataCorruptedError(forKey: .weights, in: c, debugDescription: "projection: 3 columns and 3 biases")
        }
        self.init(weights: weights, bias: bias, cell: try c.decodeIfPresent(Int.self, forKey: .cell) ?? 1)
    }

    package var channels: Int { weights.count / 3 }

    /// **x̂₀ = x − σ·v, projected**, cell by cell. `x` and `v` are `[channels, frames, h, w]`, planar: a video's latent
    /// shows its first frame (`frames` 1: an image's `[channels, h, w]`). `sigma = 0` projects `x` as is.
    package func apply(x: UnsafePointer<Float>, v: UnsafePointer<Float>?, sigma: Float,
                          height: Int, width: Int, frames: Int = 1) -> [UInt8] {
        let plane = height * width, stride = frames * plane
        var rgba = [UInt8](repeating: 255, count: plane * 4)
        for p in 0..<plane {
            var r = bias[0], g = bias[1], b = bias[2]
            for c in 0..<channels {
                var z = x[c * stride + p]
                if let v, sigma != 0 { z -= sigma * v[c * stride + p] }
                r += weights[c * 3] * z; g += weights[c * 3 + 1] * z; b += weights[c * 3 + 2] * z
            }
            for (k, value) in [r, g, b].enumerated() {
                rgba[p * 4 + k] = UInt8(max(0, min(1, value / 2 + 0.5)) * 255 + 0.5)
            }
        }
        return rgba
    }
}
