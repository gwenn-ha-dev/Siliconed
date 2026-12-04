import Foundation

/// **An edit's references, as diffusers 0.43 prepares them** (`modular_pipelines/minimax_h3_image/before_encoder.py`,
/// `encoders.py`): each picture copied twice, once for the VAE and once for the vision tower, never to the render's size.
///
///     picture ─ bound_short_edge [1024, 2048] ─ Lanczos ─ the VAE's copy ─ cropped to cells of 16 ─ encoder ─ sample ─ patches
///             └ bound_short_edge [1024, 1024] ─ Lanczos ─ the vision's copy (`Picture i: ` and its block before the prompt)
///
/// What a port by analogy would miss:
///   - **A short edge within the bounds keeps the picture as it is**, its sides whatever they are: the VAE's copy is then
///     cut at the top left to whole cells of 16 px, and its latent to whole patches of 2 (`MiniMaxH3ImageEditVaeEncoderStep`):
///     the rows the DiT reads are those of a picture up to 31 px smaller, never a resized one.
///   - **Outside them, the nearer bound** for the short edge, both sides then to multiples of 32 by Python's `round` (half
///     to even), PIL's Lanczos (`VaeImageProcessor.resize`).
///   - **The latent is sampled off the request's generator**, each reference in turn, before the image's noise
///     (`MiniMaxH3VAEEncoder.sampled(_:noise:)`); H3's keyframes have a generator of their own.
package enum H3ImageReferences {
    /// `canvas_multiple`: the VAE's 16 times the DiT's patch of 2.
    static let multiple = 32
    /// The VAE's cell, the encoder's crop.
    static let cell = MiniMaxH3ViT.factor
    /// `reference_min_short_edge`, `reference_max_short_edge`; `vision_min_short_edge`, `vision_max_short_edge`.
    package static let vaeBounds = 1024...2048, visionBounds = 1024...1024

    /// **The workaround's picture** (`FamilyTraits.workaround`): black, 32 × 32, the smallest the pipeline takes — read as
    /// any reference, raised to 1024² by `vaeBounds`. The community's: an edit of it renders 2048² without the grainy skin
    /// of the text to image (issue 20; judged at 2048², seed 765866350, 04/12), 1.8 × its time on the mini.
    package static let black = ImageRGB(pixels: [Float](repeating: -1, count: 3 * multiple * multiple), height: multiple, width: multiple)

    /// **The pictures a render reads**: the request's own, or the workaround's black when it asks for it and brings none.
    package static func read(_ references: [ImageRGB], workaround: Bool) -> [ImageRGB] {
        references.isEmpty && workaround ? [black] : references
    }

    /// Their sides, from a request's outline (`RequestOutline`).
    static func sides(_ outline: RequestOutline) -> [(width: Int, height: Int)] {
        outline.references.isEmpty && outline.workaround ? [(black.width, black.height)] : outline.references.map { ($0.width, $0.height) }
    }

    /// **`bound_short_edge`**: the size a picture is resized to for one of its readers.
    package static func bounded(width: Int, height: Int, _ bounds: ClosedRange<Int>) -> (width: Int, height: Int) {
        let short = min(width, height)
        if bounds.contains(short) { return (width, height) }
        let scale = Double(short < bounds.lowerBound ? bounds.lowerBound : bounds.upperBound) / Double(short)
        func side(_ v: Int) -> Int { max(multiple, Int((Double(v) * scale / Double(multiple)).rounded(.toNearestOrEven)) * multiple) }
        return (side(width), side(height))
    }

    /// **`MiniMaxH3ImageEditResizeStep`'s floor**: the pipeline refuses a reference whose smaller side is under a cell of the
    /// canvas.
    package static func check(width: Int, height: Int) throws(EngineError) {
        guard min(width, height) >= multiple else { throw .imageTooSmall(side: min(width, height), minimum: multiple) }
    }

    /// **The vision copy's grid in patches**, from the picture's sides alone: its bounded size (`bounded`), then the
    /// processor's `smart_resize` (`Qwen3VLImages.fitted`) — the grid `copies` then `Qwen3VLImages.pixels` give it.
    package static func visionGrid(width: Int, height: Int) -> (height: Int, width: Int) {
        let copy = bounded(width: width, height: height, visionBounds)
        let fitted = Qwen3VLImages.smartResize(height: copy.height, width: copy.width, factor: Qwen3VLImages.patch * Qwen3VLImages.merge)
        return Qwen3VLImages.grid(height: fitted.height, width: fitted.width)
    }

    /// **`MiniMaxH3ImageEditResizeStep`'s two copies** of an upright picture.
    package static func copies(_ picture: Qwen3VLImages.RGB8) -> (vae: Qwen3VLImages.RGB8, vision: Qwen3VLImages.RGB8) {
        func resized(_ bounds: ClosedRange<Int>) -> Qwen3VLImages.RGB8 {
            let s = bounded(width: picture.width, height: picture.height, bounds)
            return s == (picture.width, picture.height) ? picture : PillowResample.lanczos(picture, width: s.width, height: s.height)
        }
        return (resized(vaeBounds), resized(visionBounds))
    }

    /// The VAE's copy cut at the top left to whole cells: `[H, W, 3]` bytes, its sides.
    package static func cells(_ copy: Qwen3VLImages.RGB8) -> (rgb: [UInt8], height: Int, width: Int) {
        let (h, w) = (copy.height / cell * cell, copy.width / cell * cell)
        var rgb = [UInt8](repeating: 0, count: 3 * h * w)
        for y in 0..<h { for x in 0..<(3 * w) { rgb[3 * w * y + x] = copy.bytes[3 * copy.width * y + x] } }
        return (rgb, h, w)
    }

    /// A sampled latent `[24, lh, lw]` cut to whole patches (the bottom row and the right column of an odd side dropped):
    /// the condition latent and its sides.
    package static func patched(_ latent: [Float], height lh: Int, width lw: Int) -> (latent: [Float], height: Int, width: Int) {
        let (h, w) = (lh / 2 * 2, lw / 2 * 2), c = latent.count / (lh * lw)
        if (h, w) == (lh, lw) { return (latent, h, w) }
        var out = [Float](repeating: 0, count: c * h * w)
        for ch in 0..<c { for y in 0..<h { for x in 0..<w { out[(ch * h + y) * w + x] = latent[(ch * lh + y) * lw + x] } } }
        return (out, h, w)
    }
}
