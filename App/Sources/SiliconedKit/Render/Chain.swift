import Foundation
import os

// **The API: closed modules, typed wires, a chain that refuses to be wired wrongly.**
//
// A render is always the same sequence of stages — text, [image encoding,] denoising, decoding —
// and what distinguishes one model from another is *which* module occupies each stage. This
// file names the stages (four protocols), what flows between them (`TextFormat`, `Latent`,
// `ImageRGB`) and the wiring rule: **two modules connect only if the wire is of the same type**.
// Text encoded for Anima does not condition Krea 2's DiT, a Flux VAE latent is not decoded with
// Qwen-Image's — and `Chain` refuses it at construction, not after a minute of encoder.
//
// The system is **closed** (the Reason vision, not ComfyUI): the modules are the repository's,
// ported and verified here. The protocols are open to the package so a caller can compose its chains, not so
// it can write new links.
//
// What does not change, and must be read as a constraint: **each stage lives in its own scope**.
// A module builds its model, computes, and returns its memory on exit; the next stage begins only
// afterwards. That is what keeps a render under the machine's budget.

// ── the wires ──────────────────────────────────────────────────────────────────────────────

/// **What a text encoder produces, and therefore what a denoiser accepts.** Two formats are equal
/// only if they have the same name: the name describes the encoder, the layer taken and the shape.
package struct TextFormat: Hashable, Sendable, CustomStringConvertible {
    package let name: String
    /// **The text stage reads the reference images too** (`ModelManifest.Text.Vision`): the encoder sees them
    /// with the prompt, and the denoiser expects the slots they left in the sequence.
    package let readsImages: Bool
    /// How its prompt names an image it reads (`ImageCitation`): the label its template puts in front of each.
    package let citation: ImageCitation
    package init(_ name: String, readsImages: Bool = false, citation: ImageCitation = .tag) {
        self.name = name; self.readsImages = readsImages; self.citation = citation
    }
    package var description: String { name }
}

/// **How a prompt names the images its encoder reads**: Qwen's `<image1>` (its edit-prompt rewriter writes it literally,
/// `QwenLM/Qwen-Image-2.1@1993c3a4`, `prompt_rewrite/prompts/system_prompt_edit.txt:59`), MiniMax's `<Picture 1>` ("the
/// prompt refers to them in order as `<Picture 1>`, `<Picture 2>`", diffusers 0.43, `minimax_h3_image`; its README).
package enum ImageCitation: String, Codable, Sendable {
    case tag, picture
    /// Image `n`, from 1.
    package func name(_ n: Int) -> String { self == .tag ? "<image\(n)>" : "<Picture \(n)>" }
}

/// **A latent's space**: the VAE that defined it. The same number of channels does not mean the
/// same space — Flux and Qwen-Image both have sixteen channels and do not decode each other. A VAE drawn from its
/// manifest reads it there (`ModelManifest.VAE.space`).
package struct LatentSpace: Hashable, Sendable, CustomStringConvertible, Decodable {
    package let name: String
    package let channels: Int
    /// Pixels per latent cell, along one side.
    package let factor: Int
    /// The projection a step's preview draws the latent with (`PreviewProjection`), fitted on this space.
    package let preview: PreviewProjection
    /// Whether the pipeline draws its noise a cell after the other, all the channels of each (`[h · w, channels]`), not a
    /// channel after the other: the same draws elsewhere, so another image of the same seed.
    package let noiseByCell: Bool
    package var description: String { name }

    package init(name: String, channels: Int, factor: Int, preview: PreviewProjection, noiseByCell: Bool = false) {
        (self.name, self.channels, self.factor, self.preview, self.noiseByCell) = (name, channels, factor, preview, noiseByCell)
    }

    private enum Keys: String, CodingKey { case name, channels, factor, preview, noiseByCell }

    /// A space whose projection does not read its channels is refused (a broken manifest).
    package init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: Keys.self)
        self.init(name: try c.decode(String.self, forKey: .name), channels: try c.decode(Int.self, forKey: .channels),
                  factor: try c.decode(Int.self, forKey: .factor), preview: try c.decode(PreviewProjection.self, forKey: .preview),
                  noiseByCell: try c.decodeIfPresent(Bool.self, forKey: .noiseByCell) ?? false)
        guard preview.channels * preview.cell * preview.cell == channels else {
            throw DecodingError.dataCorruptedError(forKey: .preview, in: c,
                                                   debugDescription: "\(name): a projection of \(preview.channels) channels for \(channels)")
        }
    }
}

/// A planar latent `[channels, height, width]`, and the space that gives it meaning.
package struct Latent: Sendable {
    package let space: LatentSpace
    package let height: Int
    package let width: Int
    package var values: [Float]

    package init(space: LatentSpace, height: Int, width: Int, values: [Float]) {
        self.space = space; self.height = height; self.width = width; self.values = values
    }

    /// The starting noise: **`torch.randn` on the CPU, to the bit** (`TorchNoise`), so a seed
    /// gives diffusers' image. It is drawn in planar order `[channels, height, width]`, which is the order each
    /// pipeline draws its tensor in (`(1, 1, 64, h, w)` Qwen-Image-2.1, `(1, 16, h, w)` Z-Image and Krea 2 — Krea 2
    /// packs it afterwards —, `(1, 16, 1, h, w)` Anima, `(1, 128, h, w)` MOSS-Image), but where the space says otherwise (`noiseByCell`: `(1, h · w, 128)`, Ideogram 4.6): a square yields the same bits as
    /// before rectangles arrived. Every space has at least 16 channels, so a latent always takes the block path.
    package static func noise(_ space: LatentSpace, height: Int, width: Int, seed: UInt64) -> Latent {
        var values = [Float](repeating: 0, count: space.channels * height * width)
        var noise = TorchNoise(seed: seed)
        values.withUnsafeMutableBufferPointer { noise.fill($0.baseAddress!, count: $0.count) }
        return Latent(space: space, height: height, width: width, values: space.noiseByCell ? planes(tokens: values, channels: space.channels) : values)
    }
}

extension Latent {
    /// **Planes `[C, n]` to tokens `[n, C]`**, row-major: a latent as a sequence reads it (diffusers' `_pack_latents`
    /// without a patch).
    package static func tokens(planes: [Float], channels: Int) -> [Float] {
        let n = planes.count / channels
        var out = [Float](repeating: 0, count: planes.count)
        for t in 0..<n { for c in 0..<channels { out[t * channels + c] = planes[c * n + t] } }
        return out
    }

    /// **Tokens `[n, C]` back to planes `[C, n]`** (`_unpack_latents` without a patch).
    package static func planes(tokens: [Float], channels: Int) -> [Float] {
        let n = tokens.count / channels
        var out = [Float](repeating: 0, count: tokens.count)
        for t in 0..<n { for c in 0..<channels { out[c * n + t] = tokens[t * channels + c] } }
        return out
    }
}

/// `[3, height, width]`, planar, in `[-1, 1]` — what `png()` and `cgImage()` read, and what an
/// image encoder receives. Reading a file or a `CGImage` and fitting to the format:
/// `ImageToImage.swift`.
///
/// **An image with transparency carries it twice**: `pixels` is always the image laid over white
/// (what a VAE of three planes reads), and `rgba` the source's own bytes, unpremultiplied, alpha
/// included — what a VAE of four planes reads, as a pipeline that hands its references in RGBA
/// (`ImageRGB.planes`). An opaque image has no `rgba`: nothing changes for it.
package struct ImageRGB: Sendable, Equatable {
    package let pixels: [Float]
    package let height: Int
    package let width: Int
    /// `[height, width, 4]` interleaved 8-bit RGBA, **straight** (not premultiplied: a transparent
    /// pixel keeps its colour), when some pixel's alpha is under 255; `nil` for an opaque image.
    package let rgba: [UInt8]?

    package init(pixels: [Float], height: Int, width: Int) {
        self.init(pixels: pixels, height: height, width: width, rgba: nil)
    }

    package init(pixels: [Float], height: Int, width: Int, rgba: [UInt8]?) {
        precondition(height > 0 && width > 0, "ImageRGB: \(width)×\(height), an empty image")
        precondition(pixels.count == 3 * height * width,
                     "ImageRGB: \(pixels.count) values for 3 × \(height) × \(width)")
        precondition(rgba.map { $0.count == 4 * height * width } ?? true, "ImageRGB: RGBA of another size")
        self.pixels = pixels; self.height = height; self.width = width; self.rgba = rgba
    }
}

extension ImageRGB {
    /// **The picture as a VAE's encoder of `count` planes reads it**, `[count, H, W]` in [−1, 1]: 3, `pixels`; 4, RGBA, an
    /// opaque picture with an alpha of +1 (255 → `255/255 · 2 − 1`), one with transparency its straight `rgba` planes,
    /// each byte `b/255 · 2 − 1` — nothing composited.
    package func planes(_ count: Int) -> [Float] {
        guard count == 4 else { return pixels }
        let plane = height * width
        guard let bytes = rgba else { return pixels + [Float](repeating: 1, count: plane) }
        var planes = [Float](repeating: 0, count: 4 * plane)
        for p in 0..<plane { for c in 0..<4 { planes[c * plane + p] = Float(bytes[p * 4 + c]) / 255 * 2 - 1 } }
        return planes
    }

    /// Interleaved 8-bit RGB: `round((x + 1)/2 · 255)`, the exact inverse of `x/255 · 2 − 1` on 8-bit sources — what a
    /// reference pipeline's PIL picture is.
    package var rgb8: Qwen3VLImages.RGB8 {
        let plane = width * height
        var bytes = [UInt8](repeating: 0, count: 3 * plane)
        for c in 0..<3 {
            for p in 0..<plane {
                let v = (pixels[c * plane + p] + 1) / 2 * 255
                bytes[p * 3 + c] = UInt8(max(0, min(255, v.rounded())))
            }
        }
        return Qwen3VLImages.RGB8(bytes: bytes, width: width, height: height)
    }
}

/// What a denoiser announces before starting: where it starts, how many evaluations.
package struct DenoisingPlan: Sendable, Codable {
    /// The first step executed of the full schedule: 0 in txt2img, `t_start` in img2img.
    package let startStep: Int
    /// The starting σ, `σ[startStep]`: 1 in txt2img.
    package let startSigma: Float
    /// The evaluations actually paid for, from the starting step to the end.
    package let evaluations: Int
}

// ── the modules ─────────────────────────────────────────────────────────────────────────────

/// The text stage: a prompt goes in, a text of its `output` format comes out. It returns its memory on exit.
package protocol TextModule: Sendable {
    var output: TextFormat { get }
}

/// The denoising stage: it turns noise — or a noised image — into a latent, under a text of its
/// format.
///
/// **The starting step** (`start`) is the whole of img2img on the denoiser's side: it unrolls its
/// full schedule, computed for `step` (shift and μ included), but executes only steps
/// `start … step − 1`. The latent it receives is already noised to `σ[start]` (`Latent.start`).
package protocol DenoisingModule: Sendable {
    /// The identifier of the model whose DiT it carries (`z-image`, `anima`, `krea2`), as a render and a refusal name it.
    var model: String { get }
    var entry: TextFormat { get }
    var space: LatentSpace { get }
    var defaultSteps: Int { get }
    /// **The published pipeline it renders by**: its σ for each number of steps, what the denoiser is told, its
    /// guidance and its prompt's template (`PublishedPipeline`).
    var pipeline: PublishedPipeline { get }
    /// **Whether it reads reference images** (editing). A reference is not a starting point (img2img): it enters the
    /// sequence, next to the generated image, and the denoiser re-reads it at each layer. No count bounds them: the
    /// published pipelines take any, and a render is refused only past its encoder's longest sequence or memmax.
    var readsReferences: Bool { get }
    /// **The reference images as this denoiser reads them**, prepared once for the whole render: the
    /// text stage (if it reads images) and the image encoder receive this same copy. By default,
    /// as given (a denoiser without references never receives any).
    func preparedReferences(_ images: [ImageRGB]) throws -> [ImageRGB]
    /// **The format of an edit whose request names none**, from its first reference's size. By
    /// default the reference's own size under 1024² (its ratio kept), raised to the floor and kept
    /// under the area cap.
    func editFormat(referenceWidth: Int, referenceHeight: Int) -> (width: Int, height: Int)
    /// **The largest area the app edits at**, in pixels: `editFormat`'s result is capped to it, a format asked beyond it
    /// refused (the command line's). By default 1024²: Qwen-Image-2.1 renders 1024×1536 with three references, but in
    /// 523 s; its own rule already lands near 1 megapixel at image 1's proportions.
    var editingSurface: Int { get }
    /// Whether the denoiser starts from an encoded image (img2img). By default yes; a pipeline
    /// without img2img (Qwen-Image-2.1) says no, and the chain then offers no image entry.
    var acceptsStartImage: Bool { get }
    /// **Whether its starting image is a frame it holds** — a video's first frame, encoded once and held beside the
    /// generated rows at every step — rather than a latent it starts from (img2img): no strength, every step run. By
    /// default no.
    var holdsStartImage: Bool { get }
    /// The update rules its sampler walks (`Solver`). By default Euler alone: the chain refuses
    /// another before any computation rather than render Euler under another name.
    var solvers: [Solver] { get }
    /// **Whether its DiT runs the unconditional pass** its pipeline's guidance combines (`PublishedPipeline.Guidance`):
    /// by default no, and a request that turns the guidance on is refused.
    var guides: Bool { get }
    /// **The guidance scale of a request that names none**: the model's own (a published pipeline's default for a model
    /// rendered at its published steps, the neutral scale for a distilled one). By default none: no guidance.
    var defaultGuidance: Double? { get }
}

/// The image encoding stage (img2img): an image in the render's format goes in, a latent of its
/// space comes out — normalized as the denoiser expects. It returns its memory on exit.
package protocol ImageEncodingModule: Sendable {
    var space: LatentSpace { get }
}

/// The decoding stage: a latent of its space goes in, an image comes out.
package protocol DecodingModule: Sendable {
    var space: LatentSpace { get }
}

package extension DenoisingModule {
    var readsReferences: Bool { false }
    var editingSurface: Int { 1024 * 1024 }
    func preparedReferences(_ images: [ImageRGB]) throws -> [ImageRGB] { images }
    func editFormat(referenceWidth: Int, referenceHeight: Int) -> (width: Int, height: Int) {
        Self.ownFormat(referenceWidth: referenceWidth, referenceHeight: referenceHeight)
    }

    /// **The reference's own size under 1024²**, its ratio kept, raised to the floor and kept under the area cap:
    /// `editFormat` by default.
    static func ownFormat(referenceWidth: Int, referenceHeight: Int) -> (width: Int, height: Int) {
        // The area brought under 1024² at the reference's ratio, each side floored to the multiple.
        let m = Format.multiple
        let scale = min(1, (Double(1024 * 1024) / Double(referenceWidth * referenceHeight)).squareRoot())
        var (w, h) = (max(Format.minimumSide, Int(Double(referenceWidth) * scale) / m * m),
                      max(Format.minimumSide, Int(Double(referenceHeight) * scale) / m * m))
        // Raising the short side to the floor can push a long strip past the edit's area (10:1 gave
        // 3232×512): the long side gives way, as in Qwen-Image-2.1's rule.
        if w * h > Format.editSurface {
            if w >= h { w = Format.editSurface / h / Format.multiple * Format.multiple }
            else { h = Format.editSurface / w / Format.multiple * Format.multiple }
        }
        return (w, h)
    }
    var acceptsStartImage: Bool { true }
    var holdsStartImage: Bool { false }
    var solvers: [Solver] { [.euler] }
    var guides: Bool { false }
    var defaultGuidance: Double? { nil }

    /// **The guidance scale a render combines at**, from the request's (`nil`: the model's own): nil where it needs a
    /// single call — the pipeline has no guidance, or the scale is its neutral one (`Combination.neutral`). A scale
    /// that asks the unconditional pass of a denoiser that does not run it (`guides`), or no finite scale, is refused.
    func guidance(_ asked: Double?) throws -> Double? {
        guard let g = asked ?? defaultGuidance else { return nil }
        let with = pipeline.guidance.with
        guard g.isFinite, let neutral = with.neutral else { throw Request.Failure.guidance(g, model: model) }
        guard g != neutral else { return nil }
        guard guides else { throw Request.Failure.guidance(g, model: model) }
        return g
    }

    /// The step counts there is a schedule for: what `--steps` takes, and what a lender publishes.
    var scheduledSteps: [Int] { (1...Request.maximumSteps).filter(walks) }

    /// Whether a render of `steps` steps has a schedule: a walk of its pipeline.
    private func walks(_ steps: Int) -> Bool {
        (1...Request.maximumSteps).contains(steps) && pipeline.asked(steps: steps) != nil
    }

    /// **What the denoiser refuses before any computation**: a step count without a schedule (`walks`), a starting
    /// image (img2img) when it takes none.
    func check(steps: Int, startImage: Bool) throws {
        guard walks(steps) else {
            let allowed = scheduledSteps
            throw EngineError.invalidSteps(steps: steps, allowed: allowed.count == Request.maximumSteps ? [] : allowed)
        }
        if startImage, !acceptsStartImage { throw EngineError.imageToImageUnsupported(model: model) }
    }

    /// **The full schedule of `steps` steps** for a picture of `height` × `width` pixels: `steps + 1` σ values, ending
    /// in 0, the published pipeline's. It does not depend on the strength — img2img slices it, it does not recompute it.
    /// A count `check(steps:)` refuses has none.
    func sigmas(steps: Int, height: Int, width: Int) -> [Float] {
        guard let sigmas = pipeline.sigmas(steps: steps, height: height, width: width) else { fatalError("\(steps) steps, refused by check(steps:)") }
        return sigmas
    }

    /// **The evaluations of a render of `steps` steps from step `start`**: one a step, every step moving the latent.
    /// `height`, `width`: the latent grid, not the pixels.
    func plan(height: Int, width: Int, steps: Int, start: Int) -> DenoisingPlan {
        let sigmas = sigmas(steps: steps, height: height * space.factor, width: width * space.factor)
        return DenoisingPlan(startStep: start, startSigma: sigmas[start], evaluations: steps - start)
    }
}

// ── the chain ───────────────────────────────────────────────────────────────────────────────

/// **Three modules wired, plus the image encoder if there is one — and verified wirable.**
///
/// The encoder is optional **in the type** (a chain without it only does txt2img) and present in
/// every `Model` of the catalog. Its wire is the same as the decoder's: it must speak the
/// denoiser's space.
package struct Chain: Sendable {
    package let text: any TextModule
    package let denoising: any DenoisingModule
    package let decoding: any DecodingModule
    package let encoding: (any ImageEncodingModule)?

    package enum Failure: Error, CustomStringConvertible {
        case incompatibleText(output: TextFormat, entry: TextFormat)
        case latentIncompatible(output: LatentSpace, entry: LatentSpace)
        case imageIncompatible(output: LatentSpace, entry: LatentSpace)
        package var description: String {
            switch self {
            case let .incompatibleText(output, entry):
                return "wire refused: the text comes out as « \(output) », the denoiser expects « \(entry) »"
            case let .latentIncompatible(output, entry):
                return "wire refused: the denoiser returns a latent of \(output), the decoder expects \(entry)"
            case let .imageIncompatible(output, entry):
                return "wire refused: the image encoder returns a latent of \(output), the denoiser expects \(entry)"
            }
        }
    }

    package init(text: any TextModule, denoising: any DenoisingModule,
                decoding: any DecodingModule, encoding: (any ImageEncodingModule)? = nil) throws(EngineError) {
        guard text.output == denoising.entry else {
            throw EngineError(Failure.incompatibleText(output: text.output, entry: denoising.entry))
        }
        guard denoising.space == decoding.space else {
            throw EngineError(Failure.latentIncompatible(output: denoising.space, entry: decoding.space))
        }
        if let encoding, encoding.space != denoising.space {
            throw EngineError(Failure.imageIncompatible(output: encoding.space, entry: denoising.space))
        }
        self.text = text; self.denoising = denoising; self.decoding = decoding
        self.encoding = encoding
    }

    /// **Whether the chain starts from an image** (img2img): an image encoder, and a denoiser that starts from one. What an
    /// app offers a starting image for; an editing reference is the denoiser's (`DenoisingModule.readsReferences`).
    package var acceptsStartImage: Bool { encoding != nil && denoising.acceptsStartImage }
}
