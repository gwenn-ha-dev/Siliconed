// MiniMax-H3-Image as the app reads it: its modules, its published files, its sheet, its traits.

import Foundation

extension LatentSpace {
    /// The H3 image VAE as the DiT sees it: 24 channels at ×16, patched 2×2 into **96**, a cell of 32 pixels. The render's
    /// latent stays laid out as the VAE's grid (`H3ImageRender`): the preview reads its 24 channels there, one pixel per
    /// 16 px (`PreviewProjection.h3Image`).
    package static let h3Image = LatentSpace(name: "VAE MiniMax-H3-Image", channels: 96, factor: 32, preview: .miniMaxH3)
}

extension TextFormat {
    /// The prompt, after an edit's references (`Picture i: ` and each one's vision block): the prompt names them `<Picture i>`.
    package static let h3Image = TextFormat("qwen3-vl-32b · prompt and references · hidden_states[50]", readsImages: true, citation: .picture)
}

/// Qwen3-VL-32B to layer 50, the prompt after an edit's references (`MiniMaxH3Text`): the Compact's int8 file, Comfy-Org's.
package struct H3ImageTextModule: ImageTextModule {
    package var map: String
    package var tokenizer: String
    package var output: TextFormat { .h3Image }
    package var name: String { "Qwen3-VL-32B" }

    package init(map: String, tokenizer: String) { self.map = map; self.tokenizer = tokenizer }
}

/// The publisher's VAE decoder, f32, tiled (`H3ImageVAEDecoder`).
package struct H3ImageDecodingModule: DecodingModule {
    package var path: String
    package var space: LatentSpace { .h3Image }
    package var name: String { "VAE MiniMax-H3-Image" }
    package init(path: String) { self.path = path }
}

/// **An edit's references' encoder**: the publisher's VAE encoder, the decoder's file (`MiniMaxH3VAEEncoder`), on each
/// reference's own copy (`H3ImageReferences`). The references are held, not started from: no img2img.
package struct H3ImageEncodingModule: ImageEncodingModule {
    package var path: String
    package var space: LatentSpace { .h3Image }
    package var name: String { "VAE MiniMax-H3-Image (encoder)" }
    package init(path: String) { self.path = path }
}

/// The MiniMax-H3-Image DiT under its six distilled steps, without guidance. Each step has its own output head (PDD,
/// the published `pdd_fused_heads.safetensors`; one tensor in Comfy-Org's file), so the step count is the published one.
package struct H3ImageDenoisingModule: DenoisingModule {
    package var map: String
    package var model: String { "h3-image" }
    package var name: String { "DiT MiniMax-H3-Image" }
    package var entry: TextFormat { .h3Image }
    package var space: LatentSpace { .h3Image }
    package var defaultSteps: Int { 6 }

    package init(map: String) { self.map = map }

    /// `pdd_config.json` as published: float32 values, the same at every size.
    static let schedule: [Float] = [1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0]

    /// The published schedule. An unsupported count gives it too: `check(steps:)` has refused that count before.
    package func sigmas(steps: Int) -> [Float] { Self.schedule }

    /// The published recipe as it stands: one evaluation per step, from the start to the end.
    package func plan(height: Int, width: Int, steps: Int, start: Int) -> DenoisingPlan {
        DenoisingPlan(startStep: start, startSigma: sigmas(steps: steps)[start], evaluations: steps - start)
    }

    /// One head per step: no other count. Its edits read references, not a starting image.
    package func check(steps: Int, startImage: Bool) throws {
        guard steps == defaultSteps else { throw EngineError.invalidSteps(steps: steps, allowed: [defaultSteps]) }
        if startImage { throw EngineError.imageToImageUnsupported(model: model) }
    }

    package var acceptsStartImage: Bool { false }
    package var detailBell: Detail.Bell? { nil }

    /// An edit's references, at most three: the app's bound for every editing family (`NamedSubjects.maxImages`); the
    /// pipeline itself takes any count, each one more clock slot and its rows.
    package var maxReferences: Int { 3 }

    /// **The first reference's proportion at the smallest area the model draws** (`min_generation_area`, 2048²), each
    /// side to the multiple of 32 above: the pipeline's default is 2048² whatever the references, a picture of another
    /// proportion would then be squeezed into a square.
    package func editFormat(referenceWidth: Int, referenceHeight: Int) -> (width: Int, height: Int) {
        let scale = (Double(H3ImageEditing.area) / Double(referenceWidth * referenceHeight)).squareRoot()
        func side(_ v: Int) -> Int { Int((Double(v) * scale / 32).rounded(.up)) * 32 }
        return (side(referenceWidth), side(referenceHeight))
    }

    /// **The largest area the app edits at**: the model's floor and the rounding of `editFormat` above it (32 px on each
    /// side at most, 2048² + 32 · (W + H) + 1024 < 2304 × 2048 up to a ratio of 8:1); a larger edit is the command line's.
    package var editingSurface: Int { 2304 * 2048 }
}

/// What an edit of MiniMax-H3-Image is drawn at.
enum H3ImageEditing {
    /// `min_generation_area`: 2048².
    static let area = 2048 * 2048
}

// ── What the app reads ──────────────────────────────────────────────────────────────────────

/// Where MiniMax-H3-Image is published, at the commits an installation takes. **The Compact alone**: the bf16 DiT and
/// encoder would only be kept whole past 128 GB, and no Standard is declared (`Family.variants`).
package enum H3ImagePublished {
    /// The publisher's repository: the tokenizer, the license.
    package static let publisher = Repository("MiniMaxAI/MiniMax-H3-Image", "8ced60068623def5b74b4d10558117cb61d6482d")
    /// Comfy-Org's int8 `convrot` files: the DiT in its "pruned" form (the AdaLN as a rank-8 curve of the time) and
    /// Qwen3-VL-32B cut after layer 50 — the same bytes as in Comfy-Org's MiniMax-H3 repository.
    package static let comfy = Repository("Comfy-Org/MiniMax-H3-Image", "a70325ac34ca5c0c83df578bb5e02237460c1d8d")

    /// The license and the model's card, pinned.
    package static let licenses = [publisher.page("LICENSE"), publisher.page("README.md")]

    package static let files: [Variant: [PublishedFile]] = [
        .compact: [
            // Not an LFS object: the Hub knows it by its git blob.
            PublishedFile(publisher, "tokenizer/tokenizer.json", at: "composants/h3-image/tokenizer/tokenizer.json",
                          bytes: 7_032_403, gitBlob: "c6cc1014128b19d1fc46b1d30a23e3b1d35db421"),
            // The publisher's own, float32 (the encoder beside the decoder: the edits will read it), original keys.
            PublishedFile(publisher, "vae/diffusion_pytorch_model.safetensors", at: "composants/h3-image/vae.safetensors",
                          bytes: 2_336_964_672, sha256: "a7c8bb1e181865e7cf87c29d3d6bc728d944ce4862b92d0e1cbdcc36b3b180b2"),
            PublishedFile(comfy, "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
                          at: "minimax_h3_image_pruned_int8_convrot.safetensors",
                          bytes: 20_979_314_802, sha256: "83eb140f1ff95c068f8a6886e6d3f3d0d4ab2e07bb2fe6d2ef992a51146ee622"),
            PublishedFile(comfy, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                          at: "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                          bytes: 27_141_342_152, sha256: "bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923"),
        ],
    ]
}

extension ModelCard {
    /// ⚖️ MiniMax-H3-Image Community License: commercial under $1M annual revenue and without a hosted service (IV.1),
    /// "MiniMax-H3-Image" on the interface (IV.2), safeguards for whoever makes generation available (V.5), and no use
    /// outside its territory (I.3, IV.4).
    package static let h3Image = ModelCard(
        id: "h3-image", name: "MiniMax-H3-Image", family: .h3Image, map: nil,
        license: License(text: "MiniMax-H3-Image Community (commercial < $1M, outside its excluded territories)",
                         commercial: true, requiredFilter: true, urls: H3ImagePublished.licenses),
        // Two sizes for each of the publisher's proportions. About 4 Mpx: `min_generation_area` is 2048², a smaller
        // canvas is rendered enlarged then reduced, so each is the smallest area past it within 1 % of its proportion.
        // About 16 Mpx, its best: the publisher's table as it is (its README, "Sizes"), 21:9 in landscape alone.
        defaultSteps: 6, space: .h3Image, formats: [
            RecommendedFormat(2048, 2048), RecommendedFormat(4096, 4096),
            RecommendedFormat(1792, 2368), RecommendedFormat(3552, 4736),
            RecommendedFormat(1696, 2528), RecommendedFormat(3360, 5024),
            RecommendedFormat(1536, 2752), RecommendedFormat(3072, 5472),
            RecommendedFormat(2368, 1792), RecommendedFormat(4736, 3552),
            RecommendedFormat(2528, 1696), RecommendedFormat(5024, 3360),
            RecommendedFormat(2752, 1536), RecommendedFormat(5472, 3072),
            RecommendedFormat(3136, 1344), RecommendedFormat(6272, 2688),
        ])
}

extension FamilyTraits {
    package static let h3Image = FamilyTraits(
        name: "MiniMax-H3-Image",
        ditMaps: [.compact: "minimax_h3_image_pruned_int8_convrot.safetensors"],
        encoderMaps: [.compact: "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"],
        files: H3ImagePublished.files,
        card: .h3Image,
        presentation: .h3Image,
        writerStyle: .h3Image,
        // A token is 32 × 32 px: the VAE's 16 times the DiT's 2 × 2 patch.
        sideMultiple: 32,
        // The pipeline's `min_generation_area` (4 194 304 px, 2048²): a smaller size is generated on an enlarged canvas of
        // its proportion and resized back with LANCZOS (its README, "Sizes"); the model is drawn at 4 to 20 Mpx.
        minimumArea: 2048 * 2048,
        // The publisher's own 6 steps; new to the app (0.34).
        beta: .newPort,
        agreement: Agreement(notice: H3ImageLicense.notice, text: H3ImageLicense.text),
        // A LoRA on the refiner's and the blocks' four products (`MiniMaxH3Block`, `MiniMaxH3Refiner`): what ai-toolkit
        // adapts (a style LoRA read 28/11, rank 16, the 200 products of the blocks and the refiner's 8).
        loraModules: { MiniMaxH3Block.loraModules().merging(MiniMaxH3Refiner.loraModules()) { a, _ in a } },
        // H3's video and reference DiTs have the same modules: ai-toolkit's `ss_base_model_version` `minimax_h3_image`, the
        // model spec's `minimaxh3image/lora`.
        loraBases: ["minimaxh3image"],
        // The publisher's own expander writes every prompt out, and the API does it unasked (H3-Image-Context-IR): the model
        // reads a detailed description of the whole image. At 2048², seed 42 (26/11), the same subject at 11, 47 and 92 tokens
        // came with faulty hands and a melted brooch, at 168 and 236 clean; 200 leaves a margin over the clean. The writer,
        // asked for more (`H3ImageWriterStyle`), can stop under it: the text Rewrite left is not written again
        // (`PromptWriterInstructions.shortPrompt`). Under 150 a prompt not written out is refused; an edit's instruction goes as typed, its pictures saying the rest (`Engine.written`).
        shortPrompt: .init(below: 200, floor: 150) { prompt, model in
            guard let text = model.chain.text as? H3ImageTextModule else { return Int.max }
            return try Tokenizer(directory: text.tokenizer).encode(prompt).count
        },
        model: { try Model.h3Image(in: $0, card: $1, dit: $2) },
        admit: RenderLoop.admission(H3ImageRender.Parts.self),
        render: RenderLoop.render(H3ImageRender.Parts.self),
        prepare: RenderLoop.preparation(H3ImageRender.Parts.self))
}

extension Model {
    /// MiniMax-H3-Image, the Compact. ⚖️ MiniMax-H3-Image Community License (`ModelCard.h3Image`).
    package static func h3Image(in b: Library) throws(EngineError) -> Model {
        try building(ModelCard.h3Image.id) { try h3Image(in: b, card: .h3Image, dit: b.ditMap(.h3Image)) }
    }

    package static func h3Image(in b: Library, card: ModelCard, dit: String, encoder: String? = nil) throws -> Model {
        Model(card: card, library: b, chain: try Chain(
                   text: H3ImageTextModule(map: try map(encoder ?? b.encoderMap(.h3Image), b),
                                           tokenizer: try b.component(.h3Image, "tokenizer")),
                   denoising: H3ImageDenoisingModule(map: try map(dit, b)),
                   decoding: H3ImageDecodingModule(path: try b.component(.h3Image, "vae.safetensors")),
                   encoding: H3ImageEncodingModule(path: try b.component(.h3Image, "vae.safetensors"))))
    }
}
