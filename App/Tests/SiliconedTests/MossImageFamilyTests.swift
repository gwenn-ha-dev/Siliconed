import XCTest
@testable import SiliconedKit

/// **MOSS-Image as a family, drawn from its manifest, without a byte of weights**: its stacks, the names its maps have,
/// the chain's wires (a wrong module is refused before any computation), its steps and its guidance.
final class MossImageFamilyTests: XCTestCase {
    private let card = Family.mossImage.traits.card

    // MARK: - what the family declares

    /// A float stack and an int8 one.
    func testAFloatStackAndAnInt8One() {
        XCTAssertEqual(ModelCard.mossImage.stacks, [.float, .int8])
        XCTAssertNotEqual(ModelCard.mossImage.places(.int8)[.dit]!, ModelCard.mossImage.places(.float)[.dit]!)
        XCTAssertNotEqual(ModelCard.mossImage.places(.int8)[.text]!, ModelCard.mossImage.places(.float)[.text]!)
    }

    /// The names the stages and the engine agree on.
    func testTheMapsHaveOneName() {
        XCTAssertEqual(ModelCard.mossImage.places(.float)[.dit]!, "moss_image_sft_bf16.safetensors")
        XCTAssertEqual(ModelCard.mossImage.places(.float)[.text]!, "qwen3.5_9b_bf16.safetensors")
        XCTAssertEqual(Family.mossImage.drawnDenoiser.model, card.id)
    }

    func testTheLicenseIsTheModels() {
        let urls = card.license.urls.map(\.absoluteString)
        XCTAssertEqual(urls.count, 1)
        XCTAssertTrue(urls[0].contains("OpenMOSS-Team/MOSS-Image-SFT/blob/f972bd4b4b9e3852133cc5da954d87bc32cd8fb9/LICENSE"), urls[0])
        XCTAssertTrue(card.license.commercial)
        XCTAssertFalse(card.license.requiredFilter)
        XCTAssertEqual(ModelCard.of(.mossImage), card)
        XCTAssertEqual(ModelCard.withID("moss-image"), card)
    }

    /// **Two models of one family**: each its DiT, its pipeline, its license's page and its page on Civitai; the text encoder, the
    /// VAE, the tokenizer and the graphs are the family's, the same for both.
    func testTheSFTAndBaseAreTwoModelsOfOneFamily() throws {
        let base = try XCTUnwrap(ModelCard.withID("moss-image-base"))
        XCTAssertEqual(Array(Family.mossImage.models.prefix(2)), [card, base])
        XCTAssertEqual(Family(model: base.id), .mossImage)
        XCTAssertFalse(base.isImported)
        XCTAssertEqual(base.published, base)
        XCTAssertNotEqual(base.name, card.name)
        XCTAssertEqual(base.stacks, [.float, .int8])
        for stack in base.stacks {
            let (b, s) = (base.places(stack), card.places(stack))
            XCTAssertEqual([b[.text], b[.vae]], [s[.text], s[.vae]])
            XCTAssertNotEqual(b[.dit], s[.dit])
        }
        XCTAssertEqual(base.places(.float)[.dit], "moss_image_base_bf16.safetensors")
        XCTAssertEqual(base.common, card.common)
        XCTAssertTrue(Set(base.weights(.dit).map(\.place)).isDisjoint(with: card.weights(.dit).map(\.place)))

        let dit = base.drawnDenoiser
        XCTAssertEqual(dit.model, base.id)
        XCTAssertEqual([dit.defaultSteps, base.defaultSteps], [50, 50])
        XCTAssertEqual(try dit.guidance(nil), 3)
        XCTAssertEqual(base.traits.manifest.pipeline, "OpenMOSS-Team/MOSS-Image-Base")
        XCTAssertEqual(card.traits.manifest.pipeline, "OpenMOSS-Team/MOSS-Image-SFT")
        XCTAssertTrue(try XCTUnwrap(base.license.urls.first).path.hasPrefix("/OpenMOSS-Team/MOSS-Image-Base/blob/"))
        XCTAssertEqual(Infotext.civitaiModelVersion(model: base.id), 3409868)
        XCTAssertEqual(Infotext.civitaiModelVersion(model: card.id), 3409867)
    }

    /// **Kromoss, a fine-tune published whole**: its two files, the family's text encoder and VAE, Base's settings.
    func testKromossIsAModelOfTheFamily() throws {
        let kromoss = try XCTUnwrap(ModelCard.withID("kromoss")), base = try XCTUnwrap(ModelCard.withID("moss-image-base"))
        XCTAssertEqual(Family.mossImage.models, [card, base, kromoss])
        XCTAssertEqual(kromoss.stacks, [.float, .int8])
        for stack in kromoss.stacks {
            let (k, b) = (kromoss.places(stack), base.places(stack))
            XCTAssertEqual([k[.text], k[.vae]], [b[.text], b[.vae]])
            XCTAssertNotEqual(k[.dit], b[.dit])
        }
        let k = kromoss.drawnDenoiser
        XCTAssertEqual(k.defaultSteps, 50)
        XCTAssertEqual(try k.guidance(nil), 3)
        XCTAssertTrue(try XCTUnwrap(kromoss.license.urls.first).path.hasPrefix("/lodestones/Kromoss/blob/"))
    }

    // MARK: - the chain

    func testTheChainWiresAndRefusesTheWrongOnes() throws {
        let manifest = Family.mossImage.traits.manifest
        let text = Family.mossImage.drawnText, dit = Family.mossImage.drawnDenoiser
        let decoder = GraphDecodingModule(manifest, path: "")
        XCTAssertNoThrow(try Chain(text: text, denoising: dit, decoding: decoder))
        XCTAssertEqual(text.output, dit.entry)
        XCTAssertEqual(dit.space, decoder.space)
        XCTAssertEqual(dit.space.channels, 128)
        XCTAssertEqual(dit.space.factor, 16)
        // A text for another DiT, a decoder for another latent: refused at the wiring, not after a minute of encoder.
        XCTAssertThrowsError(try Chain(text: Family.zImage.drawnText, denoising: dit, decoding: decoder))
        XCTAssertThrowsError(try Chain(text: text, denoising: Family.krea2.drawnDenoiser, decoding: decoder))
        XCTAssertThrowsError(try Chain(text: text, denoising: dit, decoding: GraphDecodingModule(Family.anima.traits.manifest, path: "")))
        XCTAssertThrowsError(try Chain(text: text, denoising: dit, decoding: GraphDecodingModule(Family.zImage.traits.manifest, path: "")))
        // Without its encoder, no start image; with FLUX.2's, a start image (img2img), and no reference.
        XCTAssertFalse(try Chain(text: text, denoising: dit, decoding: decoder).acceptsStartImage)
        let encoder = GraphEncodingModule(manifest, path: "")
        XCTAssertEqual(encoder.space, dit.space)
        XCTAssertTrue(try Chain(text: text, denoising: dit, decoding: decoder, encoding: encoder).acceptsStartImage)
    }

    /// **The published pipeline's steps and guidance**: 50 and 3 unless asked; at 1, its neutral scale, one call a step.
    /// The 8 steps of the DMD LoRA are any step count's walk.
    func testItRendersAtThePublishedStepsAndGuidance() throws {
        let dit = Family.mossImage.drawnDenoiser
        XCTAssertEqual(dit.defaultSteps, 50)
        XCTAssertEqual(card.defaultSteps, 50)
        XCTAssertTrue(dit.guides)
        XCTAssertEqual(try dit.guidance(nil), 3)
        XCTAssertEqual(try dit.guidance(4.5), 4.5)
        XCTAssertNil(try dit.guidance(1))
        XCTAssertThrowsError(try dit.guidance(.nan))
        XCTAssertEqual(Family.mossImage.drawnPipeline.guidance.with.skipped, [22])
        XCTAssertEqual(dit.sigmas(steps: 8), [1, 0.968, 0.926, 0.871, 0.791, 0.671, 0.46300002932548523, 0.024, 0])
        XCTAssertEqual(dit.solvers, [.euler])
        XCTAssertTrue(dit.acceptsStartImage)
        XCTAssertFalse(dit.readsReferences)
        XCTAssertEqual(dit.plan(height: 64, width: 64, steps: 8, start: 0).evaluations, 8)
    }

    /// 512² and up, on a multiple of 16 — the DiT's cell.
    func testTheFormatRules() throws {
        XCTAssertNoThrow(try Format.check(width: 1024, height: 1024, family: .mossImage))
        XCTAssertNoThrow(try Format.check(width: 832, height: 1216, family: .mossImage))
        XCTAssertThrowsError(try Format.check(width: 1000, height: 1024, family: .mossImage))
        XCTAssertThrowsError(try Format.check(width: 256, height: 256, family: .mossImage))
    }

    func testTheTemplateIsTheChatTemplateWithoutASystemTurn() throws {
        XCTAssertEqual(try Family.mossImage.drawnPipeline.template.text("a cat"), "<|im_start|>user\na cat<|im_end|>\n<|im_start|>assistant\n<think>\n")
    }

    /// **The strength's N is the schedule's length** (`len(timesteps)` in diffusers' `get_timesteps`): MOSS-Image snaps
    /// its σ to the training grid and merges the duplicates (none up to 200 steps asked), and a render's steps are those
    /// of its walk (`PublishedPipeline.asked`): t_start counts in evaluations, never past the last one.
    func testTheStrengthCountsTheScheduleNotTheSteps() throws {
        let dit = Family.mossImage.drawnDenoiser, manifest = Family.mossImage.traits.manifest
        let chain = try Chain(text: Family.mossImage.drawnText, denoising: dit,
                              decoding: GraphDecodingModule(manifest, path: ""), encoding: GraphEncodingModule(manifest, path: ""))
        let picture = ImageRGB(pixels: [Float](repeating: 0, count: 3 * 512 * 512), height: 512, width: 512)
        let eight = try Admission.judge(Request("p", resolution: 512, steps: 8, image: picture, strength: 0.6), chain: chain)
        XCTAssertEqual(eight.start, 3)
        XCTAssertEqual(eight.plan.evaluations, 5)
        XCTAssertEqual(eight.plan.startSigma, dit.sigmas(steps: 8)[3])
        for steps in 1...Request.maximumSteps {
            let n = dit.sigmas(steps: steps).count - 1
            let admitted = try Admission.judge(Request("p", resolution: 512, steps: steps, image: picture, strength: 0.5),
                                               chain: chain)
            XCTAssertEqual(admitted.start, Strength.startStep(steps: n, strength: 0.5), "\(steps) steps")
            XCTAssertEqual(admitted.plan.evaluations, n - admitted.start, "\(steps) steps")
        }
    }
}
