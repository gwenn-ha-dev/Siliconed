import XCTest
@testable import SiliconedKit

/// **Each published pipeline's data**, as the app reads it: the forms of its time and its guidance, the walks it gives,
/// its template. The σ are judged
/// against diffusers' own values where the solvers are (`SolverTests`, `PureFunctionsTests`), and against the oracle's
/// at each family's trajectory (`silicheck`).
extension PublishedPipeline {
    /// **A pipeline of one walk**, `sigmas` whatever the number asked, for a test's own denoiser.
    static func fixed(_ sigmas: [Float]) -> PublishedPipeline {
        let tables = (1...200).map { "\"\($0)\": \(sigmas)" }.joined(separator: ", ")
        let none = #"{"combination": "none", "negated": false, "passes": "none", "order": ["conditional"], "skipped": []}"#
        let json = #"{"repo": "test/fixed", "revision": "0", "timesteps": "sigma*train", "train_timesteps": 1000, "time": "t", "#
            + #""sigmas": {\#(tables)}, "streams": {}, "given": {}, "guidance": {"without": \#(none), "with": \#(none)}, "#
            + #""template": {"prefix": "", "suffix": "", "appended": "", "dropped": 0, "empty": ""}, "defaults": {}}"#
        return try! JSONDecoder().decode(PublishedPipeline.self, from: Data(json.utf8))
    }
}

final class PublishedPipelineTests: XCTestCase {
    /// Every family's denoiser finds its pipeline among the app's resources, and the step counts it takes are its walks.
    func testEveryFamilyFindsItsPipeline() {
        let all = Array(1...Request.maximumSteps)
        let modules: [(any DenoisingModule, [Int])] = [
            (Family.zImage.drawnDenoiser, all), (Family.anima.drawnDenoiser, all), (Family.krea2.drawnDenoiser, all),
            (Family.mossImage.drawnDenoiser, all), (Family.qwenImage21.drawnDenoiser, [8]), (Family.ideogram46.drawnDenoiser, all), (Family.flux2Klein4B.drawnDenoiser, all), (Family.flux2Klein9B.drawnDenoiser, all),
            (Family.h3Image.drawnDenoiser, [6]), (Family.h3.drawnDenoiser, all),
        ]
        XCTAssertEqual(modules.count, Family.allCases.count)
        for (module, steps) in modules {
            XCTAssertEqual(module.scheduledSteps, steps, module.model)
            XCTAssertNoThrow(try module.check(steps: module.defaultSteps, startImage: false), module.model)
            XCTAssertEqual(module.sigmas(steps: module.defaultSteps).count, module.defaultSteps + 1, module.model)
        }
    }

    func testZImageTurbo() throws {
        let p = try PublishedPipeline.named("Tongyi-MAI/Z-Image-Turbo")
        XCTAssertEqual(p.schedule.sigmas.keys.sorted(), Array(1...200))
        // The Qwen3 chat template of one user turn, thinking on; padded to 512 with `<|endoftext|>`.
        XCTAssertEqual(p.template, .init(prefix: "<|im_start|>user\n", suffix: "<|im_end|>\n<|im_start|>assistant\n", appended: "", dropped: 0,
                                         maxLength: 512, padding: "max_length", pad: 151643, empty: "", places: nil))
        XCTAssertEqual(p.template.maxLength, 512)
        // The render negates the DiT's output (`noise_pred = −v`), one call a step, no guidance.
        XCTAssertEqual(p.guidance.without, .init(combination: .none, negated: true, passes: .none, order: ["conditional"], skipped: []))
        XCTAssertEqual(p.guidance.with, .init(combination: .fromConditional, negated: true, passes: .batch,
                                              order: ["conditional", "unconditional"], skipped: []))
        // The latent and the time anew at each step, the caption's states once a generation: the graph's `cap`.
        XCTAssertEqual(p.given, ["latent": .step, "time": .step, "text": .generation])
        XCTAssertEqual(try p.once(try PublishedGraph.named("zimage.dit")), ["cap"])
    }

    /// Anima Turbo has no pipeline of its own: its Diffusers repository's renders it. That pipeline's tokenizers cut at 512
    /// tokens where the render reads on, to the most each graph reads (`GraphText.tokens`); its guidance, off for the Turbo, is the usual one.
    func testAnima() throws {
        let p = try PublishedPipeline.named("circlestone-labs/Anima-Base-v1.0-Diffusers")
        XCTAssertEqual(p.schedule.sigmas.keys.sorted(), Array(1...200))
        XCTAssertEqual(p.template.prefix, "")
        XCTAssertEqual(p.template.suffix, "")
        XCTAssertEqual(p.template.appended, "")
        XCTAssertEqual(p.template.dropped, 0)
        XCTAssertEqual(p.guidance.without, .init(combination: .none, negated: false, passes: .none, order: ["conditional"], skipped: []))
        XCTAssertEqual(p.guidance.with, .init(combination: .fromUnconditional, negated: false, passes: .two,
                                              order: ["conditional", "unconditional"], skipped: []))
        XCTAssertEqual(p.latent, try PublishedPipeline.named("krea/Krea-2-Turbo").latent, "Qwen-Image's VAE, both")
    }

    /// **The latent's normalization traced to its VAE's decoder**: Qwen-Image's tables by channel, `latents / (1 / std)
    /// + mean` in bf16, each operation rounded; the encoder's `(z − mean) / std` its counterpart, a latent coming back
    /// within the bf16 roundings of both.
    func testTheLatentIsNormalizedAsThePipelineHandsItsDecoder() throws {
        let latent = try XCTUnwrap(try PublishedPipeline.named("circlestone-labs/Anima-Base-v1.0-Diffusers").latent)
        XCTAssertEqual(latent.form, .inverseStd)
        XCTAssertEqual(latent.channels, 16)
        XCTAssertEqual(latent.mean?[0], -0.7571)
        XCTAssertEqual(latent.std?[15], 1.916)
        let z = (0..<16 * 4).map { Float($0 % 7) * 0.37 - 1.1 }
        let decoded = latent.decoded(z, width: 4)
        // Channel 0, its first value: bf16(bf16(−1.1) / bf16(1 / bf16(2.8184))) + bf16(−0.7571), each rounded.
        let inverse = BFloat.round(1 / BFloat.round(2.8184))
        XCTAssertEqual(decoded[0], BFloat.round(BFloat.round(BFloat.round(-1.1) / inverse) + BFloat.round(-0.7571)))
        for (a, b) in zip(latent.encoded(decoded, width: 4), z) { XCTAssertEqual(a, b, accuracy: 0.05) }
    }

    /// **FLUX.2's VAE under Ideogram's pipeline**: its own tables of 128, then each cell of 2 × 2 laid out again, its place
    /// before its channel: channel `(2a + b)·32 + k` of `(i, j)` goes to channel `k` of `(2i + a, 2j + b)`.
    func testTheLatentsCellsAreLaidOutPlaceBeforeChannel() throws {
        let latent = try XCTUnwrap(try PublishedPipeline.named("ideogram-ai/Ideogram-4.6-dev").latent)
        XCTAssertEqual(latent.form, .cells)
        let (h, w) = (2, 3), (mean, std) = (try XCTUnwrap(latent.mean), try XCTUnwrap(latent.std))
        XCTAssertEqual(mean.count, 128)
        let z = (0..<128 * h * w).map { Float($0 % 11) * 0.21 - 1 }
        let decoded = latent.decoded(z, width: w)
        XCTAssertEqual(decoded.count, z.count)
        for (k, a, b, i, j) in [(0, 0, 0, 0, 0), (5, 1, 0, 1, 2), (31, 0, 1, 0, 1), (17, 1, 1, 1, 0)] {
            let c = (2 * a + b) * 32 + k
            XCTAssertEqual(decoded[(k * 2 * h + 2 * i + a) * 2 * w + 2 * j + b], BFloat.round(z[(c * h + i) * w + j] * std[c] + mean[c]))
        }
        for (a, b) in zip(latent.encoded(decoded, width: 2 * w), z) { XCTAssertEqual(a, b, accuracy: 0.02) }
    }

    /// **FLUX.2 [klein]**: one pass a step whatever the guidance, its text padded to 512 rows the DiT reads, its latent
    /// normalized by the statistics of the VAE's file in bf16.
    func testFlux2Klein() throws {
        let p = try PublishedPipeline.named("black-forest-labs/FLUX.2-klein-4B")
        XCTAssertEqual(p.guidance.with, p.guidance.without)
        XCTAssertEqual(p.guidance.without.passes, .none)
        let text = Array(1...40), padded = try p.template.padded(text)
        XCTAssertEqual(padded, text + [Int](repeating: 151643, count: 472))
        XCTAssertEqual(p.template.unpadded(padded), 40)
        XCTAssertEqual(try p.template.padded(Array(1...600)).count, 600)
        let latent = try XCTUnwrap(p.latent), (h, w) = (2, 3)
        XCTAssertEqual(latent.form, .batchNorm16)
        let mean = (0..<128).map { Float($0) * 0.013 - 0.8 }, variance = (0..<128).map { 0.3 + Float($0) * 0.031 }
        let tensors = ["bn.running_mean": mean, "bn.running_var": variance]
        let z = (0..<128 * h * w).map { Float($0 % 11) * 0.21 - 1 }
        let decoded = latent.decoded(z, width: w, tensors: tensors)
        for (k, a, b, i, j) in [(0, 0, 0, 0, 0), (5, 1, 0, 1, 2), (31, 0, 1, 0, 1), (17, 1, 1, 1, 0)] {
            let c = 4 * k + 2 * a + b
            let sigma = BFloat.round(BFloat.round(BFloat.round(variance[c]) + 0.0001).squareRoot())
            XCTAssertEqual(decoded[(k * 2 * h + 2 * i + a) * 2 * w + 2 * j + b],
                           BFloat.round(BFloat.round(BFloat.round(z[(c * h + i) * w + j]) * sigma) + BFloat.round(mean[c])))
        }
        for (a, b) in zip(latent.encoded(decoded, width: 2 * w, tensors: tensors), z) { XCTAssertEqual(a, b, accuracy: 0.03) }
    }

    /// **Flux's VAE under Z-Image's pipeline**: two factors, `latents / scaling + shift`, the latent in bf16, the factors
    /// f32 (never rounded), the quotient and the sum rounded; any channel count.
    func testTwoFactorsNormalizeTheLatentWithoutRoundingThem() throws {
        let latent = try XCTUnwrap(try PublishedPipeline.named("Tongyi-MAI/Z-Image-Turbo").latent)
        XCTAssertEqual(latent.form, .factors)
        XCTAssertNil(latent.channels)
        XCTAssertEqual(latent.scaling, 0.3611)
        XCTAssertEqual(latent.shift, 0.1159)
        let z = (0..<16 * 4).map { Float($0 % 7) * 0.37 - 1.1 }
        let decoded = latent.decoded(z, width: 4)
        XCTAssertEqual(decoded[0], BFloat.round(BFloat.round(BFloat.round(-1.1) / Float(0.3611)) + Float(0.1159)))
        XCTAssertNotEqual(BFloat.round(Float(0.3611)), Float(0.3611), "a factor that bf16 would round: the test tells the two apart")
        for (a, b) in zip(latent.encoded(decoded, width: 4), z) { XCTAssertEqual(a, b, accuracy: 0.05) }
    }

    /// The pipeline pads the prompt to its cut, then appends the assistant's turn: the render does not pad
    /// (`Template.admitted`), the cut is the reference's (`Template.reference`): 512 tokens and the template's 34, less
    /// the assistant's turn's 5.
    func testKrea2Turbo() throws {
        let p = try PublishedPipeline.named("krea/Krea-2-Turbo")
        XCTAssertEqual(p.schedule.sigmas.keys.sorted(), Array(1...200))
        XCTAssertEqual(p.template, .init(prefix: "<|im_start|>system\nDescribe the image by detailing the color, shape, size, "
                                            + "texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n"
                                            + "<|im_start|>user\n",
                                         suffix: "", appended: "<|im_end|>\n<|im_start|>assistant\n", dropped: 34,
                                         maxLength: 541, padding: "max_length", pad: 151643, empty: "", places: nil))
        XCTAssertEqual(p.guidance.without, .init(combination: .none, negated: false, passes: .none, order: ["conditional"], skipped: []))
        XCTAssertEqual(p.guidance.with, .init(combination: .fromConditional, negated: false, passes: .two,
                                              order: ["conditional", "unconditional"], skipped: []))
    }

    /// The pipeline walks the Turbo's published `sample_sigmas` whatever the number of steps asked: eight steps.
    /// Its guidance runs only with a negative prompt.
    func testQwenImage21Turbo() throws {
        let p = try PublishedPipeline.named("Qwen/Qwen-Image-2.1-Turbo")
        XCTAssertEqual(p.schedule.sigmas.keys.sorted(), Array(1...200))
        let eight = try XCTUnwrap(p.schedule.sigmas[8])
        XCTAssert(p.schedule.sigmas.values.allSatisfy { $0 == eight })
        XCTAssertEqual(p.asked(steps: 8), 1)
        XCTAssertNil(p.asked(steps: 7))
        // `_drop_idx`: the system turn's 14 tokens; "Qwen has no bos token", an empty prompt is a space.
        XCTAssertEqual(p.template, .init(prefix: "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n",
                                         suffix: "<|im_end|>\n<|im_start|>assistant\n", appended: "", dropped: 14,
                                         maxLength: nil, padding: "longest", pad: 151643, empty: " ",
                                         places: .init(each: "<image{i}><|vision_start|><|image_pad|><|vision_end|>", separator: " ", repeated: "<|image_pad|>")))
        XCTAssertEqual(p.guidance.without, .init(combination: .none, negated: false, passes: .none, order: ["conditional"], skipped: []))
        XCTAssertEqual(p.guidance.with, .init(combination: .fromUnconditional, negated: false, passes: .two,
                                              order: ["conditional", "unconditional"], skipped: []))
    }

    /// Its scheduler snaps the σ to the training grid and removes duplicates (none up to 200 steps; 250 give 246); its
    /// guidance's unconditional pass skips a layer.
    func testMossImage() throws {
        let p = try PublishedPipeline.named("OpenMOSS-Team/MOSS-Image-SFT")
        XCTAssertEqual(p.schedule.sigmas.keys.sorted(), Array(1...200))
        // The chat template of one user turn, no system turn, the thinking block opened; cut at 4096.
        XCTAssertEqual(p.template, .init(prefix: "<|im_start|>user\n", suffix: "<|im_end|>\n<|im_start|>assistant\n<think>\n", appended: "",
                                         dropped: 0, maxLength: 4096, padding: nil, pad: 248044, empty: "", places: nil))
        XCTAssertEqual(p.guidance.without, .init(combination: .none, negated: false, passes: .none, order: ["conditional"], skipped: []))
        XCTAssertEqual(p.guidance.with, .init(combination: .fromUnconditional, negated: false, passes: .two,
                                              order: ["conditional", "unconditional"], skipped: [22]))
    }

    /// Guidance-distilled on a fixed grid of six steps (one output head each): no guidance, the grid whatever the number
    /// asked, the prompt as is. The scheduler's t is `1 − σ`, and the denoiser is told it.
    func testH3Image() throws {
        let p = try PublishedPipeline.named("MiniMaxAI/MiniMax-H3-Image")
        XCTAssertEqual(p.schedule.timesteps, .complement)
        XCTAssertEqual(p.schedule.sigmas.keys.sorted(), Array(1...200))
        let six = try XCTUnwrap(p.schedule.sigmas[6])
        XCTAssertEqual(six.count, 7)
        XCTAssert(p.schedule.sigmas.values.allSatisfy { $0 == six })
        // t = 1 − σ in float32 is the difference rounded once, as `row_timestep_plan` computes it in double.
        XCTAssertEqual(six.dropLast().map(p.schedule.told), six.dropLast().map { Float(1.0 - Double($0)) })
        XCTAssertEqual(p.template, .init(prefix: "", suffix: "", appended: "", dropped: 0, maxLength: nil, padding: nil, pad: 151643, empty: nil,
                                         places: .init(each: "Picture {i}: <|vision_start|><|image_pad|><|vision_end|>", separator: "", repeated: "<|image_pad|>")))
        // Its scheduler steps `x + (σᵢ − σᵢ₊₁) · v`, the velocity toward the data: the sampler walks its opposite.
        XCTAssertEqual(p.guidance.without, .init(combination: .none, negated: true, passes: .none, order: ["conditional"], skipped: []))
        XCTAssertEqual(p.guidance.with, p.guidance.without)
        // `reference_noise_aug`: the t an edit's references are held at.
        XCTAssertEqual(p.references, .init(held: 0.999))
    }

    /// The video rows and the audio rows, each stepped down by its scheduler in one denoiser call told both times; no
    /// guidance. The pipeline's number of steps counts the grid's points, the final 0 among them: eight steps are 9.
    func testH3() throws {
        let p = try PublishedPipeline.named("MiniMaxAI/MiniMax-H3")
        let audio = try XCTUnwrap(p.streams["audio_scheduler"])
        XCTAssertEqual(Array(p.streams.keys), ["audio_scheduler"])
        for schedule in [p.schedule, audio] {
            XCTAssertEqual(schedule.timesteps, .complement)
            XCTAssertEqual(schedule.time, .timestep)
            XCTAssertEqual(schedule.sigmas.keys.sorted(), Array(2...200))  // one point is no grid
        }
        XCTAssertEqual(p.asked(steps: 8), 9)
        XCTAssertEqual(p.template, .init(prefix: "", suffix: "", appended: "", dropped: 0, maxLength: nil, padding: nil, pad: 151643, empty: "",
                                         places: .init(each: "<Picture {i}>: <|vision_start|><|image_pad|><|vision_end|>", separator: "", repeated: "<|image_pad|>")))
        // Its scheduler steps `x + (σᵢ − σᵢ₊₁) · v`, the velocity toward the data: the sampler walks its opposite.
        XCTAssertEqual(p.guidance.without, .init(combination: .none, negated: true, passes: .none, order: ["conditional"], skipped: []))
        XCTAssertEqual(p.guidance.with, p.guidance.without)
        // `keyframe_encode_seed` and `keyframe_noise_aug`: a keyframe's own draw, the t it is held at; the image's pipeline has none, nor the video's references.
        XCTAssertEqual(p.keyframes, .init(seed: 42, held: 0.999))
        XCTAssertNil(try PublishedPipeline.named("MiniMaxAI/MiniMax-H3-Image").keyframes)
        XCTAssertNil(p.references)
    }

    /// **The guidance combined as the pipeline combines it**, and refused where the DiT runs no unconditional pass: Z-Image
    /// Turbo's pipeline guides (`c + g·(c − u)`, neutral at 0), its DiT does not; MiniMax H3's pipeline has no guidance.
    func testTheGuidanceIsThePipelinesCombination() throws {
        let (c, u): ([Float], [Float]) = ([1, 2, -3], [0.5, 2.5, 1])
        let moss = Family.mossImage.drawnPipeline.guidance.with, z = PublishedPipeline.shipped("Tongyi-MAI/Z-Image-Turbo").guidance.with
        XCTAssertEqual(moss.neutral, 1)
        XCTAssertEqual(moss.combined(c, u, scale: 3), [2, 1, -11])
        XCTAssertEqual(z.neutral, 0)
        XCTAssertEqual(z.combined(c, u, scale: 2), [-2, -1, 11], "c + g·(c − u), negated")
        let turbo = Family.zImage.drawnDenoiser
        XCTAssertNil(try turbo.guidance(nil))
        XCTAssertNil(try turbo.guidance(0))
        XCTAssertThrowsError(try turbo.guidance(4)) { XCTAssertEqual(EngineError($0), .guidanceUnsupported(guidance: 4, model: turbo.model)) }
    }
}
