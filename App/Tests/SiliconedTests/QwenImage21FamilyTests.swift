import Foundation
import XCTest
@testable import SiliconedKit

/// Qwen-Image-2.1 without a map nor a reference: what the family declares, and the layout of its sequence.
final class QwenImage21FamilyTests: XCTestCase {
    /// The schedule is the published one whatever is asked, and only its eight steps are accepted; no img2img.
    func testTheScheduleIsThePublishedOne() {
        let d = Family.qwenImage21.drawnDenoiser
        XCTAssertEqual(d.defaultSteps, 8)
        XCTAssertEqual(d.sigmas(steps: 8).count, 9)
        XCTAssertEqual(d.sigmas(steps: 8).last, 0)
        XCTAssertEqual(d.sigmas(steps: 8), [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0])
        XCTAssertNoThrow(try d.check(steps: 8, startImage: false))
        for steps in [1, 4, 7, 9, 20] {
            XCTAssertThrowsError(try d.check(steps: steps, startImage: false)) {
                XCTAssertEqual($0 as? EngineError, .invalidSteps(steps: steps, allowed: [8]))
            }
        }
        XCTAssertThrowsError(try d.check(steps: 8, startImage: true))
        XCTAssertFalse(d.acceptsStartImage)
        XCTAssertEqual(d.plan(height: 64, width: 64, steps: 8, start: 0).evaluations, 8)
    }

    /// Each side a multiple of 32: the pipeline floors it without a word, the app refuses it.
    func testASideIsAMultipleOf32() {
        XCTAssertEqual(Format.multiple(for: .qwenImage21), 32)
        XCTAssertNoThrow(try Format.check(width: 1024, height: 1024, family: .qwenImage21))
        XCTAssertThrowsError(try Format.check(width: 848, height: 1216, family: .qwenImage21))
        for f in ModelCard.of(.qwenImage21).formats {
            XCTAssertNoThrow(try Format.check(width: f.width, height: f.height, family: .qwenImage21), "\(f)")
        }
    }

    /// The template is the pipeline's raw string, the system turn first; an empty prompt is a space.
    func testTheTemplate() throws {
        let template = Family.qwenImage21.drawnPipeline.template
        XCTAssertEqual(try template.text("a cat"),
                       "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\na cat<|im_end|>\n<|im_start|>assistant\n")
        XCTAssertTrue(try template.text("").contains("user\n <|im_end|>"))
        XCTAssertTrue(try template.text("x", pictures: 2)
            .contains("user\n<image1><|vision_start|><|image_pad|><|vision_end|> <image2><|vision_start|><|image_pad|><|vision_end|>x"))
    }

    /// The prefix: the text alone; with references, the oracle's own layout (`goldens-qwen21-dit-edit1-512`: 8 text
    /// rows, a 26×38 picture, 25 text rows, the 26×38 target).
    func testThePrefixsLayout() throws {
        let plain = try GraphDiT.Prefix(slots: [Bool](repeating: false, count: 19), references: [], height: 32, width: 32)
        XCTAssertEqual(plain.rows, 19)
        XCTAssertEqual(plain.spans.map { [$0.start, $0.end] }, [[0, 19]])
        XCTAssertEqual(plain.positions.count, 19 + 1024)
        let slots = [Bool](repeating: false, count: 8) + [Bool](repeating: true, count: 26 * 38 / 4) + [Bool](repeating: false, count: 25)
        let edit = try GraphDiT.Prefix(slots: slots, references: [(height: 26, width: 38)], height: 26, width: 38)
        XCTAssertEqual(edit.spans.map { [$0.start, $0.end] }, [[0, 8], [8, 996], [996, 1021]])
        XCTAssertEqual(edit.spans.map(\.isText), [true, false, true])
        XCTAssertEqual(edit.rows, 1021)
        XCTAssertEqual(edit.positions.count, 1021 + 988)
    }

    /// `latents · std + mean` in bf16, every operation rounded (`bf16(z*std+mean)`, traced in the pipeline).
    func testTheDecodersDenormalizationIsPerChannelInBf16() throws {
        let latent = try XCTUnwrap(Family.qwenImage21.drawnPipeline.latent), (mean, std) = (latent.mean!, latent.std!)
        let x: Float = 0.3337
        let out = latent.decoded([Float](repeating: x, count: 64), width: 1)
        for c in [0, 15, 63] { XCTAssertEqual(out[c], BFloat.round(BFloat.round(BFloat.round(x) * BFloat.round(std[c])) + BFloat.round(mean[c]))) }
    }

    /// The time the DiT is told: `σ · 1000` in bf16, then `/ 1000` in bf16; under DPM++ the integer timestep, cast
    /// and divided alike (at σ 0.926626, t = 926 becomes 928 in bf16).
    func testTheTimeTheDiTIsToldIsThePipelinesBf16() {
        let schedule = Family.qwenImage21.drawnPipeline.schedule
        XCTAssertEqual(schedule.told(1), 1)
        let sigma: Float = 0.978453
        XCTAssertEqual(schedule.told(sigma), BFloat.round(BFloat.round(sigma * 1000) / 1000))
        XCTAssertEqual(schedule.told(0.926626, solver: .dpmpp2m, first: false), BFloat.round(BFloat.round(926) / 1000))
        XCTAssertEqual(schedule.told(0.926626, solver: .dpmpp2m, first: false), 0.9296875)
    }

    /// **Its writer is its manifest's**: Qwen3-VL-8B installed alone with the tokenizer and the version's encoder, its
    /// language model the prefill and the decoding step of its graphs, at RoPE's θ 5·10⁶; its generation the one traced
    /// from its repository (the chat template, the stops).
    func testItsWriterIsItsManifests() throws {
        let traits = Family.qwenImage21.traits
        let alone = try XCTUnwrap(traits.writerAlone)
        XCTAssertEqual(alone.name, "Qwen3-VL-8B")
        XCTAssertEqual(Family.qwenImage21.writerFiles(.float).map(\.place), ["qwen3vl_8b_bf16.safetensors", "composants/qwen-image-2.1/tokenizer/tokenizer.json"])
        XCTAssertEqual(Family.qwenImage21.writerFiles(.int8).map(\.place), ["qwen3vl_8b_int8_convrot.safetensors", "composants/qwen-image-2.1/tokenizer/tokenizer.json"])
        XCTAssertEqual(Family.qwenImage21.writerFiles(.float).first?.bytes, 17_534_334_616)
        let c = try XCTUnwrap(traits.manifest.writer.language)
        XCTAssertEqual([c.prefill, c.pictured, c.decode, c.counter], ["qwen3vl.prefill", "qwen3vl.prefill_pictures", "qwen3vl.decode", "length"])
        XCTAssertEqual(c.capacity, 4096)
        XCTAssertEqual([1, 1024, 1025, 1536, 2049, 4096].map { GraphWriter.capacity($0, most: c.capacity) }, [1024, 1024, 1536, 1536, 2560, 4096])
        XCTAssertEqual(GraphWriter.capacity(1100, most: 1500), 1500)
        XCTAssertEqual(c.theta, 5e6)
        let g = try PublishedGeneration.named(traits.manifest.pipeline)
        XCTAssertEqual(try g.conversation.text(system: "S", user: "U"), "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n")
        XCTAssertEqual(try g.conversation.text(system: nil, user: "U"), "<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n")
        XCTAssertEqual(try g.conversation.text(system: nil, user: "U", pictures: 2),
                       "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|image_pad|><|vision_end|>U<|im_end|>\n<|im_start|>assistant\n")
        XCTAssertEqual(g.conversation.pictures?.repeated, "<|image_pad|>")
        XCTAssertEqual(g.stops, [151643, 151645])
    }
}
