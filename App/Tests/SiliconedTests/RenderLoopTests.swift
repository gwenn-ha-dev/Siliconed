import Foundation
import SiliCore
import XCTest
@testable import Siliconed

/// **The render every family runs** (`RenderLoop`), on the CPU alone: a family's part whose text, DiT and decoder are
/// fakes — the DiT's derivative zero, or NaN for the evaluations a test says, the decoder's picture zero or NaN. What is
/// judged is the loop's: a latent gone non-finite is said `.unusable` at the denoising and never decoded, the images
/// keep their index in the batch, image 0's times hold the text and the DiT's opening and the others' do not, a
/// cancellation stops the loop, and a batch left with no image fails at the stage where it was lost. Its preparation
/// (`preparation`): the part's specializations after its tokens, then the decoder's, at the shapes the render opens them.
final class RenderLoopTests: XCTestCase {
    /// What the fakes do, set by each test before it runs the loop.
    fileprivate struct Script {
        /// The DiT's evaluations (counted across the batch) whose derivative is NaN.
        var nonFinite: Set<Int> = []
        /// The evaluation whose call raises the cancellation.
        var cancelAt: Int?
        /// The decoder's pictures NaN.
        var decodesNaN = false
        var cancellation: Cancellation?
        var evaluations = 0
        /// The evaluations left the loop told the DiT, before each.
        var told: [Int] = []
        var decoderOpened = 0
        /// How long the DiT takes to open, and how many opened.
        var openingPause = RenderLoopTests.pause
        var ditOpened = 0
        /// The text's encoding raises the cancellation (the DiT opening beside it).
        var cancelAtEncoding = false
        /// How long the decoder takes to open.
        var decoderPause = 0.0
        var decoded = 0
        var tokenized = 0
        /// The shapes each preparation was asked at, the part's then the decoder's.
        var prepared: [String] = []
    }
    nonisolated(unsafe) fileprivate static var script = Script()

    /// The text and the DiT's opening, each as long: what image 0's times hold and no other's.
    fileprivate static let pause = 0.02

    override func setUp() { Self.script = Script() }

    private func model() throws -> Model {
        Model(card: .zImage, chain: try Chain(text: LoopText(), denoising: LoopDenoising(), decoding: LoopDecoding()))
    }

    private func run(seeds: [UInt64]) async throws -> (renders: [Engine.Render], events: [Engine.Event]) {
        let model = try model(), request = Request("a prompt", width: 64, height: 64, steps: 2)
        let admitted = try Admission.judge(request, chain: model.chain)
        var events: [Engine.Event] = []
        let renders = try await RenderLoop.run(LoopParts.self, request, admitted, seeds: seeds, model: model,
                                         cancellation: Self.script.cancellation) { events.append($0) }
        return (renders, events)
    }

    /// Two evaluations an image: the second image's DiT gives NaN, the first's and the third's zero.
    func testANonFiniteLatentIsUnusableAndNotDecoded() async throws {
        Self.script.nonFinite = [2, 3]
        let (renders, events) = try await run(seeds: [1, 2, 3])
        XCTAssertEqual(renders.map(\.seed), [1, 3], "the images that were finite, in their order")
        XCTAssertEqual(Self.script.evaluations, 6, "every image denoised")
        XCTAssertEqual(Self.script.decoderOpened, 1, "one decoder for the batch")
        XCTAssertEqual(Self.script.decoded, 2, "the lost image never reaches the decoder")
        var unusable: [(Int, Engine.Stage)] = [], images: [Int] = [], decoding: [Int] = []
        for event in events {
            switch event {
            case let .unusable(image, stage): unusable.append((image, stage))
            case let .image(index, _): images.append(index)
            case let .stage(.decoding, image): decoding.append(image)
            default: break
            }
        }
        XCTAssertEqual(unusable.map(\.0), [1])
        XCTAssertEqual(unusable.map(\.1), [.denoising])
        XCTAssertEqual(images, [0, 2], "each image keeps its index in the batch")
        XCTAssertEqual(decoding, [0, 2], "the decoding announced for the images decoded alone")
    }

    /// **The evaluations left**, told before each: this image's and the batch's after it, down to the last.
    func testTheDiTIsToldTheEvaluationsLeft() async throws {
        _ = try await run(seeds: [1, 2, 3])
        XCTAssertEqual(Self.script.told, [6, 5, 4, 3, 2, 1])
    }

    /// Image 0's times hold the text and the DiT's opening (beside the text, from the tokens on: what is left of it once
    /// the text is done is image 0's denoising); another's, its own denoising and decoding alone.
    func testImageZerosTimesHoldTheTextAndTheOpening() async throws {
        let (renders, _) = try await run(seeds: [1, 2])
        XCTAssertEqual(renders.count, 2)
        let (first, second) = (renders[0].timings, renders[1].timings)
        XCTAssertGreaterThanOrEqual(first.tokenizer, Self.pause)
        XCTAssertGreaterThanOrEqual(first.text, first.tokenizer)
        XCTAssertGreaterThanOrEqual(first.total, 2 * Self.pause, "the DiT's opening, from the tokens on, is image 0's")
        XCTAssertGreaterThanOrEqual(first.total, first.text + first.denoising + first.decoding)
        XCTAssertEqual(second.text, 0)
        XCTAssertEqual(second.tokenizer, 0)
        XCTAssertLessThan(second.denoising, Self.pause, "no opening in another image's denoising")
        XCTAssertGreaterThanOrEqual(second.total, second.denoising + second.decoding)
    }

    /// A cancellation raised during the denoising stops the loop at its next check: nothing more is evaluated or decoded.
    func testACancellationStopsTheLoop() async throws {
        let cancellation = Cancellation()
        Self.script.cancellation = cancellation
        Self.script.cancelAt = 2
        await XCTAssertThrowsErrorAsync(try await run(seeds: [1, 2, 3])) { XCTAssertEqual($0 as? EngineError, .cancelled) }
        XCTAssertEqual(Self.script.evaluations, 3)
        XCTAssertEqual(Self.script.decoderOpened, 0)
    }

    /// **A cancellation at the batch's last evaluation**: the decoder opened beside it is waited for, not left to open
    /// past the render.
    func testACancellationAtTheLastEvaluationWaitsForTheDecoderBeside() async throws {
        let cancellation = Cancellation()
        Self.script.cancellation = cancellation
        Self.script.cancelAt = 1
        Self.script.decoderPause = 0.2
        await XCTAssertThrowsErrorAsync(try await run(seeds: [1])) { XCTAssertEqual($0 as? EngineError, .cancelled) }
        XCTAssertEqual(Self.script.evaluations, 2)
        XCTAssertEqual(Self.script.decoderOpened, 1, "opened beside the last evaluation, and waited for")
        XCTAssertEqual(Self.script.decoded, 0)
    }

    /// **A cancellation while the DiT opens beside the text** (a compilation of minutes): the render ends without waiting for
    /// the opening, which is stopped and opens nothing.
    func testACancellationDuringTheOpeningDoesNotWaitForIt() async throws {
        Self.script.cancellation = Cancellation()
        Self.script.cancelAtEncoding = true
        Self.script.openingPause = 60
        let start = Date()
        await XCTAssertThrowsErrorAsync(try await run(seeds: [1])) { XCTAssertEqual($0 as? EngineError, .cancelled) }
        XCTAssertLessThan(Date().timeIntervalSince(start), 10, "the opening's minute not waited for")
        XCTAssertEqual(Self.script.ditOpened, 0)
        XCTAssertEqual(Self.script.evaluations, 0)
    }

    /// The same, the loop already waiting for the DiT once the text is done: woken by the cancellation, not by the opening.
    func testACancellationWhileTheLoopWaitsForTheDiTEndsTheWait() async throws {
        let cancellation = Cancellation()
        Self.script.cancellation = cancellation
        Self.script.openingPause = 60
        let start = Date()
        Task { try await Task.sleep(for: .seconds(0.3)); cancellation.cancel() }
        await XCTAssertThrowsErrorAsync(try await run(seeds: [1])) { XCTAssertEqual($0 as? EngineError, .cancelled) }
        XCTAssertLessThan(Date().timeIntervalSince(start), 10, "the opening's minute not waited for")
        XCTAssertEqual(Self.script.ditOpened, 0)
        XCTAssertEqual(Self.script.evaluations, 0)
    }

    /// Every latent lost at the DiT: the batch fails there, no decoder opened.
    func testABatchLostAtTheDiTFailsThere() async throws {
        Self.script.nonFinite = Set(0..<4)
        await XCTAssertThrowsErrorAsync(try await run(seeds: [1, 2])) { XCTAssertEqual($0 as? EngineError, .nonFiniteImage(stage: .denoising)) }
        XCTAssertEqual(Self.script.decoderOpened, 0)
    }

    /// **A preparation** (`RenderLoop.preparation`): the prompt tokenized first, the part's specializations then the
    /// decoder's, each at the latent's shape the render opens it; nothing opened, nothing evaluated.
    func testAPreparationIsThePartsThenTheDecoders() throws {
        let model = try model(), request = Request("a prompt", width: 64, height: 128, steps: 2)
        let admitted = try Admission.judge(request, chain: model.chain)
        let all = try RenderLoop.preparation(LoopParts.self)(request, admitted, model)
        XCTAssertEqual(Self.script.tokenized, 1)
        XCTAssertEqual(all.map(\.name), ["part", "decoder"])
        XCTAssertEqual(Self.script.prepared, ["part \(admitted.height)×\(admitted.width)", "decoder \(admitted.height)×\(admitted.width)"])
        XCTAssertEqual(Self.script.decoderOpened + Self.script.evaluations, 0)
    }

    /// Every picture lost at the decoder: each said unusable there, the batch failing at the decoding.
    func testABatchLostAtTheDecoderFailsThere() async throws {
        Self.script.decodesNaN = true
        var unusable: [(Int, Engine.Stage)] = []
        let model = try model(), request = Request("a prompt", width: 64, height: 64, steps: 2)
        let admitted = try Admission.judge(request, chain: model.chain)
        await XCTAssertThrowsErrorAsync(try await RenderLoop.run(LoopParts.self, request, admitted, seeds: [1, 2], model: model, cancellation: nil) {
            if case let .unusable(image, stage) = $0 { unusable.append((image, stage)) }
        }) { XCTAssertEqual($0 as? EngineError, .nonFiniteImage(stage: .decoding)) }
        XCTAssertEqual(unusable.map(\.0), [0, 1])
        XCTAssertEqual(unusable.map(\.1), [.decoding, .decoding])
    }

    /// **What the loop holds beside its DiT is on the DiT's floor** (`RenderLoop.held`): a latent's bytes for the noise,
    /// the latent and a step's derivative, each page of the solver, each image of the batch already denoised, the image
    /// to start from, a variation's second draw.
    func testTheLoopsLatentsAreCountedOnTheDiTsFloor() {
        let latent = 1000 * MemoryLayout<Float>.size
        var request = Request("a prompt", width: 64, height: 64)
        XCTAssertEqual(RenderLoop.held(values: 1000, request: request, images: 1, encodes: false), 3 * latent)
        request.solver = .unipc
        XCTAssertEqual(RenderLoop.held(values: 1000, request: request, images: 1, encodes: false), (3 + 4) * latent)
        XCTAssertEqual(RenderLoop.held(values: 1000, request: request, images: 4, encodes: true), (3 + 4 + 3 + 1) * latent)
        request.variations = [Variation(seed: 7, strength: 0.3)]
        XCTAssertEqual(RenderLoop.held(values: 1000, request: request, images: 4, encodes: true), (3 + 4 + 3 + 1 + 1) * latent)
    }
}

private struct LoopText: TextModule {
    var output: TextFormat { TextFormat("loop") }
}

/// Two steps, two evaluations.
private struct LoopDenoising: DenoisingModule {
    var model: String { "loop" }
    var entry: TextFormat { TextFormat("loop") }
    var space: LatentSpace { .flux }
    var defaultSteps: Int { 2 }
    func sigmas(steps: Int) -> [Float] { [1, 0.5, 0] }
    func plan(height: Int, width: Int, steps: Int, start: Int) -> DenoisingPlan { DenoisingPlan(startStep: 0, startSigma: 1, evaluations: 2) }
}

private struct LoopDecoding: DecodingModule {
    var space: LatentSpace { .flux }
}

private struct LoopParts: RenderParts {
    typealias Decoder = LoopDecoder
    init(_ request: Request, _ admitted: Admission, model: Model) throws {}
    static func admit(_ outline: RequestOutline, model: Model) throws {}
    var encodes: Bool { false }
    mutating func tokens() throws -> Int {
        Thread.sleep(forTimeInterval: RenderLoopTests.pause)
        RenderLoopTests.script.tokenized += 1
        return 3
    }
    mutating func encode(ahead: Stage.Ahead?) async throws -> Bool {
        if RenderLoopTests.script.cancelAtEncoding { RenderLoopTests.script.cancellation?.cancel() }
        return false
    }
    mutating func image(ahead: Stage.Ahead?) async throws -> Latent? { nil }
    func denoiser(height: Int, width: Int, pending: Int) async throws -> any RenderDenoiser {
        try await Task.sleep(for: .seconds(RenderLoopTests.script.openingPause))
        RenderLoopTests.script.ditOpened += 1
        return LoopDiT()
    }
    func give(_ dit: any RenderDenoiser) async throws {}
    func prepare(height: Int, width: Int) throws -> [Preparation] {
        XCTAssertEqual(RenderLoopTests.script.tokenized, 1, "prepared after its tokens")
        RenderLoopTests.script.prepared.append("part \(height)×\(width)")
        return [.specialization(Functions.Specialization(URL(fileURLWithPath: "/part"), unit: .gpu))]
    }
    var decoderPath: String { "" }
}

private final class LoopDiT: RenderDenoiser {
    func expect(evaluations: Int) { RenderLoopTests.script.told.append(evaluations) }
    func close() async {}
    func derivative(_ latent: [Float], sigma: Float, solver: Solver, first: Bool) async throws -> [Float] {
        let n = RenderLoopTests.script.evaluations
        RenderLoopTests.script.evaluations += 1
        if RenderLoopTests.script.cancelAt == n { RenderLoopTests.script.cancellation?.cancel() }
        return [Float](repeating: RenderLoopTests.script.nonFinite.contains(n) ? .nan : 0, count: latent.count)
    }
}

private struct LoopDecoder: LatentDecoder {
    let pixels: Int
    static func open(_ admitted: Int) async throws -> LoopDecoder {
        try await Task.sleep(for: .seconds(RenderLoopTests.script.decoderPause))
        RenderLoopTests.script.decoderOpened += 1
        return LoopDecoder(pixels: admitted)
    }
    /// What it judged: the pixels it will give.
    static func admit(path: String, latentHeight: Int, latentWidth: Int, budget: Int) throws -> Int {
        let factor = LatentSpace.flux.factor
        return 3 * factor * latentHeight * factor * latentWidth
    }
    static func prepare(path: String, latentHeight: Int, latentWidth: Int, budget: Int) throws -> [Preparation] {
        RenderLoopTests.script.prepared.append("decoder \(latentHeight)×\(latentWidth)")
        return [.specialization(Functions.Specialization(URL(fileURLWithPath: "/decoder"), unit: .gpu))]
    }
    func pixels(_ latent: [Float]) async throws -> [Float] {
        RenderLoopTests.script.decoded += 1
        return [Float](repeating: RenderLoopTests.script.decodesNaN ? .nan : 0, count: pixels)
    }
}

