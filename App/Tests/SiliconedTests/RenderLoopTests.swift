import Foundation
import SiliCore
import XCTest
@testable import SiliconedKit

/// **The render every family runs** (`RenderLoop`), on the CPU alone: a family's part whose text, DiT and decoder are
/// fakes — the DiT's derivative zero, or NaN for the evaluations a test says, the decoder's picture zero or NaN. What is
/// judged is the loop's: a latent gone non-finite is said `.unusable` at the denoising and never decoded, the images
/// keep their index in the batch, image 0's times hold the text and the DiT's opening and the others' do not, a
/// cancellation stops the loop, a batch left with no image fails at the stage where it was lost, and a DiT refused under
/// B is refused before the text computes, what it judged the DiT it opens. Its preparation
/// (`preparation`): the part's specializations after its tokens, then the decoder's, at the shapes the render opens them.
final class RenderLoopTests: XCTestCase {
    /// What the fakes do, set by each test before it runs the loop.
    fileprivate struct Script {
        /// The DiT's evaluations (counted across the batch) whose derivative is NaN.
        var nonFinite: Set<Int> = []
        /// The evaluation whose call raises the cancellation.
        var cancelAt: Int?
        /// The decoder's pictures lost.
        var decodesNaN = false
        var cancellation: Cancellation?
        var evaluations = 0
        /// The evaluations left the loop told the DiT, before each.
        var told: [Int] = []
        var decoderOpened = 0
        /// How long the DiT takes to open.
        var openingPause = RenderLoopTests.pause
        /// The text's encoding raises the cancellation (the DiT opening beside it).
        var cancelAtEncoding = false
        /// How long the decoder takes to open.
        var decoderPause = 0.0
        var decoded = 0
        /// The decoder hands a movie with each picture; those not let go yet, and the most there were.
        var decodesMovies = false
        var alive = 0, mostAlive = 0
        var tokenized = 0
        /// The DiT's judgment refuses (`admitDenoiser`); what the text encoded, and what the DiT opened was judged.
        var refusesDiT = false
        var encoded = 0
        var opened: [Int] = []
        /// The latent's streams where not the one by default; the derivative of each, the latents and each stream's σ the
        /// DiT was given, an evaluation each.
        var streams: [LatentStream]?
        var derivatives: [Float] = []
        var latents: [[Float]] = []
        var sigmas: [[Float]] = []
        /// The shapes each preparation was asked at, the part's then the decoder's.
        var prepared: [String] = []
    }
    nonisolated(unsafe) fileprivate static var script = Script()

    /// The text and the DiT's opening, each as long: what image 0's times hold and no other's.
    fileprivate static let pause = 0.02

    override func setUp() { Self.script = Script() }
    override func tearDown() { RenderLoop.keeping = nil }

    private func model() throws -> Model {
        Model(card: .of(.zImage), chain: try Chain(text: LoopText(), denoising: LoopDenoising(), decoding: LoopDecoding()))
    }

    private func run(seeds: [UInt64]) async throws -> (renders: [Engine.Render], events: [Engine.Event]) {
        try await run(cells: seeds.map { Request.Cell(seed: $0) })
    }

    private func run(cells: [Request.Cell]) async throws -> (renders: [Engine.Render], events: [Engine.Event]) {
        let model = try model(), request = Request("a prompt", width: 64, height: 64, steps: 2)
        let admitted = try cells.map { try Admission.judge(request.rendering($0), chain: model.chain) }
        var events: [Engine.Event] = []
        try await RenderLoop.run(LoopParts.self, request, admitted, cells: cells, model: model,
                                 cancellation: Self.script.cancellation) { events.append($0) }
        return (events.compactMap { if case .image(_, let render) = $0 { render } else { nil } }, events)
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

    /// **Two streams under two schedulers** (a video and its sound): one evaluation a step for both, each at the σ of its own
    /// schedule, each stepped by it over its own values.
    func testEachStreamWalksItsOwnSchedule() async throws {
        Self.script.streams = [LatentStream("", count: 3, schedule: [1, 0.5, 0]), LatentStream("sound", count: 2, schedule: [1, 0.25, 0])]
        Self.script.derivatives = [1, -2]
        _ = try await run(seeds: [1])
        XCTAssertEqual(Self.script.sigmas, [[1, 1], [0.5, 0.25]])
        XCTAssertEqual(Self.script.latents, [[0, 0, 0, 0, 0], [-0.5, -0.5, -0.5, 1.5, 1.5]])
    }

    /// **A train of cells**: one DiT, one decoder, each image walked by its own cell's solver and handed over with it, in
    /// the cells' order — a seed repeated under another solver is another image.
    func testATrainWalksEachCellsSolver() async throws {
        let cells = [Request.Cell(seed: 1), Request.Cell(seed: 1, solver: .unipc), Request.Cell(seed: 2, solver: .dpmpp2m)]
        let (renders, events) = try await run(cells: cells)
        XCTAssertEqual(renders.map(\.seed), [1, 1, 2])
        XCTAssertEqual(renders.map(\.solver), [.euler, .unipc, .dpmpp2m])
        XCTAssertEqual(Self.script.opened.count, 1, "one DiT for the train")
        XCTAssertEqual(Self.script.decoderOpened, 1, "one decoder for the train")
        XCTAssertEqual(Self.script.told, [6, 5, 4, 3, 2, 1])
        let plans = events.compactMap { if case .start(let p) = $0 { p.images.count } else { nil } }
        XCTAssertEqual(plans, [3], "a plan an image")
    }

    /// **A cell the render would refuse never enters the queue**: a train is one call, refused whole on any of its cells,
    /// so the door judges each cell's strength and the job's guidance as the render does — a series whose strengths reach 0
    /// is refused at once.
    func testTheDoorRefusesASeriesWithARefusedCell() throws {
        let manifest = Family.mossImage.traits.manifest
        let model = Model(card: .of(.mossImage), chain: try Chain(
            text: Family.mossImage.drawnText, denoising: Family.mossImage.drawnDenoiser,
            decoding: GraphDecodingModule(manifest, path: ""), encoding: GraphEncodingModule(manifest, path: "")))
        let outline = RequestOutline("p", width: 512, height: 512, start: .init(width: 512, height: 512))
        let strengths = [0.8, 0.4].map { Request.Cell(seed: 1, strength: $0) }
        XCTAssertNoThrow(try Admission.cells(strengths, of: outline, steps: 8, guidance: nil, model: model))
        XCTAssertThrowsError(try Admission.cells(strengths + [Request.Cell(seed: 1, strength: 0)], of: outline, steps: 8,
                                                 guidance: nil, model: model)) {
            XCTAssertEqual($0 as? EngineError, .strengthOutOfRange(strength: 0))
        }
        // The job's guidance, judged as the render judges it: any scale of the rack on a model that guides, no infinite one.
        XCTAssertNoThrow(try Admission.cells(strengths, of: outline, steps: 8, guidance: 1, model: model))
        XCTAssertNoThrow(try Admission.cells(strengths, of: outline, steps: 8, guidance: 7.5, model: model))
        XCTAssertThrowsError(try Admission.cells(strengths, of: outline, steps: 8, guidance: .infinity, model: model)) {
            XCTAssertEqual($0 as? EngineError, .guidanceUnsupported(guidance: .infinity, model: "moss-image"))
        }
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
        XCTAssertEqual(Self.script.opened, [])
        XCTAssertEqual(Self.script.evaluations, 0)
    }

    /// The same, the loop already waiting for the DiT once the text is done: woken by the cancellation, not by the opening.
    func testACancellationWhileTheLoopWaitsForTheDiTEndsTheWait() async throws {
        let cancellation = Cancellation()
        Self.script.cancellation = cancellation
        Self.script.openingPause = 60
        let start = Date()
        _ = Task { try await Task.sleep(for: .seconds(0.3)); cancellation.cancel() }
        await XCTAssertThrowsErrorAsync(try await run(seeds: [1])) { XCTAssertEqual($0 as? EngineError, .cancelled) }
        XCTAssertLessThan(Date().timeIntervalSince(start), 10, "the opening's minute not waited for")
        XCTAssertEqual(Self.script.opened, [])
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
        await XCTAssertThrowsErrorAsync(try await RenderLoop.run(LoopParts.self, request, [admitted, admitted], cells: [Request.Cell(seed: 1), Request.Cell(seed: 2)],
                                                                 model: model, cancellation: nil) {
            if case let .unusable(image, stage) = $0 { unusable.append((image, stage)) }
        }) { XCTAssertEqual($0 as? EngineError, .nonFiniteImage(stage: .decoding)) }
        XCTAssertEqual(unusable.map(\.0), [0, 1])
        XCTAssertEqual(unusable.map(\.1), [.decoding, .decoding])
    }

    /// **What a decoder computed is judged before it is clamped** (`GraphVAEDecoder.finish`), a picture's or a frame's, in
    /// every pipeline's step: an infinity clamped passed for a white, a NaN brought to 8 bits stopped the worker.
    func testAPlaneThatIsNotFiniteIsRefusedBeforeItIsClamped() throws {
        let latents = try Family.allCases.map { ($0, try XCTUnwrap($0.drawnPipeline.latent)) }
        XCTAssertGreaterThan(Set(latents.map { $0.1.picture?.rawValue ?? "none" }).count, 2)
        for (family, latent) in latents {
            for value in [Float.nan, .infinity, -.infinity] {
                for truncated in [true, false] {
                    var plane = [Float](repeating: 0.25, count: 12)
                    plane[7] = value
                    XCTAssertThrowsError(try GraphVAEDecoder.finish(&plane, latent, truncated: truncated), "\(family), \(value)") { XCTAssertTrue($0 is FiniteImage.Lost) }
                }
            }
            var plane = [Float](repeating: 0.25, count: 12)
            XCTAssertNoThrow(try GraphVAEDecoder.finish(&plane, latent, truncated: true))
        }
    }

    /// **A batch holds one image at a time**: each is let go once its event is handled, before the next is decoded.
    func testABatchHoldsOneImageAtATime() async throws {
        Self.script.decodesMovies = true
        let cells = (1...4).map { Request.Cell(seed: $0) }
        let model = try model(), request = Request("a prompt", width: 64, height: 64, steps: 2)
        let admitted = try cells.map { try Admission.judge(request.rendering($0), chain: model.chain) }
        var images = 0
        try await RenderLoop.run(LoopParts.self, request, admitted, cells: cells, model: model, cancellation: nil) {
            if case .image(_, let render) = $0 { images += render.movie == nil ? 0 : 1 }
        }
        XCTAssertEqual(images, 4)
        XCTAssertEqual(Self.script.mostAlive, 1)
        XCTAssertEqual(Self.script.alive, 0)
    }

    /// **Latents that cannot be kept** (a full disk, a folder gone) cost the net they are, not the render.
    func testARenderOutlivesItsKeptLatents() async throws {
        RenderLoop.keeping = FileManager.default.temporaryDirectory.appendingPathComponent("no-folder-\(UUID().uuidString)/1.latents")
        let (renders, _) = try await run(seeds: [1, 2])
        XCTAssertEqual(renders.map(\.seed), [1, 2])
    }

    /// **A render taken again at its decoding writes nothing** (`Engine.written`): the prompt its latents are of is the one
    /// the first pass wrote, or the one typed where it wrote none; the writer is not asked, no stage announced.
    func testAResumedRenderDoesNotWriteAgain() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).latents")
        defer { try? FileManager.default.removeItem(at: url) }
        try KeptLatents(tokens: 3, images: [KeptLatents.Image(index: 0, latent: [0.25], timings: Engine.Timings(), elapsed: 60)]).write(to: url)
        RenderLoop.keeping = url
        let family = try XCTUnwrap(Family.allCases.first { $0.traits.shortPrompt != nil })
        let model = Model(card: .of(family), library: Library(root: FileManager.default.temporaryDirectory), chain: try model().chain)
        var request = Request("a cat", width: 64, height: 64), said = 0
        request.rewrite = "Write it out."
        let typed = try await Engine().written(request, model: model, cancellation: nil) { _ in said += 1 }
        XCTAssertEqual(typed.0, request)
        XCTAssertNil(typed.typed)
        request.written = "a cat asleep on a windowsill, the evening sun behind it"
        let written = try await Engine().written(request, model: model, cancellation: nil) { _ in said += 1 }
        XCTAssertEqual(written.0.prompt, request.written)
        XCTAssertEqual(written.typed, "a cat")
        XCTAssertEqual(said, 0)
    }

    /// **A seed's noise drawn with its conditions is taken once, by that seed's draw**: a variation's seed gets none of it.
    func testTheNoiseDrawnWithTheConditionsIsTakenOnce() {
        let handed = HandedNoise()
        XCTAssertNil(handed.take(1))
        handed.give([0.5, -1], seed: 1)
        XCTAssertNil(handed.take(2))
        XCTAssertEqual(handed.take(1), [0.5, -1])
        XCTAssertNil(handed.take(1))
    }

    /// **A text that is not finite fails before the DiT and is not kept** (`RenderCache.conditioning`): the next render of
    /// the prompt encodes it again, and keeps what is finite.
    func testAConditioningThatIsNotFiniteIsNotKept() async throws {
        let model = Model(card: .of(.zImage), library: Library(root: FileManager.default.temporaryDirectory), chain: try model().chain)
        let stage = "a test's encoder \(UUID().uuidString)"
        var encoded = 0
        func conditioning(_ value: Float) async throws -> (values: FloatTensor, cached: Bool) {
            try await RenderCache.conditioning(RenderCache.Key(stage), of: model) { encoded += 1; return FloatTensor([1, 2], floats: [0.5, value]) }
        }
        for value in [Float.nan, .infinity] {
            await XCTAssertThrowsErrorAsync(try await conditioning(value)) { XCTAssertEqual($0 as? EngineError, .nonFiniteImage(stage: .text)) }
        }
        let first = try await conditioning(1), again = try await conditioning(2)
        XCTAssertEqual(first.values.floats, [0.5, 1])
        XCTAssertFalse(first.cached)
        XCTAssertEqual(again.values.floats, [0.5, 1])
        XCTAssertTrue(again.cached)
        XCTAssertEqual(encoded, 3)
    }

    /// **A DiT refused under B is refused before the text computes** (`RenderParts.admitDenoiser`): after the tokens, which
    /// its shapes need, before `encode`; nothing opened, nothing decoded. Judged, the DiT opened is the one judged.
    func testADiTRefusedUnderBIsRefusedBeforeTheText() async throws {
        Self.script.refusesDiT = true
        await XCTAssertThrowsErrorAsync(try await run(seeds: [1])) { XCTAssertTrue($0 is DiTRefused, "\($0)") }
        XCTAssertEqual(Self.script.tokenized, 1, "the tokens first: the DiT's shapes")
        XCTAssertEqual(Self.script.encoded, 0, "no text computed")
        XCTAssertEqual(Self.script.evaluations + Self.script.decoderOpened, 0)
        Self.script = Script()
        _ = try await run(seeds: [1])
        XCTAssertEqual(Self.script.encoded, 1)
        XCTAssertEqual(Self.script.opened, [LoopParts.judged], "what was judged, opened")
    }

    /// **The shared files are hashed once the render is judged** (`RenderLoop.judged`): not for a render B refuses or one
    /// cancelled; for any other failure of the judgments, before it goes up — a damaged file found says so in its place.
    func testTheSharedFilesAreHashedAfterTheJudgmentUnlessBRefuses() async throws {
        var hashed = 0
        /// The error `judged` throws, nil when it returns.
        func failure(hash: () async throws -> Void, _ body: () async throws -> Int) async -> Error? {
            do { _ = try await RenderLoop.judged(hash: hash, body); return nil } catch { return error }
        }
        let value = try await RenderLoop.judged(hash: { hashed += 1 }) { 3 }
        XCTAssertEqual(value, 3)
        XCTAssertEqual(hashed, 1, "judged: hashed")
        for refusal in [EngineError.insufficientMemory(needed: 2 << 30, budget: 1 << 30), .cancelled] {
            hashed = 0
            let error = await failure(hash: { hashed += 1 }) { throw refusal }
            XCTAssertNotNil(error)
            XCTAssertEqual(hashed, 0, "\(refusal): nothing hashed")
        }
        hashed = 0
        let other = await failure(hash: { hashed += 1 }) { throw DiTRefused() }
        XCTAssertTrue(other is DiTRefused, "\(String(describing: other))")
        XCTAssertEqual(hashed, 1, "another failure: hashed before it goes up")
        let damaged = await failure(hash: { throw EngineError.corruptMap(file: "/vae") }) { throw DiTRefused() }
        XCTAssertEqual(damaged as? EngineError, .corruptMap(file: "/vae"), "a damaged file said in its place")
    }

    /// **What the loop holds beside its DiT is on the DiT's floor** (`RenderLoop.held`): a latent's bytes for the noise,
    /// the latent and a step's derivative, each page of the solver (the most a cell's keeps), each image of the batch
    /// already denoised, the image to start from, a variation's second draw.
    func testTheLoopsLatentsAreCountedOnTheDiTsFloor() {
        let latent = 1000 * MemoryLayout<Float>.size
        var request = Request("a prompt", width: 64, height: 64)
        let euler = Request.Cell(seed: 1), unipc = Request.Cell(seed: 1, solver: .unipc)
        XCTAssertEqual(RenderLoop.held(values: 1000, request: request, cells: [euler], encodes: false), 3 * latent)
        XCTAssertEqual(RenderLoop.held(values: 1000, request: request, cells: [unipc], encodes: false), (3 + 4) * latent)
        let four = [euler, unipc, euler, euler]
        XCTAssertEqual(RenderLoop.held(values: 1000, request: request, cells: four, encodes: true), (3 + 4 + 3 + 1) * latent)
        request.variations = [Variation(seed: 7, strength: 0.3)]
        XCTAssertEqual(RenderLoop.held(values: 1000, request: request, cells: four, encodes: true), (3 + 4 + 3 + 1 + 1) * latent)
    }
}

private struct LoopText: TextModule {
    var output: TextFormat { TextFormat("loop") }
}

/// Two steps, two evaluations.
private struct LoopDenoising: DenoisingModule {
    var model: String { "loop" }
    var entry: TextFormat { TextFormat("loop") }
    var space: LatentSpace { Family.zImage.traits.manifest.latentSpace }
    var defaultSteps: Int { 2 }
    var pipeline: PublishedPipeline { .fixed([1, 0.5, 0]) }
    var solvers: [Solver] { Solver.allCases }
}

private struct LoopDecoding: DecodingModule {
    var space: LatentSpace { Family.zImage.traits.manifest.latentSpace }
}

private struct LoopParts: RenderParts {
    typealias Decoder = LoopDecoder
    /// What the fake DiT's judgment gives, and its opening reads.
    static let judged = 7
    init(_ request: Request, _ admitted: Admission, model: Model) throws {}
    static func admit(_ outline: RequestOutline, model: Model) throws {}
    var encodes: Bool { false }
    mutating func tokens() throws -> Int {
        Thread.sleep(forTimeInterval: RenderLoopTests.pause)
        RenderLoopTests.script.tokenized += 1
        return 3
    }
    mutating func encode(ahead: Stage.Ahead?) async throws -> Bool {
        RenderLoopTests.script.encoded += 1
        if RenderLoopTests.script.cancelAtEncoding { RenderLoopTests.script.cancellation?.cancel() }
        return false
    }
    mutating func image(ahead: Stage.Ahead?) async throws -> Latent? { nil }
    func admitDenoiser(height: Int, width: Int, pending: Int) async throws -> Int {
        if RenderLoopTests.script.refusesDiT { throw DiTRefused() }
        return Self.judged
    }
    func denoiser(_ judged: Int, height: Int, width: Int, pending: Int) async throws -> any RenderDenoiser {
        try await Task.sleep(for: .seconds(RenderLoopTests.script.openingPause))
        RenderLoopTests.script.opened.append(judged)
        return LoopDiT()
    }
    func give(_ dit: any RenderDenoiser) async throws {}
    func streams(_ space: LatentSpace, height: Int, width: Int, schedule: [Float]) -> [LatentStream] {
        RenderLoopTests.script.streams ?? [LatentStream("", count: space.channels * height * width, schedule: schedule)]
    }
    func noise(_ space: LatentSpace, height: Int, width: Int, seed: UInt64) -> [Float] {
        if let streams = RenderLoopTests.script.streams { return [Float](repeating: 0, count: streams.reduce(0) { $0 + $1.count }) }
        return Latent.noise(space, height: height, width: width, seed: seed).values
    }
    func prepare(height: Int, width: Int) throws -> [Preparation] {
        XCTAssertEqual(RenderLoopTests.script.tokenized, 1, "prepared after its tokens")
        RenderLoopTests.script.prepared.append("part \(height)×\(width)")
        return [.specialization(Functions.Specialization(URL(fileURLWithPath: "/part"), unit: .gpu, budget: 0))]
    }
    /// What the decoder's judgment gives: the pixels it will give.
    func admitDecoder(height: Int, width: Int, budget: Int) throws -> Int {
        let factor = Family.zImage.traits.manifest.latentSpace.factor
        return 3 * factor * height * factor * width
    }
    func prepareDecoder(height: Int, width: Int, budget: Int) throws -> [Preparation] {
        RenderLoopTests.script.prepared.append("decoder \(height)×\(width)")
        return [.specialization(Functions.Specialization(URL(fileURLWithPath: "/decoder"), unit: .gpu, budget: 0))]
    }
}

/// What the fake DiT's judgment throws in place of the engine's `OverBudget`.
private struct DiTRefused: Error {}

private final class LoopDiT: RenderDenoiser {
    func expect(evaluations: Int) { RenderLoopTests.script.told.append(evaluations) }
    func close() async {}
    func derivative(_ latent: [Float], streams: [LatentStream], step: Int, solver: Solver, first: Bool) async throws -> [Float] {
        let n = RenderLoopTests.script.evaluations
        RenderLoopTests.script.evaluations += 1
        if RenderLoopTests.script.cancelAt == n { RenderLoopTests.script.cancellation?.cancel() }
        if !RenderLoopTests.script.derivatives.isEmpty {
            RenderLoopTests.script.latents.append(latent)
            RenderLoopTests.script.sigmas.append(streams.map { $0.schedule[step] })
            return zip(streams, RenderLoopTests.script.derivatives).flatMap { [Float](repeating: $1, count: $0.count) }
        }
        return [Float](repeating: RenderLoopTests.script.nonFinite.contains(n) ? .nan : 0, count: latent.count)
    }
}

private struct LoopDecoder: RenderDecoder {
    let pixels: Int
    static func open(_ admitted: Int) async throws -> LoopDecoder {
        try await Task.sleep(for: .seconds(RenderLoopTests.script.decoderPause))
        RenderLoopTests.script.decoderOpened += 1
        return LoopDecoder(pixels: admitted)
    }
    func decoded(_ latent: [Float], cancellation: Cancellation?) async throws -> Decoded {
        RenderLoopTests.script.decoded += 1
        if RenderLoopTests.script.decodesNaN { throw FiniteImage.Lost() }
        guard RenderLoopTests.script.decodesMovies else { return Decoded(pixels: [Float](repeating: 0, count: pixels)) }
        RenderLoopTests.script.alive += 1
        RenderLoopTests.script.mostAlive = max(RenderLoopTests.script.mostAlive, RenderLoopTests.script.alive)
        let bytes = UnsafeMutableRawPointer.allocate(byteCount: 1 << 16, alignment: 16)
        let data = Data(bytesNoCopy: bytes, count: 1 << 16, deallocator: .custom { p, _ in p.deallocate(); RenderLoopTests.script.alive -= 1 })
        return Decoded(pixels: [Float](repeating: 0, count: pixels), movie: Movie.File(data: data, frames: 1, framesPerSecond: 1, format: .hevc, sound: nil))
    }
}

