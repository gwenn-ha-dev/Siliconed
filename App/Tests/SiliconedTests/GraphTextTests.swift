import SiliCore
import XCTest
@testable import SiliconedKit

/// **A model's text by its manifest** (`GraphText`), without a byte of weights: the graphs sized from what they are
/// given, the text's rows known from the tokens, each tokenizer bounded by its graph's size.
final class GraphTextTests: XCTestCase {
    static let anima = Family.anima.drawnText

    /// Anima's two graphs sized from the identifiers: Qwen3-0.6B at the Qwen tokens, the conditioner at its states' rows
    /// and the T5 tokens; its context at least 512 rows, the T5 tokens past them, 1 024 wide.
    func testAnimasGraphsSizedFromTheTokens() throws {
        let short = try GraphText(ids: ["qwen": Array(1...7), "t5": Array(1...9)], Self.anima)
        XCTAssertEqual(short.sizes, [["tokens": 7], ["source": 7, "target": 9]])
        XCTAssertEqual(short.shape, [512, 1024])
        XCTAssertEqual(short.tokens, 7)
        let long = try GraphText(ids: ["qwen": Array(1...512), "t5": Array(1...512)], Self.anima)
        XCTAssertEqual(long.shape, [512, 1024])
        XCTAssertEqual(try GraphText(ids: ["qwen": [1, 2], "t5": [1]], Self.anima).sizes[1], ["source": 2, "target": 1])
    }

    /// Each tokenizer reads at most what its graph's size holds: Qwen's, Qwen3-0.6B's tokens; T5's, the conditioner's 512.
    /// Qwen's states, the conditioner's source, are bounded there too: a prompt too long, refused before any computation.
    func testEachTokenizerBoundedByItsGraph() throws {
        let text = try XCTUnwrap(Family.anima.traits.manifest.text)
        XCTAssertEqual(try GraphText.longest("t5", text), 512)
        XCTAssertEqual(try GraphText.longest("qwen", text), 1088)
        for ids in [["qwen": [1, 2], "t5": Array(1...513)], ["qwen": Array(1...513), "t5": [1, 2]]] {
            XCTAssertThrowsError(try GraphText(ids: ids, Self.anima)) { XCTAssertEqual($0 as? Request.Failure, .promptTooLong(tokens: 513, max: 512)) }
        }
    }

    /// **The refusal counts the prompt's own tokens**, and the most it may be: Z-Image's 512 rows hold the template's 8 too, and
    /// a prompt cut to « 512 » was refused again.
    func testTheRefusalCountsThePromptAlone() throws {
        let module = Family.zImage.drawnText, name = try XCTUnwrap(module.text.tokenizers.first?.name)
        XCTAssertThrowsError(try GraphText(ids: [name: Array(1...518)], module, own: [name: 510])) {
            XCTAssertEqual($0 as? Request.Failure, .promptTooLong(tokens: 510, max: 504))
        }
        XCTAssertNoThrow(try GraphText(ids: [name: Array(1...512)], module, own: [name: 504]))
    }

    /// A picture past the domain the tower's graph was traced for (512 patches a side) is refused before anything is
    /// read, with the most the domain admits at its shorter side: a reference of H3-Image at its short edge's 64 patches,
    /// 8:1. At the domain's edge it passes; the 32B's tower (H3's keyframes) has the same domain.
    func testAPictureTooElongatedRefusedByTheTowersDomain() throws {
        let module = Family.h3Image.drawnText, vision = try module.vision
        XCTAssertNoThrow(try vision.admit([(64, 512), (512, 64), (88, 88)]))
        XCTAssertThrowsError(try vision.admit([(88, 88), (64, 514)])) { XCTAssertEqual($0 as? EngineError, .imageTooElongated(ratio: 8)) }
        XCTAssertThrowsError(try vision.admit([(600, 100)])) { XCTAssertEqual($0 as? EngineError, .imageTooElongated(ratio: 5)) }
        XCTAssertThrowsError(try GraphText(ids: [:], module, grids: [(64, 514)])) { XCTAssertEqual($0 as? EngineError, .imageTooElongated(ratio: 8)) }
        XCTAssertThrowsError(try GraphVision.admit(PublishedGraph.named("qwen3vl.vision_32b"), [(514, 64)])) {
            XCTAssertEqual($0 as? EngineError, .imageTooElongated(ratio: 8))
        }
    }

    /// **An input of another width is refused**: Ideogram 4.6's conditioner reads the encoder's states, 53 248 wide. Its own
    /// output, 4 608 wide, handed to it again was sized by its rows alone and conditioned a second time, without a word.
    func testAGraphHandedAnotherWidthRefused() throws {
        let graph = try PublishedGraph.named("ideogram46.conditioner")
        XCTAssertEqual(try GraphText.sizes(graph, given: ["states": [33, 53248]]), ["caption": 33])
        XCTAssertThrowsError(try GraphText.sizes(graph, given: ["states": [33, 4608]]))
    }

    /// **A trajectory's text is what the cache would hold** (`RenderCache.given`): the output of the last graph the cache
    /// holds, never the text past the graphs the render runs after it. What the check names is not what the DiT's check
    /// gives its DiT, where such a graph follows.
    func testATrajectoryIsGivenTheTextTheCacheHolds() throws {
        var beside = 0
        for family in Family.allCases {
            let manifest = family.traits.manifest
            guard let given = manifest.checks?.trajectory?.text, let dit = manifest.checks?.dit, let text = manifest.text,
                  text.graphs.contains(where: { manifest.dit?.beside?.contains($0.graph) == true }) else { continue }
            beside += 1
            XCTAssertNotEqual(given.tensor, dit.inputs["text"], "\(family.rawValue): the DiT's own text, conditioned again")
        }
        XCTAssertGreaterThan(beside, 0)
    }

    /// Krea 2's: Qwen3-VL's twelve taps at the tokens, the template's 34 first states dropped on the tokens' axis, then the
    /// fusion, beside the DiT, at the caption's rows; it carries on `y`, 6 144 wide. The cache holds the taps alone: the
    /// fusion runs under the request's LoRAs, after it. Its caption is bounded by its graph, 512 rows.
    func testKrea2sTapsDroppedThenFused() throws {
        let module = Family.krea2.drawnText
        let text = try GraphText(ids: ["qwen": Array(1...50)], module)
        XCTAssertEqual(text.sizes, [["tokens": 50], ["caption": 16]])
        XCTAssertEqual(text.shape, [16, 6144])
        XCTAssertEqual(module.cached, 0..<1)
        XCTAssertEqual(module.text.graphs.map(module.adapted), [false, true])
        XCTAssertEqual(Family.anima.drawnText.cached, 0..<2)
        XCTAssertThrowsError(try GraphText(ids: ["qwen": Array(1...547)], module)) { XCTAssertEqual($0 as? Request.Failure, .promptTooLong(tokens: 513, max: 512)) }
        let taps = FloatTensor([4, 2, 3], floats: (0..<24).map(Float.init)).dropping(3, axis: 0)
        XCTAssertEqual(taps, FloatTensor([1, 2, 3], floats: (18..<24).map(Float.init)))
        XCTAssertEqual(FloatTensor([2, 3, 1], floats: (0..<6).map(Float.init)).dropping(1, axis: 1), FloatTensor([2, 2, 1], floats: [1, 2, 4, 5]))
    }
}
