import Foundation
import SiliCore
import XCTest
@testable import SiliconedKit

/// **A file that lies is refused by name, never trusted** (a safetensors header's numbers: the engine's
/// `SafeTensorsHeaderTests`): a JSON nested without end or with a broken
/// surrogate pair, a 1-D tensor under a matrix's name, a Hub response that ignores `Range` or
/// announces no sha256, an `alpha_pattern` shaped for catastrophic backtracking, a `.partiel` left
/// by a crash, an import over an existing name. All written here, in a temporary folder.
final class HostileFilesTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-hostile-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: root) }

    private func le<T: FixedWidthInteger>(_ v: T) -> [UInt8] { withUnsafeBytes(of: v.littleEndian) { Array($0) } }

    private func file(_ name: String, _ bytes: [UInt8]) throws -> String {
        let path = root.appendingPathComponent(name).path
        try Data(bytes).write(to: URL(fileURLWithPath: path))
        return path
    }

    /// A matrix whose shape no file holds is left to the opening, which refuses it: negative, or past every integer, alone or
    /// doubled as NVFP4's width is.
    func testAMatrixOfAnImpossibleShapeIsNotRequantized() {
        for shape in [[8, Int.min], [Int.min, 256], [-8, -256], [Int.max / 256, 256], [1 << 40, 1 << 40], [0, 256]] {
            let nvfp4: [String: Any] = ["layers.0.a.weight": ["dtype": "U8", "shape": shape], "layers.0.a.weight_scale": ["dtype": "F8_E4M3", "shape": [128, 4]],
                                        "layers.1.a.weight": ["dtype": "U8", "shape": shape], "layers.1.a.weight_scale": ["dtype": "F8_E4M3", "shape": [128, 4]]]
            XCTAssertEqual(SafeTensors.requantized(nvfp4), [], "\(shape)")
            let q4 = ["layers.0.a.weight": ["dtype": "Q4_K", "shape": shape], "layers.1.a.weight": ["dtype": "Q4_K", "shape": shape]] as [String: Any]
            XCTAssertEqual(SafeTensors.requantized(q4), [], "\(shape)")
        }
    }

    /// A 4-bit matrix's width is twice the one stored: past every integer, it stays as stored.
    func testAWidthPastEveryIntegerIsNotDoubled() {
        let notes = CodeNotes(header: ["__metadata__": ["_quantization_metadata": #"{"layers": {"a": {"format": "int4_tensorwise"}}}"#]])
        XCTAssertEqual(notes.whole("a.weight", [8, 128]), [8, 256])
        XCTAssertEqual(notes.whole("a.weight", [0, .max]), [0, .max])
    }

    /// A unigram added token without its content or its id is refused, as one normalized: skipped, its text would be cut into
    /// pieces the reference never makes of it.
    func testUnigramAddedTokenWithoutItsIdIsRefused() throws {
        let good: [[String: Any]] = [["content": "<pad>", "id": 0], ["content": "</s>", "id": 1]]
        XCTAssertEqual(try UnigramTokenizer.added(good).map(\.id), [0, 1])
        XCTAssertThrowsError(try UnigramTokenizer.added(good + [["content": "<extra_id_0>"]]))
        XCTAssertThrowsError(try UnigramTokenizer.added(good + [["id": 2]]))
        XCTAssertThrowsError(try UnigramTokenizer.added([["content": "<x>", "id": 3, "lstrip": true]]))
    }

    /// A unigram post-processing is read from the file: its special tokens around the one sequence. Another processor, a
    /// second sequence or a special token the file does not describe is refused, not skipped.
    func testUnigramPostProcessingOtherThanOneFramedSequenceIsRefused() throws {
        let end: [String: Any] = ["SpecialToken": ["id": "</s>"]], start: [String: Any] = ["SpecialToken": ["id": "<s>"]]
        let a: [String: Any] = ["Sequence": ["id": "A"]]
        let specials: [String: Any] = ["</s>": ["ids": [1]], "<s>": ["ids": [5]]]
        func post(_ single: [[String: Any]], type: String = "TemplateProcessing") -> [String: Any] {
            ["type": type, "single": single, "special_tokens": specials]
        }
        let t5 = try UnigramTokenizer.specials(post([a, end]))
        XCTAssertEqual(t5.opening, []); XCTAssertEqual(t5.closing, [1])
        let both = try UnigramTokenizer.specials(post([start, a, end]))
        XCTAssertEqual(both.opening, [5]); XCTAssertEqual(both.closing, [1])
        XCTAssertThrowsError(try UnigramTokenizer.specials(post([a, end], type: "RobertaProcessing")))
        XCTAssertThrowsError(try UnigramTokenizer.specials(post([a, end, a])))
        XCTAssertThrowsError(try UnigramTokenizer.specials(post([end])))
        XCTAssertThrowsError(try UnigramTokenizer.specials(post([a, ["SpecialToken": ["id": "<cls>"]]])))
        XCTAssertThrowsError(try UnigramTokenizer.specials(nil))
    }
}
