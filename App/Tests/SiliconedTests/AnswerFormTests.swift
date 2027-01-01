import XCTest
@testable import SiliconedKit

/// **An answer is held to its form as it is written** (`AnswerForm`).
final class AnswerFormTests: XCTestCase {
    private func reads(_ form: AnswerForm, _ text: String) -> (carries: Bool, complete: Bool) {
        var r = AnswerForm.Reader(form)
        guard r.accepts(text.utf8) else { return (false, false) }
        r.read(text.utf8)
        return (true, r.complete)
    }

    func testAFormTakesWhatItSaysAndNothingElse() {
        let form = AnswerForm.object([("say", .text), ("of", .maybe(.names(["a \"b\"", "c"]))), ("n", .list(.whole)), ("s", .number)])
        for right in [#"{"say": "é\n\"x\" \u00e9", "of": "a \"b\"", "n": [], "s": 0.6}"#, #"{"say": "", "of": null, "n": [1, 22], "s": 12}"#] {
            XCTAssertTrue(reads(form, right).complete, right)
        }
        for wrong in [#"{"of"#, #"{"say": "x", "of": "d"#, #"{"say": "x"}"#, #"{"say": "\x"#, #"{"say": "x", "of": "c", "n": [1,2"#, #"{"say": "x", "of": "c", "n": [], "s": .5"#, "{ "] {
            XCTAssertFalse(reads(form, wrong).carries, wrong)
        }
        XCTAssertTrue(reads(form, #"{"say": "x", "of"#).carries)
        XCTAssertFalse(reads(form, #"{"say": "x", "of"#).complete)
    }

    func testFieldsInAnyOrder() {
        let form = AnswerForm.object(first: [("a", .bool)], any: [("b", .whole), ("c", .text)])
        for right in [#"{"a": true}"#, #"{"a": false, "c": "", "b": 3}"#] { XCTAssertTrue(reads(form, right).complete, right) }
        XCTAssertFalse(reads(form, #"{"b""#).carries)
    }

    /// « Use moss to make me a market »: wanting a field that is not there, it wrote « of » again and again (28/12).
    func testAFieldIsWrittenOnce() {
        let form = AnswerForm.list(.object(first: [("a", .bool)], any: [("b", .whole), ("c", .text)]))
        XCTAssertFalse(reads(form, #"[{"a": true, "b": 1, "b"#).carries)
        XCTAssertTrue(reads(form, #"[{"a": true, "b": 1}, {"a": true, "b": 1, "c": "x"}]"#).complete)
    }

    func testItEndsWhereNothingFollows() {
        var r = AnswerForm.Reader(.list(.whole))
        r.read("[1".utf8)
        XCTAssertFalse(r.ended)
        r.read("]".utf8)
        XCTAssertTrue(r.ended)
    }

    /// The best token is passed over when it breaks the form, and a character cut in two by its tokens is not.
    func testThePickIsTheBestTheFormLetsThrough() {
        let tokens: [[UInt8]] = [Array("cat".utf8), Array("\"kr".utf8), Array("\"anima\"".utf8), [], [0x22, 0xC3], [0xA9, 0x22]]
        func pick(_ form: AnswerForm, after: [UInt8] = [], _ scores: [Float]) -> Int? {
            var r = AnswerForm.Reader(form)
            r.read(after)
            return tokens.withUnsafeBufferPointers { bytes in r.pick(scores) { bytes[$0] } }
        }
        XCTAssertEqual(pick(.names(["krea2", "anima"]), [9, 1, 2, 8, 7, 0]), 2)
        XCTAssertEqual(pick(.names(["krea2"]), [9, 1, 2, 8, 7, 0]), 1)
        XCTAssertEqual(pick(.text, [9, 1, 2, 8, 7, 0]), 4)
        XCTAssertEqual(pick(.text, after: tokens[4], [1, 0, 0, 8, 0, 7]), 5)
        XCTAssertNil(pick(.whole, [9, 1, 2, 8, 7, 0]))
    }
}

private extension Array where Element == [UInt8] {
    func withUnsafeBufferPointers<R>(_ body: ([UnsafeBufferPointer<UInt8>]) -> R) -> R {
        let held = map { bytes in let b = UnsafeMutableBufferPointer<UInt8>.allocate(capacity: bytes.count); _ = b.initialize(from: bytes); return b }
        defer { held.forEach { $0.deallocate() } }
        return body(held.map { UnsafeBufferPointer($0) })
    }
}
