import Foundation
import XCTest
@testable import SiliconedKit

/// **Removal undone, history resynchronised, refusals as codes** — the messages and the trash, without a
/// network: what crosses decodes to what was encoded, and the trash keeps what a client removed, no more.
final class RemoteUndoTests: XCTestCase {

    private func roundTrip(_ m: SessionMessage) throws -> SessionMessage {
        try WireJSON.decode(SessionMessage.self, from: WireJSON.encode(m))
    }

    func testTheNewMessagesCrossAsTheyWere() throws {
        let messages: [SessionMessage] = [
            .restoreImages([3, 9]), .synced(RemoteSync(entries: [9, 3], jobs: [1, 2, 5])),
            .synced(RemoteSync(entries: [], jobs: [])),
            .refused(.app(.imagesNotRestorable)),
            .refused(.text("No.")),
        ]
        for m in messages { XCTAssertEqual(try roundTrip(m), m) }
    }

    /// An error crosses as itself, whatever its parameters: the borrowing Mac says it in its language.
    func testEveryKindOfEngineErrorCrossesAsItself() throws {
        let errors: [EngineError] = [
            .modelNotInstalled(model: "z-image"), .emptyPrompt, .diskFull(needed: 5 << 30, available: nil),
            .invalidSteps(steps: 7, allowed: [4, 8, 16]),
            .formatRefused(width: 1000, height: 1000, reason: .notMultiple, bound: 16),
            .promptSyntax(position: 3, reason: .unclosedGroup),
            .insufficientMemory(needed: 12 << 30, budget: 10 << 30),
            .strengthTooLow(strength: 0.1, steps: 8, floor: 0.2),
            .internalFailure(component: "gpu", detail: "x"),
            .libraryRefused(path: "/a", reason: .notALibrary),
        ]
        for e in errors {
            let r = RemoteRefusal.engine(e)
            XCTAssertEqual(try roundTrip(.refused(r)), .refused(r))
            let a = RemoteAnswer.refused(r), i = RemoteIssue.failed(r)
            XCTAssertEqual(try JSONDecoder().decode(RemoteAnswer.self, from: JSONEncoder().encode(a)), a)
            XCTAssertEqual(try JSONDecoder().decode(RemoteIssue.self, from: JSONEncoder().encode(i)), i)
        }
    }

    func testTheAppSentencesCrossWithTheirParameters() throws {
        let sentences: [AppRefusal] = [
            .imageGone(7), .editSurface(width: 1536, height: 1024, surface: 1048576),
            .loraNotInstalled(name: "Gwenn"), .seedCount, .enlargeModelDownload, .enlargeFailed,
            .cropNeeds(side: 512), .cropSmallest(side: 512), .cropFailed, .imagesNotRestorable,
        ]
        for s in sentences {
            let r = RemoteRefusal.app(s)
            XCTAssertEqual(try JSONDecoder().decode(RemoteRefusal.self, from: JSONEncoder().encode(r)), r)
        }
    }

    func testAStringLiteralIsTheTextFallback() {
        let r: RemoteRefusal = "No."
        XCTAssertEqual(r, .text("No."))
    }

    // MARK: - The trash

    func testTheTrashGivesBackWhatItHoldsOnceAndSaysNothingOfTheRest() {
        var t = SessionTrash<String>()
        t.put([3: "c"]) { _ in 1 }
        t.put([5: "e", 4: "d"]) { _ in 1 }
        XCTAssertEqual(t.take([3, 9]), [3: "c"])
        XCTAssertEqual(t.take([3]), [:], "taken once")
        XCTAssertEqual(t.take([4, 5]), [4: "d", 5: "e"])
        XCTAssertEqual(t.take([3, 4, 5]), [:], "empty")
    }

    func testTheTrashForgetsTheOldestRemovedFirst() {
        var t = SessionTrash<Int>(removals: 3)
        for o in 1...5 { t.put([o: o * 10]) { _ in 1 } }
        XCTAssertEqual(t.take([1, 2]), [:])
        t.put([3: 31]) { _ in 1 }
        t.put([6: 60]) { _ in 1 }
        t.put([7: 70]) { _ in 1 }
        XCTAssertEqual(t.take([3, 4, 5, 6, 7]), [3: 31, 6: 60, 7: 70], "put again, 3 became the newest: 4 and 5 went first")
    }

    func testRemovalsPastTheBytesGoWholeAndTheLastOneStays() {
        var t = SessionTrash<Int>(bytes: 10)
        t.put([1: 1, 2: 2]) { _ in 3 }
        t.put([3: 3]) { _ in 5 }
        XCTAssertEqual(t.take([1, 2, 3]), [3: 3], "11 bytes: the first removal went, both its images")
        t.put([4: 4, 5: 5]) { _ in 50 }
        XCTAssertEqual(t.take([4, 5]), [4: 4, 5: 5])
    }
}
