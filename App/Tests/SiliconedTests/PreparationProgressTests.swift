import XCTest
@testable import SiliconedKit

/// **How far a preparation is, in time** (`PreparationProgress`).
final class PreparationProgressTests: XCTestCase {
    /// The GPU's many short functions done beside one long one of the ANE's: a count said 99 %, the time says little.
    func testTheLongOneWeighsItsTime() {
        var p = PreparationProgress()
        p.waits([.neuralEngine] + Array(repeating: .gpu, count: 99))
        p.began(.neuralEngine, at: 0)
        for _ in 0..<99 { p.began(.gpu, at: 0); p.ended(.gpu, in: 0.02) }
        let early = p.fraction(at: 0.5)
        XCTAssertLessThan(early, 0.5)
        XCTAssertGreaterThan(p.fraction(at: 3), early, "its time passing moves it")
        XCTAssertLessThan(p.fraction(at: 60), 1, "past its expectation, not done")
        p.ended(.neuralEngine, in: 60)
        XCTAssertEqual(p.fraction(at: 60), 1)
    }

    /// Pieces begun together are not done; those the cache held count for nothing done.
    func testBegunIsNotDone() {
        var p = PreparationProgress()
        p.waits([.gpu, .gpu, .neuralEngine, .neuralEngine])
        for kind in [PreparationProgress.Kind.gpu, .gpu, .neuralEngine, .neuralEngine] { p.began(kind, at: 0) }
        XCTAssertEqual(p.fraction(at: 0), 0)
        p.ended(.gpu, in: 0.0003)
        p.ended(.neuralEngine, in: 0.003)
        XCTAssertLessThan(p.fraction(at: 0.003), 0.01)
        XCTAssertEqual(p.expected[.neuralEngine], PreparationProgress().expected[.neuralEngine], "a lookup teaches no compilation")
    }

    /// It never goes back on the same work, does once on work added, and the next burst counts from nothing.
    func testItGoesBackForAddedWorkAlone() {
        var p = PreparationProgress()
        p.waits([.gpu, .gpu])
        p.began(.gpu, at: 0)
        p.ended(.gpu, in: 0.05)
        let half = p.fraction(at: 0.05)
        p.began(.gpu, at: 0.05)
        p.ended(.gpu, in: nil)
        p.waits([.gpu, .gpu, .gpu])
        XCTAssertEqual(p.fraction(at: 0.1), half)
        p.add()
        XCTAssertLessThan(p.fraction(at: 0.1), half)
        p.over()
        p.waits([.gpu])
        XCTAssertEqual(p.fraction(at: 1), 0)
    }

    /// A model whose format is still to measure holds more work than its one piece: what the format gives.
    func testAFormatWaitingCountsWhatItGives() {
        var one = PreparationProgress(), two = PreparationProgress()
        one.waits([.gpu])
        two.waits([.gpu, .format])
        one.began(.gpu, at: 0); one.ended(.gpu, in: 5)
        two.began(.gpu, at: 0); two.ended(.gpu, in: 5)
        XCTAssertEqual(one.fraction(at: 5), 1)
        XCTAssertLessThan(two.fraction(at: 5), 5 / (5 + two.expected[.format]!), "its functions counted too")
        let before = two.fraction(at: 5)
        two.began(.format, at: 5)
        two.ended(.format, in: 1, giving: [.neuralEngine, .gpu])
        XCTAssertGreaterThanOrEqual(two.fraction(at: 6), before)
        XCTAssertLessThan(two.fraction(at: 6), 1, "they are still to compile")
    }
}
