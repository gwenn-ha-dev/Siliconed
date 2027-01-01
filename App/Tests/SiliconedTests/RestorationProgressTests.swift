import XCTest
@testable import SiliconedKit

final class RestorationProgressTests: XCTestCase {
    /// The part done only grows, and the time left is told from the second tile of the DiT, never past it.
    func testAnEnlargementTellsWhereItIs() {
        var p = RestorationProgress(), at = Date(timeIntervalSince1970: 0), last = -1.0
        for (phase, seconds) in [(Restoration.Phase.encoding, 4.0), (.restoring, 9.0), (.decoding, 3.0)] {
            for i in 0..<4 {
                p.begins(phase, i, of: 4, at: at)
                XCTAssertGreaterThan(p.fraction, last)
                XCTAssertEqual(p.tile, i + 1)
                if phase == .encoding || phase == .restoring && i == 0 { XCTAssertNil(p.remaining) }
                if phase == .restoring, i == 1 { XCTAssertEqual(p.remaining!, 27 + 36 * 3.1 / 8.7, accuracy: 1e-6) }
                if phase == .decoding, i == 3 { XCTAssertEqual(p.remaining!, 3, accuracy: 1e-6) }
                last = p.fraction
                at += seconds
            }
        }
        XCTAssertLessThan(p.fraction, 1)
    }
}
