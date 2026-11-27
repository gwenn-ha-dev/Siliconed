import CryptoKit
import XCTest
@testable import Siliconed

/// **MiniMax-H3-Image, without a byte of weights**: what the family declares of its publisher's files.
final class H3ImageFamilyTests: XCTestCase {
    /// The license is the repository's `LICENSE` at the pinned revision, byte for byte, and its III.4 notice is in it word
    /// for word.
    func testTheLicenseIsThePublishedFile() {
        let digest = SHA256.hash(data: Data(H3ImageLicense.text.utf8)).map { String(format: "%02x", $0) }.joined()
        XCTAssertEqual(digest, H3ImageLicense.sha256)
        XCTAssertTrue(H3ImageLicense.text.contains("“\(H3ImageLicense.notice)”"))
    }

    /// The published schedule: six steps, one head each, and no other count.
    func testTheScheduleIsThePublishedOne() {
        let d = H3ImageDenoisingModule(map: "")
        XCTAssertEqual(d.sigmas(steps: 6).count, 7)
        XCTAssertEqual(d.sigmas(steps: 6).first, 1)
        XCTAssertEqual(d.sigmas(steps: 6).last, 0)
        XCTAssertNoThrow(try d.check(steps: 6, startImage: false))
        XCTAssertThrowsError(try d.check(steps: 8, startImage: false))
        XCTAssertThrowsError(try d.check(steps: 6, startImage: true))
    }
}
