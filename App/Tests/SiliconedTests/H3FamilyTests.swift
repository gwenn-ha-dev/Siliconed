import CryptoKit
import XCTest
@testable import Siliconed

/// **MiniMax H3 (the video), without a byte of weights**: what the family declares of its publishers' files.
final class H3FamilyTests: XCTestCase {
    /// The license is the publisher's `LICENSE` at the pinned revision, byte for byte, and its III.4 notice is in it word
    /// for word.
    func testTheLicenseIsThePublishedFile() {
        let digest = SHA256.hash(data: Data(H3License.text.utf8)).map { String(format: "%02x", $0) }.joined()
        XCTAssertEqual(digest, H3License.sha256)
        XCTAssertTrue(H3License.text.contains("“\(H3License.notice)”"))
    }

    /// The pipeline's lengths: 17n + 5 frames for 5n + 2 latent frames, 5 s at 24 a second the 124 of 37.
    func testTheDecoderGivesThePipelinesFrames() {
        XCTAssertEqual(H3VAEDecoder.frames(latentFrames: 7), 22)
        XCTAssertEqual(H3VAEDecoder.frames(latentFrames: 12), 39)
        XCTAssertEqual(H3VAEDecoder.frames(latentFrames: 37), 124)
    }

    /// A video is no picture: the family is installed and checked, never offered where the app makes images.
    func testTheVideoIsKeptOutOfThePicturesLists() {
        XCTAssertTrue(Family.h3.traits.video)
        XCTAssertFalse(ModelCard.pictureCards.contains { $0.family == .h3 })
        XCTAssertTrue(ModelCard.allCards.contains { $0.family == .h3 })
    }
}
