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

    /// A video is offered as a model of the library, and its render is the family's own (no longer `notOnEngine`).
    func testTheVideoIsOfferedAsAModel() {
        XCTAssertTrue(Family.h3.traits.video)
        XCTAssertTrue(ModelCard.allCards.contains { $0.family == .h3 })
    }

    /// The pipeline's sizes: 124 frames are 37 latent frames and 207 audio latents a channel; another length or a side
    /// off the 32 px grid is refused.
    func testTheRenderShape() throws {
        let s = try H3Render.Shape(width: 1024, height: 512, frames: 124)
        XCTAssertEqual([s.latentFrames, s.latentHeight, s.latentWidth, s.audio], [37, 32, 64, 207])
        XCTAssertThrowsError(try H3Render.Shape(width: 1024, height: 512, frames: 120))
        XCTAssertThrowsError(try H3Render.Shape(width: 1000, height: 512, frames: 124))
    }

    /// The scheduler's blend: from σ to σ next, `x0 = x + (1 − t) · v`, `x' = r · x + (1 − r) · x0`; to σ = 0, x0 itself.
    func testTheStepIsTheSchedulersBlend() {
        var x: [Float] = [1, -2]
        H3Render.step(&x, velocity: [0.5, 1], sigma: 0.5, next: 0)
        XCTAssertEqual(x, [1.25, -1.5])
        var y: [Float] = [2]
        H3Render.step(&y, velocity: [4], sigma: 1, next: 0.5)
        XCTAssertEqual(y, [4])
    }
}
