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

    /// **The scheduler's blend is the solver's Euler on `d = −v`**: `r · x + (1 − r)(x + σ · v) = x + (σ − σ') · v`, r =
    /// σ' / σ, on each stream's own σ (the video's, the audio's), every step to σ = 0.
    func testTheBlendIsTheEulerStep() {
        for schedule in [H3DenoisingModule.schedule, H3DenoisingModule.audioSchedule] {
            let walk = SolverWalk(solver: .euler, schedule: schedule, start: 0, count: 2)
            var x: [Float] = [1, -2]
            let v: [Float] = [0.5, 1], d = v.map { -$0 }
            for i in 0..<(schedule.count - 1) {
                let (s, t) = (Double(schedule[i]), Double(schedule[i + 1])), r = t / s
                let blend = x.indices.map { Float(r * Double(x[$0]) + (1 - r) * (Double(x[$0]) + s * Double(v[$0]))) }
                x.withUnsafeMutableBufferPointer { p in d.withUnsafeBufferPointer { walk.step(latent: p.baseAddress!, derivative: $0.baseAddress!) } }
                for (a, b) in zip(x, blend) { XCTAssertEqual(a, b, accuracy: 1e-6) }
            }
        }
    }

    /// A last frame's anchor (`build_packed_sequence`, `"last"`): `float(T) + float(spans.sum()) − 5/3` as numpy gives it,
    /// bit for bit (the values printed by numpy 2 on 27/11) — sequential under 8, eight accumulators to 128, halves beyond.
    func testTheLastAnchorSumsAsNumpy() {
        let numpy: [(text: Int, frames: Int, time: Double)] = [
            (450, 7, 0x1.e500000000000p+8), (745, 37, 0x1.db00000000000p+9),
            (1264, 37, 0x1.6f3ffffffffffp+10), (0, 8, 0x1.4d55555555556p+5),
            (0, 129, 0x1.6c2aaaaaaaaabp+9), (300, 112, 0x1.d100000000001p+9),
        ]
        for c in numpy {
            XCTAssertEqual(H3Session.anchorTime(.last, text: c.text, frames: c.frames).bitPattern, c.time.bitPattern, "\(c.text) + \(c.frames)")
        }
        XCTAssertEqual(H3Session.anchorTime(.first, text: 450, frames: 7), 450)
    }

    /// One draw a keyframe, in packed order, before the video's: the conditions are the stream's first values.
    func testTheConditionsAreDrawnFirst() throws {
        let shape = try H3Render.Shape(width: 768, height: 512, frames: 22)
        let (none, two) = (H3Render.noise(seed: 7, shape), H3Render.noise(seed: 7, shape, keyframes: 2))
        var g = TorchNoise(seed: 7), all = [Float](repeating: 0, count: 2 * 24 * 32 * 48 + shape.videoValues)
        all.withUnsafeMutableBufferPointer { g.fill($0.baseAddress!, count: $0.count) }
        XCTAssertEqual(two.conditions.flatMap { $0 } + two.video, all)
        XCTAssertNotEqual(two.video, none.video)
    }
}
