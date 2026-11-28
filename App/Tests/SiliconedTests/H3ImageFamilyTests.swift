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

    // ── the edit ──

    /// Image 1's proportion at the model's floor: never under 2048², never past the app's edit area, sides of 32, a
    /// format the family renders, the proportion within a multiple.
    func testAnEditKeepsImage1sProportionAtTheFloor() throws {
        let d = H3ImageDenoisingModule(map: "")
        for (w, h) in [(1024, 1024), (4032, 3024), (3024, 4032), (1920, 1080), (2560, 1080), (640, 5120), (5120, 640), (1000, 1501), (33, 47)] {
            let f = d.editFormat(referenceWidth: w, referenceHeight: h)
            XCTAssertGreaterThanOrEqual(f.width * f.height, 2048 * 2048, "\(w)×\(h) → \(f)")
            XCTAssertLessThanOrEqual(f.width * f.height, d.editingSurface, "\(w)×\(h) → \(f)")
            XCTAssertEqual([f.width % 32, f.height % 32], [0, 0])
            XCTAssertNoThrow(try Format.check(width: f.width, height: f.height, family: .h3Image), "\(w)×\(h) → \(f)")
            XCTAssertEqual(Double(f.width) / Double(f.height), Double(w) / Double(h), accuracy: 32 * Double(w) / Double(h) / Double(min(f.width, f.height)) + 1e-9)
        }
        XCTAssertEqual(d.maxReferences, 3)
    }

    /// **The seed's draws in diffusers' order**: each reference's posterior on its moments' whole grid, then the image's
    /// noise, then each reference's noise on its grid cut to patches — the image's noise is the generator's after the
    /// posteriors' draws, and a reference's condition is its sample noised by the draws after the image's.
    func testAnEditsDrawsFollowThePipelinesOrder() {
        func moments(_ h: Int, _ w: Int, _ k: Float) -> (values: [Float], height: Int, width: Int) {
            ((0..<(48 * h * w)).map { Float($0 % 7) * 0.1 * k - 0.2 }, h, w)
        }
        let refs = [moments(3, 5, 1), moments(4, 4, -1)], image = 24 * 6
        let drawn = H3ImageRender.drawn(seed: 7, moments: refs, image: image)
        var g = TorchNoise(seed: 7)
        func take(_ n: Int) -> [Float] {
            var v = [Float](repeating: 0, count: n)
            v.withUnsafeMutableBufferPointer { g.fill($0.baseAddress!, count: n) }
            return v
        }
        let clean = refs.map { H3ImageReferences.patched(MiniMaxH3VAEEncoder.sampled($0.values, noise: &g), height: $0.height, width: $0.width) }
        XCTAssertEqual([clean[0].height, clean[0].width, clean[1].height, clean[1].width], [2, 4, 4, 4])
        XCTAssertEqual(drawn.image, take(image))
        XCTAssertEqual(drawn.conditions, clean.map { MiniMaxH3Block.noised($0.latent, noise: take($0.latent.count)) })
    }

    /// The prompt names its pictures as MiniMax does, `<Picture i>`, and its encoder reads them.
    func testThePromptNamesItsPicturesAsMiniMaxDoes() {
        XCTAssertTrue(TextFormat.h3Image.readsImages)
        XCTAssertEqual(TextFormat.h3Image.citation, .picture)
        XCTAssertEqual(NamedSubjects.Phrasing.references([1, 2], .picture), "<Picture 1> and <Picture 2>")
        XCTAssertEqual(TextFormat.qwenImage21.citation, .tag)
    }

    /// **A reference's text counted on its sides alone**, as the render's copies give it: the vision copy's short edge at
    /// 1024, then `smart_resize` — the grid `copies` then `pixels` make, without a pixel decoded. A 3000 × 700 panorama
    /// takes 4 384 rows of vision alone, past the encoder's 4 096 once labelled: refused before the queue (28/11, the chaos
    /// monkey's), never at the render.
    func testAReferencesTextIsCountedOnItsSides() {
        for (w, h) in [(3000, 700), (1024, 1024), (4000, 3000), (733, 1999)] {
            let copy = H3ImageReferences.bounded(width: w, height: h, H3ImageReferences.visionBounds)
            let fitted = Qwen3VLImages.smartResize(height: copy.height, width: copy.width, factor: 32)
            XCTAssertEqual(H3ImageReferences.visionGrid(width: w, height: h).height, fitted.height / 16)
            XCTAssertEqual(H3ImageReferences.visionGrid(width: w, height: h).width, fitted.width / 16)
        }
        let panorama = H3ImageReferences.visionGrid(width: 3000, height: 700)
        XCTAssertEqual(panorama.height * panorama.width / 4, 4384)
        XCTAssertGreaterThan(panorama.height * panorama.width / 4, Qwen3Encoder.longest)
        XCTAssertThrowsError(try H3ImageReferences.check(width: 20, height: 400)) {
            XCTAssertEqual($0 as? EngineError, .imageTooSmall(side: 20, minimum: 32))
        }
        XCTAssertNoThrow(try H3ImageReferences.check(width: 32, height: 32))
    }
}
