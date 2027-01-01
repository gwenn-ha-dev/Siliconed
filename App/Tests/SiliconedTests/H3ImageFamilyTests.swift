import CryptoKit
import XCTest
@testable import SiliconedKit

/// **MiniMax-H3-Image, without a byte of weights**: what the family declares of its publisher's files.
final class H3ImageFamilyTests: XCTestCase {
    /// The license is the repository's `LICENSE` at the pinned revision, byte for byte, and its III.4 notice is in it word
    /// for word.
    func testTheLicenseIsThePublishedFile() {
        guard let quoted = Family.h3Image.traits.manifest.agreement else { return XCTFail("the license is quoted whole") }
        let digest = SHA256.hash(data: Data(quoted.text.utf8)).map { String(format: "%02x", $0) }.joined()
        XCTAssertEqual(digest, quoted.sha256)
        XCTAssertTrue(quoted.text.contains("“\(quoted.notice)”"))
    }

    /// **Its short prompt, its manifest's**: written out under 200 tokens, refused under 150; no other family writes one.
    func testItsShortPromptIsItsManifests() throws {
        let short = try XCTUnwrap(Family.h3Image.traits.shortPrompt)
        XCTAssertEqual(short.below, 200)
        XCTAssertEqual(short.floor, 150)
        for family in Family.allCases where family != .h3Image { XCTAssertNil(family.traits.shortPrompt, "\(family)") }
    }

    /// A preparation reads a text at the floor, the shortest a render hands the encoder; one past it, as it is.
    func testAPreparationReadsAtLeastTheFloor() throws {
        let short = try XCTUnwrap(Family.h3Image.traits.shortPrompt)
        let words = { (s: String) in s.split(separator: " ").count }
        XCTAssertEqual(words(short.atFloor("a photograph", count: words)), short.floor)
        let long = String(repeating: "word ", count: 180)
        XCTAssertEqual(short.atFloor(long, count: words), long)
    }

    /// The published schedule: six steps, one head each, and no other count.
    func testTheScheduleIsThePublishedOne() {
        let d = Family.h3Image.drawnDenoiser
        XCTAssertEqual(d.sigmas(steps: 6).count, 7)
        XCTAssertEqual(d.sigmas(steps: 6).first, 1)
        XCTAssertEqual(d.sigmas(steps: 6).last, 0)
        XCTAssertNoThrow(try d.check(steps: 6, startImage: false))
        XCTAssertThrowsError(try d.check(steps: 8, startImage: false))
        XCTAssertThrowsError(try d.check(steps: 6, startImage: true))
    }

    /// **Its VAE drawn from its manifest, in tiles**: tiles of 256 px read from its graphs, the DiT's cell of 32 px two of
    /// the VAE's a side, its latent normalized in f32 by 24 channels, its decoder's ImageNet scale undone, clamped and
    /// truncated as the pipeline does; the tiles laid as `_split_tiles` lays them (2048: 11 a side, overlaps of 80 then 64).
    func testItsVAEIsDrawnInTiles() throws {
        let vae = Family.h3Image.drawnVAE
        let tiled = try XCTUnwrap(vae.tiled)
        XCTAssertEqual([tiled.decoder.tile, tiled.decoder.factor, tiled.decoder.planesIn, tiled.decoder.planesOut], [256, 16, 24, 3])
        XCTAssertEqual([tiled.encoder?.tile, tiled.encoder?.factor, tiled.encoder?.planesOut], [256, 16, 48])
        XCTAssertEqual([vae.grid, vae.encoderPlanes, vae.space.channels, vae.space.factor], [2, 3, 96, 32])
        XCTAssertEqual(vae.latent.form, .product32)
        XCTAssertEqual(vae.latent.picture, .imageNet)
        XCTAssertEqual([vae.latent.mean?.count, vae.latent.std?.count], [24, 24])
        let tiling = tiled.decoder.tiling(height: 2048, width: 2048)
        XCTAssertEqual([tiling.across, tiling.count, tiling.batch(tiled.decoder.most)], [11, 121, 16])
        XCTAssertEqual(tiling.pixelOrigin(1).x, 256 - 80)
        XCTAssertEqual(tiling.pixelOrigin(10).x, 2048 - 256)
        XCTAssertEqual(tiled.encoder?.tiling(height: 1088, width: 1488).batch(tiled.encoder!.most), 2)
    }

    // ── the edit ──

    /// Image 1's proportion at the model's floor: never under 2048², never past the app's edit area, sides of 32, a
    /// format the family renders, the proportion within a multiple.
    func testAnEditKeepsImage1sProportionAtTheFloor() throws {
        let d = Family.h3Image.drawnDenoiser
        for (w, h) in [(1024, 1024), (4032, 3024), (3024, 4032), (1920, 1080), (2560, 1080), (640, 5120), (5120, 640), (1000, 1501), (33, 47)] {
            let f = d.editFormat(referenceWidth: w, referenceHeight: h)
            XCTAssertGreaterThanOrEqual(f.width * f.height, 2048 * 2048, "\(w)×\(h) → \(f)")
            XCTAssertLessThanOrEqual(f.width * f.height, d.editingSurface, "\(w)×\(h) → \(f)")
            XCTAssertEqual([f.width % 32, f.height % 32], [0, 0])
            XCTAssertNoThrow(try Format.check(width: f.width, height: f.height, family: .h3Image), "\(w)×\(h) → \(f)")
            XCTAssertEqual(Double(f.width) / Double(f.height), Double(w) / Double(h), accuracy: 32 * Double(w) / Double(h) / Double(min(f.width, f.height)) + 1e-9)
        }
        XCTAssertTrue(d.readsReferences)
    }

    /// **The seed's draws in diffusers' order, by its manifest** (`ManifestParts.drawn`): each reference's posterior on its
    /// moments' whole grid, then the image's noise, then each reference's noise on its grid cut to patches — the image's
    /// noise is the generator's after the posteriors' draws, and a reference's condition is its sample noised by the draws
    /// after the image's.
    func testAnEditsDrawsFollowThePipelinesOrder() throws {
        func moments(_ h: Int, _ w: Int, _ k: Float) -> (values: [Float], height: Int, width: Int) {
            ((0..<(48 * h * w)).map { Float($0 % 7) * 0.1 * k - 0.2 }, h, w)
        }
        let refs = [moments(3, 5, 1), moments(4, 4, -1)], image = 24 * 6
        let posterior = try XCTUnwrap(Family.h3Image.traits.manifest.interface.references?.posterior)
        let drawn = ManifestParts.drawn(seed: 7, moments: refs, image: image, vae: Family.h3Image.drawnVAE, posterior: posterior,
                                         held: 0.999, patch: 2)
        var g = TorchNoise(seed: 7)
        func take(_ n: Int) -> [Float] {
            var v = [Float](repeating: 0, count: n)
            v.withUnsafeMutableBufferPointer { g.fill($0.baseAddress!, count: n) }
            return v
        }
        for r in refs { _ = take(24 * r.height * r.width) }
        XCTAssertEqual(drawn.image, take(image))
        XCTAssertEqual(drawn.conditions.map(\.count), [24 * 2 * 4, 24 * 4 * 4])
    }

    /// **An edit's two copies by their short edge** (`ManifestDenoisingModule.copies`): a short edge within the VAE's
    /// bounds keeps the picture, the vision copy brought to 1024; outside, the nearer bound at multiples of 32 (half to
    /// even); the VAE's copy cut to its whole cells of 16 px (`GraphVAE.cells`), its encoder's planes ImageNet's
    /// (`GraphVAE.planes`: `/255`, `− pixel_mean`, `/ pixel_std`, plane by plane).
    func testAnEditsCopiesAreBoundByTheirShortEdge() throws {
        let d = Family.h3Image.drawnDenoiser
        let s = try d.copySizes(width: 1100, height: 1500)
        XCTAssertEqual([s.vae.width, s.vae.height, s.vision.width, s.vision.height], [1100, 1500, 1024, 1408])
        let small = try d.copySizes(width: 600, height: 400)
        XCTAssertEqual([small.vae.width, small.vae.height, small.vision.width, small.vision.height], [1536, 1024, 1536, 1024])
        let bytes = (0..<(3 * 1030 * 1050)).map { UInt8($0 % 251) }
        let picture = ManifestDenoisingModule.image(Qwen3VLImages.RGB8(bytes: bytes, width: 1050, height: 1030))
        let copy = try XCTUnwrap(d.copies([picture]).first)
        XCTAssertEqual([copy.vae.width, copy.vae.height, copy.vision.width, copy.vision.height], [1050, 1030, 1056, 1024])
        let cut = Family.h3Image.drawnVAE.cells(copy.vae)
        XCTAssertEqual([cut.width, cut.height], [1040, 1024])
        let rgb = cut.rgb8
        XCTAssertEqual(rgb.bytes[3 * 1040 * 5 + 7], bytes[3 * 1050 * 5 + 7])
        let planes = Family.h3Image.drawnVAE.planes(of: cut), plane = 1024 * 1040, at = 5 * 1040 + 7
        for (c, (m, sd)) in zip([Float(0.485), 0.456, 0.406], [Float(0.229), 0.224, 0.225]).enumerated() {
            XCTAssertEqual(planes[c * plane + at], (Float(rgb.bytes[3 * at + c]) / 255 - m) / sd, accuracy: 1e-6)
        }
        XCTAssertEqual(d.editingSurface, 2304 * 2048)
        XCTAssertFalse(d.acceptsStartImage)
    }

    /// The prompt names its pictures as MiniMax does, `<Picture i>`, and its encoder reads them.
    func testThePromptNamesItsPicturesAsMiniMaxDoes() {
        XCTAssertTrue(Family.h3Image.traits.manifest.textFormat.readsImages)
        XCTAssertEqual(Family.h3Image.traits.manifest.textFormat.citation, .picture)
        XCTAssertEqual(NamedSubjects.Phrasing.references([1, 2], .picture), "<Picture 1> and <Picture 2>")
        XCTAssertEqual(Family.qwenImage21.traits.manifest.textFormat.citation, .tag)
    }

    /// **A reference's text counted on its sides alone**, as the render's copies give it: the vision copy's short edge at
    /// 1024, then `smart_resize` — the grid `copies` then `pixels` make, without a pixel decoded. A 3000 × 700 panorama
    /// takes 4 384 rows of vision alone, past the encoder's 4 096 once labelled: refused before the queue (the chaos
    /// monkey's), never at the render.
    func testAReferencesTextIsCountedOnItsSides() throws {
        let d = Family.h3Image.drawnDenoiser
        for (w, h) in [(3000, 700), (1024, 1024), (4000, 3000), (733, 1999)] {
            let copy = ManifestDenoisingModule.bounded(width: w, height: h, [1024, 1024], multiple: 32)
            let fitted = Qwen3VLImages.smartResize(height: copy.height, width: copy.width, factor: 32)
            XCTAssertEqual(try d.visionGrid(width: w, height: h).height, fitted.height / 16)
            XCTAssertEqual(try d.visionGrid(width: w, height: h).width, fitted.width / 16)
        }
        let panorama = try d.visionGrid(width: 3000, height: 700)
        XCTAssertEqual(panorama.height * panorama.width / 4, 4384)
        XCTAssertGreaterThan(4 * panorama.height * panorama.width / 4, Qwen3VLSequence.paliers.last!, "four panoramas pass the encoder's longest")
        XCTAssertThrowsError(try d.check(width: 20, height: 400)) {
            XCTAssertEqual($0 as? EngineError, .imageTooSmall(side: 20, minimum: 32))
        }
        XCTAssertNoThrow(try d.check(width: 32, height: 32))
        XCTAssertNoThrow(try Family.qwenImage21.drawnDenoiser.check(width: 20, height: 400), "a model sized by its area has no floor")
    }

    // ── the workaround ──

    /// **The workaround is an edit of the black picture, only where nothing else is read**: asked of the family that
    /// declares it, on a request without pictures — the black read then as any reference, 32 × 32 raised to 1024² for both
    /// readers, its text counted on its sides at the queue's door as at the render; the image says it and gives it back.
    func testTheWorkaroundEditsTheBlackPictureOnlyWithoutPictures() throws {
        var request = Request("p", resolution: 2048)
        XCTAssertFalse(Family.h3Image.traits.runsWorkaround(request))
        request.workaround = true
        XCTAssertTrue(Family.h3Image.traits.runsWorkaround(request))
        XCTAssertFalse(Family.zImage.traits.runsWorkaround(request), "a family that declares none")
        let photo = ImageRGB(pixels: [Float](repeating: 0, count: 3 * 64 * 48), height: 64, width: 48)
        request.references = [photo]
        XCTAssertFalse(Family.h3Image.traits.runsWorkaround(request), "an edit reads its own pictures")

        let manifest = Family.h3Image.traits.manifest, d = Family.h3Image.drawnDenoiser
        let black = try XCTUnwrap(manifest.pictures([], workaround: true).first)
        XCTAssertEqual([black.width, black.height], [32, 32])
        XCTAssertEqual(black.rgb8.bytes, [UInt8](repeating: 0, count: 3 * 32 * 32))
        XCTAssertNoThrow(try d.check(width: black.width, height: black.height))
        XCTAssertEqual(manifest.pictures([], workaround: false).count, 0)
        XCTAssertEqual(manifest.pictures([photo], workaround: true).map(\.width), [48])
        XCTAssertEqual(Family.zImage.traits.manifest.pictures([], workaround: true).count, 0, "a family that declares none")
        let copies = try XCTUnwrap(d.copies([black]).first)
        XCTAssertEqual([copies.vae.width, copies.vae.height, copies.vision.width, copies.vision.height], [1024, 1024, 1024, 1024])

        let outline = RequestOutline("p", width: 4096, height: 4096, workaround: true)
        XCTAssertEqual(manifest.sides(outline).map { [$0.width, $0.height] }, [[32, 32]])
        XCTAssertEqual(manifest.sides(RequestOutline("p", width: 4096, height: 4096)).count, 0)
        XCTAssertEqual(manifest.sides(RequestOutline("p", width: 2048, height: 2048, references: [.init(width: 48, height: 64)],
                                                     workaround: true)).map(\.width), [48])

        var render = Engine.Render(model: "h3-image", prompt: "p", seed: 765_866_350, steps: 6, loras: [],
                                   image: ImageRGB(pixels: [Float](repeating: 0, count: 3 * 16 * 16), height: 16, width: 16), evaluations: 6,
                                   strength: nil, startStep: 0, startSigma: 1, timings: .init(), footprints: .init(), tokens: 1)
        XCTAssertNil(render.metadata["workaround"])
        XCTAssertEqual(Engine.Render.Recipe(metadata: render.metadata)?.workaround, false)
        render.workaround = true
        XCTAssertEqual(render.metadata["workaround"], "yes")
        XCTAssertEqual(try XCTUnwrap(Engine.Render.Recipe(metadata: PNG.text(try render.png()))).workaround, true)
    }
}
