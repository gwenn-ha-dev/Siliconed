import CoreGraphics
import Foundation
import ImageIO
import SiliCore
import XCTest
@testable import SiliconedKit

/// **What an app reads from the library** — catalog, errors, cancellation token, preview
/// projection, PNG chunks, progress. No map, no GPU.
final class AppTests: XCTestCase {

    // ── the catalog ────────────────────────────────────────────────────────────────────────

    /// Every suggested format is renderable, and every orientation is represented — H3's video too, its portraits and
    /// squares.
    func testRecommendedFormatsPassFormat() throws {
        for card in ModelCard.allCards {
            for f in card.formats { XCTAssertNoThrow(try Format.check(width: f.width, height: f.height), "\(f)") }
        }
        for card in ModelCard.allCards {
            XCTAssertEqual(Set(card.formats.map(\.orientation)), [.square, .portrait, .landscape])
        }
        XCTAssertEqual(RecommendedFormat(832, 1216).orientation, .portrait)
        XCTAssertEqual(RecommendedFormat(1216, 832).description, "1216×832 (landscape)")
    }

    /// The sheet says what the module does: default steps, space — a single truth.
    func testTheCardMatchesTheDenoiser() {
        XCTAssertEqual(Model.identifiers, ["z-image", "anima", "krea2", "moss-image", "moss-image-base", "kromoss", "qwen-image-2.1", "ideogram-4.6", "flux2-klein-4b", "flux2-klein-9b", "h3-image", "h3"])
        for card in ModelCard.allCards {
            let d = card.drawnDenoiser
            XCTAssertEqual(card.defaultSteps, d.defaultSteps)
            XCTAssertEqual(card.space, d.space)
            XCTAssertEqual(d.model, card.id)
            XCTAssertEqual(ModelCard.withID(card.id), card)
            XCTAssertEqual(Family(model: card.id), card.family)
        }
        XCTAssertFalse(ModelCard.of(.anima).license.commercial)
        XCTAssertFalse(ModelCard.of(.qwenImage21).license.commercial)
        XCTAssertTrue(ModelCard.of(.krea2).license.requiredFilter)
    }

    /// An empty library does not throw: it has nothing, and says what is missing.
    func testAnEmptyLibraryDoesNotThrow() {
        let empty = Library(root: URL(fileURLWithPath: "/nulle-part-\(UUID())"))
        XCTAssertEqual(empty.models().count, 0)
        XCTAssertNotNil(ModelCard.of(.krea2).missing(in: empty))
    }

    // ── the errors ─────────────────────────────────────────────────────────────────────────

    /// **Every internal failure folds into its named case** at the door — and none falls back to
    /// "The operation couldn't be completed".
    func testInternalFailuresFoldIntoTheirCase() {
        let folds: [(any Error, EngineError)] = [
            (Strength.Failure.outOfBounds(2), .strengthOutOfRange(strength: 2)),
            (Model.Failure.unknown("sd15"), .unknownModel(model: "sd15")),
            (MissingFile("/x", .published), .fileMissing(path: "/x")),
            (MissingFile("/x.safetensors", .map), .fileMissing(path: "/x.safetensors")),
            (Chain.Failure.latentIncompatible(output: Family.zImage.traits.manifest.latentSpace, entry: Family.anima.traits.manifest.latentSpace),
             .incompatibleChain(output: "\(Family.zImage.traits.manifest.latentSpace)", input: "\(Family.anima.traits.manifest.latentSpace)")),
            (SafeTensors.Unreadable.system("/vae", call: "open", code: EACCES), .fileUnreadable(path: "/vae")),
            (SafeTensors.Unreadable.absent("/vae"), .fileMissing(path: "/vae")),
            (SafeTensors.Unreadable.header("/vae", "length"), .corruptMap(file: "/vae")),
            (ImageRGB.Failure.unreadable("/a.png"), .imageUnreadable(file: "/a.png")),
            (Request.Failure.emptyPrompt, .emptyPrompt),
            (Request.Failure.steps(0), .invalidSteps(steps: 0, allowed: [])),
            (CancellationError(), .cancelled),
            (NSError(domain: NSPOSIXErrorDomain, code: Int(ENOSPC)), .diskFull(needed: nil, available: nil)),
            (EngineError.renderAlreadyRunning, .renderAlreadyRunning),
        ]
        for (failure, expected) in folds {
            XCTAssertEqual(EngineError(failure), expected, "\(failure)")
        }
        for e in folds.map(\.1) {
            let text = e.localizedDescription
            XCTAssertFalse(text.contains("couldn’t be completed") || text.contains("couldn't be completed"), text)
            XCTAssertEqual(text, e.errorDescription)
        }
    }

    /// A write without room is the disk's, said as such — an image's (`PNG.write`) as a download's; a write refused is not.
    func testAWriteWithoutRoomIsTheDisks() throws {
        XCTAssertTrue(EngineError.ranOutOfRoom(NSError(domain: NSPOSIXErrorDomain, code: Int(ENOSPC))))
        XCTAssertTrue(EngineError.ranOutOfRoom(NSError(domain: NSCocoaErrorDomain, code: NSFileWriteOutOfSpaceError)))
        XCTAssertFalse(EngineError.ranOutOfRoom(NSError(domain: NSPOSIXErrorDomain, code: Int(EACCES))))
        XCTAssertFalse(EngineError.ranOutOfRoom(NSError(domain: NSCocoaErrorDomain, code: NSFileWriteNoPermissionError)))
        let nowhere = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-\(UUID())/none/a.png").path
        XCTAssertThrowsError(try PNG.write(Data([1]), to: nowhere)) { XCTAssertEqual($0 as? EngineError, .imageWriteFailed(file: nowhere)) }
    }

    /// "File absent" is an error of its own — not a bad header.
    func testAMissingFileIsNotABadHeader() {
        let path = "/nulle-part-\(UUID()).safetensors"
        XCTAssertThrowsError(try SafeTensors(path)) {
            XCTAssertEqual($0 as? SafeTensors.Unreadable, .absent(path))
        }
    }

    // ── cancellation ────────────────────────────────────────────────────────────────────────

    func testTheTokenRaisesOnceRaised() throws {
        let token = Cancellation()
        XCTAssertFalse(token.isCancelled)
        XCTAssertNoThrow(try token.check())
        token.cancel(); token.cancel()
        XCTAssertTrue(token.isCancelled)
        XCTAssertThrowsError(try token.check()) { XCTAssertEqual($0 as? EngineError, .cancelled) }
        let noCancellation: Cancellation? = nil
        XCTAssertNoThrow(try noCancellation.check())
    }

    /// Raised from another thread, seen by the one that computes.
    func testTheTokenCrossesThreads() {
        let token = Cancellation()
        let finished = expectation(description: "raised")
        DispatchQueue.global().async { token.cancel(); finished.fulfill() }
        wait(for: [finished], timeout: 1)
        XCTAssertTrue(token.isCancelled)
    }

    // ── the preview ────────────────────────────────────────────────────────────────────────────

    /// x̂₀ = x − σ·v, projected; σ = 0 projects x as is; the bias alone gives the expected gray.
    func testTheProjectionTakesXHatZero() {
        // Two channels, 1 × 2 cells: channel 0 → red, channel 1 → blue.
        let p = PreviewProjection(weights: [1, 0, 0, 0, 0, 1], bias: [0, 0, 0])
        let x: [Float] = [0.5, -1, 0, 1], v: [Float] = [1, 0, 2, 0]
        // σ = 0.5: x̂₀ = [0, -1 | -1, 1] → red (0 → 128, -1 → 0), blue (-1 → 0, 1 → 255); green,
        // with no weight or bias, stays in the middle (0 → 128).
        XCTAssertEqual(p.apply(x: x, v: v, sigma: 0.5, height: 1, width: 2), [128, 128, 0, 255, 0, 128, 255, 255])
        XCTAssertEqual(p.apply(x: x, v: v, sigma: 0, height: 1, width: 2),
                       p.apply(x: x, v: nil, sigma: 0.5, height: 1, width: 2))
        // Clipped, never overflowing.
        let strong = PreviewProjection(weights: [10, -10, 0, 0, 0, 0], bias: [0, 0, 0.5])
        XCTAssertEqual(strong.apply(x: [1, 0], v: nil, sigma: 0, height: 1, width: 1), [255, 0, 191, 255])
    }

    /// A video's latent `[channels, frames, h, w]` shows its first frame: the same pixels as that frame alone.
    func testAVideosPreviewIsItsFirstFrame() {
        let p = PreviewProjection(weights: [1, 0, 0, 0, 0, 1], bias: [0, 0, 0])
        // Two channels, three frames of 1 × 2 cells; frame 0 is [0.5, -1 | 0, 1], the others far from it.
        let video: [Float] = [0.5, -1, 9, 9, 9, 9, 0, 1, -9, -9, -9, -9]
        XCTAssertEqual(p.apply(x: video, v: nil, sigma: 0, height: 1, width: 2, frames: 3),
                       p.apply(x: [0.5, -1, 0, 1], v: nil, sigma: 0, height: 1, width: 2))
    }

    /// Every space has its fitted coefficients, channels × 3, finite and non-zero.
    func testEverySpaceHasAProjection() throws {
        for space in [Family.zImage.traits.manifest.latentSpace, Family.anima.traits.manifest.latentSpace, Family.mossImage.traits.manifest.latentSpace, Family.h3Image.traits.manifest.latentSpace, ModelManifest.shipped("h3").latentSpace] {
            let p = try XCTUnwrap(space.preview)
            XCTAssertEqual(p.channels * p.cell * p.cell, space.channels)
            XCTAssertTrue(p.weights.allSatisfy(\.isFinite) && p.weights.contains { $0 != 0 })
        }
        XCTAssertNotEqual(Family.zImage.traits.manifest.latentSpace.preview, Family.anima.traits.manifest.latentSpace.preview)
        // Anima and Krea 2 read the same VAE: their manifests say the same space, and a chain wires one to the other.
        XCTAssertEqual(Family.anima.traits.manifest.latentSpace, Family.krea2.traits.manifest.latentSpace)
    }

    // ── images and PNG ────────────────────────────────────────────────────────────────

    /// The PNG carries its metadata (UTF-8 included), reads back, and two encodings are identical.
    func testThePNGCarriesItsMetadata() throws {
        let image = ImageRGB(pixels: (0..<(3 * 4 * 6)).map { (i: Int) -> Float in Float(i % 7) / 3 - 1 }, height: 4, width: 6)
        let meta = ["prompt": "une bibliothèque, « livres » — 書", "seed": "42", "model": "krea2"]
        let a = try image.png(metadata: meta), b = try image.png(metadata: meta)
        XCTAssertEqual(a, b, "no date: two identical encodings")
        XCTAssertEqual(PNG.text(a), meta)
        XCTAssertEqual(PNG.text(try image.png()), [:])
        // Read back by ImageIO: a valid PNG, with the right pixels (the CRC is correct, otherwise it refuses).
        let source = try XCTUnwrap(CGImageSourceCreateWithData(a as CFData, nil))
        let reread = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
        XCTAssertEqual(reread.width, 6); XCTAssertEqual(reread.height, 4)
        XCTAssertEqual(reread.colorSpace?.name, CGColorSpace.sRGB as CFString)
        // Redrawn in an sRGB RGBX context: same space, hence no conversion — the bytes must be
        // those of `rgba8`.
        var bytes = [UInt8](repeating: 0, count: 6 * 4 * 4)
        bytes.withUnsafeMutableBytes { raw in
            let c = CGContext(data: raw.baseAddress, width: 6, height: 4, bitsPerComponent: 8, bytesPerRow: 24,
                              space: CGColorSpace(name: CGColorSpace.sRGB)!,
                              bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
            c.draw(reread, in: CGRect(x: 0, y: 0, width: 6, height: 4))
        }
        let withoutAlpha = { (o: [UInt8]) in o.enumerated().filter { $0.offset % 4 != 3 }.map(\.element) }
        XCTAssertEqual(withoutAlpha(bytes), withoutAlpha(image.rgba8()))
    }

    /// PNG's CRC-32: the reference value of an empty "IEND".
    func testTheCRCIsPNGs() {
        XCTAssertEqual(PNG.crc32(Data("IEND".utf8)), 0xAE42_6082)
    }

    /// The rounding of `rgba8` is the reference's: (x/2 + 0.5), clipped, ×255, +0.5.
    func testRoundingIsTheReferences() {
        let image = ImageRGB(pixels: [-1.2, -1, 0, 1, 1.14, 0.5, 0, 0, 0, 0, 0, 0], height: 1, width: 4)
        XCTAssertEqual(image.rgba8().enumerated().filter { $0.offset % 4 == 0 }.map(\.element), [0, 0, 128, 255])
    }

    // ── progress ────────────────────────────────────────────────────────────────────────

    func testProgressGoesFromZeroToOneWithoutGoingBack() {
        let plan = Engine.Plan(images: [DenoisingPlan(startStep: 0, startSigma: 1, evaluations: 2),
                                        DenoisingPlan(startStep: 0, startSigma: 1, evaluations: 2)], stages: [.text, .denoising, .decoding])
        var a = Engine.Progress()
        var events: [Engine.Event] = [.start(plan), .stage(.text, image: 0), .text(tokens: 3, tokenizer: 0, encoder: 1)]
        for n in 0..<2 {
            events += [.stage(.denoising, image: n),
                           .step(image: n, index: 1, total: 2, sigma: 1, seconds: 10, latentGridHeight: 64, latentGridWidth: 64),
                           .step(image: n, index: 2, total: 2, sigma: 0.5, seconds: 10, latentGridHeight: 64, latentGridWidth: 64),
                           .stage(.decoding, image: n), .decoding(seconds: 1)]
        }
        var previousValue = -1.0
        for e in events {
            a.receive(e)
            XCTAssertGreaterThanOrEqual(a.fraction, previousValue)
            previousValue = a.fraction
        }
        XCTAssertEqual(a.fraction, 1, accuracy: 1e-12)
        XCTAssertEqual(a.estimatedRemaining ?? -1, 0, accuracy: 1e-9)
        var b = Engine.Progress()
        b.receive(.start(plan))
        XCTAssertNil(b.estimatedRemaining, "no estimate before the first step")
        b.receive(.text(tokens: 1, tokenizer: 0, encoder: 0))
        b.receive(.step(image: 0, index: 1, total: 2, sigma: 1, seconds: 10, latentGridHeight: 64, latentGridWidth: 64))
        // Remaining: 1 eval + 0.2 (image 1) + 2.2 (image 2) = 3.4 units at 10 s.
        XCTAssertEqual(b.estimatedRemaining ?? 0, 34, accuracy: 1e-9)
        // B3: a second `start` starts again from zero — the remaining time is not drawn from the
        // previous render's steps (here 10 s), but from its own (1 s).
        b.receive(.start(plan))
        XCTAssertEqual(b.fraction, 0)
        XCTAssertNil(b.estimatedRemaining, "the previous render no longer counts")
        b.receive(.text(tokens: 1, tokenizer: 0, encoder: 0))
        b.receive(.step(image: 0, index: 1, total: 2, sigma: 1, seconds: 1, latentGridHeight: 64, latentGridWidth: 64))
        XCTAssertEqual(b.estimatedRemaining ?? 0, 3.4, accuracy: 1e-9)
    }

    /// The first step pays the compilations and the weights read: once another is done, it says nothing of those left.
    func testTheFirstStepDoesNotWeighOnTheTimeRemaining() {
        var p = Engine.Progress()
        p.receive(.start(Engine.Plan(images: [DenoisingPlan(startStep: 0, startSigma: 1, evaluations: 8)], stages: [.text, .denoising, .decoding])))
        func step(_ n: Int, _ seconds: Double) {
            p.receive(.step(image: 0, index: n, total: 8, sigma: 1, seconds: seconds, latentGridHeight: 64, latentGridWidth: 64))
        }
        step(1, 40)
        XCTAssertEqual(p.estimatedRemaining ?? 0, 7.2 * 40, accuracy: 1e-9)
        step(2, 5)
        XCTAssertEqual(p.estimatedRemaining ?? 0, 6.2 * 5, accuracy: 1e-9)
    }

    /// An image lost at the DiT is never decoded: its decoding counts as done, the fraction reaches 1 and the time
    /// remaining no longer counts it.
    func testAnImageLostAtTheDiTCountsAsDecoded() {
        let plan = Engine.Plan(images: [DenoisingPlan(startStep: 0, startSigma: 1, evaluations: 2),
                                        DenoisingPlan(startStep: 0, startSigma: 1, evaluations: 2)], stages: [.text, .denoising, .decoding])
        var p = Engine.Progress()
        p.receive(.start(plan))
        p.receive(.text(tokens: 3, tokenizer: 0, encoder: 1))
        for n in 0..<2 {
            p.receive(.step(image: n, index: 1, total: 2, sigma: 1, seconds: 10, latentGridHeight: 64, latentGridWidth: 64))
            p.receive(.step(image: n, index: 2, total: 2, sigma: 0.5, seconds: 10, latentGridHeight: 64, latentGridWidth: 64))
        }
        p.receive(.unusable(image: 0, stage: .denoising))
        // Only image 1's decoding remains: 0.2 of a step, 2 s.
        XCTAssertEqual(p.estimatedRemaining ?? -1, 2, accuracy: 1e-9)
        p.receive(.decoding(seconds: 1))
        XCTAssertEqual(p.fraction, 1, accuracy: 1e-12)
        XCTAssertEqual(p.estimatedRemaining ?? -1, 0, accuracy: 1e-9)
    }

    /// A render's metadata: enough to redo it, and no date — and, in img2img, the fact that the
    /// source image is not in it.
    func testTheMetadataOfARender() {
        let r = Engine.Render(model: "anima", prompt: "p", seed: 7, steps: 8,
                             loras: [LoRAEntry("store/niji.safetensors", strength: 0.8)],
                             image: ImageRGB(pixels: [0, 0, 0], height: 1, width: 1),
                             evaluations: 8, strength: 0.6,
                             startStep: 3, startSigma: 0.8, timings: .init(), footprints: .init(), tokens: 1)
        XCTAssertEqual(r.metadata, ["prompt": "p", "seed": "7", "model": "anima", "steps": "8", "format": "1x1",
                                       "Software": "Siliconed", "strength": "0.60",
                                       "image": "source not included", "lora": "niji.safetensors:0.80",
                                       "parameters": r.parameters()])
    }

    /// What a dropped PNG gives back (`Engine.Render.Recipe`): the round trip through the bytes,
    /// several LoRAs in their order, missing keys, unreadable values, another program's PNG.
    func testARecipeReadsBackFromTheMetadata() throws {
        let r = Engine.Render(model: "qwen-image-2.1", prompt: "woman posing in a library, « livres »", seed: 4_000_000_000_123,
                             steps: 6, loras: [LoRAEntry("store/flat.safetensors", strength: 0.8),
                                               LoRAEntry("/x/a:b.safetensors", strength: -0.25)],
                             image: ImageRGB(pixels: [Float](repeating: 0, count: 3 * 16 * 32), height: 16, width: 32), evaluations: 6, strength: nil,
                             startStep: 0, startSigma: 1, timings: .init(), footprints: .init(), tokens: 1)
        let recipe = try XCTUnwrap(Engine.Render.Recipe(metadata: PNG.text(try r.png())))
        XCTAssertEqual(recipe.model, "qwen-image-2.1")
        XCTAssertEqual(recipe.prompt, r.prompt)
        XCTAssertEqual(recipe.seed, 4_000_000_000_123)
        XCTAssertEqual(recipe.steps, 6)
        XCTAssertEqual(recipe.width, 32); XCTAssertEqual(recipe.height, 16)
        // File names only, in order; a colon in the name survives (split at the last one).
        XCTAssertEqual(recipe.loras, [LoRAEntry("flat.safetensors", strength: 0.8),
                                      LoRAEntry("a:b.safetensors", strength: -0.25)])
        XCTAssertNil(recipe.strength); XCTAssertFalse(recipe.sourceImageMissing)
        XCTAssertEqual(recipe.unreadable, [])

        // A comma in a file's name, whatever follows it: the names whole, an entry ended by its strength alone.
        let commas = ["flat, v2.safetensors", "a,b,c.safetensors", "plain.safetensors", "ink:2,3.safetensors"]
        let listed = Engine.Render(model: "m", prompt: "p", seed: 1, steps: 1, loras: commas.map { LoRAEntry($0, strength: 0.8) },
                                   image: ImageRGB(pixels: [Float](repeating: 0, count: 3 * 16 * 32), height: 16, width: 32), evaluations: 1, strength: nil,
                                   startStep: 0, startSigma: 1, timings: .init(), footprints: .init(), tokens: 1)
        let relisted = try XCTUnwrap(Engine.Render.Recipe(metadata: PNG.text(try listed.png())))
        XCTAssertEqual(relisted.loras, commas.map { LoRAEntry($0, strength: 0.8) })
        XCTAssertEqual(relisted.unreadable, [])

        // img2img: the strength comes back, and the fact that the source image does not.
        let i2i = try XCTUnwrap(Engine.Render.Recipe(metadata: ["Software": "Siliconed", "strength": "0.60",
                                                                "image": "source not included"]))
        XCTAssertEqual(i2i.strength, 0.6); XCTAssertTrue(i2i.sourceImageMissing)
        // Missing keys are nil, not invented.
        XCTAssertNil(i2i.model); XCTAssertNil(i2i.prompt); XCTAssertNil(i2i.seed); XCTAssertNil(i2i.steps)
        XCTAssertNil(i2i.width); XCTAssertEqual(i2i.loras, [])

        // Unreadable values: nil, and named; a bad LoRA entry is skipped, the good ones kept.
        let bad = try XCTUnwrap(Engine.Render.Recipe(metadata: [
            "Software": "Siliconed", "model": "z-image", "seed": "-3", "steps": "0", "format": "wide",
            "strength": "2", "lora": "flat.safetensors:0.50,broken,:0.3,x.safetensors:nan"]))
        XCTAssertEqual(bad.model, "z-image")
        XCTAssertNil(bad.seed); XCTAssertNil(bad.steps); XCTAssertNil(bad.width)
        XCTAssertNil(bad.strength)
        XCTAssertEqual(bad.loras, [LoRAEntry("flat.safetensors", strength: 0.5)])
        XCTAssertEqual(bad.unreadable, ["format", "lora", "seed", "steps", "strength"])
        // Above the cap, the steps are unreadable too: 2·10⁹ would allocate the schedule (8 GB) first.
        let many = try XCTUnwrap(Engine.Render.Recipe(metadata: ["Software": "Siliconed", "steps": "2000000000"]))
        XCTAssertNil(many.steps); XCTAssertEqual(many.unreadable, ["steps"])
        XCTAssertEqual(Engine.Render.Recipe(metadata: ["Software": "Siliconed", "steps": "\(Request.maximumSteps)"])?.steps,
                       Request.maximumSteps)
        // A key this version does not read (an image of another version carries some) is left alone, not unreadable.
        let other = try XCTUnwrap(Engine.Render.Recipe(metadata: ["Software": "Siliconed", "seed": "7", "faster-rendering": "true"]))
        XCTAssertEqual(other.seed, 7); XCTAssertEqual(other.unreadable, [])

        // Another program's PNG, or none: nothing is interpreted.
        XCTAssertNil(Engine.Render.Recipe(metadata: ["prompt": "{\"3\": {\"class_type\": \"KSampler\"}}"]))
        XCTAssertNil(Engine.Render.Recipe(metadata: ["Software": "ComfyUI", "prompt": "p", "seed": "1"]))
        XCTAssertNil(Engine.Render.Recipe(metadata: PNG.text(Data("not a png".utf8))))
    }

    /// A starting image only with an encoder.
    func testTheChainTakesAStartImageWithAnEncoder() throws {
        let without = try Chain(text: FakeTextModule(), denoising: FakeDenoisingModule(), decoding: FakeDecodingModule())
        XCTAssertFalse(without.acceptsStartImage)
        let with = try Chain(text: FakeTextModule(), denoising: FakeDenoisingModule(), decoding: FakeDecodingModule(),
                              encoding: FakeEncodingModule())
        XCTAssertTrue(with.acceptsStartImage)
    }
}

/// A counter that a `@Sendable` closure increments.

// ── the `async` facade, on a dummy chain ────────────────────────────────────────────────────
//
// Modules with no map: what is judged here is the plumbing — the engine's turn, the order of the refusals, the stream.

private struct FakeTextModule: TextModule {
    var output: TextFormat { TextFormat("factice") }
}

/// Two evaluations.
private struct FakeDenoisingModule: DenoisingModule {
    var model: String { "factice" }
    var entry: TextFormat { TextFormat("factice") }
    var space: LatentSpace { Family.zImage.traits.manifest.latentSpace }
    var defaultSteps: Int { 2 }
    var pipeline: PublishedPipeline { .fixed([1, 0.5, 0]) }
}

private struct FakeDecodingModule: DecodingModule {
    var space: LatentSpace { Family.zImage.traits.manifest.latentSpace }
}

private struct FakeEncodingModule: ImageEncodingModule {
    var space: LatentSpace { Family.zImage.traits.manifest.latentSpace }
}

final class EntriesTests: XCTestCase {
}

final class FacadeTests: XCTestCase {
    private func model() throws -> Model {
        Model(card: .of(.zImage), chain: try Chain(text: FakeTextModule(), denoising: FakeDenoisingModule(), decoding: FakeDecodingModule()))
    }

    /// The request's own refusals come first, then the model's: no family is translated for the engine yet.
    func testTheFacadeRefusesWhatTheEngineDoesNotRunYet() async throws {
        do { _ = try await Engine().render(Request("p", resolution: 512, seed: 7), model: try model()); XCTFail("rendered") }
        catch { XCTAssertEqual(error as? EngineError, .notOnEngine(model: "z-image"), "\(error)") }
        do { _ = try await Engine().render(Request(" ", resolution: 512), model: try model()); XCTFail("rendered") }
        catch { XCTAssertEqual(error as? EngineError, .emptyPrompt, "\(error)") }
    }
}
