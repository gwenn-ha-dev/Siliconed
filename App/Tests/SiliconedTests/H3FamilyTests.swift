import CryptoKit
import SiliCore
import XCTest
@testable import SiliconedKit

/// **MiniMax H3 (the video), without a byte of weights**: its manifest's license, its two decoders and a keyframe's
/// encoder drawn from it, its text, its version's files and its film's lengths.
final class H3FamilyTests: XCTestCase {
    private let manifest = ModelManifest.shipped("h3")
    private var pipeline: PublishedPipeline { PublishedPipeline.shipped(manifest.pipeline) }
    private var vae: GraphVAE { GraphVAE.shipped(manifest, pipeline: pipeline) }
    private var sound: GraphSound { try! GraphSound(manifest, pipeline: pipeline) }

    /// The license is the publisher's `LICENSE` at the pinned revision, byte for byte, and its III.4 notice is in it word
    /// for word.
    func testTheLicenseIsThePublishedFile() {
        guard let quoted = manifest.agreement else { return XCTFail("the license is quoted whole") }
        let digest = SHA256.hash(data: Data(quoted.text.utf8)).map { String(format: "%02x", $0) }.joined()
        XCTAssertEqual(digest, quoted.sha256)
        XCTAssertTrue(quoted.text.contains("“\(quoted.notice)”"))
    }

    /// The pipeline's lengths, its VAE's clips as its manifest draws them: 17n + 5 frames for 5n + 2 latent frames, 5 s at
    /// 24 a second the 124 of 37; a clip reads 7 latent frames and gives 28, keeps 17 and cross-fades 5; no other length.
    func testTheDecoderGivesThePipelinesFrames() throws {
        let g = vae.geometry
        XCTAssertEqual([g.framesIn, g.framesOut, g.half, g.kept, g.overlap], [7, 28, 20, 17, 5])
        XCTAssertEqual(g.frames(latentFrames: 7), 22)
        XCTAssertEqual(g.frames(latentFrames: 12), 39)
        XCTAssertEqual(g.frames(latentFrames: 37), 124)
        XCTAssertNil(g.frames(latentFrames: 8))
        XCTAssertNil(g.frames(latentFrames: 2))
    }

    /// **Its video VAE drawn from its manifest, in tiles and clips**: tiles of 256 px of 7 latent frames to 28 pixel
    /// frames, the DiT's cell of 32 px two of the VAE's a side, its latent normalized in f32 by 24 channels, its decoder's
    /// ImageNet scale undone and clamped, not truncated (the movie rounds); a landscape's clip in 15 tiles, three calls of 5.
    func testItsVAEIsDrawnInTilesAndClips() throws {
        let tiles = try XCTUnwrap(vae.tiled).decoder
        XCTAssertEqual([tiles.tile, tiles.factor, tiles.planesIn, tiles.framesIn, tiles.planesOut, tiles.framesOut], [256, 16, 24 * 7, 7, 3 * 28, 28])
        XCTAssertEqual([vae.grid, vae.space.channels, vae.space.factor], [2, 96, 32])
        XCTAssertEqual(vae.latent.form, .product32)
        XCTAssertEqual(vae.latent.picture, .imageNetUnrounded)
        XCTAssertEqual([vae.latent.mean?.count, vae.latent.std?.count], [24, 24])
        XCTAssertEqual(vae.latent.pixelMean, [0.485, 0.456, 0.406])
        let tiling = tiles.tiling(height: 512, width: 896)
        XCTAssertEqual([tiling.count, tiling.batch(tiles.most)], [15, 5])
        XCTAssertEqual(manifest.latentSpace.preview, Family.h3Image.traits.manifest.latentSpace.preview)
    }

    /// **Its audio VAE drawn from its manifest**: the pipeline's two stereo channels at 32 kHz, the latent normalized in
    /// f32 by 32 channels, 800 samples a latent (the graph's); the whole clip of a 5 s video (207 latents) written by the
    /// engine as traced, its transposed convolutions and replicate paddings included, every weight kept in f32.
    func testItsSoundIsDrawnFromItsManifest() throws {
        XCTAssertEqual([sound.sound.channels, sound.sound.rate, sound.sound.mean.count, sound.hop], [2, 32_000, 32, 800])
        XCTAssertEqual(sound.sound.form, .product32)
        let traced = try GraphTraced(try PublishedGraph.named(sound.program), sizes: ["channels": 2, "latents": 207])
        XCTAssertEqual(try traced.shape(traced.outputs[0].value), [2, 1, 800 * 207])
        let declaration = try traced.declaration(sound.name)
        XCTAssertTrue(declaration.residents.allSatisfy { if case .float = $0.recipe { true } else { false } })
    }

    /// **Its int8 stack names the official files**: the pruned `fl2va` DiT, the text encoder H3-Image's reads, and the
    /// two VAEs its decoders open; the catalog lists it, a video.
    func testItsStackNamesTheOfficialFiles() throws {
        XCTAssertEqual(ModelCard.h3.stacks, [.int8])
        XCTAssertTrue(Family.allCases.contains(.h3))
        XCTAssertTrue(Family.h3.traits.video)
        XCTAssertEqual(ModelCard.h3.places(.int8)[.text], ModelCard.h3Image.places(.int8)[.text])
        XCTAssertEqual(ModelCard.h3.places(.int8)[.dit], "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
        let places = Set(ModelCard.h3.files(.int8).map(\.place))
        XCTAssertTrue(places.contains(try XCTUnwrap(manifest.sound).at))
        XCTAssertTrue(places.contains(ModelCard.h3.places(.int8)[.vae]!))
    }

    /// **Its card asks the published 50 as 49 steps**: the pipeline's count is its grid's points, the final 0 among them; a
    /// step is an evaluation, and the model has no guidance. New to the app, said « Beta », its files' origin said.
    func testItsCardAsksThePublishedSteps() throws {
        let card = ModelCard.of(.h3), dit = Family.h3.drawnDenoiser
        XCTAssertEqual(card.defaultSteps, 49)
        XCTAssertEqual(pipeline.asked(steps: card.defaultSteps), try XCTUnwrap(pipeline.defaults.numInferenceSteps))
        XCTAssertEqual(dit.sigmas(steps: card.defaultSteps).count, 50)
        XCTAssertFalse(dit.guides)
        XCTAssertEqual(card.formats.first, RecommendedFormat(896, 512))
        XCTAssertNotNil(Family.h3.traits.presentation.details[.int8])
        XCTAssertEqual(Installer.licensePages(.h3, ModelCard.h3.files(.int8)).map { $0.path.split(separator: "/").prefix(2).joined(separator: "/") },
                       ["MiniMaxAI/MiniMax-H3", "MiniMaxAI/MiniMax-H3", "Comfy-Org/MiniMax-H3"])
    }

    /// **Its film's lengths** (`GraphFilm`): 124 frames at 24 a second are 37 latent frames, and 207 latents a channel of
    /// sound (206.67 rounded); a frame count its VAE does not decode is none.
    func testItsFilmsLengths() throws {
        let film = try GraphFilm(try XCTUnwrap(manifest.videoLength(nil, model: "h3")), manifest, pipeline: pipeline, vae: vae)
        XCTAssertEqual([film.frames, film.rate, film.latentFrames, film.latents], [124, 24, 37, 207])
        let count = film.values(height: 16, width: 28)
        XCTAssertEqual([count.video, count.sound], [24 * 37 * 32 * 56, 2 * 207 * 32])
        // `check h3 movie`: the 39 frames of the VAE's reference, and as much sound as they last.
        let short = try GraphFilm(.init(frames: 39, rate: 24), manifest, pipeline: pipeline, vae: vae)
        XCTAssertEqual([short.latentFrames, short.latents], [12, 65])
        for latent in [7, 12, 37] { XCTAssertEqual(vae.geometry.latentFrames(of: try XCTUnwrap(vae.geometry.frames(latentFrames: latent))), latent) }
        XCTAssertNil(vae.geometry.latentFrames(of: 120))
        XCTAssertNil(vae.geometry.latentFrames(of: 5))
    }

    /// **The lengths offered**: 5, 10 and 14 s, each decoded by the VAE and within the 102 latent frames the traced DiT takes; another
    /// is refused, by a model of pictures too. The writer bounds its shots by the one asked.
    func testTheLengthsItOffers() throws {
        let traits = Family.h3.traits
        XCTAssertEqual(traits.videoLengths.map(\.seconds), [5, 10, 14])
        let films = try traits.videoLengths.map { try GraphFilm($0, manifest, pipeline: pipeline, vae: vae) }
        XCTAssertEqual(films.map(\.latentFrames), [37, 72, 102])
        XCTAssertEqual(films.map(\.latents), [207, 405, 575])
        XCTAssertEqual(try manifest.videoLength(243, model: "h3")?.seconds, 10)
        XCTAssertThrowsError(try manifest.videoLength(240, model: "h3")) {
            XCTAssertEqual(EngineError($0), .videoLengthUnsupported(frames: 240, model: "h3"))
        }
        XCTAssertNil(try Family.zImage.traits.manifest.videoLength(nil, model: "z-image"))
        XCTAssertThrowsError(try Family.zImage.traits.manifest.videoLength(124, model: "z-image"))
        let asked = traits.manifest.writer.rewrite
        XCTAssertTrue(asked.contains("before 00:05.000"))
        XCTAssertEqual(traits.instruction(asked, for: nil), asked)
        XCTAssertTrue(traits.instruction(asked, for: traits.videoLengths[2]).contains("before 00:14.000"))
    }

    /// **The sound's rows as its decoder reads them**: a channel after the other, each one's values by width then time.
    func testTheSoundsRowsAreLaidByChannel() {
        // Two channels of 3 latents of 2 values: 10·latent + value, the second channel's 100 above.
        let rows: [Float] = [0, 1, 10, 11, 20, 21, 100, 101, 110, 111, 120, 121]
        XCTAssertEqual(GraphFilm.laid(([-1] + rows)[1...], channels: 2, width: 2), [0, 10, 20, 1, 11, 21, 100, 110, 120, 101, 111, 121])
    }

    /// **A keyframe's encoder drawn from its manifest** (fl2va): the spatial CNN alone on one frame, tiles of 256 px to
    /// 16 latents of 48 channels (the moments), 2 a call; the picture handed to it in ImageNet's scale; its posterior
    /// rounded to f16.
    func testAKeyframesEncoderIsDrawnInTiles() throws {
        let tiles = try XCTUnwrap(vae.tiled?.encoder)
        XCTAssertEqual([tiles.tile, tiles.factor, tiles.planesIn, tiles.framesIn, tiles.planesOut, tiles.most], [256, 16, 3, 1, 48, 2])
        XCTAssertEqual(vae.encoderPlanes, 3)
        XCTAssertEqual(vae.cell, 16)
        XCTAssertEqual(vae.latent.picture?.imageNetScale, true)
        XCTAssertEqual(manifest.interface.keyframes?.rounded, .f16)
    }

    /// **Its DiT drawn with no keyframe, one or two** (`GraphDiT.Clock`): the keyframes' rows between the sound's and the
    /// video's, every function written — one keyframe is an axis of 1 the program's inputs are carried without, laid back
    /// beside the video's frames.
    func testItsDiTIsDrawnWithItsKeyframes() throws {
        let kind = Family.h3.ditKind, names = try XCTUnwrap(kind.dit.clock), file = try Self.file()
        for keyframes in [[], [.first], [.first, .last]] as [[GraphDiT.Clock.Anchor]] {
            let pictures = keyframes.indices.map { (10 + 50 * $0)..<(40 + 50 * $0) }
            let clock = GraphDiT.Clock(names, text: 300, frames: 7, sound: 37, keyframes: keyframes, pictures: pictures)
            let k = try kind.fineness, sizes = try kind.sizes(latentHeight: 32 / k, latentWidth: 48 / k, textRows: 300, also: clock.sizes)
            let drawn = try kind.drawn(sizes, values: clock.values, file: file), arithmetic = Arithmetic.file(codes: true, .gpu)
            XCTAssertGreaterThanOrEqual(drawn.rows, 74 + (7 + keyframes.count) * 16 * 24 + 300, "\(keyframes)")
            let d = try GraphDiT.Plan(kind, file: file, drawn: drawn, about: "", ranks: [:]).declaration(arithmetic)
            XCTAssertFalse(try Block.functions(d, files: [file], share: arithmetic.share).isEmpty, "\(keyframes)")
        }
    }

    /// **A file of the pruned form's header** (Comfy-Org's `fl2va` file: int8 codes on the blocks' products and their f32
    /// scales `[out, 1]`, the curve, the bases and the edges in f32, the rest in bf16), its data a hole of its size.
    private static func file() throws -> SafeTensors {
        var header: [String: Any] = [:], at = 0
        func add(_ key: String, _ dtype: String, _ shape: [Int], _ bytes: Int) {
            let n = shape.reduce(1, *) * bytes
            header[key] = ["dtype": dtype, "shape": shape, "data_offsets": [at, at + n]]
            at += n
        }
        for (k, shape) in ModelImport.tensors(of: .h3).sorted(by: { $0.key < $1.key }) {
            if k.hasPrefix("blocks."), k.hasSuffix("_proj.weight") || k.contains(".mlp."), !k.contains("adaln") {
                add(k, "I8", shape, 1)
                add(String(k.dropLast(".weight".count)) + ".weight_scale", "F32", [shape[0], 1], 4)
            } else {
                let wide = k.contains("adaln") || k.contains("patch_proj") || k.hasPrefix("final_layer.")
                add(k, wide ? "F32" : "BF16", shape, wide ? 4 : 2)
            }
        }
        let json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        let folder = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../.build/tests").standardizedFileURL
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let url = folder.appendingPathComponent("h3-int8-header.safetensors")
        try (withUnsafeBytes(of: UInt64(json.count).littleEndian, { Data($0) }) + json).write(to: url)
        let h = try FileHandle(forWritingTo: url)
        try h.truncate(atOffset: UInt64(8 + json.count + at))
        try h.close()
        return try SafeTensors(url.path)
    }
}
