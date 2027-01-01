import SiliCore
import XCTest
@testable import SiliconedKit
@testable import Verification

/// **A DiT's sizes read from its graph's inputs** (`GraphDiT.Kind.sizes`), on each family's graph: the latent's sides and
/// the text's rows where the graph has sizes, the extents it fixes its own, checked where it fixes the rows.
final class GraphDiTSizesTests: XCTestCase {
    func testTheSizesComeFromTheLatentAndTheText() throws {
        XCTAssertEqual(try Family.krea2.ditKind.sizes(latentHeight: 128, latentWidth: 96, textRows: 77), ["height": 128, "width": 96, "caption": 77])
        XCTAssertEqual(try Family.mossImage.ditKind.sizes(latentHeight: 64, latentWidth: 64, textRows: 300), ["height": 64, "width": 64, "caption": 300])
        XCTAssertEqual(try Family.zImage.ditKind.sizes(latentHeight: 128, latentWidth: 128, textRows: 40), ["height": 128, "width": 128, "caption": 40])
        XCTAssertEqual(try Family.qwenImage21.ditKind.sizes(latentHeight: 64, latentWidth: 64, textRows: 700), ["height": 64, "width": 64, "prefix": 700])
        // Anima's caption is fixed: its rows checked, no size of them.
        XCTAssertEqual(try Family.anima.ditKind.sizes(latentHeight: 128, latentWidth: 128, textRows: 512), ["height": 128, "width": 128])
        XCTAssertThrowsError(try Family.anima.ditKind.sizes(latentHeight: 128, latentWidth: 128, textRows: 500))
    }

    /// The text goes into the graph's input of role `text`, the widest where several are: Qwen-Image 2.1's and H3-Image's
    /// text beside their pictures' rows and their layout.
    func testTheTextGoesIntoTheWidestInputOfItsRole() throws {
        XCTAssertEqual(try Family.anima.ditKind.textInput, "caption")
        XCTAssertEqual(try Family.zImage.ditKind.textInput, "cap")
        XCTAssertEqual(try Family.qwenImage21.ditKind.textInput, "text")
        XCTAssertEqual(try Family.h3Image.ditKind.textInput, "text")
    }

    /// **A DiT that reads its latent on a finer grid than the render's**: MiniMax-H3-Image's 24 channels at 16 px, the
    /// render's 96 at 32 — its sizes at twice the render's sides, its references' rows given beside (`Frames.sizes`);
    /// every other family's grid the render's.
    func testTheLatentIsReadOnItsOwnGrid() throws {
        let kind = Family.h3Image.ditKind
        XCTAssertEqual(try kind.fineness, 2)
        for family in [Family.anima, .krea2, .mossImage, .zImage, .qwenImage21] { XCTAssertEqual(try family.ditKind.fineness, 1, "\(family)") }
        XCTAssertEqual(try kind.sizes(latentHeight: 64, latentWidth: 48, textRows: 300, also: ["references": 0]),
                       ["height": 128, "width": 96, "caption": 300, "references": 0])
    }

    /// **The step's index**, where the DiT reads one (role `step`): MiniMax-H3-Image's head weights, five for its walk of
    /// six; no other family reads one.
    func testTheStepsIndexIsReadByItsRole() throws {
        let kind = Family.h3Image.ditKind, step = try XCTUnwrap(try kind.step)
        XCTAssertEqual(step.name, "heads")
        XCTAssertEqual(step.steps, 6)
        XCTAssertEqual(try kind.pipeline.tabled(steps: step.steps),
                       Family.h3Image.drawnDenoiser.sigmas(steps: 6))
        for family in [Family.anima, .krea2, .mossImage, .zImage, .qwenImage21] { XCTAssertNil(try family.ditKind.step, "\(family)") }
    }

    /// **MiniMax-H3-Image's frames by its manifest** (`GraphDiT.Frames`, diffusers' `build_image_packed_sequence`): the
    /// references' rows a size, the inputs given once, a reference's patch laid "c (h p1) (w p2) → (h w) (c p1 p2)"; the
    /// rows' positions are judged against the reference's, bit for bit, by `check h3-image dit --edit 2`.
    func testTheFrames() throws {
        let names = try XCTUnwrap(Family.h3Image.ditKind.dit.frames)
        let refs = [GraphDiT.Frames.Grid(height: 64, width: 96), .init(height: 2, width: 2)]
        let frames = try GraphDiT.Frames(names, text: 120, references: refs, pictures: [3..<40])
        XCTAssertEqual(frames.sizes, ["references": 32 * 48 + 1])
        let image = GraphDiT.Frames.Grid(height: 80, width: 128)
        let given = try frames.given(image)
        XCTAssertEqual(Set(given.keys), ["tags", "places", "frame", "lines", "columns"])
        XCTAssertEqual(given["tags"]?.shape, [120])
        XCTAssertEqual(given["places"]?.shape, [32 * 48 + 1, 3])
        XCTAssertEqual(given["lines"]?.shape, [40])
        XCTAssertEqual(given["columns"]?.shape, [64])
        XCTAssertEqual(given["frame"]?.real, [122])
        let positions = frames.positions(image)
        XCTAssertEqual(positions.count, 120 + 32 * 48 + 1 + 40 * 64)
        XCTAssert(positions[5] == (5, 0, 0) && positions[120].0 == 120 && positions.last!.0 == 122)
        // The second reference, one patch: its 96 values the channel slowest, then the patch's line, then its column.
        let small = (0..<(24 * 4)).map(Float.init), first = [Float](repeating: -1, count: 24 * 64 * 96)
        let patched = try frames.patched([first, small])
        XCTAssertEqual(Array(patched.suffix(96)), (0..<24).flatMap { ch in [0, 1, 2, 3].map { Float(ch * 4 + $0) } })
        XCTAssertThrowsError(try frames.given(.init(height: 81, width: 128)), "an odd side is no patch")
    }

    /// **MiniMax H3's keyframes on its clock** (`GraphDiT.Clock`, diffusers' `build_packed_sequence`): the first at the
    /// text's end, the last at the spans' sum less one frame (22 frames: 7 latents, 22 · 5/3 − 5/3), their vision blocks
    /// untagged, their latents laid channel first; the stream's rows in the published order; the draws the keyframes' first.
    func testTheKeyframesOnTheClock() throws {
        let kind = Family.h3.ditKind, names = try XCTUnwrap(kind.dit.clock)
        let clock = GraphDiT.Clock(names, text: 10, frames: 7, sound: 37, keyframes: [.first, .last], pictures: [2..<5])
        XCTAssertEqual(clock.sizes, ["frames": 7, "audio": 37, "keyframes": 2])
        XCTAssertEqual(clock.tags.real, [1, 1, 0, 0, 0, 1, 1, 1, 1, 1])
        XCTAssertEqual(clock.anchors[0], 10)
        XCTAssertEqual(clock.anchors[1], 10 + 21 * 5.0 / 3, accuracy: 1e-12)
        XCTAssertEqual(try clock.given(.init(height: 4, width: 6))[names.anchors]?.shape, [2])
        XCTAssertEqual(try clock.also([[0, 1, 2, 3], [4, 5, 6, 7]], channels: 2), [names.pictures: [0, 1, 4, 5, 2, 3, 6, 7]])
        XCTAssertThrowsError(try clock.also([[0, 1]], channels: 2), "a condition for each keyframe")
        // Six cells a frame: the sound's 74 rows, the keyframes' 12, the video's 42, the text's 10.
        XCTAssertEqual(clock.published(.init(height: 4, width: 6), channels: 2), [128..<138, 74..<86, 0..<74, 86..<128])
        let none = GraphDiT.Clock(names, text: 10, frames: 7, sound: 37)
        XCTAssertEqual(none.anchors, [])
        XCTAssertEqual(try none.also([], channels: 24), [:])
        // The video's noise comes after the keyframes' off the same generator; without one, first.
        let clean = [Float](repeating: 0, count: 16), with = GraphDiT.Clock.drawn(seed: 42, keyframes: [clean], held: 0.5, video: 16, sound: 16)
        let without = GraphDiT.Clock.drawn(seed: 42, keyframes: [], held: 0.5, video: 16, sound: 16)
        XCTAssertEqual(with.conditions[0], without.video.map { $0 * 0.5 })
        XCTAssertEqual(with.video, without.sound)
        // Its streams: the video on the render's walk, the sound's rows on its own scheduler's of as many steps.
        let pipeline = kind.pipeline, walk = try pipeline.tabled(steps: 8)
        XCTAssertEqual(try clock.streams(pipeline, video: 24 * 7 * 32 * 48, schedule: walk, height: 512, width: 768),
                       [LatentStream("", count: 24 * 7 * 32 * 48, schedule: walk),
                        LatentStream("audio_scheduler", count: 74 * 32, schedule: try XCTUnwrap(pipeline.streams["audio_scheduler"]?.sigmas[9]))])
        // numpy's sum: eight sums side by side, the tail after them.
        XCTAssertEqual(GraphDiT.Clock.pairwise((0..<300).map(Double.init)[...]), 44850)
    }
}
