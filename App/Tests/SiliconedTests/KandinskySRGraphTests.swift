import SiliCore
import XCTest
@testable import SiliconedKit

/// **Kandinsky ImageSR 2.0's transformer as the engine draws it**, without a byte of weights: 50 blocks of one class over
/// the 4 096 rows of a tile of 1 024 pixels, no text, the timestep a row of the file's tables.
final class KandinskySRGraphTests: XCTestCase {
    func testTheBlocksAreDrawn() throws {
        let graph = try PublishedGraph.named("kandinsky_sr.dit")
        XCTAssertEqual(graph.roles, ["x": "latent", "i": "time"])
        let drawn = try GraphBlock.drawn(graph, sizes: ["height": 128, "width": 128], once: [])
        XCTAssertEqual(drawn.cycle.count, 50)
        XCTAssertEqual(drawn.rows, 4096)
        XCTAssertNoThrow(try drawn.declaration("kandinsky_sr", emission: nil, element: .bfloat16, sides: []))
        XCTAssertNoThrow(try drawn.declaration("kandinsky_sr", emission: nil, element: .float16, sides: []))
    }

    /// The tiles of the pipeline's `tile_positions` (its values, computed there), their windows' sum 1 at every pixel.
    func testTheTilesAreThePipelines() {
        XCTAssertEqual(RestorationTiles.positions(1024, tile: 256, stride: 192), [0, 192, 384, 576, 768])
        XCTAssertEqual(RestorationTiles.positions(1000, tile: 512, stride: 384), [0, 384, 488])
        XCTAssertEqual(RestorationTiles.positions(200, tile: 256, stride: 192), [0])
        for (w, h, f) in [(448, 300, 4), (700, 1100, 2), (100, 90, 4), (1500, 1024, 1)] {
            let t = RestorationTiles(width: w, height: h, factor: f), n = t.result
            var sum = [Float](repeating: 0, count: 3 * n.width * n.height)
            let ones = [Float](repeating: 1, count: 3 * t.side * t.side)
            for i in 0..<t.count { t.add(i, ones, to: &sum) }
            XCTAssertLessThan(sum.map { abs($0 - 1) }.max()!, 1e-5, "\(w)×\(h) ×\(f)")
        }
    }

    /// Every time a strength asks is one the tables hold; the file's VAE is the family's.
    func testTheManifestHolds() throws {
        let r = try XCTUnwrap(Restorer.all.first), recipe = r.recipe
        XCTAssertEqual(recipe.times.keys.sorted(), [1, 2, 4])
        for (_, times) in recipe.times { for t in times { XCTAssertTrue(recipe.dit.times.contains(t), "\(t)") } }
        XCTAssertEqual(r.stacks, [.float, .int8])
        XCTAssertNotNil(r.file(.int8))
    }
}
