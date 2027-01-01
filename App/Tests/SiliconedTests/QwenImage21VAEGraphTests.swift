import SiliCore
import XCTest
@testable import SiliconedKit

/// **The Qwen-Image 2.1 VAE drawn from its graphs** (`GraphBands`, `GraphPlanes`), without a byte of weights.
final class QwenImage21VAEGraphTests: XCTestCase {
    /// **Each block's shortcut is a movement** (`Movement`): the decoder's four DupUp3D an ×2 of cells, block 0 and 1
    /// the nearest, block 2 its odd channels, block 3 a channel a row; the encoder's four AvgDown3D a 2 × 2 averaged,
    /// blocks 1 to 3 with a zero channel before each, the last block's an identity; every padding of the 2-D kernels
    /// their own.
    func testTheShortcutsAreMovements() throws {
        let decoder = try GraphBands(try PublishedGraph.named("qwenimage21.vae_decode"), sizes: ["height": 32, "width": 24])
        let ups = decoder.layers.flatMap(\.ops).compactMap { op -> Movement? in if case .moved(let m) = op.kind { m } else { nil } }
        XCTAssertEqual(ups.map(\.from), [[1, 1], [1, 1], [1, 1], [1, 1]])
        XCTAssertEqual(ups.map(\.to), [[2, 2], [2, 2], [2, 2], [2, 2]])
        XCTAssertEqual(ups.map(\.channels), [1152, 1152, 576, 288])
        func source(_ m: Movement, _ o: Int, _ i: Int, _ j: Int) -> Int32 { m.terms[(o * 2 + i) * 2 + j] }
        XCTAssert((0..<1152).allSatisfy { o in source(ups[0], o, 1, 1) == o && source(ups[1], o, 0, 1) == o })
        XCTAssert((0..<576).allSatisfy { o in source(ups[2], o, 0, 0) == 2 * o + 1 && source(ups[2], o, 1, 0) == 2 * o + 1 })
        XCTAssert((0..<288).allSatisfy { o in source(ups[3], o, 0, 1) == 2 * o && source(ups[3], o, 1, 0) == 2 * o + 1 })
        XCTAssertFalse(decoder.layers.flatMap(\.ops).contains { if case .padded = $0.kind { true } else { false } })
        XCTAssertEqual(decoder.planes[decoder.output], [1, 4, 512, 384])
        XCTAssertEqual(decoder.layers.filter(\.whole).count, 1)

        let encoder = try GraphBands(try PublishedGraph.named("qwenimage21.vae_encode"), sizes: ["height": 512, "width": 384])
        let downs = encoder.layers.flatMap(\.ops).compactMap { op -> Movement? in if case .moved(let m) = op.kind { m } else { nil } }
        XCTAssertEqual(downs.map(\.channels), [96, 192, 384, 768])
        XCTAssert(downs.allSatisfy { $0.from == [2, 2] && $0.to == [1, 1] && $0.width == 4 && $0.divisor == 4 })
        XCTAssertEqual(Array(downs[0].terms.prefix(8)), [0, 1, 2, 3, 4, 5, 6, 7])
        XCTAssertEqual(Array(downs[1].terms.prefix(8)), [-1, -1, -1, -1, 0, 1, 2, 3])
        XCTAssertEqual(encoder.planes[encoder.output], [1, 64, 32, 24])
        XCTAssertEqual(encoder.layers.filter(\.whole).count, 1)
    }

    /// **The VAE as stages of bands**, under the guard as it renders: a picture as tall as it likes, each plane at least
    /// as tall as its band, the same functions by bands; a plane shorter than its band, bands no taller than it, functions
    /// of their own; every function built at the shortest band; the latent in, the RGBA picture out.
    func testTheVAEsGraphsAreStagesOfBands() throws {
        let decoder = try PublishedGraph.named("qwenimage21.vae_decode"), encoder = try PublishedGraph.named("qwenimage21.vae_encode")
        let vae = try GraphVAE(Family.qwenImage21.traits.manifest, pipeline: Family.qwenImage21.drawnPipeline), emission = GraphPlanes.emission(for: .bf16)
        XCTAssertEqual(vae.encoderPlanes, 4)
        func banded(_ p: GraphBands.Plan) throws -> Set<Bands.Shaped> { Set(try p.bands.modules().keys.filter { $0.geometry.outputs.values.allSatisfy(\.masked) }) }
        let plans = try [512, 832, 1024].map { try GraphBands(decoder, sizes: ["height": $0 / 16, "width": 52]).plan(positions: GraphPlanes.candidates.last!, emission: emission) }
        XCTAssert(try plans.allSatisfy { try banded($0) == banded(plans[0]) })
        XCTAssertLessThan(plans[0].bands.callCount, plans[2].bands.callCount)
        // At the tallest band, a picture whose deepest plane is shorter than its band: bands no taller than that plane,
        // functions of their own.
        func tallest(_ height: Int) throws -> GraphBands.Plan {
            try GraphBands(decoder, sizes: ["height": height / 16, "width": 52]).plan(positions: GraphPlanes.candidates[0], emission: emission)
        }
        XCTAssertNotEqual(try banded(tallest(512)), try banded(tallest(1024)))
        for (graph, sizes) in [(decoder, ["height": 32, "width": 48]), (encoder, ["height": 512, "width": 768])] {
            let p = try GraphBands(graph, sizes: sizes).plan(positions: GraphPlanes.candidates.last!, emission: emission)
            XCTAssertEqual(try p.bands.modules().count, p.bands.functionCount, graph.name)
        }
        let d = try GraphBands(decoder, sizes: ["height": 64, "width": 48]).plan(positions: GraphPlanes.candidates[0], emission: emission)
        XCTAssertEqual([d.input.channels, d.input.rows, d.input.width], [64, 64, 48])
        XCTAssertEqual([d.output.channels, d.output.rows, d.output.width], [4, 1024, 768])
        let e = try GraphBands(encoder, sizes: ["height": 1024, "width": 512]).plan(positions: GraphPlanes.candidates[0], emission: emission)
        XCTAssertEqual([e.output.channels, e.output.rows, e.output.width], [64, 64, 32])
    }
}
