import SiliCore
import XCTest
@testable import SiliconedKit

/// **The Qwen-Image VAE drawn from its graphs** (`GraphBands`, `GraphPlanes`): one frame through a causal video VAE,
/// without a byte of weights.
final class QwenImageVAEGraphTests: XCTestCase {
    /// **One frame of a causal VAE is planes**: every kernel of three steps read at its last (`lastStep`), the padding of
    /// the steps before it gone, its rows' and columns' its own; the RMS norm one operation of each position, in its
    /// layer; the attention a layer whole. The decoder: `post_quant_conv` and `conv_in` on the latent's window, two layers
    /// a resnet, three ×2, the clamp in the last; the encoder: three ↓, the first 16 channels of `quant_conv` in the last.
    func testTheVAEsGraphsAreCutIntoLayersOfBands() throws {
        let decoder = try GraphBands(try PublishedGraph.named("qwenimage.vae_decode"), sizes: ["height": 64, "width": 48])
        XCTAssertEqual(decoder.layers.count, 34)
        XCTAssertEqual(decoder.layers.filter(\.whole).count, 1)
        XCTAssertEqual(decoder.layers[0].reads, [GraphBands.Read(plane: "z", before: true, after: true, per: 1, over: 1, statistics: false)])
        XCTAssertEqual(decoder.layers.filter { $0.reads.contains { $0.over == 2 && $0.before && $0.after } }.count, 3)
        XCTAssertEqual(decoder.planes[decoder.output], [1, 3, 512, 384])
        XCTAssert(decoder.statistics.isEmpty)
        XCTAssertEqual(decoder.lastStep["decoder.conv_in.weight"], 2)
        XCTAssertEqual(decoder.weights["decoder.conv_in.weight"], [384, 16, 3, 3])
        XCTAssertEqual(decoder.weights["post_quant_conv.weight"], [16, 16, 1, 1])
        XCTAssertNil(decoder.lastStep["decoder.up_blocks.0.upsamplers.0.resample.1.weight"], "a 2-D kernel")
        XCTAssertFalse(decoder.weights.keys.contains { $0.contains("time_conv") }, "never read on one frame")
        let encoder = try GraphBands(try PublishedGraph.named("qwenimage.vae_encode"), sizes: ["height": 512, "width": 384])
        XCTAssertEqual(encoder.layers.count, 26)
        XCTAssertEqual(encoder.layers.filter(\.whole).count, 1)
        XCTAssertEqual(encoder.layers.filter { $0.reads.contains { $0.per == 2 && !$0.before && $0.after } }.count, 3)
        XCTAssertEqual(encoder.planes[encoder.output], [1, 16, 64, 48])
    }

    /// **The VAE drawn from its graphs as stages of bands**, under the guard as it renders: a picture as tall as it likes,
    /// each plane at least as tall as its band, the same functions by bands, a taller one more calls; a plane shorter than
    /// its band, bands no taller than it, functions of their own; every function built at the shortest band; the latent
    /// in, the picture out.
    func testTheVAEsGraphsAreStagesOfBands() throws {
        let decoder = try PublishedGraph.named("qwenimage.vae_decode"), encoder = try PublishedGraph.named("qwenimage.vae_encode")
        let emission = GraphPlanes.emission(for: .bf16)
        func banded(_ p: GraphBands.Plan) throws -> Set<Bands.Shaped> { Set(try p.bands.modules().keys.filter { $0.geometry.outputs.values.allSatisfy(\.masked) }) }
        let plans = try [512, 832, 1024, 1248].map { try GraphBands(decoder, sizes: ["height": $0 / 8, "width": 104]).plan(positions: GraphPlanes.candidates.last!, emission: emission) }
        XCTAssert(try plans.allSatisfy { try banded($0) == banded(plans[0]) })
        XCTAssertLessThan(plans[0].bands.callCount, plans[3].bands.callCount)
        // At the tallest band, a picture whose deepest plane is shorter than its band: bands no taller than that plane,
        // functions of their own.
        func tallest(_ height: Int) throws -> GraphBands.Plan {
            try GraphBands(decoder, sizes: ["height": height / 8, "width": 104]).plan(positions: GraphPlanes.candidates[0], emission: emission)
        }
        XCTAssertNotEqual(try banded(tallest(512)), try banded(tallest(1024)))
        let encoders = try [512, 1024, 1248].map { try GraphBands(encoder, sizes: ["height": $0, "width": 832]).plan(positions: GraphPlanes.candidates.last!, emission: emission) }
        XCTAssert(try encoders.allSatisfy { try banded($0) == banded(encoders[0]) })
        for (graph, sizes) in [(decoder, ["height": 64, "width": 96]), (encoder, ["height": 512, "width": 768])] {
            let p = try GraphBands(graph, sizes: sizes).plan(positions: GraphPlanes.candidates.last!, emission: emission)
            XCTAssertEqual(try p.bands.modules().count, p.bands.functionCount, graph.name)
        }
        let d = try GraphBands(decoder, sizes: ["height": 128, "width": 96]).plan(positions: GraphPlanes.candidates[0], emission: emission)
        XCTAssertEqual([d.input.channels, d.input.rows, d.input.width], [16, 128, 96])
        XCTAssertEqual([d.output.channels, d.output.rows, d.output.width], [3, 1024, 768])
        XCTAssertEqual(d.residents.first { $0.key == "decoder.conv_in.weight" }?.recipe, .halfLast(axis: 2))
        let e = try GraphBands(encoder, sizes: ["height": 1024, "width": 512]).plan(positions: GraphPlanes.candidates[0], emission: emission)
        XCTAssertEqual([e.output.channels, e.output.rows, e.output.width], [16, 128, 64])
        print("qwen-image decoder: \(d.bands.functionCount) functions, \(d.bands.callCount) calls; encoder \(e.bands.functionCount), \(e.bands.callCount)")
    }
}
