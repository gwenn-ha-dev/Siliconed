import SiliCore
import XCTest
@testable import SiliconedKit

/// **Ideogram 4.6's graphs as the engine draws them**, without a byte of weights: its
/// DiT at 1024² for a text of 300 rows, its text's two graphs, its VAE's bands.
final class Ideogram46GraphTests: XCTestCase {
    /// The 34 blocks over the text's rows then the image's, the ANE's share the image's. Its image's edge adds a row of each
    /// of two embedding tables (`select.int` of a weight).
    func testTheBlockIsDrawn() throws {
        let graph = try PublishedGraph.named("ideogram46.dit")
        XCTAssertEqual(graph.roles, ["x": "latent", "t": "time", "text": "text"])
        let drawn = try GraphBlock.drawn(graph, sizes: ["height": 64, "width": 64, "caption": 300], paliers: ["caption": 512], rows: 1,
                                             once: ["text"], values: [:], file: nil)
        XCTAssertEqual(drawn.cycle, (0..<34).map { "layers.\($0)" })
        XCTAssertEqual(drawn.passes.map(\.rows), [0..<4396])
        XCTAssertEqual(drawn.passes[0].shareable, 0..<4096)
        XCTAssertNoThrow(try drawn.declaration("Ideogram 4.6", emission: nil, element: .bfloat16, sides: []))
    }

    /// Its text's graphs, run as they are traced, as any text's (`GraphText`): every function written; the language model's
    /// states 13 × 4 096 wide, which the conditioner brings to the DiT's 4 608.
    func testTheTextsGraphsAreWritten() throws {
        for (name, sizes, shape) in [("qwen3vl_text.thirteen", ["tokens": 300], [300, 53248]), ("ideogram46.conditioner", ["caption": 300], [1, 300, 4608])] {
            let traced = try GraphTraced(try PublishedGraph.named(name), sizes: sizes)
            XCTAssertEqual(try traced.shape(try XCTUnwrap(traced.outputs.first).value), shape, name)
            XCTAssertNoThrow(try traced.declaration(name), name)
        }
    }

    func testTheVAEsGraphsAreStagesOfBands() throws {
        let emission = GraphPlanes.emission(for: .bf16)
        for (name, sizes) in [("ideogram46.vae_decode", ["height": 128, "width": 128]), ("ideogram46.vae_encode", ["height": 1024, "width": 1024])] {
            let p = try GraphBands(try PublishedGraph.named(name), sizes: sizes).plan(positions: GraphPlanes.candidates.last!, emission: emission)
            XCTAssertEqual(try p.bands.modules().count, p.bands.functionCount, name)
        }
    }
}
