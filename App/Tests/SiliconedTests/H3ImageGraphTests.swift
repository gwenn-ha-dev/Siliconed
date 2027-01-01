import SiliCore
import XCTest
@testable import SiliconedKit
@testable import Verification

/// **MiniMax-H3-Image's DiT drawn from its neutral graph** (`PublishedGraph`, `GraphBlock`), without a byte of weights.
final class H3ImageGraphTests: XCTestCase {
    static let once: Set<String> = ["text", "tags", "pictures", "places", "frame", "lines", "columns"]

    /// **The block as the engine draws it at 1024²**, one reference of 1024²: a group a block over the rows
    /// `[references | image | text]`, the ANE's share the visual rows; the table `(time, modality)` each row reads by its
    /// index, written as the hand writes its tags — a tag a row for the text's and the references' lines, the image's the
    /// rest —, each line of each gain a tensor apart; the point on the curve the CPU's, in f32.
    func testTheBlockIsDrawn() throws {
        let graph = try PublishedGraph.named("h3_image.dit")
        let tags = HostTensor(element: "bool", shape: [300], real: (0..<300).map { $0 < 10 ? 0 : 1 })
        let drawn = try GraphBlock(graph, sizes: ["height": 64, "width": 64, "references": 1024, "caption": 300], paliers: ["caption": 512],
                                   rows: 64, once: Self.once, values: ["tags": tags])
        XCTAssertEqual(drawn.cycle, (0..<50).map { "transformer_blocks.\($0)" })
        XCTAssertEqual(drawn.passes.map(\.rows), [0..<2348])
        XCTAssertEqual(drawn.passes[0].shareable, 0..<2048)
        let n = try drawn.declaration("MiniMax-H3-Image", emission: nil, element: .bfloat16)
        let rows = Dictionary(n.perRow.map { ($0.name, $0) }) { a, _ in a }
        XCTAssertEqual(rows["transformer_blocks.in2.1"]?.width, 1)
        XCTAssertEqual(rows["transformer_blocks.in2.3"]?.width, 1)
        XCTAssertNil(rows["transformer_blocks.in2.0"], "the first line takes the rest")
        XCTAssertEqual(rows["transformer_blocks.in3"]?.width, 96)
        let tensors = Dictionary(n.tensors.map { ($0.name, $0.bytes) }) { a, _ in a }
        XCTAssertEqual(n.tensors.filter { $0.name.hasPrefix("transformer_blocks.modulation.") }.count, 6 * 3)
        XCTAssertEqual(tensors["transformer_blocks.in0"], 2 * 8 * 4, "the point on the curve, f32")
        XCTAssertEqual(n.tensors.filter { $0.name == "transformer_blocks.in0" }.count, 1)
        XCTAssertTrue(n.residents.contains { $0.name == "final_layer.video_out.weight" })
        XCTAssertFalse(n.residents.contains { $0.name == "adaln_t_table" }, "the CPU reads its rows")
    }

    /// **Without a reference**, the table's lines are the image's and the text's: one tag a row.
    func testWithoutReferencesOneTag() throws {
        let graph = try PublishedGraph.named("h3_image.dit")
        let tags = HostTensor(element: "bool", shape: [300], real: [Double](repeating: 1, count: 300))
        let drawn = try GraphBlock(graph, sizes: ["height": 64, "width": 64, "references": 0, "caption": 300], paliers: ["caption": 512],
                                   rows: 64, once: Self.once, values: ["tags": tags])
        let n = try drawn.declaration("MiniMax-H3-Image", emission: nil, element: .bfloat16)
        XCTAssertEqual(n.perRow.filter { $0.name.hasPrefix("transformer_blocks.in2.") }.map(\.name), ["transformer_blocks.in2.1"])
        XCTAssertEqual(n.tensors.filter { $0.name.hasPrefix("transformer_blocks.modulation.") }.count, 6 * 2)
    }

    /// **The refiner traced, its q, k, v read whole** as the file fuses them (`qkv_proj`, stacked): one product on the
    /// fused weight a block, each part sliced from its result; a LoRA adapts it under the file's name, its path read by
    /// that product (bound under the class's name, it was declared and written but read by none).
    func testTheRefinerReadsTheFusedWeightWhole() throws {
        let traced = try GraphTraced(try PublishedGraph.named("h3_image.refiner"), sizes: ["caption": 10], files: [])
        let d = try traced.declaration("refiner")
        let block0 = d.groups["token_refiner.refiner_blocks.0"]?.map(\.key) ?? []
        XCTAssertTrue(block0.contains("token_refiner.blocks.0.attn.qkv_proj.weight"), "\(block0)")
        XCTAssertFalse(block0.contains { $0.contains("to_q") })
        let products = try traced.products().flatMap(\.products)
        let qkv = products.first { $0.key == "token_refiner.blocks.0.attn.qkv_proj" }
        XCTAssertEqual(qkv?.name, "attn.qkv_proj.weight")
        XCTAssertEqual(qkv.map { [$0.inn, $0.out] }, [5376, 3 * 7168])
        // Every product's path read, the fused one's under the file's name (its function refuses a path no product reads).
        let ranks = Dictionary(products.map { ($0.name, LowRank.Layout(rank: 4)) }) { a, _ in a }
        XCTAssertNoThrow(try traced.declaration("refiner", ranks: ranks))
    }
}
