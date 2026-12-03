import SiliCore
import XCTest
@testable import Siliconed

/// **Z-Image's DiT declared, without a byte of weights**: its block and its edges written in Flow, what each part a check
/// opens declares, each weight read by its use.
final class ZImageFamilyTests: XCTestCase {
    /// **The declaration is whole**: the edges written in Flow (the image's rows padded to 32: 31 × 31 tokens, 992 rows;
    /// the caption's palier 512), every weight by its use, no factor declared, the steps' values the engine's; layer 0
    /// alone, its modulation's edge, and its tap's in a tapped run; the LoRA's factors in the stream's element.
    func testTheDeclarationIsWritten() throws {
        let g = try ZImageTransformer.Geometry(latentHeight: 62, latentWidth: 62, capLength: 37)
        XCTAssertEqual([g.tokens, g.image, g.caption, g.keys], [961, 992, 512, 992 + 512])
        for arithmetic in [Arithmetic.file(codes: false, .gpu), .file(codes: true, .inFlight), .shared(.codes, .gpu), .shared(.half, .told(512))] {
            let ranks = ["x_embedder": LowRank.Layout(rank: 16), "ada": LowRank.Layout(rank: 32), "w2": LowRank.Layout(rank: 32)]
            let d = ZImageTransformer.declaration(g, arithmetic, ranks: ranks)
            XCTAssertEqual(d.emission, arithmetic.format.emission)
            XCTAssertTrue(d.edges.isEmpty)
            XCTAssertEqual(d.flowEdges.map(\.name), ["timestep", "embed-image", "embed-caption", "modulation", "final"])
            XCTAssertEqual(d.flowEdges.map(\.rows), [1, 992, 512, 1, 992])
            for e in d.residents + d.groups.flatMap(\.weights) { XCTAssertEqual(e.recipe, .used, "\(arithmetic): \(e.name)") }
            XCTAssertTrue(d.perRow.allSatisfy { $0.factor == nil }, "\(arithmetic): a factor declared, not told")
            XCTAssertEqual(d.perRow.first { $0.name == "saved" }?.rows, 512)
            XCTAssertFalse(d.groups.first { $0.name == "context_refiner.0" }!.weights.contains { $0.name == "ada" })
            for (name, count) in [("x_embedder_down", 64 * 16), ("layers.29.ada_down", 256 * 32), ("noise_refiner.1.w2_down", 10_240 * 32)] {
                XCTAssertEqual(d.tensors.first { $0.name == name }?.bytes, count * 2, name)
            }
            XCTAssertEqual(ZImageTransformer.declaration(g, arithmetic, part: .layer).flowEdges.map(\.name), ["modulation"])
            let tapped = ZImageTransformer.declaration(g, arithmetic, part: .tapped)
            XCTAssertEqual(tapped.flowEdges.map(\.name), ["modulation", ZImageBlock.tappedModulation])
            XCTAssertTrue(tapped.residents.isEmpty && tapped.tapped)
        }
        // At 1024², 64 × 64 tokens: no padding row, the image's pad token unread, undeclared.
        let square = try ZImageTransformer.Geometry(latentHeight: 128, latentWidth: 128, capLength: 37)
        XCTAssertEqual(square.image, square.tokens)
        XCTAssertNil(ZImageTransformer.declaration(square, .file(codes: false, .gpu)).residents.first { $0.name == "x_pad_token" })
        XCTAssertNotNil(ZImageTransformer.declaration(g, .file(codes: false, .gpu)).residents.first { $0.name == "x_pad_token" })
    }
}
