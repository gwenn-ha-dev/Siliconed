import SiliCore
import XCTest
@testable import SiliconedKit

/// **Z-Image's DiT declared from its manifest, without a byte of weights**: its block drawn by the engine from its graph
/// (`GraphDiT.Kind.drawn`), what a check's part declares, each weight read by its use.
final class ZImageFamilyTests: XCTestCase {
    /// **The declaration is whole**: the edges drawn from the graph, by their first write's place (the image's rows padded
    /// to 32: 31 × 31 tokens, 992 rows; the caption's palier 512), every weight by its use, no factor declared, the steps'
    /// values the engine's; the main layers and the noise refiner one form, the context refiner its own, each pass over its
    /// class's; layer 0 alone and its modulation's edge; the LoRA's factors in the stream's element, under the file's
    /// names of the products.
    func testTheDeclarationIsWritten() throws {
        let kind = Family.zImage.ditKind
        let (timestep, caption, image, final) = ("noise_refiner.in0", "context_refiner.in0", "noise_refiner.in1", "y")
        let drawn = try kind.drawn(latentHeight: 62, latentWidth: 62, textRows: 37)
        // The keys: the image's rows and the caption's palier, 512.
        XCTAssertEqual(drawn.rows, 992 + 512)
        let modulation = "noise_refiner.modulation"
        // Each edge called from the first row of the pass its place lands in: the caption's at the caption's rows.
        XCTAssertEqual([timestep, caption, image, final].map(drawn.start(of:)), [0, 992, 0, 0])
        XCTAssertEqual(drawn.saved.map { drawn.passes[$0].name }, ["context_refiner"])
        for arithmetic in [Arithmetic.file(codes: false, .gpu), .file(codes: true, .inFlight), .shared(.codes, .gpu), .shared(.half, .told(512))] {
            let ranks = ["x_embedder.weight": LowRank.Layout(rank: 16), "adaLN_modulation.0.weight": LowRank.Layout(rank: 32), "feed_forward.w2.weight": LowRank.Layout(rank: 32)]
            let d = try GraphDiT.declaration(kind, drawn, about: "62×62", arithmetic, ranks: ranks)
            XCTAssertEqual(d.emission, arithmetic.format.emission)
            XCTAssertTrue(d.edges.isEmpty)
            XCTAssertEqual(d.flowEdges.map(\.name), [timestep, caption, image, final, modulation])
            XCTAssertEqual(d.flowEdges.map(\.rows), [1, 512, 992, 992, 1])
            for e in d.residents + d.groups.flatMap(\.weights) { XCTAssertEqual(e.recipe, .used, "\(arithmetic): \(e.name)") }
            XCTAssertTrue(d.perRow.allSatisfy { $0.factor == nil }, "\(arithmetic): a factor declared, not told")
            XCTAssertEqual(d.perRow.first { $0.name == "context_refiner.saved" }?.rows, 512)
            XCTAssertFalse(d.groups.first { $0.name == "context_refiner.0" }!.weights.contains { $0.name.hasPrefix("adaLN_modulation") })
            XCTAssertEqual(Dictionary(uniqueKeysWithValues: d.groups.map { ($0.name, $0.form) })["context_refiner.1"], "context_refiner")
            XCTAssertEqual(d.once, ["context_refiner.0", "context_refiner.1"])
            XCTAssertEqual(d.cycle, ["noise_refiner.0", "noise_refiner.1"] + (0..<30).map { "layers.\($0)" })
            XCTAssertEqual(d.forms.map(\.name), ["noise_refiner", "context_refiner"])
            XCTAssertEqual(d.passes.map { $0.forms ?? [] }, [["noise_refiner"], ["context_refiner"], ["noise_refiner"]])
            XCTAssertEqual(d.passes.map(\.rows), [0..<992, 992..<1056, 0..<1056])
            XCTAssertEqual(d.passes.map(\.shareable), [0..<992, nil, 0..<992])
            for (name, count) in [("x_embedder.weight_down", 64 * 16), ("layers.29.adaLN_modulation.0.weight_down", 256 * 32), ("noise_refiner.1.feed_forward.w2.weight_down", 10_240 * 32)] {
                XCTAssertEqual(d.tensors.first { $0.name == name }?.bytes, count * 2, name)
            }
            let layer = try GraphDiT.declaration(kind, drawn, about: "62×62", arithmetic, part: .alone("layers.0", taps: []))
            XCTAssertEqual(layer.flowEdges.map(\.name), [modulation])
            XCTAssertEqual(layer.forms.map(\.name), ["noise_refiner"])
            XCTAssertEqual(layer.groups.map(\.name), ["layers.0"])
            XCTAssertEqual(layer.passes.map(\.name), ["layers"])
            XCTAssertTrue(layer.residents.isEmpty && !layer.tapped)
        }
        // At 1024², 64 × 64 tokens: no padding row, the image's pad token unread, undeclared.
        let a = Arithmetic.file(codes: false, .gpu)
        let whole = try GraphDiT.declaration(kind, drawn, about: "62×62", a)
        let flat = try GraphDiT.declaration(kind, try kind.drawn(latentHeight: 128, latentWidth: 128, textRows: 37), about: "128×128", a)
        XCTAssertNil(flat.residents.first { $0.name == "x_pad_token" })
        XCTAssertNotNil(whole.residents.first { $0.name == "x_pad_token" })
        // The edges' weights, their products' biases and the caption's gain among them (named by the operation's kind).
        let edges = Set(ModelImport.tensors(of: .zImage).keys.filter { k in !["noise_refiner.", "context_refiner.", "layers.", "x_pad_token"].contains(where: k.hasPrefix) })
        XCTAssertEqual(Set(whole.residents.map(\.name)), edges.union(["x_pad_token"]))
        XCTAssertEqual(Set(flat.residents.map(\.name)), edges)
    }
}
