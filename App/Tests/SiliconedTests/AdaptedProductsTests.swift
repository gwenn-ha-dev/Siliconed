import SiliCore
import XCTest
@testable import SiliconedKit
@testable import Verification

/// **The products a LoRA adapts, from the graph** (`GraphBlock.adapted`, `GraphTraced.products`): every module a family's
/// LoRA may adapt (`LoRAStack.modules`, its graphs' own: `FamilyTraits.loraModules`) lands on a product its DiT drawn from
/// its graph, or the program traced beside it in the same file (a text fusion, a text refiner), adapts, of its widths — a
/// part of a fused product within its rows —, and every product they adapt is a module of its published name. Checked
/// equal to each family's lists by hand before they were removed: the same, or more where the lists left out
/// products the DiT drawn from its graph adapts (Anima's edges, MOSS-Image's, H3-Image's modulations and head).
final class AdaptedProductsTests: XCTestCase {
    private func lands(_ b: GraphBlock, _ family: Family, beside: [GraphTraced] = []) throws {
        var products: [String: (inn: Int, out: Int)] = [:]
        for g in try b.adapted() { for p in g.products { products[p.key] = (p.inn, p.out) } }
        for t in beside { for g in try t.products() { for p in g.products { products[p.key] = (p.inn, p.out) } } }
        let modules = LoRAStack.modules(of: family)
        for (key, m) in modules {
            guard let p = products[m.product ?? key] else { XCTFail("\(family): \(key) lands on no product of the graph"); continue }
            XCTAssertEqual(p.inn, m.inn, "\(family): \(key)")
            if m.product == nil { XCTAssertEqual(p.out, m.out, "\(family): \(key)") } else { XCTAssertLessThanOrEqual(m.row + m.out, p.out, "\(family): \(key)") }
        }
        for (key, p) in products {
            XCTAssertEqual(modules[key].map { [$0.inn, $0.out] }, [p.inn, p.out], "\(family): \(key), adapted, is no module")
            XCTAssertNil(modules[key]?.product, "\(family): \(key)")
        }
    }

    func testAnima() throws {
        try lands(try Family.anima.ditKind.drawn(["height": 64, "width": 64]), .anima)
    }

    func testKrea2() throws {
        try lands(try Family.krea2.ditKind.drawn(["height": 64, "width": 64, "caption": 48]), .krea2, beside: [try GraphTraced(try PublishedGraph.named("krea2.fusion"), sizes: ["caption": 48])])
    }

    func testMossImage() throws {
        try lands(try Family.mossImage.ditKind.drawn(["height": 64, "width": 64, "caption": 48]), .mossImage)
    }

    func testQwenImage21() throws {
        try lands(try Family.qwenImage21.ditKind.drawn(["height": 64, "width": 64, "prefix": 48]), .qwenImage21)
    }

    func testZImage() throws {
        try lands(try Family.zImage.ditKind.drawn(["height": 64, "width": 64, "caption": 48]), .zImage)
    }

    func testH3Image() throws {
        let tags = HostTensor(element: "bool", shape: [48], real: [Double](repeating: 1, count: 48))
        try lands(try Family.h3Image.ditKind.drawn(["height": 32, "width": 32, "references": 0, "caption": 48], values: ["tags": tags]), .h3Image,
                  beside: [try GraphTraced(try PublishedGraph.named("h3_image.refiner"), sizes: ["caption": 48], files: [])])
    }

    // MARK: - What an int8 file keeps in codes

    /// **A program traced beside the DiT adapts every product its graph reads, in the int8 file as in the bf16 one**:
    /// `FamilyTraits.loraModules` counts each product of the beside graphs (`NeutralGraph.lowRankModules`), the file unseen,
    /// and `GraphTraced.products` skips a product the file keeps in int8 codes; an int8 file with one of them in codes would
    /// have a LoRA recognized and not applied. The published int8 files keep them in bf16 (read in their headers: Krea 2's
    /// `krea2_turbo_int8_convrot`, which `Krea2GraphTests.file` reproduces; H3-Image's `minimax_h3_image_pruned_int8_convrot`,
    /// its refiner's tensors below); a file that changed this fails here once its header is put in the fixture.
    private func keys(_ t: GraphTraced) throws -> Set<String> { Set(try t.products().flatMap { $0.products.map(\.key) }) }

    func testKrea2sFusionIsAdaptedInTheInt8File() throws {
        let graph = try PublishedGraph.named("krea2.fusion"), sizes = ["caption": 48]
        let file = try Krea2GraphTests.file(codes: true)
        XCTAssertEqual(file.tensors["blocks.0.attn.wq.weight"]?.dtype, "I8", "the fixture is the int8 file")
        let drawn = try keys(try GraphTraced(graph, sizes: sizes)), onFile = try keys(try GraphTraced(graph, sizes: sizes, files: [file]))
        XCTAssertFalse(drawn.isEmpty)
        XCTAssertEqual(onFile, drawn)
        XCTAssertEqual(Set(try graph.lowRankModules().filter { $0.value.product == nil }.keys), drawn)
    }

    func testH3ImagesRefinerIsAdaptedInTheInt8File() throws {
        var header: [String: Any] = [:], at = 0
        func add(_ key: String, _ shape: [Int]) {
            let n = shape.reduce(1, *) * 2
            header[key] = ["dtype": "BF16", "shape": shape, "data_offsets": [at, at + n]]
            at += n
        }
        for b in 0..<2 {
            let p = "token_refiner.blocks.\(b)."
            add(p + "attn.k_norm.weight", [128]); add(p + "attn.q_norm.weight", [128])
            add(p + "attn.out_proj.weight", [5376, 7168]); add(p + "attn.qkv_proj.weight", [21504, 5376])
            add(p + "mlp.fc1.weight", [28672, 5376]); add(p + "mlp.fc2.weight", [5376, 14336])
            add(p + "norm1.weight", [5376]); add(p + "norm2.weight", [5376])
        }
        add("token_refiner.final_norm.weight", [5376])
        let json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        let folder = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../.build/tests").standardizedFileURL
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let url = folder.appendingPathComponent("h3-image-refiner-header.safetensors")
        try (withUnsafeBytes(of: UInt64(json.count).littleEndian, { Data($0) }) + json).write(to: url)
        let h = try FileHandle(forWritingTo: url)
        try h.truncate(atOffset: UInt64(8 + json.count + at))
        try h.close()
        let file = try SafeTensors(url.path)
        let graph = try PublishedGraph.named("h3_image.refiner"), sizes = ["caption": 48]
        let drawn = try keys(try GraphTraced(graph, sizes: sizes)), onFile = try keys(try GraphTraced(graph, sizes: sizes, files: [file]))
        XCTAssertFalse(drawn.isEmpty)
        XCTAssertEqual(onFile, drawn)
        XCTAssertEqual(Set(try graph.lowRankModules().filter { $0.value.product == nil }.keys), drawn)
    }
}
