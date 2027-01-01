import SiliCore
import os
import XCTest
@testable import SiliconedKit
@testable import Verification

/// **Anima's DiT drawn from its neutral graph** (`PublishedGraph`, `GraphBlock`), without a byte of weights: the block's
/// operations of sense, and the declaration and functions the engine draws.
final class AnimaGraphTests: XCTestCase {
    static let block = "transformer.transformer_blocks"
    /// The edges, by the place each writes first: the time's (temb), the image's, the final one (the velocity).
    enum Edge { static let time = "transformer.transformer_blocks.in1", image = "transformer.transformer_blocks.in2", final = "y" }

    /// **The engine reads Anima's block**: the LayerNorm modulated with its shift, three times; the head norms through the
    /// layout of heads first; the rotation by halves on the CPU's tables; two attentions, the second's keys and values the
    /// caption's; the GELU; the weights under the file's prefix of a block, `blocks.{i}.`.
    func testTheEngineReadsTheBlock() throws {
        let graph = try PublishedGraph.named("anima.dit")
        let s = try graph.senses(of: Self.block, in: graph.variant(["height": 128, "width": 128]))
        let kinds = s.senses.map { "\($0.kind)" }
        XCTAssertEqual(kinds.filter { $0.hasPrefix("rope") }.count, 2)
        XCTAssertTrue(kinds.filter { $0.hasPrefix("rope") }.allSatisfy { $0.contains("halves") })
        XCTAssertEqual(kinds.filter { $0.hasPrefix("attention") }.count, 2)
        XCTAssertEqual(kinds.filter { $0.hasPrefix("layerNorm") }.count, 3)
        XCTAssertEqual(s.senses.filter { $0.kind == .modulate }.map(\.args.count), [3, 3, 3])
        XCTAssertEqual(kinds.filter { $0 == "gelu" }.count, 1)
        XCTAssertEqual(s.prefix, "blocks.{i}.")
    }

    /// **The declaration drawn** at 832 × 1216 (52 × 76 tokens, 3 952 rows padded to 4 096 keys), from the bf16 file and the int8 one:
    /// its steps cut as the hand cut them (the products and updates either unit, the heads and the attentions the GPU's);
    /// a form a laying of the file's weights (the int8 file's blocks 0 and 27 in bf16, 1 to 3 all but the MLP on codes, the
    /// others all: three); the caption's keys' products held by each group; every weight by its use; the edges, the
    /// modulation's and the once of each form; the functions drawn.
    func testTheDeclarationDrawn() throws {
        for codes in [false, true] {
            let file = try Self.file(codes: codes)
            let drawn = try Family.anima.ditKind.drawn(latentHeight: 104, latentWidth: 152, textRows: 512, file: file)
            XCTAssertEqual(drawn.rows, 4096)
            XCTAssertEqual(drawn.calls.count, 28)
            let all: [Arithmetic] = codes ? [.file(codes: true, .gpu), .shared(.codes, .gpu)] : [.file(codes: false, .gpu), .shared(.half, .gpu), .shared(.half, .told(512))]
            for arithmetic in all {
                let ranks = Dictionary(uniqueKeysWithValues: Self.blockProducts.map { ($0, LowRank.Layout(rank: 16)) })
                let d = try GraphDiT.Plan(Family.anima.ditKind, file: file, drawn: drawn, about: "", ranks: ranks).declaration(arithmetic)
                // Every product a LoRA adapts has its factors in every group, as `open` writes them.
                for p in Self.blockProducts {
                    XCTAssertNotNil(d.tensors.first { $0.name == "transformer.transformer_blocks.13.\(p)_down" }, "\(arithmetic): \(p)")
                }
                let forms = Set(d.groups.map(\.form))
                XCTAssertEqual(forms.count, codes ? 3 : 1, "\(arithmetic)")
                XCTAssertEqual(d.forms[0].steps.map(\.name), ["0.before", "0.toward", "0.across", "0.after", "1.toward", "1.across", "1.after", "2"])
                XCTAssertEqual(Set(d.flowEdges.map(\.name)), Set([Self.Edge.time, Self.Edge.image, Self.Edge.final]
                                                                  + forms.flatMap { ["\($0).modulation", "\($0).once"] }), "\(arithmetic)")
                for gr in d.groups { XCTAssertEqual(gr.held.count, 3, gr.name) }
                for e in d.residents + d.groups.flatMap({ $0.weights + $0.held }) { XCTAssertEqual(e.recipe, .used, "\(arithmetic): \(e.name)") }
                XCTAssertFalse(try Block.functions(d, files: [file], share: arithmetic.share).isEmpty)
            }
        }
    }

    /// A block's products a LoRA adapts, by the functions' names for them (the file's key less the block's).
    static let blockProducts = LoRAStack.modules(of: .anima).filter { $0.key.hasPrefix("blocks.0.") && $0.value.product == nil }
        .map { String($0.key.dropFirst("blocks.0.".count)) + ".weight" }

    static let files = OSAllocatedUnfairLock(initialState: [Bool: SafeTensors]())

    /// **A file of the published model's header** (bf16; or int8 codes on the products of the
    /// inner blocks and their f32 scales `[out, 1]`), its data a hole of its size, its names as the app reads them
    /// (`GraphDiT.Kind.file`: under the file's prefix).
    static func file(codes: Bool) throws -> SafeTensors {
        try files.withLock { files in
            if let f = files[codes] { return f }
            var header: [String: Any] = [:], at = 0
            func add(_ key: String, _ dtype: String, _ shape: [Int], _ bytes: Int) {
                let n = shape.reduce(1, *) * bytes
                header[key] = ["dtype": dtype, "shape": shape, "data_offsets": [at, at + n]]
                at += n
            }
            for (k, shape) in ModelImport.tensors(of: .anima).sorted(by: { $0.key < $1.key }) {
                let parts = k.split(separator: "."), i = parts.first == "blocks" ? Int(parts[1])! : -1
                let product = shape.count == 2 && i >= 0 && !k.contains("adaln") && !k.contains("norm")
                if codes && product && i > 0 && i < 27 && (i > 3 || !k.contains("mlp")) {
                    add(k, "I8", shape, 1)
                    add(String(k.dropLast(".weight".count)) + ".weight_scale", "F32", [shape[0], 1], 4)
                } else {
                    add(k, "BF16", shape, 2)
                }
            }
            let json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
            let folder = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../.build/tests").standardizedFileURL
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let url = folder.appendingPathComponent("anima-\(codes ? "int8" : "bf16")-header.safetensors")
            try (withUnsafeBytes(of: UInt64(json.count).littleEndian, { Data($0) }) + json).write(to: url)
            let h = try FileHandle(forWritingTo: url)
            try h.truncate(atOffset: UInt64(8 + json.count + at))
            try h.close()
            let f = try SafeTensors(url.path)
            files[codes] = f
            return f
        }
    }
}

/// **Each name of the graph a check of the manifest reads is a place of the DiT drawn** (`GraphStages.Boundaries`):
/// without a byte of weights, the boundaries of `check anima dit` found where the check reads them.
final class GraphChecksTests: XCTestCase {
    func testAnimasBoundariesAreTheDiTsPlaces() throws {
        let check = try XCTUnwrap(Family.anima.traits.manifest.checks?.dit)
        let file = try AnimaGraphTests.file(codes: false)
        let drawn = try Family.anima.ditKind.drawn(latentHeight: 128, latentWidth: 128, textRows: 512, file: file)
        let d = try GraphDiT.Plan(Family.anima.ditKind, file: file, drawn: drawn, about: "").declaration(.file(codes: false, .gpu))
        let places = try check.boundaries.map { try GraphStages.Boundaries.place($0[1], d, cycle: drawn.cycle) }
        XCTAssertEqual(places, [.values("transformer.transformer_blocks.in1"), .values("transformer.transformer_blocks.in0"),
                                .rows("transformer.transformer_blocks.in2"), .stream, .stream, .stream, .stream])
        XCTAssertEqual(Set(check.stacks.keys), ["float", "int8"])
    }
}
