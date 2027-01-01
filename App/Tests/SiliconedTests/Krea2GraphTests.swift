import SiliCore
import os
import XCTest
@testable import SiliconedKit

/// **Krea 2's DiT drawn from its neutral graph** (`PublishedGraph`, `GraphBlock`), without a byte of weights: the block's
/// operations of sense, and the order of its rows.
final class Krea2GraphTests: XCTestCase {
    static let block = "transformer_blocks"
    /// 1024² (64 × 64 image rows), a caption of 77 tokens at its palier of 512.
    static let sizes = ["height": 128, "width": 128, "caption": 77]

    /// **The engine reads Krea 2's block** as the hand wrote it: the modulation's six rows of the shared table plus the
    /// block's own; the norms `1 + w` in f32, one rounding, the head norms over 48 and 12 heads; the rotation by pairs on
    /// the CPU's tables in f32; the attention with each key head the next four queries' (no key repeated); the sigmoid gate
    /// on its output; the SwiGLU; the weights under the file's prefix of a block, `blocks.{i}.`.
    func testTheEngineReadsTheBlock() throws {
        let graph = try PublishedGraph.named("krea2.dit")
        let s = try graph.senses(of: Self.block, in: graph.variant(Self.sizes))
        let kinds = s.senses.map { "\($0.kind)" }
        XCTAssertEqual(kinds.filter { $0.hasPrefix("rmsNorm") }.map { $0.replacingOccurrences(of: #"γ 1 \+ [^,\]]+"#, with: "γ 1 + w", options: .regularExpression) },
                       ["rmsNorm[eps 1e-05, γ 1 + w, f32]", "rmsNorm[eps 1e-05, γ 1 + w, 48 heads, f32]", "rmsNorm[eps 1e-05, γ 1 + w, 12 heads, f32]",
                        "rmsNorm[eps 1e-05, γ 1 + w, f32]"])
        XCTAssertEqual(kinds.filter { $0.hasPrefix("rope") }, ["rope[pairs, tables, f32]", "rope[pairs, tables, f32]"])
        let attention = try XCTUnwrap(s.senses.first { $0.kind == .attention(scale: nil) })
        XCTAssertEqual(attention.args.map { s.types[$0]?.shape[2] }, [.fixed(48), .fixed(12), .fixed(12)])
        XCTAssertEqual(kinds.filter { $0 == "sigmoid" }.count, 1)
        XCTAssertEqual(kinds.filter { $0 == "swiGLU" }.count, 1)
        XCTAssertEqual(s.senses.filter { $0.kind == .modulate }.map(\.args.count), [3, 3])
        XCTAssertEqual(s.prefix, "blocks.{i}.")
    }

    /// **The rows ordered by the engine** (`NeutralGraph.ordered`): the image's first, the caption's at its palier after; the
    /// ANE's share the image's rows; the caption given once, its 28 blocks each run at every evaluation over one pass.
    func testTheRowsImageFirst() throws {
        let graph = try PublishedGraph.named("krea2.dit")
        let drawn = try GraphBlock(graph, sizes: Self.sizes, paliers: ["caption": 512], once: try PublishedPipeline.shipped("krea/Krea-2-Turbo").once(graph))
        XCTAssertEqual(drawn.passes.map(\.rows), [0..<4096 + 77])
        XCTAssertEqual(drawn.passes.map(\.shareable), [0..<4096])
        XCTAssertEqual([drawn.once.count, drawn.cycle.count], [0, 28])
    }

    /// **The attention reads the caption's keys at its rows**, rounded to 64 as its calls are, not at its palier: the
    /// mask's width, the calls' reach unmoved; in a guided step both sides at the longer's.
    func testTheCaptionsKeysAtItsRows() throws {
        let graph = try PublishedGraph.named("krea2.dit"), once = try PublishedPipeline.shipped("krea/Krea-2-Turbo").once(graph)
        for (caption, keys) in [(16, 4160), (64, 4160), (77, 4224), (512, 4608)] {
            let drawn = try GraphBlock(graph, sizes: ["height": 128, "width": 128, "caption": caption], paliers: ["caption": 512], once: once)
            XCTAssertEqual([drawn.passes[0].limit, drawn.passes[0].keys], [4608, keys], "\(caption)")
            let d = try drawn.declaration("Krea 2", emission: nil, element: .bfloat16)
            XCTAssertEqual(d.tensors.first { $0.name == drawn.passes[0].name + ".mask" }?.values, keys, "\(caption)")
            XCTAssertEqual(d.forms.map(d.reach), [keys], "\(caption)")
        }
    }

    /// **The block drawn with a file** at 1024², the bf16 one and the int8 one, in the five arithmetics, as its render draws
    /// it: one form (the int8 file's 28 blocks all on codes); every weight by its use; a LoRA's factors on every block's
    /// products and the edges', in the arithmetic's element; the edges the time's, the image's, the final and the
    /// modulation; its functions drawn, whole and listening to block 0's branches.
    func testTheDeclarationDrawn() throws {
        for codes in [false, true] {
            let file = try Self.file(codes: codes)
            let drawn = try Family.krea2.ditKind.drawn(latentHeight: 128, latentWidth: 128, textRows: 77, file: file)
            XCTAssertEqual(drawn.rows, 4096 + 512)
            XCTAssertEqual(drawn.calls.count, 28)
            XCTAssertEqual(Set(drawn.calls.map(\.form)).count, 1)
            let adapted = try drawn.adapted()
            XCTAssertEqual(adapted.last?.prefix, "")
            XCTAssertEqual(adapted.last?.products.map(\.key), ["tmlp.0", "tmlp.2", "tproj.1", "first", "last.linear"])
            XCTAssertEqual(adapted.first { $0.prefix == drawn.calls[27].name + "." }?.products.count, 8)
            let all: [Arithmetic] = codes ? [.file(codes: true, .gpu), .shared(.codes, .gpu)] : [.file(codes: false, .gpu), .shared(.half, .gpu), .shared(.half, .told(512))]
            for arithmetic in all {
                let ranks = ["attn.wq.weight": LowRank.Layout(rank: 32), "mlp.down.weight": LowRank.Layout(rank: 32), "first.weight": LowRank.Layout(rank: 32)]
                let d = try GraphDiT.Plan(Family.krea2.ditKind, file: file, drawn: drawn, about: "", ranks: ranks).declaration(arithmetic)
                let bytes = Dictionary(uniqueKeysWithValues: d.tensors.map { ($0.name, $0.bytes) }), element = arithmetic.element == .float32 ? 4 : 2
                XCTAssertEqual(bytes["transformer_blocks.27.attn.wq.weight_down"], 6144 * 32 * element, "\(arithmetic)")
                XCTAssertEqual(bytes["first.weight_down"], 64 * 32 * element, "\(arithmetic)")
                XCTAssertNil(bytes["transformer_blocks.27.attn.wk.weight_down"])
                XCTAssertEqual(Set(d.flowEdges.map(\.name)), ["transformer_blocks.in0", "transformer_blocks.in1", "y",
                                                               "transformer_blocks.modulation"], "\(arithmetic)")
                for e in d.residents + d.groups.flatMap({ $0.weights + $0.held }) { XCTAssertEqual(e.recipe, .used, "\(arithmetic): \(e.name)") }
                XCTAssertFalse(try Block.functions(d, files: [file], share: arithmetic.share).isEmpty, "\(arithmetic)")
                let listening = try GraphDiT.Plan(Family.krea2.ditKind, file: file, drawn: drawn, about: "", ranks: [:], part: .tapped("transformer_blocks.0", taps: ["v85", "v99"])).declaration(arithmetic)
                XCTAssertTrue(listening.tapped)
                XCTAssertFalse(try Block.functions(listening, files: [file], share: arithmetic.share).isEmpty, "\(arithmetic), listening")
            }
        }
    }

    static let files = OSAllocatedUnfairLock(initialState: [Bool: SafeTensors]())

    /// **A file of the published model's header**, its data a hole of its size: in bf16, its norms, tables
    /// and edges in f32; or in int8 (`krea2_turbo_int8_convrot`), codes on every product of the 28
    /// blocks and their f32 scales `[out, 1]`, the edges and tables in bf16, the norms in f32.
    static func file(codes: Bool) throws -> SafeTensors {
        try files.withLock { files in
            if let f = files[codes] { return f }
            var header: [String: Any] = [:], at = 0
            func add(_ key: String, _ dtype: String, _ shape: [Int], _ bytes: Int) {
                let n = shape.reduce(1, *) * bytes
                header[key] = ["dtype": dtype, "shape": shape, "data_offsets": [at, at + n]]
                at += n
            }
            for (k, module) in ModelImport.tensors(of: .krea2).sorted(by: { $0.key < $1.key }) {
                // A block's table `mod.lin` flat in the file, `[6, d]` in the module.
                let shape = k.hasSuffix(".mod.lin") ? [module.reduce(1, *)] : module
                let block = k.hasPrefix("blocks."), product = block && shape.count == 2 && k.hasSuffix(".weight")
                if codes && product {
                    add(k, "I8", shape, 1)
                    add(String(k.dropLast(".weight".count)) + ".weight_scale", "F32", [shape[0], 1], 4)
                } else if k.hasSuffix(".scale") || (!codes && !product && !k.hasPrefix("txtfusion.")) {
                    add(k, "F32", shape, 4)
                } else {
                    add(k, "BF16", shape, 2)
                }
            }
            let json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
            let folder = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../.build/tests").standardizedFileURL
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let url = folder.appendingPathComponent("krea2-\(codes ? "int8" : "bf16")-header.safetensors")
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
