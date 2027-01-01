@testable import SiliCore
import XCTest
@testable import SiliconedKit
import Verification

/// **Qwen-Image-2.1's DiT drawn from its neutral graph** (`PublishedGraph`, `GraphBlock`), without a byte of weights.
final class QwenImage21GraphTests: XCTestCase {
    /// What the manifest says of the DiT (`GraphDiT.Kind`).
    let kind = GraphDiT.Kind(Family.qwenImage21.traits.manifest, pipeline: Family.qwenImage21.drawnPipeline)
    /// The program's places and edges the generic checks name in its manifest (`checks.dit`): its inputs and output, each
    /// pass's modulation (the prefix's, the target's), the edges that write the prefix's stream and the target's.
    let places = ["text", "pictures", "x", "y", "transformer_blocks#0.in0", "transformer_blocks#2.in0"]
    let edges = ["transformer_blocks#0.in0", "transformer_blocks#0.in1", "transformer_blocks#2.in1", "y"]

    func sizes(_ s: GraphDiT.Prefix) throws -> [String: Int] { try kind.sizes(latentHeight: s.height, latentWidth: s.width, textRows: s.rows) }

    /// Every tensor of the published DiT is named once, the SwiGLU's input fused (`FamilyTraits.ditTensors`, its graph's).
    func testTheTensorsOfThePublishedDiT() {
        let tensors = ModelImport.tensors(of: .qwenImage21)
        XCTAssertEqual(tensors.count, 9 + 32 * 8)
        XCTAssertEqual(tensors["transformer_blocks.31.img_mlp.gate_up.weight"], [24576, 4096])
        XCTAssertEqual(tensors["transformer_blocks.0.img_mlp.out.weight"], [4096, 12288])
        XCTAssertEqual(tensors["transformer_blocks.0.attn.norm_q.weight"], [128])
    }

    /// A LoRA adapts every product, and the fused SwiGLU input by either half under diffusers' names
    /// (`FamilyTraits.loraModules`, its graph's): the 8 outside the layers, each layer's 6 and its 2 halves.
    func testTheLoRAModulesCoverEveryProductAndTheSwiGLUHalves() {
        let modules = LoRAStack.modules(of: .qwenImage21)
        for (key, shape) in ModelImport.tensors(of: .qwenImage21) where shape.count == 2 {
            XCTAssertEqual(modules[String(key.dropLast(".weight".count))].map { [$0.out, $0.inn] }, shape, key)
        }
        XCTAssertEqual(modules.count, 8 + 32 * 6 + 32 * 2)
        XCTAssertEqual(modules["transformer_blocks.7.img_mlp.gate_layer"].map { [$0.out, $0.inn] }, [12288, 4096])
        XCTAssertEqual(modules["transformer_blocks.7.img_mlp.proj"]?.product, "transformer_blocks.7.img_mlp.gate_up")
        XCTAssertEqual(modules["transformer_blocks.7.img_mlp.proj"]?.row, 12288)
        XCTAssertEqual(modules["transformer_blocks.7.img_mlp.gate_layer"]?.row, 0)
    }

    /// **The prefix's layout**: each row's picture (−1 the text's), its positions, the frame the target starts at.
    func testThePrefixIsLaidOut() throws {
        let s = try GraphDiT.Prefix(slots: [false, false, true, true, false], references: [(height: 4, width: 2)], height: 4, width: 4)
        let l = s.layout(try XCTUnwrap(kind.dit.prefix))
        XCTAssertEqual(l["blocks"]?.ints, [-1, -1, 0, 0, 0, 0, 0, 0, 0, 0, -1])
        XCTAssertEqual(l["positions"]?.shape, [11, 3])
        XCTAssertEqual(Array(l["positions"]!.ints.prefix(6)), [0, 0, 0, 1, 1, 1])
        XCTAssertEqual(l["frame"]?.ints, [s.positions[s.rows].0])
    }

    /// **The block as the engine draws it at 1024²**: one program in two passes over the 32 layers, a group a layer with
    /// the prefix's form and the target's, its weights counted once; the prefix's pass the GPU's, each layer's keys and
    /// values kept for the target's, its attention over them beside its own.
    func testTheBlockIsDrawnInTwoPasses() throws {
        let s = GraphDiT.Prefix([.text(300)], height: 64, width: 64), sizes = try sizes(s)
        XCTAssertEqual(try kind.paliers(sizes)["prefix"], 512)
        let drawn = try kind.drawn(sizes)
        let layers = (0..<32).map { "transformer_blocks.\($0)" }
        XCTAssertEqual(drawn.once, layers)
        XCTAssertEqual(drawn.cycle, layers)
        XCTAssertEqual(drawn.passes.map(\.rows), [0..<300, 0..<4096])
        XCTAssertEqual(drawn.passes.map(\.limit), [512, 4096])
        XCTAssertNil(drawn.passes[0].shareable)
        XCTAssertEqual(drawn.passes[1].shareable, 0..<4096)
        XCTAssertEqual(drawn.saved, [])
        let n = try drawn.declaration("Qwen-Image 2.1", emission: nil, element: .bfloat16)
        XCTAssertEqual(n.groups.count, 32)
        XCTAssertEqual(n.groups[0].forms, ["transformer_blocks#0", "transformer_blocks#2"])
        XCTAssertEqual(n.groups[31].forms, ["transformer_blocks#1", "transformer_blocks#2"])
        XCTAssertEqual(n.groups[0].weights.count, Set(n.groups[0].weights.map(\.name)).count, "a weight twice in a group")
        let rows = Dictionary(n.perRow.map { ($0.name, $0) }) { a, _ in a }
        for r in 0..<2 { XCTAssertEqual(rows["transformer_blocks.5.result.\(r)"]?.rows, 512) }
        XCTAssertEqual(n.forms.first { $0.name == "transformer_blocks#2" }?.bind["in3"], .rows("result.0"))
        XCTAssertEqual(n.forms.first { $0.name == "transformer_blocks#2" }?.bind["in4"], .rows("result.1"))
        for e in edges { XCTAssertTrue(n.flowEdges.contains { $0.name == e }, e) }
        for t in places { XCTAssertTrue(n.tensors.contains { $0.name == t }, t) }
    }

    /// **An edit's prefix longer than the target** (two references of 1024²): the target's pass reads its own keys at its
    /// rows (`Pass.limit`), beside the prefix's at theirs — 8448 + 4096 keys, not the block's 8448 twice.
    func testAnEditsTargetReadsItsOwnKeysAtItsRows() throws {
        let s = GraphDiT.Prefix([.text(100), .image(height: 64, width: 64), .image(height: 64, width: 64), .text(50)],
                                height: 64, width: 64), sizes = try sizes(s)
        XCTAssertEqual(try kind.paliers(sizes)["prefix"], 8448)
        let drawn = try kind.drawn(sizes)
        XCTAssertEqual(drawn.rows, 8448)
        XCTAssertEqual(drawn.passes.map(\.limit), [8448, 4096])
        XCTAssertEqual(drawn.passes.map(\.keys), [8448, 4096])
        let n = try drawn.declaration("Qwen-Image 2.1", emission: nil, element: .bfloat16)
        let masks = drawn.passes.map { p in n.tensors.first { $0.name == p.name + ".mask" }?.values }
        XCTAssertEqual(masks, [8448, 8448 + 4096])
    }

    /// **Each table of the CPU a class reads, computed once** at an edit's sizes: the rotation of each pass and the
    /// prefix's mask, which every layer reads through views of it (two references of 1024², 8213 rows: computed for each
    /// view, the mask took minutes before the first call).
    func testEachTableOfTheCPUIsWrittenOnce() throws {
        let s = GraphDiT.Prefix([.text(100), .image(height: 64, width: 64), .image(height: 64, width: 64), .text(50)],
                                height: 64, width: 64)
        let places = try kind.drawn(try sizes(s)).edges.rows.map(\.place)
        XCTAssertEqual(places.count, Set(places).count, "\(places)")
        XCTAssertEqual(Set(places), ["transformer_blocks#0.in2", "transformer_blocks#0.in3", "transformer_blocks#2.in2"])
    }

    /// The RoPE table: the prefix's rows, then the target's, 64 complex columns each (the tables the manifest's DiT
    /// check names, `checks.dit.prefix.rope`).
    func testTheRotaryTableCoversTheJointSequence() throws {
        let s = GraphDiT.Prefix([.text(19)], height: 8, width: 6), sizes = try sizes(s), graph = try kind.graph
        let names = try XCTUnwrap(Family.qwenImage21.traits.manifest.checks?.dit?.prefix?.rope.tables)
        let tables = try graph.program(in: try graph.variant(sizes), at: sizes).tables(names, given: s.layout(try XCTUnwrap(kind.dit.prefix)))
        let cos = names.flatMap { tables[$0]?.floats ?? [] }, sin = names.flatMap { tables[$0]?.imaginaryFloats ?? [] }
        XCTAssertEqual(cos.count, (s.rows + 48) * 64)
        XCTAssertEqual(sin.count, (s.rows + 48) * 64)
        XCTAssertEqual(cos[0], 1)
        XCTAssertEqual(sin[0], 0)
    }
}
