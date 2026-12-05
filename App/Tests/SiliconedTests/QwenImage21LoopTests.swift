import Foundation
import SiliCore
import XCTest
@testable import Siliconed

/// Qwen-Image-2.1's DiT on the engine, without a map: what it reads, how its rows are laid out, what its stage declares.
final class QwenImage21LoopTests: XCTestCase {
    typealias F = QwenImage21Loop
    typealias Loop = QwenImage21Loop

    /// Every key the DiT reads is a tensor of the published DiT, and every tensor is read.
    func testEveryKeyReadIsAPublishedTensor() {
        let tensors = F.tensors()
        XCTAssertEqual(tensors.count, 9 + 32 * 8)
        XCTAssertEqual(tensors["transformer_blocks.31.img_mlp.gate_up.weight"], [24576, 4096])
        XCTAssertEqual(tensors["transformer_blocks.0.img_mlp.out.weight"], [4096, 12288])
        let keys = (0..<32).flatMap { F.layer($0) } + F.others()
        for (name, key, _) in keys { XCTAssertNotNil(tensors[key], "\(name): \(key)") }
        XCTAssertEqual(Set(keys.map(\.key)), Set(tensors.keys))
    }

    /// A LoRA adapts every product, and the fused SwiGLU input by either half under diffusers' names.
    func testTheLoRAModulesCoverEveryProductAndTheSwiGLUHalves() {
        let modules = F.loraModules()
        for (_, shape, name) in F.layerModules() {
            XCTAssertEqual(modules[name].map { [$0.out, $0.inn] }, shape, name)
        }
        XCTAssertEqual(modules["transformer_blocks.7.img_mlp.gate_layer"].map { [$0.out, $0.inn] }, [12288, 4096])
        XCTAssertEqual(modules["transformer_blocks.7.img_mlp.proj"].map { [$0.out, $0.inn] }, [12288, 4096])
        XCTAssertEqual(modules["transformer_blocks.7.img_mlp.proj"]?.product, "transformer_blocks.7.img_mlp.gate_up")
        XCTAssertEqual(modules["transformer_blocks.7.img_mlp.proj"]?.row, 12288)
        XCTAssertEqual(modules["transformer_blocks.7.img_mlp.gate_layer"]?.row, 0)
        XCTAssertEqual(modules["img_in"].map { [$0.out, $0.inn] }, [4096, 64])
    }

    /// The prefix within a palier of 256 keys, the target within a multiple of 64.
    func testTheRowsOfEachPass() {
        let g = Loop.Geometry(QwenImage21DiT.Sequence(text: 19, height: 48, width: 40))
        XCTAssertEqual([g.prefix, g.prefixKeys, g.target, g.targetKeys, g.keys, g.rows], [19, 256, 1920, 1920, 2176, 1920])
    }

    /// **The declaration is whole**, in each arithmetic: one form of Flow steps over the 32 groups both passes use, the
    /// edges in Flow, every weight by its use (the steps and edges tell the engine), the GPU's format the arithmetic's; the
    /// layer's prefix keys a pair of the steps' values per group at the prefix's rows, the target's at its own, the masks
    /// values too (none declared with a factor); each pass bound to its keys, tables and mask, the prefix's gains tensors
    /// of their own as the target's; the low-rank factors in the layers' element, outside the layers and in them.
    func testTheDeclarationOfEachArithmetic() {
        let g = Loop.Geometry(QwenImage21DiT.Sequence(text: 19, height: 32, width: 32))
        for arithmetic in [Arithmetic.file(codes: false, .gpu), .file(codes: true, .inFlight), .shared(.codes, .gpu), .shared(.half, .told(512))] {
            let d = Loop.declaration(g, arithmetic, layers: 32, ranks: ["gate_up": LowRank.Layout(rank: 16)])
            XCTAssertEqual(d.emission, arithmetic.format.emission)
            XCTAssertEqual(d.forms.map(\.name), ["layer"])
            XCTAssertEqual(d.forms[0].steps.map(\.name), ["pre", "heads", "attention", "out", "ffn"])
            XCTAssertEqual(d.forms[0].steps.filter { $0.unit == .either }.map(\.name), ["pre", "out", "ffn"])
            XCTAssertEqual(d.groups.map(\.form), Array(repeating: "layer", count: 32))
            for e in d.groups.flatMap(\.weights) + d.residents { XCTAssertEqual(e.recipe, .used, "\(arithmetic): \(e.name)") }
            XCTAssertEqual(d.once, d.cycle)
            XCTAssertEqual(d.rows, g.rows)
            XCTAssertEqual(d.passes.map(\.name), ["prefix", "target"])
            XCTAssertEqual(d.passes.map(\.limit), [g.prefixKeys, g.targetKeys])
            XCTAssertEqual(d.passes[1].shareable, 0..<g.target)
            XCTAssertEqual(d.passes[0].bind["k"], .rows("kp"))
            XCTAssertEqual(d.passes[1].bind["k"], .rows("kt"))
            XCTAssertEqual(d.passes[1].bind["mask"], .rows("mask-target"))
            XCTAssertEqual(d.passes[0].bind["scale1"], .tensor("scale1_0"))
            XCTAssertNil(d.passes[1].bind["scale1"])
            let rows = Dictionary(uniqueKeysWithValues: d.perRow.map { ($0.name, $0) })
            XCTAssertNil(rows["kp"])
            XCTAssertEqual(rows["layer.31.kp"]?.rows, g.prefixKeys)
            XCTAssertEqual(rows["layer.31.kp"]?.values, true)
            XCTAssertEqual(rows["kt"]?.rows, g.targetKeys)
            XCTAssertEqual(rows["mask-target"]?.width, g.keys)
            XCTAssertEqual(rows["mask-target"]?.values, true)
            XCTAssertTrue(d.perRow.allSatisfy { $0.factor == nil }, "\(arithmetic): a factor declared, not told")
            XCTAssertTrue(d.tensors.contains { $0.name == "scale1" && $0.values == 4096 })
            XCTAssertTrue(d.tensors.contains { $0.name == "gate2_0" && $0.values == 4096 })
            XCTAssertTrue(d.edges.isEmpty)
            XCTAssertEqual(d.flowEdges.map(\.name), ["timestep", "embed-prefix", "embed-target", "final"])
            XCTAssertEqual(d.flowEdges.map(\.rows), [1, g.prefixKeys, g.targetKeys, g.targetKeys])
            XCTAssertEqual(d.tensors.first { $0.name == "layer.5.gate_up_down" }?.bytes, 4096 * 16 * 2)
        }
    }

    /// Under a LoRA adapting every product, each product's factors are a pair of tensors in the layers' element: outside
    /// the layers by their names, a layer's under its group; a fine-tune deeper than the published model's every layer too.
    func testEveryProductHasItsFactors() {
        let g = Loop.Geometry(QwenImage21DiT.Sequence(text: 19, height: 32, width: 32))
        let every = Dictionary(uniqueKeysWithValues: (F.outerLoRA() + F.layerLoRA(0)).map { ($0.name, LowRank.Layout(rank: 32)) })
        for ranks in [F.Ranks(), every] {
            for arithmetic in [Arithmetic.file(codes: false, .gpu), .shared(.codes, .gpu)] { for layers in [32, 40] {
                let d = Loop.declaration(g, arithmetic, layers: layers, ranks: ranks, tapped: true)
                XCTAssertEqual(d.cycle, (0..<layers).map { "layer.\($0)" })
                let factors = d.tensors.filter { $0.name.hasSuffix("_down") || $0.name.hasSuffix("_up") }
                XCTAssertEqual(factors.count, ranks.isEmpty ? 0 : 2 * (F.outerLoRA().count + layers * F.layerLoRA(0).count), "\(arithmetic)")
                if !ranks.isEmpty { XCTAssertEqual(d.tensors.first { $0.name == "img_in_down" }?.bytes, 64 * 32 * 2, "\(arithmetic)") }
            } }
        }
    }
}
