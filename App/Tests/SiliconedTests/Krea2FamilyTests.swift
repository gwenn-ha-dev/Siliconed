import SiliCore
import XCTest
@testable import SiliconedKit

/// **Krea 2 without a byte of weights**: its text fusion written from its graph, with and without a LoRA's low rank; what
/// a file is recognized against and what a LoRA adapts, from the config.
final class Krea2FamilyTests: XCTestCase {
    let d = 6144

    /// **The fusion written as its graph is traced** (`GraphTraced`), at a caption of 77 rows and of 1 (the graph's other
    /// variant): every function written, with and without a LoRA on every product; its outputs `fused` `[1, T, 2560]` and
    /// `y` `[1, T, 6144]`; every weight read in the graph's type, under the file's names, a call's its group in the calls' order.
    func testTheFusionIsWrittenFromItsGraph() throws {
        for t in [77, 1] {
            let traced = try GraphTraced(try PublishedGraph.named("krea2.fusion"), sizes: ["caption": t])
            XCTAssertEqual(traced.outputs.map(\.name).sorted(), ["fused", "y"])
            let products = try traced.products()
            XCTAssertEqual(Set(products.map(\.prefix)), ["text_fusion.layerwise_blocks.0.", "text_fusion.layerwise_blocks.1.", "",
                                                         "text_fusion.refiner_blocks.0.", "text_fusion.refiner_blocks.1."])
            let names = Set(products.flatMap { $0.products.map(\.name) })
            XCTAssertTrue(names.isSuperset(of: ["attn.to_q.weight", "ff.down.weight", "text_fusion.projector.weight", "txt_in.linear_2.weight"]), "\(names.sorted())")
            XCTAssertTrue(products.flatMap(\.products).contains { $0.key == "txtfusion.layerwise_blocks.1.attn.wq" && $0.inn == 2560 && $0.out == 2560 })
            for ranks in [[:], Dictionary(uniqueKeysWithValues: names.map { ($0, LowRank.Layout(rank: 32)) })] as [[String: LowRank.Layout]] {
                let d = try traced.declaration("fusion", ranks: ranks)
                XCTAssertEqual(d.functions.count, 4)
                for (_, f) in d.functions { XCTAssertFalse(try f.build().outputs.isEmpty) }
                XCTAssertTrue(d.residents.contains { $0.key == "txtmlp.0.scale" && $0.recipe == .float })
                XCTAssertTrue(d.groups["text_fusion.refiner_blocks.0"]!.contains { $0.key == "txtfusion.refiner_blocks.0.mlp.down.weight" && $0.recipe == .bfloat16 })
                XCTAssertEqual(d.once, ["text_fusion.layerwise_blocks.0", "text_fusion.layerwise_blocks.1", "text_fusion.refiner_blocks.0", "text_fusion.refiner_blocks.1"])
                let bytes = Dictionary(uniqueKeysWithValues: d.tensors.map { ($0.name, $0.bytes) })
                XCTAssertEqual(bytes["text_fusion.layerwise_blocks.0.attn.to_q.weight_down"], ranks.isEmpty ? nil : 2560 * 32 * 2)
                XCTAssertEqual(bytes["text_fusion.projector.weight_up"], ranks.isEmpty ? nil : 32 * 1 * 2)
            }
        }
    }

    /// The published names: every product is adapted — the blocks' and the fusion's blocks', the projector, `txtmlp`, the
    /// timestep's, the embedding's and the final layer's (issue 25: trainers adapting every linear layer, refused by 0.34);
    /// a norm and a block past the 28th are not. **Under diffusers' names as well** (issue 17: lvladikov's 4-step LoRA,
    /// refused by 0.30), each landing on the published product, its shape the same.
    func testWhatALoRAAdapts() {
        let modules = LoRAStack.modules(of: .krea2)
        for name in ["blocks.0.attn.wq", "blocks.27.attn.gate", "blocks.0.mlp.up", "txtfusion.refiner_blocks.0.attn.wo", "txtfusion.layerwise_blocks.1.mlp.down",
                     "tmlp.0", "tmlp.2", "tproj.1", "last.linear", "first", "txtfusion.projector", "txtmlp.1", "txtmlp.3"] {
            XCTAssertNotNil(modules[name], name)
            XCTAssertNil(modules[name]?.product, name)
        }
        for name in ["blocks.28.attn.wq", "blocks.0.prenorm", "txtmlp.0", "txt_in.norm"] {
            XCTAssertNil(modules[name], name)
        }
        let diffusers = ["transformer_blocks.3.attn.to_q": "blocks.3.attn.wq", "transformer_blocks.27.attn.to_out.0": "blocks.27.attn.wo",
                         "transformer_blocks.0.attn.to_gate": "blocks.0.attn.gate", "transformer_blocks.5.ff.gate": "blocks.5.mlp.gate",
                         "text_fusion.refiner_blocks.1.ff.down": "txtfusion.refiner_blocks.1.mlp.down",
                         "text_fusion.layerwise_blocks.0.attn.to_k": "txtfusion.layerwise_blocks.0.attn.wk",
                         "time_embed.linear_1": "tmlp.0", "time_embed.linear_2": "tmlp.2", "time_mod_proj": "tproj.1", "final_layer.linear": "last.linear",
                         "img_in": "first", "text_fusion.projector": "txtfusion.projector", "txt_in.linear_1": "txtmlp.1", "txt_in.linear_2": "txtmlp.3"]
        for (alias, product) in diffusers {
            XCTAssertEqual(modules[alias]?.product, product, alias)
            XCTAssertEqual(modules[alias].map { [$0.out, $0.inn] }, modules[product].map { [$0.out, $0.inn] }, alias)
        }
        // 28 blocks × 8 and 4 fusion blocks × 8, the 5 edges, the projector and txtmlp's 2, each under two names.
        XCTAssertEqual(modules.count, 2 * (28 * 8 + 4 * 8 + 5 + 3))
        XCTAssertEqual(modules["txtfusion.projector"].map { [$0.out, $0.inn] }, [1, 12])
        XCTAssertEqual(modules["txtmlp.1"].map { [$0.out, $0.inn] }, [d, 2560])
        XCTAssertEqual(modules["first"].map { [$0.out, $0.inn] }, [d, 64])
        XCTAssertEqual(modules["tproj.1"].map { [$0.out, $0.inn] }, [6 * d, d])
        XCTAssertEqual(modules["last.linear"].map { [$0.out, $0.inn] }, [64, d])
        XCTAssertEqual(modules["blocks.0.attn.wk"].map { [$0.out, $0.inn] }, [1536, d])
        XCTAssertEqual(modules["blocks.0.mlp.down"].map { [$0.out, $0.inn] }, [d, 16384])
        XCTAssertEqual(ModelImport.tensors(of: .krea2)["blocks.0.attn.wq.weight"], [d, d])
        XCTAssertEqual(ModelImport.tensors(of: .krea2)["last.modulation.lin"], [2, d])
    }
}
