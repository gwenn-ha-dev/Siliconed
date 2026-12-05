import SiliCore
import XCTest
@testable import Siliconed

/// **Krea 2's functions, without a byte of weights**: every function its text fusion loads, with and without a LoRA's low
/// rank, reads only arguments it declares and writes outputs of the shapes its callers' views take; the block and its
/// edges declared in Flow steps; what a file is recognized against and what a LoRA adapts, from the config.
final class Krea2FamilyTests: XCTestCase {
    let d = Krea2Functions.d

    func outputs(_ m: Aicode.Module) -> [String: [Int]] {
        Dictionary(uniqueKeysWithValues: m.outputs.map { ($0.0, Aicode.shape(m.body.types[$0.1]).shape) })
    }

    /// The text fusion's, bf16 on both files: 32 tokens' twelve taps a tile, the palier for the refiners and `txtmlp`;
    /// each with a LoRA's factors beside its products, the projector's folded into its twelve weights.
    func testTheFusionsFunctionsAreWritten() {
        let (w, t, p) = (Krea2Functions.textWidth, Krea2Functions.tokens, 512)
        for ranks in [[:], ["wq": LowRank.Layout(rank: 32), "up": LowRank.Layout(rank: 64)]] as [[String: LowRank.Layout]] {
            XCTAssertEqual(outputs(Krea2Functions.module("layerwise", rows: 12 * t, keys: 12 * t, ranks: ranks)), ["y": [12 * t, w]])
            XCTAssertEqual(outputs(Krea2Functions.module("refiner", rows: p, keys: p, ranks: ranks)), ["y": [p, w]])
        }
        for ranks in [[:], ["projector": LowRank.Layout(rank: 32)]] as [[String: LowRank.Layout]] {
            XCTAssertEqual(outputs(Krea2Functions.module("projector", rows: t, keys: t, ranks: ranks)), ["y": [t, w]])
        }
        for ranks in [[:], ["txt1": LowRank.Layout(rank: 32), "txt3": LowRank.Layout(rank: 64)]] as [[String: LowRank.Layout]] {
            XCTAssertEqual(outputs(Krea2Functions.module("txtmlp", rows: p, keys: p, ranks: ranks)), ["y": [p, d]])
        }
        let fusion = Krea2Fusion.declaration(palier: p, ranks: ["projector": ["projector": LowRank.Layout(rank: 32)], "txtmlp": ["txt3": LowRank.Layout(rank: 32)]])
        let bytes = Dictionary(uniqueKeysWithValues: fusion.tensors.map { ($0.name, $0.bytes) })
        XCTAssertEqual(bytes["lora.projector_down"], 12 * 32 * 2)
        XCTAssertEqual(bytes["lora.projector_up"], 32 * 2)
        XCTAssertEqual(bytes["lora.txt3_up"], 32 * d * 2)
        XCTAssertNil(bytes["lora.txt1_down"])
    }

    /// **Each weight read by the recipe its reader is written for**: the fusion's as the file lays them (`bfloat16`,
    /// `float`: the functions transpose); the DiT's, its blocks' and its edges', by their use (`Recipe.used`), which its
    /// Flow steps and edges tell the engine in the GPU's format.
    func testEachWeightIsReadByItsRecipe() {
        let g = Krea2Session.Geometry(latentHeight: 64, latentWidth: 64, text: 512)
        func free(_ r: Recipe) -> Bool {
            switch r {
            case .bfloat16, .float, .half, .halfLast, .floatLast, .target: true
            case .codes, .product, .halfTransposed, .floatTransposed, .bfloatTransposed, .bfloatBiased, .used: false
            }
        }
        for ranks in [[:], ["wq": LowRank.Layout(rank: 32), "down": LowRank.Layout(rank: 32)]] as [[String: LowRank.Layout]] {
            for arithmetic in [Arithmetic.file(codes: false, .gpu), .file(codes: true, .inFlight), .shared(.codes, .gpu), .shared(.half, .told(512))] {
                let d = Krea2Session.declaration(g, arithmetic, layers: 28, ranks: ranks, taps: false)
                for e in d.residents + d.groups.flatMap(\.weights) { XCTAssertEqual(e.recipe, .used, "\(arithmetic): \(e.name): \(e.recipe)") }
            }
            let fusion = Krea2Fusion.declaration(palier: 512, ranks: ["layerwise": ranks, "refiner": ranks])
            for e in fusion.residents + fusion.groups.values.flatMap({ $0 }) { XCTAssertTrue(free(e.recipe), "the fusion's \(e.name): \(e.recipe)") }
        }
    }

    /// **The declaration is whole**: every group a block of its one form of Flow steps, its passes inside the keys, the
    /// steps' values told by the engine (none declared with an element or a factor), the edges written in Flow, the GPU's
    /// format the arithmetic's, the taps only where a check listens, the LoRA's factors in the stream's element.
    func testTheDeclarationIsWritten() {
        let g = Krea2Session.Geometry(latentHeight: 64, latentWidth: 64, text: 37)
        XCTAssertEqual(g.keys, 1024 + 512)
        for arithmetic in [Arithmetic.file(codes: false, .gpu), .shared(.codes, .gpu), .shared(.half, .inFlight)] {
            for taps in [false, true] {
                let ranks = ["wq": LowRank.Layout(rank: 32), "down": LowRank.Layout(rank: 32)]
                let d = Krea2Session.declaration(g, arithmetic, layers: 28, ranks: ranks, taps: taps)
                XCTAssertEqual(d.tapped, taps)
                XCTAssertEqual(d.emission, arithmetic.format.emission)
                XCTAssertEqual(d.groups.map(\.name), Krea2Session.blocks(28))
                XCTAssertEqual(Set(d.groups.map(\.form)), ["block"])
                XCTAssertEqual(d.cycle, Krea2Session.blocks(28))
                XCTAssertEqual(d.passes.map(\.rows), [0..<(1024 + 37)])
                XCTAssertTrue(d.edges.isEmpty)
                XCTAssertEqual(d.flowEdges.map(\.name), ["timestep", "embed", "modulation", "final"])
                XCTAssertEqual(d.flowEdges.map(\.rows), [1, 1024, 1, 1024])
                XCTAssertTrue(d.perRow.allSatisfy { $0.factor == nil }, "\(arithmetic): a factor declared, not told")
                XCTAssertEqual(Set(d.perRow.map(\.name)).isSuperset(of: Krea2Block.taps), taps)
                let form = d.forms[0]
                XCTAssertEqual(form.steps.map(\.name), ["pre", "heads", "attention", "out", "ffn"])
                XCTAssertEqual(form.steps.filter { $0.unit == .either }.map(\.name), ["pre", "out", "ffn"])
                XCTAssertEqual(form.steps.filter(\.taps).map(\.name), taps ? ["out", "ffn"] : [])
                let low = d.tensors.first { $0.name == "blocks.27.wq_down" }
                XCTAssertEqual(low?.bytes, 6144 * 32 * 2)
                let embedding = Krea2Session.declaration(g, arithmetic, layers: 28, ranks: ["first": LowRank.Layout(rank: 32)], taps: taps).tensors.first { $0.name == "first_down" }
                XCTAssertEqual(embedding?.bytes, 64 * 32 * (arithmetic.element == .float32 ? 4 : 2))
                XCTAssertNil(d.tensors.first { $0.name == "blocks.27.wk_down" })
                // A fine-tune deeper than the published model: its blocks, their factors, the loop over them.
                let deeper = Krea2Session.declaration(g, arithmetic, layers: 40, ranks: ranks, taps: taps)
                XCTAssertEqual(deeper.cycle, Krea2Session.blocks(40))
                XCTAssertEqual(deeper.tensors.first { $0.name == "blocks.39.wq_down" }?.bytes, low?.bytes)
            }
        }
    }

    /// An asset's name says its LoRA's ranks, in one order.
    func testAnAssetNamesItsRanks() {
        XCTAssertEqual(Krea2Functions.named([:]), "")
        XCTAssertEqual(Krea2Functions.named(["wq": LowRank.Layout(rank: 32), "down": LowRank.Layout(rank: 64)]), "-lora-down64-wq32")
    }

    /// The published names: every product is adapted — the blocks' and the fusion's blocks', the projector, `txtmlp`, the
    /// timestep's, the embedding's and the final layer's (issue 25: trainers adapting every linear layer, refused by 0.34);
    /// a norm and a block past the 28th are not. **Under diffusers' names as well** (issue 17: lvladikov's 4-step LoRA,
    /// refused by 0.30), each landing on the published product, its shape the same.
    func testWhatALoRAAdapts() {
        let modules = Krea2Transformer.loraModules()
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
        XCTAssertEqual(Krea2Transformer.tensors()["blocks.0.attn.wq.weight"], [d, d])
        XCTAssertEqual(Krea2Transformer.tensors()["last.modulation.lin"], [2, d])
    }
}
