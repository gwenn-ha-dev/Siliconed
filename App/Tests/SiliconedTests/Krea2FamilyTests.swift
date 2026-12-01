import SiliCore
import XCTest
@testable import Siliconed

/// **Krea 2's functions, without a byte of weights**: every edge the DiT and its text fusion load, written in each format
/// (the file's; under the guard of f16), with and without a LoRA's low rank, reads only arguments it declares and writes
/// outputs of the shapes its callers' views take; the block declared in Flow steps; what a file is recognized against and
/// what a LoRA adapts, from the config.
final class Krea2FamilyTests: XCTestCase {
    let d = Krea2Functions.d

    func outputs(_ m: Aicode.Module) -> [String: [Int]] {
        Dictionary(uniqueKeysWithValues: m.outputs.map { ($0.0, Aicode.shape(m.body.types[$0.1]).shape) })
    }

    /// The edges at 512² (1024 image rows, a palier of 512), in either format, bare and under a LoRA: the timestep bf16 in
    /// both; embed and final as the stream lies, (x̂, X) under the guard; the modulation's six rows `[1, 1, d]`.
    func testTheEdgesAreWritten() {
        let (n, keys) = (1024, 1536)
        let rows = Dictionary(uniqueKeysWithValues: Krea2Block.gains.map { ($0, [1, 1, d]) })
        for ranks in [[:], ["tmlp0": 32, "tproj": 16, "last_linear": 32]] as [[String: Int]] {
            XCTAssertEqual(outputs(Krea2Functions.module("timestep", rows: n, keys: keys, ranks: Krea2Functions.edgeRanks("timestep", ranks))),
                           ["temb": [1, d], "temb_mod": [6, d]])
            for guarded in [false, true] {
                let final = Krea2Functions.edgeRanks("final", ranks)
                XCTAssertEqual(outputs(Krea2Functions.module("embed", rows: n, keys: keys, guarded: guarded)),
                               guarded ? ["x": [1, n, d], "x_factor": [1, n, 1]] : ["x": [n, d]])
                XCTAssertEqual(outputs(Krea2Functions.module("final", rows: n, keys: keys, ranks: final, guarded: guarded)), ["velocity": [n, 64]])
                XCTAssertEqual(outputs(Krea2Functions.module("modulation", rows: 1, keys: keys, guarded: guarded)), rows)
            }
        }
    }

    /// The text fusion's, bf16 on both files: 32 tokens' twelve taps a tile, the palier for the refiners and `txtmlp`.
    func testTheFusionsFunctionsAreWritten() {
        let (w, t, p) = (Krea2Functions.textWidth, Krea2Functions.tokens, 512)
        for ranks in [[:], ["wq": 32, "up": 64]] as [[String: Int]] {
            XCTAssertEqual(outputs(Krea2Functions.module("layerwise", rows: 12 * t, keys: 12 * t, ranks: ranks)), ["y": [12 * t, w]])
            XCTAssertEqual(outputs(Krea2Functions.module("refiner", rows: p, keys: p, ranks: ranks)), ["y": [p, w]])
        }
        XCTAssertEqual(outputs(Krea2Functions.module("projector", rows: t, keys: t)), ["y": [t, w]])
        XCTAssertEqual(outputs(Krea2Functions.module("txtmlp", rows: p, keys: p)), ["y": [p, d]])
    }

    /// **Each weight read by the recipe its reader is written for**: the edges' and the fusion's as the file lays them
    /// (`bfloat16`, `float`: the functions transpose), a block's table `bfloat16` (its modulation's edge reads it); the
    /// block's products and norms by their use (`Recipe.used`), which its Flow steps tell the engine in the GPU's format.
    func testEachWeightIsReadByItsRecipe() {
        let g = Krea2Session.Geometry(latentHeight: 64, latentWidth: 64, text: 512)
        func free(_ r: Recipe) -> Bool {
            switch r {
            case .bfloat16, .float, .half, .halfLast, .floatLast, .target: true
            case .codes, .product, .halfTransposed, .floatTransposed, .bfloatTransposed, .used: false
            }
        }
        for ranks in [[:], ["wq": 32, "down": 32]] as [[String: Int]] {
            for arithmetic in [Arithmetic.file(codes: false, .gpu), .file(codes: true, .inFlight), .shared(.codes, .gpu), .shared(.half, .told(512))] {
                let d = Krea2Session.declaration(g, arithmetic, ranks: ranks, taps: false)
                for e in d.residents { XCTAssertTrue(free(e.recipe), "\(arithmetic): \(e.name): \(e.recipe)") }
                for e in d.groups.flatMap(\.weights) {
                    XCTAssertEqual(e.recipe, e.name == "mod" ? .bfloat16(joined: []) : .used, "\(arithmetic): \(e.name): \(e.recipe)")
                }
            }
            let fusion = Krea2Fusion.declaration(palier: 512, ranks: ["layerwise": ranks, "refiner": ranks])
            for e in fusion.residents + fusion.groups.values.flatMap({ $0 }) { XCTAssertTrue(free(e.recipe), "the fusion's \(e.name): \(e.recipe)") }
        }
    }

    /// **The declaration is whole**: every group a block of its one form of Flow steps, its passes inside the keys, the
    /// steps' values told by the engine (none declared with an element or a factor), the GPU's format the arithmetic's, the
    /// taps only where a check listens, the LoRA's factors in the stream's element.
    func testTheDeclarationIsWritten() {
        let g = Krea2Session.Geometry(latentHeight: 64, latentWidth: 64, text: 37)
        XCTAssertEqual(g.keys, 1024 + 512)
        for arithmetic in [Arithmetic.file(codes: false, .gpu), .shared(.codes, .gpu), .shared(.half, .inFlight)] {
            for taps in [false, true] {
                let ranks = ["wq": 32, "down": 32]
                let d = Krea2Session.declaration(g, arithmetic, ranks: ranks, taps: taps)
                XCTAssertEqual(d.tapped, taps)
                XCTAssertEqual(d.emission, arithmetic.format.emission)
                XCTAssertEqual(d.groups.map(\.name), Krea2Session.blocks)
                XCTAssertEqual(Set(d.groups.map(\.form)), ["block"])
                XCTAssertEqual(d.cycle, Krea2Session.blocks)
                XCTAssertEqual(d.passes.map(\.rows), [0..<(1024 + 37)])
                XCTAssertEqual(Set(d.edges.keys), ["timestep", "embed", "modulation", "final"])
                XCTAssertTrue(d.perRow.allSatisfy { $0.factor == nil }, "\(arithmetic): a factor declared, not told")
                XCTAssertEqual(Set(d.perRow.map(\.name)).isSuperset(of: Krea2Block.taps), taps)
                let form = d.forms[0]
                XCTAssertEqual(form.steps.map(\.name), ["pre", "heads", "attention", "out", "ffn"])
                XCTAssertEqual(form.steps.filter { $0.unit == .either }.map(\.name), ["pre", "out", "ffn"])
                XCTAssertEqual(form.steps.filter(\.taps).map(\.name), taps ? ["out", "ffn"] : [])
                let low = d.tensors.first { $0.name == "blocks.27.wq_down" }
                XCTAssertEqual(low?.bytes, 6144 * 32 * 2)
                XCTAssertNil(d.tensors.first { $0.name == "blocks.27.wk_down" })
            }
        }
    }

    /// An asset's name says its LoRA's ranks, in one order.
    func testAnAssetNamesItsRanks() {
        XCTAssertEqual(Krea2Functions.named([:]), "")
        XCTAssertEqual(Krea2Functions.named(["wq": 32, "down": 64]), "-lora-down64-wq32")
    }

    /// The published names: the blocks' and the fusion's blocks' products are adapted, the timestep's and the final
    /// layer's too; a norm, a block past the 28th, the projector, `txtmlp` and `first`, which no function adapts, are not.
    /// **Under diffusers' names as well** (issue 17: lvladikov's 4-step LoRA, refused by 0.30), each landing on the
    /// published product, its shape the same.
    func testWhatALoRAAdapts() {
        let modules = Krea2Transformer.loraModules()
        for name in ["blocks.0.attn.wq", "blocks.27.attn.gate", "blocks.0.mlp.up", "txtfusion.refiner_blocks.0.attn.wo", "txtfusion.layerwise_blocks.1.mlp.down",
                     "tmlp.0", "tmlp.2", "tproj.1", "last.linear"] {
            XCTAssertNotNil(modules[name], name)
            XCTAssertNil(modules[name]?.product, name)
        }
        for name in ["blocks.28.attn.wq", "blocks.0.prenorm", "txtfusion.projector", "text_fusion.projector", "txtmlp.1", "first", "img_in"] {
            XCTAssertNil(modules[name], name)
        }
        let diffusers = ["transformer_blocks.3.attn.to_q": "blocks.3.attn.wq", "transformer_blocks.27.attn.to_out.0": "blocks.27.attn.wo",
                         "transformer_blocks.0.attn.to_gate": "blocks.0.attn.gate", "transformer_blocks.5.ff.gate": "blocks.5.mlp.gate",
                         "text_fusion.refiner_blocks.1.ff.down": "txtfusion.refiner_blocks.1.mlp.down",
                         "text_fusion.layerwise_blocks.0.attn.to_k": "txtfusion.layerwise_blocks.0.attn.wk",
                         "time_embed.linear_1": "tmlp.0", "time_embed.linear_2": "tmlp.2", "time_mod_proj": "tproj.1", "final_layer.linear": "last.linear"]
        for (alias, product) in diffusers {
            XCTAssertEqual(modules[alias]?.product, product, alias)
            XCTAssertEqual(modules[alias].map { [$0.out, $0.inn] }, modules[product].map { [$0.out, $0.inn] }, alias)
        }
        // 28 blocks × 8 and 4 fusion blocks × 8, the 4 edges, each under two names.
        XCTAssertEqual(modules.count, 2 * (28 * 8 + 4 * 8 + 4))
        XCTAssertEqual(modules["tproj.1"].map { [$0.out, $0.inn] }, [6 * d, d])
        XCTAssertEqual(modules["last.linear"].map { [$0.out, $0.inn] }, [64, d])
        XCTAssertEqual(modules["blocks.0.attn.wk"].map { [$0.out, $0.inn] }, [1536, d])
        XCTAssertEqual(modules["blocks.0.mlp.down"].map { [$0.out, $0.inn] }, [d, 16384])
        XCTAssertEqual(Krea2Transformer.tensors()["blocks.0.attn.wq.weight"], [d, d])
        XCTAssertEqual(Krea2Transformer.tensors()["last.modulation.lin"], [2, d])
    }
}
