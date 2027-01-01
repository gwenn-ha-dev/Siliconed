import SiliCore
import XCTest
@testable import SiliconedKit
@testable import Verification

/// **MOSS-Image's DiT drawn from its neutral graph** (`PublishedGraph`, `GraphBlock`), without a byte of weights.
final class MossImageGraphTests: XCTestCase {
    /// The caption's palier: 128, 512, 1152, then its multiple of 64, the longer caption's when guided.
    func testTheCaptionTakesAPalier() throws {
        XCTAssertEqual(try Family.mossImage.ditKind.paliers(try Self.block(40)), ["caption": 128])
        XCTAssertEqual(try Family.mossImage.ditKind.paliers(try Self.block(40, 129)), ["caption": 512])
        XCTAssertEqual(try Family.mossImage.ditKind.paliers(try Self.block(1200)), ["caption": 1216])
    }

    /// The block's sizes at a latent of 64 × 64 and each side's caption of `rows`: the longer side's.
    static func block(_ rows: Int...) throws -> [String: Int] {
        let sizes = try rows.map { try Family.mossImage.ditKind.sizes(latentHeight: 64, latentWidth: 64, textRows: $0) }
        return GraphDenoiser.Sides(sizes[0], unconditional: sizes.count > 1 ? sizes[1] : nil).block
    }

    /// **The block as the engine draws it at 1024², guided**: the text blocks once over the caption's rows after the image's,
    /// set aside; the 42 blocks over the sequence, the ANE's share the image's rows; the unconditional side's stream, rows
    /// set aside, RoPE table, masks, caption and velocity its own, its passes bound to them.
    func testTheGuidedBlockIsDrawn() throws {
        let drawn = try Family.mossImage.ditKind.drawn(try Self.block(77, 20))
        XCTAssertEqual(drawn.once, ["text_embedder.blocks.0", "text_embedder.blocks.1"])
        XCTAssertEqual(drawn.cycle, (0..<42).map { "layers.\($0)" })
        XCTAssertEqual(drawn.passes.map(\.rows), [4096..<4173, 0..<4173])
        XCTAssertEqual(drawn.passes[1].shareable, 0..<4096)
        XCTAssertEqual(drawn.rows, 4224)
        XCTAssertEqual(drawn.saved, [0])
        let n = try drawn.declaration("MOSS-Image", emission: nil, element: .bfloat16, sides: ["u"])
        let s = drawn.stream.name, (modulation, velocity) = ("layers.in0", "y")
        XCTAssertEqual(n.passes.map(\.name), ["text_embedder.blocks", "layers", "u.text_embedder.blocks", "u.layers"])
        XCTAssertEqual(n.passes[3].bind["mask"], .tensor("u.layers.mask"))
        XCTAssertTrue(n.passes[3].bind.values.contains(.next("u." + s)))
        XCTAssertTrue(n.passes[3].bind.values.contains(.rows("u.layers.in2")))
        for name in ["u." + s, "u.text_embedder.blocks.saved", "u.layers.in2"] { XCTAssertNotNil(n.perRow.first { $0.name == name }, name) }
        for name in ["u.text", "u." + velocity, "u.layers.mask"] { XCTAssertNotNil(n.tensors.first { $0.name == name }, name) }
        XCTAssertNil(n.tensors.first { $0.name == "u." + modulation }, "the modulation is shared")
        XCTAssertEqual(Set(n.flowEdges.map(\.name)).isSuperset(of: [modulation, "linear_4", "text_embedder.blocks.in0", velocity]), true)
    }

    /// **The VAE drawn from its graphs as stages of bands** (`GraphPlanes`), in f32 as it renders: a picture as tall as it
    /// likes, each plane at least as tall as its band, the same functions by bands (the attention's layer whole aside), a
    /// taller one more calls; a plane shorter than its band, bands no taller than it, functions of their own; every
    /// function built at the shortest band; the VAE's latent `[32, 2h, 2w]` in, the picture out; the encoder's mode
    /// `[32, H/8, W/8]`.
    func testTheVAEsGraphsAreStagesOfBands() throws {
        let decoder = try PublishedGraph.named("moss_image.vae_decode"), encoder = try PublishedGraph.named("moss_image.vae_encode")
        let emission = GraphPlanes.emission(for: .fp32)
        func banded(_ p: GraphBands.Plan) throws -> Set<Bands.Shaped> { Set(try p.bands.modules().keys.filter { $0.geometry.outputs.values.allSatisfy(\.masked) }) }
        let plans = try [512, 832, 1024, 1248].map { try GraphBands(decoder, sizes: ["height": $0 / 8, "width": 104]).plan(positions: GraphPlanes.candidates.last!, emission: emission) }
        XCTAssert(try plans.allSatisfy { try banded($0) == banded(plans[0]) })
        XCTAssertLessThan(plans[0].bands.callCount, plans[3].bands.callCount)
        // At the tallest band, a picture whose deepest plane is shorter than its band: bands no taller than that plane,
        // functions of their own.
        func tallest(_ height: Int) throws -> GraphBands.Plan {
            try GraphBands(decoder, sizes: ["height": height / 8, "width": 104]).plan(positions: GraphPlanes.candidates[0], emission: emission)
        }
        XCTAssertNotEqual(try banded(tallest(512)), try banded(tallest(1024)))
        let encoders = try [512, 1024, 1248].map { try GraphBands(encoder, sizes: ["height": $0, "width": 832]).plan(positions: GraphPlanes.candidates.last!, emission: emission) }
        XCTAssert(try encoders.allSatisfy { try banded($0) == banded(encoders[0]) })
        for (graph, sizes) in [(decoder, ["height": 64, "width": 96]), (encoder, ["height": 512, "width": 768])] {
            let p = try GraphBands(graph, sizes: sizes).plan(positions: GraphPlanes.candidates.last!, emission: emission)
            XCTAssertEqual(try p.bands.modules().count, p.bands.functionCount, graph.name)
        }
        let d = try GraphBands(decoder, sizes: ["height": 128, "width": 96]).plan(positions: GraphPlanes.candidates[0], emission: emission)
        XCTAssertEqual([d.input.channels, d.input.rows, d.input.width], [32, 128, 96])
        XCTAssertEqual([d.output.channels, d.output.rows, d.output.width], [3, 1024, 768])
        XCTAssert(d.residents.contains { $0.key == "post_quant_conv.weight" })
        XCTAssertFalse(d.residents.contains { $0.key.hasPrefix("encoder.") || $0.key.hasPrefix("bn.") })
        let e = try GraphBands(encoder, sizes: ["height": 1024, "width": 512]).plan(positions: GraphPlanes.candidates[0], emission: emission)
        XCTAssertEqual([e.output.channels, e.output.rows, e.output.width], [32, 128, 64])
        XCTAssert(e.residents.contains { $0.key == "quant_conv.weight" })
        print("flux2 decoder: \(d.bands.functionCount) functions, \(d.bands.callCount) calls; encoder \(e.bands.functionCount), \(e.bands.callCount)")
    }

    /// **The pipeline's cells and statistics around the VAE** (`PublishedPipeline.Latent.batchNorm`, traced): the decoder's
    /// unpatchify puts channel `4k + 2a + b` of a cell at `(2i + a, 2j + b)` of channel `k`, after `z · √(var + eps) + mean`
    /// in f32; the encoder's patchify and `(z − mean) / √(var + eps)` undo it; the picture clamped.
    func testTheCellsAndStatisticsUndoEachOther() throws {
        let latent = try XCTUnwrap(Family.mossImage.drawnPipeline.latent)
        XCTAssertEqual(latent.form, .batchNorm)
        XCTAssertEqual(latent.tensors, ["bn.running_mean", "bn.running_var"])
        XCTAssertEqual(latent.eps, 1e-4)
        XCTAssertTrue(latent.cell == (2, 2))
        XCTAssertEqual(latent.picture, .clamp)
        let (h, w) = (3, 5)
        let tables = ["bn.running_mean": (0..<128).map { Float($0) / 64 - 1 }, "bn.running_var": (0..<128).map { 0.5 + Float($0) / 128 }]
        let z = (0..<(128 * h * w)).map { Float(($0 * 7919) % 1000) / 500 - 1 }
        let planes = latent.decoded(z, width: w, tensors: tables)
        // Channel 4·3 + 2·1 + 0 = 14 of cell (1, 2): channel 3 at (3, 4).
        let sigma = (tables["bn.running_var"]![14] + 1e-4).squareRoot()
        XCTAssertEqual(planes[(3 * 2 * h + 3) * 2 * w + 4], z[(14 * h + 1) * w + 2] * sigma + tables["bn.running_mean"]![14])
        let back = latent.encoded(planes, width: 2 * w, tensors: tables)
        XCTAssertEqual(zip(back, z).map { abs($0 - $1) }.max()!, 0, accuracy: 1e-5)
    }

    /// **The LoRA's name a reference writes, with or without its strength** (`GraphStages.loraName`): MOSS-Image's reference
    /// writes `lora.safetensors, strength 1`, Qwen-Image 2.1's the file's name alone; `check dit-lora --lora` compares the
    /// file given to the name only.
    func testTheReferencesLoRANameDropsItsStrength() {
        XCTAssertEqual(GraphStages.loraName("lora.safetensors, strength 1"), "lora.safetensors")
        XCTAssertEqual(GraphStages.loraName("Qwen-Image-2.1-Natural-Exposure-LoRA-4000.safetensors"), "Qwen-Image-2.1-Natural-Exposure-LoRA-4000.safetensors")
    }
}
