import CryptoKit
import SiliCore
import XCTest
@testable import SiliconedKit

/// **FLUX.2 [klein]'s graphs as the engine draws them**, without a byte of weights: its two DiTs at 1024² over the
/// text's 512 rows, its text's states, the names its files go by.
final class Flux2GraphTests: XCTestCase {
    /// The double blocks then the single ones, over every row of the padded text and the image's.
    func testTheBlocksAreDrawn() throws {
        for (name, doubles, singles) in [("flux2.dit", 5, 20), ("flux2.dit_9b", 8, 24)] {
            let graph = try PublishedGraph.named(name)
            XCTAssertEqual(graph.roles, ["x": "latent", "t": "time", "text": "text"], name)
            let drawn = try GraphBlock.drawn(graph, sizes: ["height": 64, "width": 64, "caption": 512], paliers: ["caption": 512], rows: 1,
                                             once: ["text"], values: [:], file: nil)
            XCTAssertEqual(drawn.cycle.count, doubles + singles, name)
            XCTAssertEqual(drawn.passes.map(\.rows.count), Array(repeating: 4608, count: drawn.passes.count), name)
            XCTAssertNoThrow(try drawn.declaration(name, emission: nil, element: .bfloat16, sides: []), name)
        }
    }

    /// The single blocks, one stream over the joined rows, are read whole.
    func testTheSingleBlocksAreRead() throws {
        for name in ["flux2.dit", "flux2.dit_9b"] {
            let graph = try PublishedGraph.named(name)
            XCTAssertNoThrow(try graph.senses(of: "single_transformer_blocks", in: graph.variants[0]).cut(form: "single_transformer_blocks"), name)
        }
    }

    /// Three layers of Qwen3 side by side: 3 × 2 560 for the 4B, 3 × 4 096 for the 8B.
    func testTheTextsGraphsAreWritten() throws {
        for (name, width) in [("qwen3.three", 7680), ("qwen3.three_8b", 12288)] {
            let traced = try GraphTraced(try PublishedGraph.named(name), sizes: ["tokens": 512])
            XCTAssertEqual(try traced.shape(try XCTUnwrap(traced.outputs.first).value).suffix(2), [512, width], name)
            XCTAssertNoThrow(try traced.declaration(name), name)
        }
    }

    /// A quantizer's file calls the norms' scales `.weight`, the publisher's `.scale`: both open under the published name.
    func testAQuantizersNamesAreRead() throws {
        let names = try PublishedGraph.moduleNames("flux2.dit")
        XCTAssertEqual(names["double_blocks.4.txt_attn.norm.key_norm.weight"], "double_blocks.4.txt_attn.norm.key_norm.scale")
        XCTAssertEqual(names["single_blocks.19.norm.query_norm.weight"], "single_blocks.19.norm.query_norm.scale")
        XCTAssertNil(names["double_blocks.0.img_attn.proj.weight"])
    }

    /// The 9B's license is the publisher's `LICENSE.md`, byte for byte, its § 3.b notice in it word for word; the model is
    /// for non-commercial purposes, its images for any (§ 2.d), and its sheet says whose duty the filter is.
    func testThe9BsLicenseIsThePublishedFile() throws {
        let card = ModelCard.of(.flux2Klein9B), quoted = try XCTUnwrap(ModelManifest.shipped("flux2-klein-9b").agreement)
        XCTAssertEqual(SHA256.hash(data: Data(quoted.text.utf8)).map { String(format: "%02x", $0) }.joined(), quoted.sha256)
        XCTAssertTrue(quoted.text.contains(quoted.notice))
        XCTAssertFalse(card.license.commercial)
        XCTAssertTrue(card.license.requiredFilter)
        XCTAssertTrue(card.traits.commercialImages)
        XCTAssertEqual(card.traits.presentation.licenseNotes.count, 2)
    }

    /// The two models share their VAE and tokenizer, installed once, and neither their DiT nor their encoder.
    func testTheTwoModelsShareTheirVAE() {
        for stack in [Stack.float, .int8] {
            let four = Set(ModelCard.of(.flux2Klein4B).files(stack).map(\.place)), nine = Set(ModelCard.of(.flux2Klein9B).files(stack).map(\.place))
            XCTAssertEqual(four.intersection(nine), ["composants/ideogram-4.6/vae.safetensors", "composants/z-image/tokenizer/tokenizer.json"])
        }
    }
}
