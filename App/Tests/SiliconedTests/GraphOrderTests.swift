import SiliCore
import XCTest
@testable import SiliconedKit
import Verification

/// **A DiT's run in the order of its graph** (`GraphBlock.order`): the edges and the groups each family's loop calls by
/// hand, in the same order, found from the graph alone.
final class GraphOrderTests: XCTestCase {
    private func order(_ program: String, _ sizes: [String: Int], paliers: [String: Int] = [:], rows: Int = 1,
                       pipeline: PublishedPipeline) throws -> (once: [GraphBlock.Item], cycle: [GraphBlock.Item]) {
        let graph = try PublishedGraph.named(program)
        let block = try GraphBlock(graph, sizes: sizes, paliers: paliers, rows: rows, once: try pipeline.once(graph))
        return (try block.order(once: true), try block.order(once: false))
    }

    func testMossImagesOrder() throws {
        let (once, cycle) = try order("moss_image.dit", ["height": 64, "width": 64, "caption": 48], paliers: ["caption": 512],
                                      pipeline: Family.mossImage.drawnPipeline)
        XCTAssertEqual(once.first, .edge("text_embedder.blocks.in0"))
        XCTAssertEqual(once.last, .setAside)
        XCTAssertEqual(Array(cycle.prefix(3)), [.edge("layers.in0"), .edge("linear_4"), .putBack])
        XCTAssertEqual(cycle.last, .edge("y"))
        XCTAssertEqual(groups(cycle).count, cycle.count - 4)
    }

    /// The modulations' edge writes the target's (of `t`) and the prefix's (of `t.new_zeros`): in the run once and the cycle.
    func testQwenImage21sOrder() throws {
        let (once, cycle) = try order("qwenimage21.dit", ["height": 64, "width": 64, "prefix": 48], paliers: ["prefix": 512],
                                      pipeline: Family.qwenImage21.drawnPipeline)
        let edges = { (items: [GraphBlock.Item]) in items.filter { if case .group = $0 { false } else { true } } }
        XCTAssertEqual(Set(edges(once).map { "\($0)" }), ["\(GraphBlock.Item.edge("transformer_blocks#0.in0"))", "\(GraphBlock.Item.edge("transformer_blocks#0.in1"))"])
        XCTAssertEqual(edges(cycle).first, .edge("transformer_blocks#0.in0"))
        XCTAssertEqual(edges(cycle).dropFirst().first, .edge("transformer_blocks#2.in1"))
        XCTAssertEqual(cycle.last, .edge("y"))
    }

    private func groups(_ items: [GraphBlock.Item]) -> [String] {
        items.compactMap { if case .group(let g) = $0 { g } else { nil } }
    }

    func testZImagesOrder() throws {
        let (once, cycle) = try order("zimage.dit", ["height": 64, "width": 64, "caption": 48], paliers: ["caption": 512],
                                      pipeline: Family.zImage.drawnPipeline)
        print("z once", once, "\nz cycle", cycle.filter { if case .group = $0 { false } else { true } })
        XCTAssertEqual(once.first, .edge("context_refiner.in0"))
        XCTAssertEqual(once.last, .setAside)
        XCTAssertEqual(groups(once), ["context_refiner.0", "context_refiner.1"])
        let refiners = (0..<2).map { GraphBlock.Item.group("noise_refiner.\($0)") }, layers = (0..<30).map { GraphBlock.Item.group("layers.\($0)") }
        XCTAssertEqual(cycle, [.edge("noise_refiner.in0"), .edge("noise_refiner.in1")] + refiners + [.putBack] + layers + [.edge("y")])
    }

    /// **The order is the graph's whatever the text's length**: a text that fills its padding exactly takes another variant,
    /// whose nodes have other names (Z-Image at a multiple of 32: the image's edge run once, the first noise read at every
    /// step). Every family whose text has a palier and whose graph asks no size but the latent's and the text's.
    func testTheOrderIsTheSameAtEveryLengthOfText() throws {
        var judged = 0
        for family in Family.allCases {
            let kind = family.ditKind
            guard kind.dit.paliers != nil, try kind.graph.sizes.count == 3 else { continue }
            let at = { (n: Int) throws -> [[GraphBlock.Item]] in
                let block = try kind.drawn(latentHeight: 64, latentWidth: 48, textRows: n)
                return [try block.order(once: true), try block.order(once: false)]
            }
            let expected = try at(48)
            for n in [31, 32, 64] { XCTAssertEqual(try at(n), expected, "\(family) \(n)") }
            judged += 1
        }
        XCTAssertGreaterThan(judged, 3)
    }

    func testAnimasOrder() throws {
        let (once, cycle) = try order("anima.dit", ["height": 64, "width": 64], rows: 256, pipeline: Family.anima.drawnPipeline)
        print("anima once", once, "\nanima cycle", cycle.filter { if case .group = $0 { false } else { true } })
        // The time's edge and the image's read nothing of each other: the module's order, the hand's other, the same bits.
        XCTAssertEqual(Set(cycle.prefix(2).map { "\($0)" }), ["\(GraphBlock.Item.edge(AnimaGraphTests.Edge.time))", "\(GraphBlock.Item.edge(AnimaGraphTests.Edge.image))"])
        XCTAssertEqual(groups(cycle).count, cycle.count - 3)
        XCTAssertEqual(cycle.last, .edge(AnimaGraphTests.Edge.final))
    }

    func testKrea2sOrder() throws {
        let (once, cycle) = try order("krea2.dit", ["height": 64, "width": 64, "caption": 48], paliers: ["caption": 512],
                                      pipeline: PublishedPipeline.shipped("krea/Krea-2-Turbo"))
        print("krea2 once", once, "\nkrea2 cycle", cycle.filter { if case .group = $0 { false } else { true } })
        // The time's edge and the image's read nothing of each other: the module's order, the hand's other, the same bits.
        XCTAssertEqual(Set(cycle.prefix(2).map { "\($0)" }), ["\(GraphBlock.Item.edge("transformer_blocks.in0"))", "\(GraphBlock.Item.edge("transformer_blocks.in1"))"])
        XCTAssertEqual(groups(cycle).count, cycle.count - 3)
        XCTAssertEqual(cycle.last, .edge("y"))
    }
}
