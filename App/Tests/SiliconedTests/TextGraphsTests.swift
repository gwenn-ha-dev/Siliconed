import SiliCore
import XCTest
@testable import SiliconedKit

/// **The text encoders' graphs written as traced** (`GraphTraced`), without a byte of weights: every function of each,
/// at one token and at many, its weights read in the graph's types.
final class TextGraphsTests: XCTestCase {
    static let encoders = ["qwen3.features", "qwen3.states", "qwen3vl_text.taps", "qwen3vl_text.last", "qwen3vl_text.layer50", "qwen35.states",
                           "qwen3vl_text.last_pictures", "qwen3vl_text.layer50_pictures"]

    func testEveryEncoderIsWritten() throws {
        var refused: [String] = []
        for name in Self.encoders {
            for tokens in name.hasSuffix("_pictures") ? [3, 77] : [1, 77] {
                do {
                    let traced = try GraphTraced(try PublishedGraph.named(name), sizes: ["tokens": tokens])
                    let d = try traced.declaration(name)
                    for (_, f) in d.functions { _ = try f.build() }
                } catch { refused.append("\(name) at \(tokens): \(error)") }
            }
        }
        XCTAssertEqual(refused, [], refused.joined(separator: "\n"))
    }

    /// Qwen3-VL's vision tower, at the smallest grid and at an edit's (36 × 52 patches).
    func testTheVisionTowerIsWritten() throws {
        var refused: [String] = []
        for (h, w) in [(2, 2), (36, 52)] {
            do {
                let traced = try GraphTraced(try PublishedGraph.named("qwen3vl.vision"), sizes: ["frames": 1, "height": h, "width": w])
                let d = try traced.declaration("qwen3vl.vision")
                for (_, f) in d.functions { _ = try f.build() }
            } catch { refused.append("\(h)×\(w): \(error)") }
        }
        XCTAssertEqual(refused, [], refused.joined(separator: "\n"))
    }
}

/// **The writer's decoding step written as traced, its state held by the engine** (`GraphTraced`, `GraphState`): its
/// attention reads the mask the graph gives (`[1, 1, 1, 1 + capacity]`, the keys past the count masked), its keys and
/// values the state the step's outputs answer, counted by `length`.
final class WriterGraphsTests: XCTestCase {
    func testTheDecodingStepIsWrittenWithItsMaskAndItsState() throws {
        let language = try XCTUnwrap(Family.qwenImage21.traits.manifest.writer.language), capacity = language.capacity
        let traced = try GraphTraced(try PublishedGraph.named(language.decode), sizes: ["tokens": 1, "capacity": capacity])
        let state = try GraphState(traced, counter: language.counter)
        XCTAssertEqual(state.held.count, 72)
        XCTAssertEqual(state.capacity, capacity)
        XCTAssertTrue(state.held.allSatisfy { $0.axis == 2 && $0.shape == [1, 8, capacity, 128] && $0.rows == 1 })
        let d = try state.declaration("qwen3vl.decode")
        // The layers' class, one function for its 36 calls: its attention with the mask, `[1, 1 + capacity]`.
        var masks: [[Int]] = []
        for (_, f) in d.functions {
            let m = try f.build()
            for op in m.body.ops where op.name == "dataflow.invoke_v1" && op.operands.count == 4 { masks.append(Aicode.shape(m.body.types[op.operands[3]]).shape) }
        }
        XCTAssertEqual(masks, [[1, 1 + capacity]])
    }

    /// Its reader on the same stage: the same state and the same weights, functions of their own, each row its own mask.
    func testTheRequestsReaderSharesTheStepsStateAndWeights() throws {
        let language = try XCTUnwrap(Family.qwenImage21.traits.manifest.writer.language), graph = try PublishedGraph.named(language.decode)
        func traced(_ rows: Int) throws -> GraphTraced { try GraphTraced(graph, sizes: ["tokens": rows, "capacity": 2560]) }
        let alone = try GraphState(try traced(1), counter: language.counter).declaration("alone")
        let state = try GraphState(try traced(1), counter: language.counter, readers: [try traced(GraphWriter.reader)])
        XCTAssertEqual(state.readers.map(\.rows), [64])
        let d = try state.declaration("read")
        XCTAssertEqual(d.residents.map(\.name), alone.residents.map(\.name))
        XCTAssertEqual(d.cycle, alone.cycle)
        XCTAssertEqual(d.functions.count, 2 * alone.functions.count)
        XCTAssertEqual(Set(d.tensors.map(\.name)).count, d.tensors.count)
        XCTAssertEqual(d.tensors.filter { $0.name == "k0" }.count, 1)
        var masks = Set<[Int]>()
        for (_, f) in d.functions {
            let m = try f.build()
            for op in m.body.ops where op.name == "dataflow.invoke_v1" && op.operands.count == 4 { masks.insert(Aicode.shape(m.body.types[op.operands[3]]).shape) }
        }
        XCTAssertEqual(masks, [[1, 2561], [4 * 64, 2560 + 64]])
    }
}
