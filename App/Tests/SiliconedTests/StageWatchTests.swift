import Foundation
@testable import SiliCore
import XCTest
@testable import SiliconedKit

/// **A render's stages as the engine's told them** (`StageWatch`): each engine stage opened while a stage of the render
/// was under way is that stage's; what its plan counted above the floor, its ring, the
/// share of the Neural Engine the family said, weighted by the seconds each stage lived.
final class StageWatchTests: XCTestCase {
    private func plan(_ name: String, bytes: Int) throws -> SiliCore.Stage.Plan {
        var d = SiliCore.Stage.Declaration(name)
        d.tensors = [.init("x", bytes: bytes)]
        return try SiliCore.Stage.plan(d, files: [], budget: 1 << 40, floor: 100 << 20)
    }

    func testEachEngineStageIsTheRenderStageUnderWay() throws {
        let ledger = StageWatch()
        defer { ledger.stop() }
        let tell = SiliCore.Stages.tell
        let text = try plan("text", bytes: 64 << 20), dit = try plan("dit", bytes: 512 << 20)

        ledger.begin(.text)
        tell(.opened(text)); tell(.closed(text, seconds: 1))
        ledger.begin(.denoising)
        tell(.opened(dit))
        tell(.neural(stage: "dit", 0.25)); tell(.closed(dit, seconds: 3))

        let (stages, share) = ledger.held()
        XCTAssertEqual(stages.map(\.stage), [.text, .denoising])
        XCTAssertEqual(stages[0].counted, text.p - text.floor)
        XCTAssertEqual(stages[1].counted, dit.p - dit.floor)
        XCTAssertEqual(stages[1].neuralEngine, 0.25)
        XCTAssertEqual(share ?? 0, 0.75 / 4, accuracy: 1e-12, "3 s at 0.25 over 4 s lived")
        XCTAssertGreaterThan(stages[1].process, 0)
        XCTAssertEqual(ledger.heard.map(\.name), ["text", "dit"])
        XCTAssertEqual(ledger.heard.map(\.open), [false, false])
    }

    /// **What a stage executed and held is said whole**: a text encoder's work, its rate over its span; the Neural Engine's
    /// memory read, beside the footprint. A render kept before that reading reads back with none.
    func testAStageTellsItsWorkAndTheNeuralEnginesMemory() throws {
        let ledger = StageWatch()
        defer { ledger.stop() }
        let tell = SiliCore.Stages.tell, text = try plan("text", bytes: 64 << 20)
        ledger.begin(.text)
        tell(.opened(text)); tell(.calling(stage: "text"))
        tell(.work(.init(stage: "text", flops: .init(gpu: 3_000_000_000_000), seconds: 1.5, end: DispatchTime.now().uptimeNanoseconds)))
        tell(.closed(text, seconds: 2))

        let held = try XCTUnwrap(ledger.held().stages.first)
        XCTAssertEqual(held.work.map(\.tflops), [2])
        XCTAssertNotNil(held.neuralMemory)
        var kept = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(held)) as? [String: Any])
        kept["neuralMemory"] = nil
        let back = try JSONDecoder().decode(Engine.Held.self, from: JSONSerialization.data(withJSONObject: kept))
        XCTAssertNil(back.neuralMemory)
        XCTAssertEqual(back.work, held.work)
    }

    /// **A stage lists the operations its calls executed**, the same one's runs summed over its engine stages, the most FLOP
    /// first; a render told before they were listed reads back with none.
    func testAStageListsTheOperationsItExecuted() throws {
        func operation(_ rows: Int, neural: Bool = false) -> Ceiling.Operation {
            .init(.init(kind: .product, shape: [1, rows, 8, 8], elements: [.si8, .si8], masked: false, added: nil, flops: 2 * rows * 64), neural: neural)
        }
        let ledger = StageWatch()
        defer { ledger.stop() }
        let tell = SiliCore.Stages.tell, dit = try plan("dit", bytes: 64 << 20)
        ledger.begin(.denoising)
        tell(.opened(dit)); tell(.calling(stage: "dit"))
        for runs in [2, 3] {
            tell(.work(.init(stage: "dit", flops: .init(gpu: 1), seconds: 1, end: DispatchTime.now().uptimeNanoseconds,
                             operations: [operation(64): runs, operation(512, neural: true): 1])))
        }
        tell(.closed(dit, seconds: 2))
        let held = try XCTUnwrap(ledger.held().stages.first)
        XCTAssertEqual(held.operations, [.init(operation(512, neural: true), runs: 2), .init(operation(64), runs: 5)])
        var kept = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(held)) as? [String: Any])
        XCTAssertEqual(try JSONDecoder().decode(Engine.Held.self, from: JSONSerialization.data(withJSONObject: kept)), held)
        kept["operations"] = nil
        XCTAssertNil(try JSONDecoder().decode(Engine.Held.self, from: JSONSerialization.data(withJSONObject: kept)).operations)
    }

    /// **A compilation is the stage's that loads**: the DiT opened beside the text compiles past the text's close —
    /// counted on it from its start to its end, said under the denoising once it calls, nothing left compiling.
    func testACompilationBesideIsTheStageThatLoads() throws {
        let ledger = StageWatch()
        defer { ledger.stop() }
        let tell = SiliCore.Stages.tell
        let text = try plan("text", bytes: 64 << 20), dit = try plan("dit", bytes: 512 << 20)

        ledger.begin(.text)
        tell(.opened(text)); tell(.calling(stage: "text"))
        tell(.opened(dit)); tell(.compiling(stage: "dit"))
        XCTAssertEqual(ledger.held().stages.map(\.compiling), [true], "the DiT compiles, the text's until it calls")
        tell(.closed(text, seconds: 1))
        ledger.begin(.denoising)
        tell(.compiled(stage: "dit", seconds: 2))
        tell(.calling(stage: "dit"))

        let (stages, _) = ledger.held()
        XCTAssertEqual(stages.map(\.stage), [.text, .denoising])
        XCTAssertEqual(stages.map(\.compiling), [false, false])
        XCTAssertEqual(stages.map(\.compilation), [0, 2])
    }

    /// **A stage opened beside the one that runs** (`Stage.beside`) is the render's stage under way at its first call;
    /// what each tells while both are open is its own.
    func testAStageOpenedBesideIsTheStageOfItsFirstCall() throws {
        let ledger = StageWatch()
        defer { ledger.stop() }
        let tell = SiliCore.Stages.tell
        let text = try plan("text", bytes: 64 << 20), dit = try plan("dit", bytes: 512 << 20), decoder = try plan("decoder", bytes: 32 << 20)

        ledger.begin(.text)
        tell(.opened(text)); tell(.calling(stage: "text"))
        tell(.opened(dit))
        tell(.closed(text, seconds: 1))
        ledger.begin(.denoising)
        tell(.calling(stage: "dit"))
        tell(.opened(decoder))
        tell(.neural(stage: "dit", 0.25)); tell(.kept(stage: "dit", 3, weights: 7))
        XCTAssertEqual(ledger.heard.map(\.kept), [0, 3, 0], "kept by the DiT, the decoder open beside it")
        tell(.closed(dit, seconds: 3))
        ledger.begin(.decoding)
        tell(.calling(stage: "decoder")); tell(.closed(decoder, seconds: 1))

        let (stages, _) = ledger.held()
        XCTAssertEqual(stages.map(\.stage), [.text, .denoising, .decoding])
        XCTAssertEqual(stages[0].counted, text.p - text.floor, "the DiT, opened during the text, is not the text's")
        XCTAssertEqual(stages[1].counted, dit.p - dit.floor)
        XCTAssertEqual(stages[1].neuralEngine, 0.25)
        XCTAssertNil(stages[2].neuralEngine)
        XCTAssertEqual(stages[2].counted, decoder.p - decoder.floor)
    }

    // MARK: - The trace

    private let second: UInt64 = 1_000_000_000

    /// A run of `seconds` from `start`: a step of the ANE at 6 TFLOP/s (3 TFLOP in 0.5 s), a step whose calls were not
    /// timed, idle seconds on each unit, a wait for the ANE's copies, two calls unread.
    private func run(from start: UInt64, seconds: Double) -> SiliCore.Stages.Occupancy {
        var ffn = SiliCore.Stages.Calls.Step(name: "ffn", unit: "ane")
        ffn.add(rows: 2048, seconds: 0.5, flops: 3_000_000_000_000)
        var aneIdle = SiliCore.Stages.Occupancy.Idle(), gpuIdle = SiliCore.Stages.Occupancy.Idle()
        (aneIdle.acrossAlone, aneIdle.atGroups, aneIdle.between, aneIdle.outside) = (0.25, 0.125, 0.0625, 0.5)
        (gpuIdle.between, gpuIdle.inside) = (0.03125, 0.0078125)
        return .init(start: start, end: start + UInt64(seconds * 1e9), ane: 0.5, gpu: 0.75, aneIdle: aneIdle, gpuIdle: gpuIdle, copyWait: 0.015625, ringWait: 0.0234375,
                     steps: [ffn, .init(name: "heads", unit: "alone")], unread: 2)
    }

    private func cycle(_ stage: String, end: UInt64) -> SiliCore.Stages.Cycle {
        .init(block: stage, stage: stage, unit: 512, rows: 1024, shareable: 4096, trying: false, seconds: 1, end: end,
              moved: nil, climbed: nil, calls: nil, refused: false, flops: .init(gpu: 1_000_000_000_000))
    }

    /// **An occupancy as a render tells it**: its seconds and each unit's, the idle seconds where they stood, the wait for
    /// the ANE's copies, the unread calls, and each step's TFLOP/s over its calls' seconds — none where they were not timed.
    func testAnOccupancyIsToldWithEachStepsRate() {
        let o = StageWatch.occupancy(run(from: 5 * second, seconds: 2.25))
        XCTAssertEqual(o.seconds, 2.25, accuracy: 1e-9)
        XCTAssertEqual([o.ane, o.gpu], [0.5, 0.75])
        XCTAssertEqual([o.aneIdle.acrossAlone, o.aneIdle.atGroups, o.aneIdle.between, o.aneIdle.outside], [0.25, 0.125, 0.0625, 0.5])
        XCTAssertEqual([o.gpuIdle.acrossAlone, o.gpuIdle.atGroups, o.gpuIdle.between, o.gpuIdle.outside], [0, 0, 0.03125, 0])
        XCTAssertEqual([o.aneIdle.inside, o.gpuIdle.inside], [0, 0.0078125])
        XCTAssertEqual(o.copyWait, 0.015625)
        XCTAssertEqual(o.ringWait, 0.0234375)
        XCTAssertEqual(o.unread, 2)
        XCTAssertEqual(o.steps, [.init(unit: "ane", name: "ffn", calls: 1, rows: 2048, seconds: 0.5, tflops: 6),
                                 .init(unit: "alone", name: "heads", calls: 0, rows: 0, seconds: 0, tflops: 0)])
    }

    /// **What the trace recorded goes to its stage** (`Stages.Event.traced`): the opening and the close on the series'
    /// clock, piece by piece; a cycle's calls on that cycle (by its ordinal), the runs outside the cycles apart. A stage
    /// that traced nothing has no trace and its cycles no occupancy; a trace of a stage never opened is dropped.
    func testTheTraceGoesToItsStageAndItsCycle() throws {
        let ledger = StageWatch()
        defer { ledger.stop() }
        let tell = SiliCore.Stages.tell
        let text = try plan("text", bytes: 64 << 20), dit = try plan("dit", bytes: 512 << 20)
        let now = DispatchTime.now().uptimeNanoseconds

        ledger.begin(.text)
        tell(.opened(text)); tell(.calling(stage: "text")); tell(.cycle(cycle("text", end: now))); tell(.closed(text, seconds: 1))
        ledger.begin(.denoising)
        tell(.opened(dit)); tell(.calling(stage: "dit"))
        tell(.traced(.opening(stage: "dit", start: now + second, pieces: [.init(name: "arena", seconds: 0.25)])))
        tell(.traced(.calls(stage: "dit", cycle: nil, run(from: now + second, seconds: 0.5))))
        tell(.cycle(cycle("dit", end: now + 2 * second)))
        tell(.traced(.calls(stage: "dit", cycle: 1, run(from: now + 2 * second, seconds: 1))))
        tell(.cycle(cycle("dit", end: now + 3 * second)))
        tell(.traced(.calls(stage: "elsewhere", cycle: nil, run(from: now, seconds: 1))))
        tell(.traced(.closing(stage: "dit", start: now + 3 * second, pieces: [.init(name: "let go", seconds: 0.125)])))
        tell(.closed(dit, seconds: 3))

        let (stages, _) = ledger.held()
        XCTAssertEqual(stages.map(\.stage), [.text, .denoising])
        XCTAssertEqual(stages[0].traces, [], "the text traced nothing")
        XCTAssertEqual(stages[0].cycles.map { $0.occupancy == nil }, [true])
        XCTAssertEqual(stages[1].cycles.map(\.occupancy), [nil, StageWatch.occupancy(run(from: now + 2 * second, seconds: 1))])
        XCTAssertEqual(stages[1].traces.count, 1, "the stage never opened is nowhere")
        let t = try XCTUnwrap(stages[1].traces.first)
        XCTAssertEqual(t.name, "dit")
        let opened = try XCTUnwrap(t.opened), closed = try XCTUnwrap(t.closed)
        XCTAssertGreaterThanOrEqual(opened, 1, "on the series' clock, which began before")
        XCTAssertEqual(closed - opened, 2, accuracy: 1e-6)
        XCTAssertEqual(t.opening, [.init(name: "arena", seconds: 0.25)])
        XCTAssertEqual(t.closing, [.init(name: "let go", seconds: 0.125)])
        XCTAssertEqual(t.runs, [StageWatch.occupancy(run(from: now + second, seconds: 0.5))])
    }
}
