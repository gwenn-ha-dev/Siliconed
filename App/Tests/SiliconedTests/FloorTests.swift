@testable import SiliCore
import XCTest
@testable import SiliconedKit

/// **A stage against its floor** (`Engine.Floor`), on a stage written by hand: 10 s from its first call to its last, the
/// GPU at work 8 of them.
final class FloorTests: XCTestCase {
    private func operation(_ rows: Int, neural: Bool = false, added: Aicode.Added? = nil) -> Ceiling.Operation {
        .init(.init(kind: .product, shape: [1, rows, 8, 8], elements: [.si8, .si8], masked: false, added: added, flops: 2 * rows * 64), neural: neural)
    }

    private func stage(_ operations: [Engine.Executed], traced: Bool = true, unread: Int = 0) -> Engine.Held {
        var h = Engine.Held(stage: .denoising)
        h.work = [.init(tflops: 1, seconds: 6), .init(tflops: 1, seconds: 4)]
        h.operations = operations
        guard traced else { return h }
        var step = Engine.Occupancy(seconds: 6, ane: 1.5, gpu: 5), run = Engine.Occupancy(seconds: 3.5, ane: 0, gpu: 3)
        (step.ringWait, run.ringWait, run.unread) = (0.75, 0, unread)
        h.cycles = [.init(rows: 0, shareable: 0, unit: 1, seconds: 6, occupancy: step)]
        var t = Engine.StageTrace(name: "dit")
        t.runs = [run]
        h.traces = [t]
        return h
    }

    private var all: [Engine.Executed] {
        [.init(operation(64), runs: 4), .init(operation(64, added: .rotation), runs: 1), .init(operation(16, added: .lowRank), runs: 2),
         .init(operation(512, neural: true), runs: 2)]
    }
    private var alone: [String: Double] { [operation(64).key: 1, operation(16).key: 0.25, operation(512, neural: true).key: 0.5] }

    /// The floor is each operation's seconds times its runs, what the arithmetic added in it and told apart; the seconds
    /// past it are the disk's, the other waits' — those between two runs too — and the calls' own, nothing left over.
    func testTheGapIsSharedOutWhole() throws {
        let f = try XCTUnwrap(Engine.Floor(stage(all), alone: alone)), gpu = try XCTUnwrap(f.gpu), gap = try XCTUnwrap(f.gap)
        XCTAssertEqual([f.seconds, gpu.floor, gpu.rotation, gpu.lowRank, gpu.busy], [10, 5.5, 1, 0.5, 8])
        XCTAssertEqual(try XCTUnwrap(f.ratio), 0.55, accuracy: 1e-12)
        XCTAssertEqual([gap.disk, gap.waits, gap.around], [0.75, 1.25, 2.5])
        XCTAssertEqual(gpu.floor + gap.disk + gap.waits + gap.around, f.seconds, accuracy: 1e-12)
        XCTAssertEqual(f.neuralEngine, .init(floor: 1, busy: 1.5))
        XCTAssertEqual(f.untimed, [])
    }

    /// An operation not timed is named, once, and nothing is told against a floor that lacks it.
    func testAnOperationNotTimedLeavesNoFloor() throws {
        let f = try XCTUnwrap(Engine.Floor(stage(all), alone: [operation(16).key: 0.25, operation(512, neural: true).key: 0.5]))
        XCTAssertEqual(f.untimed, [operation(64).key])
        XCTAssertEqual(f.seconds, 10)
        XCTAssertNil(f.gpu); XCTAssertNil(f.neuralEngine); XCTAssertNil(f.ratio); XCTAssertNil(f.gap)
    }

    /// Without the trace, or a call's end unread, the floor and its ratio stand and the gap is not shared out.
    func testWithoutEveryCallsEndTheGapIsNotSharedOut() throws {
        for h in [stage(all, traced: false), stage(all, unread: 1)] {
            let f = try XCTUnwrap(Engine.Floor(h, alone: alone))
            XCTAssertEqual(f.gpu?.floor, 5.5)
            XCTAssertNil(f.gpu?.busy); XCTAssertNil(f.gap)
        }
    }

    /// **A Mac slowed is told apart from the engine**: the floor grown by the witness's slowdown is the Mac's, the calls'
    /// part loses as much, the whole stays the stage's seconds. A witness of other seconds than the floor's tells nothing.
    func testTheMacsSlowdownIsToldApart() throws {
        let w = Engine.Witness(operation: operation(64), kept: 1, seconds: 1.25)
        let f = try XCTUnwrap(Engine.Floor(stage(all), alone: alone, witness: w)), gap = try XCTUnwrap(f.gap)
        XCTAssertEqual(f.mac, 1.375)
        XCTAssertEqual([gap.disk, gap.waits, gap.around], [0.75, 1.25, 1.125])
        XCTAssertEqual(5.5 + 1.375 + gap.disk + gap.waits + gap.around, f.seconds, accuracy: 1e-12)
        XCTAssertEqual(try XCTUnwrap(Engine.Floor(stage(all, traced: false), alone: alone, witness: w)).mac, 1.375, "without the trace too")
        XCTAssertNil(try XCTUnwrap(Engine.Floor(stage(all), alone: alone, witness: .init(operation: operation(64), kept: 2, seconds: 2.5))).mac)
        XCTAssertNil(try XCTUnwrap(Engine.Floor(stage(all), alone: alone)).mac)
    }

    /// The witness is the GPU's operation that weighs the most seconds, whoever asked for it, of those timed.
    func testTheWitnessIsTheHeaviestTimedOnTheGPU() {
        XCTAssertEqual(Engine.Witness.choice([stage(all)], alone: alone), operation(64))
        XCTAssertEqual(Engine.Witness.choice([stage(all)], alone: [operation(16).key: 0.25, operation(512, neural: true).key: 9]), operation(16))
        XCTAssertNil(Engine.Witness.choice([stage(all)], alone: [operation(512, neural: true).key: 9]))
    }

    /// **A block's floor on both units**, as the engine's split tells it: 4 runs of a product of 1024 rows, 4 s on the GPU
    /// alone; with 512 rows the ANE's, the longer of the two units' seconds beside each other. The best share, the one the
    /// block ended at, and what is not timed named without a floor.
    func testTheFloorOnBothUnitsIsTheBestSharesAndTheKeptOnes() throws {
        let whole = operation(1024), past = operation(512), ane = operation(512, neural: true)
        func line(_ kind: Block.Timed.Kind, _ o: Ceiling.Operation, _ rows: Int) -> Stages.Split.Line {
            .init(kind: kind, step: "s", phase: 0, rows: rows, first: false, operations: [.init(operation: o, runs: 1)])
        }
        let split = Stages.Split(unit: 512, rows: 0, shares: [
            [.init(runs: 4, lines: [line(.fixed, whole, 1024)])],
            [.init(runs: 4, lines: Stages.Split.paired([line(.neural, ane, 512), line(.past, past, 512)]))],
        ], apart: [])
        var h = stage(all)
        h.work = [.init(tflops: 1, seconds: 5, split: split)]
        let timed = alone.merging([whole.key: 1, past.beside(ane).key: 0.6, ane.beside(past).key: 0.75]) { $1 }
        let f = try XCTUnwrap(try XCTUnwrap(Engine.Floor(h, alone: timed)).shared.first)
        XCTAssertEqual(f.best, .init(rows: 512, floor: 3)); XCTAssertEqual(f.kept, .init(rows: 0, floor: 4))
        XCTAssertEqual([f.unit, f.rows], [512, 0]); XCTAssertEqual(f.untimed, [])
        // Taken alone, the ANE's seconds are not its seconds beside the GPU.
        let g = try XCTUnwrap(try XCTUnwrap(Engine.Floor(h, alone: alone.merging([whole.key: 1, past.beside(ane).key: 0.6]) { $1 })).shared.first)
        XCTAssertEqual(g.untimed, [ane.beside(past).key]); XCTAssertNil(g.best); XCTAssertNil(g.kept)
        XCTAssertEqual(Engine.asked([h]).filter { $0.runs == 0 }.map(\.operation.key).sorted(), [whole.key, past.beside(ane).key, ane.beside(past).key].sorted())
        XCTAssertEqual(try JSONDecoder().decode(Engine.Held.self, from: JSONEncoder().encode(h)), h)
        XCTAssertEqual(try XCTUnwrap(Engine.Floor(stage(all), alone: alone)).shared, [])
    }

    /// A stage that listed no operations has no floor; one the Neural Engine took nothing of has none for it.
    func testAStageWithoutOperationsHasNoFloor() throws {
        XCTAssertNil(Engine.Floor(Engine.Held(stage: .text), alone: alone))
        XCTAssertNil(try XCTUnwrap(Engine.Floor(stage([.init(operation(64), runs: 1)]), alone: alone)).neuralEngine)
    }
}
