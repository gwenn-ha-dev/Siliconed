import Foundation
@testable import SiliCore
import Synchronization
import Testing

/// A step on one new row after `length` held: `s` the state [1, 2, capacity, 4] (its rows along axis 2), the new row `x`
/// twice; the output `s` the new row alone, `out` what was held and the new row together.
private let stateful = """
{"schema": 1, "name": "toy.state", "published": "bfloat16",
 "sizes": {"n": {"rows": true, "domain": [1, 3, 1]}, "capacity": {"rows": false, "domain": [2, 65, 1]}},
 "variants": [{"when": [[]],
  "inputs": [{"name": "x", "dtype": "bfloat16", "shape": [1, 2, "n", 4], "rows": []},
             {"name": "length", "dtype": "int32", "shape": [1], "rows": []},
             {"name": "s", "dtype": "bfloat16", "shape": [1, 2, "capacity", 4], "rows": []}],
  "weights": [], "constants": [],
  "nodes": [{"name": "y", "op": "mul.Tensor", "args": [{"v": "x"}, 2.0], "out": [{"dtype": "bfloat16", "shape": [1, 2, "n", 4], "rows": []}]},
            {"name": "c", "op": "cat.default", "args": [[{"v": "s"}, {"v": "y"}], 2], "out": [{"dtype": "bfloat16", "shape": [1, 2, "capacity + n", 4], "rows": []}]}],
  "outputs": [{"name": "out", "v": "c"}, {"name": "s", "v": "y"}],
  "classes": {}}]}
"""

extension Runs {
    /// **The state held from a run to the next** (`GraphState.Session`): two rows given whole, then each run's row
    /// appended at the count on the stage, what the program reads of the state the rows held so far, the zeros past them;
    /// the run past the capacity refused before it runs. Exact: small integers, bf16 holds them.
    @Test(.enabled(if: metalEnabled))
    func theStateIsHeldFromARunToTheNext() async throws {
        let bench = try await Bench()
        let traced = try GraphTraced(try NeutralGraph(Data(stateful.utf8)), sizes: ["n": 1, "capacity": 4])
        let state = try GraphState(traced, counter: "length")
        let told = Mutex<[Stages.Work]>([])
        let hearing = Stages.observe { if case .work(let w) = $0, w.stage == "run-state" { told.withLock { $0.append(w) } } }
        defer { hearing.cancel() }
        let stage = try await Stage.open(bench.device, try state.declaration("run-state"), files: [], budget: 1 << 40)
        let session = state.session(on: stage)
        // [1, 2, 2, 4]: head h, row r, column c = 100h + 10r + c.
        func rows(_ r: [Int]) -> [Float] { (0..<2).flatMap { h in r.flatMap { r in (0..<4).map { Float(100 * h + 10 * r + $0) } } } }
        try session.start(["s": rows([0, 1])], rows: 2)
        // Each run reads the state ([capacity] rows) and its own row: [1, 2, 5, 4].
        func expected(_ held: [[Float]?], _ new: [Float]) -> [Float] {
            (0..<2).flatMap { h in held.flatMap { $0.map { Array($0[(h * 4)..<(h * 4 + 4)]) } ?? [0, 0, 0, 0] } + Array(new[(h * 4)..<(h * 4 + 4)]) }
        }
        func one(_ r: Int) -> [Float] { rows([r]) }
        func twice(_ r: Int) -> [Float] { one(r).map { 2 * $0 } }
        func held(_ r: Int) -> [Float] { (0..<2).flatMap { h in Array(rows([0, 1])[(h * 8 + r * 4)..<(h * 8 + r * 4 + 4)]) } }
        let first = try await session.run(given: ["x": HostTensor(shape: [1, 2, 1, 4], floats: one(5))], files: [])
        #expect(first["s"] == nil)
        #expect(first["out"] == expected([held(0), held(1), nil, nil], twice(5)))
        #expect(session.count == 3)
        let second = try await session.run(given: ["x": HostTensor(shape: [1, 2, 1, 4], floats: one(6))], files: [])
        #expect(second["out"] == expected([held(0), held(1), twice(5), nil], twice(6)))
        #expect(session.count == 4)
        await #expect { _ = try await session.run(given: ["x": HostTensor(shape: [1, 2, 1, 4], floats: one(7))], files: []) } throws: {
            "\($0)".contains("pass its capacity 4")
        }
        #expect(session.count == 4)
        // Its two runs' work told once, at the close: no product in it, a span of its own.
        #expect(told.withLock { $0.isEmpty })
        await stage.close()
        let work = told.withLock { $0 }
        #expect(work.count == 1 && work[0].flops == Stages.Flops() && work[0].seconds > 0)
    }

    /// **A reader on the same stage** (`GraphState.readers`): two rows a run, one of them counted, the other never read; then the rows
    /// kept, taken back on a stage of another capacity.
    @Test(.enabled(if: metalEnabled))
    func aReadersRowsAreCountedAndKept() async throws {
        let bench = try await Bench(), graph = try NeutralGraph(Data(stateful.utf8))
        func opened(_ capacity: Int, _ name: String) async throws -> (Stage, GraphState.Session) {
            let state = try GraphState(try GraphTraced(graph, sizes: ["n": 1, "capacity": capacity]), counter: "length",
                                       readers: [try GraphTraced(graph, sizes: ["n": 2, "capacity": capacity])])
            let stage = try await Stage.open(bench.device, try state.declaration(name), files: [], budget: 1 << 40)
            return (stage, state.session(on: stage))
        }
        func rows(_ r: [Int]) -> [Float] { (0..<2).flatMap { h in r.flatMap { r in (0..<4).map { Float(100 * h + 10 * r + $0) } } } }
        func x(_ r: [Int]) -> [String: HostTensor] { ["x": HostTensor(shape: [1, 2, r.count, 4], floats: rows(r))] }
        // [1, 2, slots, 4], twice the rows given, zeros where nothing was written.
        func doubled(_ slots: [Int?]) -> [Float] {
            var all: [Float] = []
            for h in 0..<2 {
                for r in slots { for c in 0..<4 { all.append(r.map { Float(2 * (100 * h + 10 * $0 + c)) } ?? 0) } }
            }
            return all
        }
        let (stage, session) = try await opened(4, "run-readers")
        let reader = session.state.readers[0]
        try await session.read(reader, rows: 2, given: x([1, 2]), files: [])
        try await session.read(reader, rows: 1, given: x([3, 9]), files: [])
        #expect(session.count == 3)
        #expect(try await session.run(given: x([4]), files: [])["out"] == doubled([1, 2, 3, nil, 4]))
        let kept = session.kept(3)
        #expect(kept.rows == 3 && kept.bytes == 2 * 3 * 4 * 2)
        await stage.close()
        let (other, taken) = try await opened(6, "run-readers-taken")
        try taken.start(kept)
        #expect(taken.count == 3)
        #expect(try await taken.run(given: x([5]), files: [])["out"] == doubled([1, 2, 3, nil, nil, nil, 5]))
        await other.close()
    }
}
