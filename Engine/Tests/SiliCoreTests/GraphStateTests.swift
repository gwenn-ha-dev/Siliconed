import Foundation
import Testing
@testable import SiliCore

// MARK: - A program whose state the engine holds

/// A step on `n` new rows after `length` held: `s` the state [1, 2, capacity, w] (its rows along axis 2), the new rows
/// `x` twice; the output `s` the new rows alone, `out` what was held and the new rows together. `element`: the state's.
private func stateful(width w: Int = 4, element: String = "bfloat16") -> String {
    func t(_ shape: String, _ e: String = "bfloat16") -> String { #"{"dtype": "\#(e)", "shape": [\#(shape)], "rows": []}"# }
    return """
    {"schema": 1, "name": "toy.state", "published": "bfloat16",
     "sizes": {"n": {"rows": true, "domain": [1, 3, 1]}, "capacity": {"rows": false, "domain": [2, 1048577, 1]}},
     "variants": [{"when": [[]],
      "inputs": [{"name": "x", "dtype": "bfloat16", "shape": [1, 2, "n", \(w)], "rows": []},
                 {"name": "length", "dtype": "int32", "shape": [1], "rows": []},
                 {"name": "s", "dtype": "\(element)", "shape": [1, 2, "capacity", \(w)], "rows": []}],
      "weights": [], "constants": [],
      "nodes": [{"name": "y", "op": "mul.Tensor", "args": [{"v": "x"}, 2.0], "out": [\(t("1, 2, \"n\", \(w)"))]},
                {"name": "c", "op": "cat.default", "args": [[{"v": "s"}, {"v": "y"}], 2], "out": [\(t("1, 2, \"capacity + n\", \(w)"))]}],
      "outputs": [{"name": "out", "v": "c"}, {"name": "s", "v": "y"}],
      "classes": {}}]}
    """
}

/// **The state a program carries from a run to the next** (`GraphState`): the input an output of its name answers, its
/// rows along the one axis their shapes differ on, its capacity the program's size; the count given under the input the
/// client names, bounded by the capacity. Refused: a count of no int32, an output of another element than its input's.
@Test func aProgramsStateIsTheInputItsOutputAnswers() throws {
    let traced = try GraphTraced(try NeutralGraph(Data(stateful().utf8)), sizes: ["n": 1, "capacity": 64])
    let state = try GraphState(traced, counter: "length")
    #expect(state.held.map(\.name) == ["s"])
    #expect(state.held[0].axis == 2 && state.held[0].shape == [1, 2, 64, 4] && state.held[0].rows == 1)
    #expect(state.capacity == 64 && state.rows == 1)
    // Its runs are short calls of one function, layer after layer: one put on the stream while the last computes.
    #expect(try state.declaration("state").inFlight == 2)
    #expect(try traced.declaration("once").inFlight == 1)
    #expect(state.bytes == 2 * 64 * 4 * 2)
    #expect { _ = try GraphState(traced, counter: "x") } throws: { "\($0)".contains("not one int32") }
    #expect { _ = try GraphState(traced, counter: "none") } throws: { "\($0)".contains("no input none") }
    #expect(try state.counted(0, more: 64) == 64 && state.counted(62, more: 1) == 63)
    #expect { _ = try state.counted(64, more: 1) } throws: { "\($0)".contains("pass its capacity 64") }
    let typed = try GraphTraced(try NeutralGraph(Data(stateful(element: "float32").utf8)), sizes: ["n": 1, "capacity": 64])
    #expect { _ = try GraphState(typed, counter: "length") } throws: { "\($0)".contains("not one axis apart") }
}

/// **Readers on the state's stage**: the held values once, the rest theirs under their rows; refused of another capacity, or of as many rows.
@Test func readersShareTheStateOfTheStep() throws {
    func traced(_ n: Int, _ capacity: Int = 64) throws -> GraphTraced { try GraphTraced(try NeutralGraph(Data(stateful().utf8)), sizes: ["n": n, "capacity": capacity]) }
    let state = try GraphState(try traced(1), counter: "length", readers: [try traced(2)])
    #expect(state.rows == 1 && state.readers.map(\.rows) == [2])
    let d = try state.declaration("toy")
    #expect(d.tensors.filter { $0.name.hasSuffix("s") }.map(\.name) == ["s"])
    #expect(Set(d.functions.keys) == ["edge.0", "2/edge.0"])
    #expect(throws: Failure.self) { _ = try GraphState(try traced(1), counter: "length", readers: [try traced(2, 32)]) }
    #expect(throws: Failure.self) { _ = try GraphState(try traced(1), counter: "length", readers: [try traced(1)]) }
}

/// **The state's memory is the stage's**: each held value a tensor of the stage at its capacity, the program run again
/// (its calls the cycle); its plan refused past memmax as the capacity grows, held under it below.
@Test func theStatesMemoryIsInTheStagesPlan() throws {
    func declared(_ capacity: Int) throws -> (Stage.Declaration, GraphState) {
        let traced = try GraphTraced(try NeutralGraph(Data(stateful(width: 256).utf8)), sizes: ["n": 1, "capacity": capacity])
        let state = try GraphState(traced, counter: "length")
        return (try state.declaration("toy"), state)
    }
    let (small, state) = try declared(16384)
    let s = try #require(small.tensors.first { $0.name == "s" })
    #expect(s.bytes == state.bytes && state.bytes == 2 * 16384 * 256 * 2)
    let budget = 256 << 20
    #expect(throws: Never.self) { _ = try Stage.plan(small, files: [], budget: budget, floor: 0) }
    let (large, _) = try declared(262144)
    #expect(throws: OverBudget.self) { _ = try Stage.plan(large, files: [], budget: budget, floor: 0) }
}

/// **A run's rows appended at the count** (`GraphState.place`): along the axis, behind what the axes before it hold,
/// each run of them its own; nothing past them touched.
@Test func aRunsRowsAreAppendedAtTheCount() {
    let shape = [1, 2, 5, 3], size = 4
    var held = [Int32](repeating: -1, count: shape.reduce(1, *))
    let rows: [Int32] = [10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42]   // [1, 2, 2, 3]
    held.withUnsafeMutableBytes { into in
        rows.withUnsafeBytes { GraphState.place($0.baseAddress!, rows: 2, into: into.baseAddress!, at: 1, shape: shape, axis: 2, size: size) }
    }
    #expect(held == [-1, -1, -1, 10, 11, 12, 20, 21, 22, -1, -1, -1, -1, -1, -1,
                     -1, -1, -1, 30, 31, 32, 40, 41, 42, -1, -1, -1, -1, -1, -1])
}
