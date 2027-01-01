import Foundation
import Metal
import SiliCore

/// **A vision tower drawn from its graph** (`GraphTraced`): a picture's patches, as the processor lays them out
/// (`Qwen3VLImages.Pixels`, a merged row's patches together), to the rows the language model reads at its slots
/// (`tokens`) and those it adds after its first layers (`deepstack<j>`). The graph is the published module traced at the
/// picture's grid (`frames`, `height`, `width` in patches): its position table read at the grid's taps, its rotation, its
/// attention within the picture. One picture at a time, each on a stage of its own planned under memmax and let go
/// before the next; its weights read from the text encoder's file, under the graph's names of them.
package struct GraphVision: Sendable {
    package let graph: NeutralGraph
    /// The text encoder's file, or the index of its shards: the tower's weights lie in it.
    package let encoder: String

    package init(_ program: String, encoder: String) throws {
        (graph, self.encoder) = (try PublishedGraph.named(program), encoder)
    }

    /// The graph's sizes for a picture of `grid` patches.
    static func sizes(_ grid: (height: Int, width: Int)) -> [String: Int] { ["frames": 1, "height": grid.height, "width": grid.width] }

    /// **Pictures of these grids refused past the graph's domain**, before anything is read: a side of more patches than
    /// the recipe traced the tower for (`height`, `width`) is a picture too elongated for it — the processor bounds its
    /// area, never its proportions. The ratio said is the most the domain admits at the picture's shorter side.
    package func admit(_ grids: [(height: Int, width: Int)]) throws(EngineError) {
        try Self.admit(graph, grids)
    }

    package static func admit(_ graph: NeutralGraph, _ grids: [(height: Int, width: Int)]) throws(EngineError) {
        for grid in grids {
            let past = sizes(grid).sorted { $0.key < $1.key }.compactMap { name, n in
                graph.sizes[name].flatMap { $0.domain.contains(n) ? nil : $0.domain.max() }
            }
            guard let most = past.first else { continue }
            let shorter = min(grid.height, grid.width)
            throw .imageTooElongated(ratio: max(1, most / max(1, shorter)))
        }
    }

    /// **The patches a merged row holds**: the second axis of the graph's input, `[rows, group, values]`.
    package var group: Int {
        get throws {
            let sizes = Self.sizes((2, 2))
            guard let x = try graph.variant(sizes).inputs.first, let g = try x.shape(sizes).dropFirst().first else {
                throw ProgramError("\(graph.name): no input of merged rows")
            }
            return g
        }
    }

    /// The side of a merge: `group` is its square.
    package var merge: Int {
        get throws {
            let g = try group, m = Int(Double(g).squareRoot())
            guard m * m == g else { throw ProgramError("\(graph.name): \(g) patches a row, no square") }
            return m
        }
    }

    /// The width of the rows it gives: the language model's.
    package var width: Int {
        get throws {
            let traced = try GraphTraced(graph, sizes: Self.sizes((2, 2)))
            guard let o = traced.outputs.first, let w = try traced.shape(o.value).last else { throw ProgramError("\(graph.name): no output") }
            return w
        }
    }

    func file() throws -> SafeTensors { try .coded(encoder) }

    /// **What `rows` would specialize for pictures of these grids**, each grid's stage planned under memmax, nothing read.
    package func prepare(grids: [(height: Int, width: Int)]) throws -> [Preparation] {
        guard !grids.isEmpty else { return [] }
        let file = try file()
        return try grids.flatMap { grid in
            let traced = try GraphTraced(graph, sizes: Self.sizes(grid), files: [file])
            return try SiliCore.Stage.prepare(try traced.declaration(graph.name), files: [file], budget: MemoryBudget.machineCeiling())
        }
    }

    /// **The pictures through the tower**: each output (`tokens`, `deepstack<j>`), the pictures' rows one after the other,
    /// in f32. `taps`: `layer<i>`, the output of the i-th call of the class called most (its blocks), too, by picture in
    /// the same way (a check's: what a reference holds midway).
    package func rows(_ pictures: [Qwen3VLImages.Pixels], taps: Set<Int> = []) async throws -> [String: [Float]] {
        guard !pictures.isEmpty else { return [:] }
        guard let device = MTLCreateSystemDefaultDevice() else { throw ProgramError("no Metal device") }
        let file = try file()
        var rows: [String: [Float]] = [:]
        for picture in pictures {
            let sizes = Self.sizes((picture.gridHeight, picture.gridWidth))
            let traced = try GraphTraced(graph, sizes: sizes, files: [file])
            let declaration = try traced.declaration(graph.name)
            var calls: [Int: String] = [:]
            if let slot = declaration.slot, let dot = slot.lastIndex(of: ".") {
                for i in taps { calls[i] = slot[..<dot] + ".\(i)" }
            }
            guard calls.count == taps.count, calls.values.allSatisfy(traced.calls.contains) else { throw ProgramError("\(graph.name): no call \(taps.sorted())") }
            guard let input = traced.inputs.first, traced.inputs.count == 1 else { throw ProgramError("\(graph.name): not one input") }
            // Made before the stage, so that its floor counts them: the patches widened (the picture held until then).
            let x = HostTensor(element: "float32", shape: try traced.shape(input), real: withExtendedLifetime(picture) { picture.values.map(Double.init) })
            let stage = try await SiliCore.Stage.open(device, declaration, files: [file], budget: MemoryBudget.machineCeiling())
            let out: [String: [Float]]
            do { out = try await traced.run(stage, given: [input: x], files: [file], taps: Set(calls.values)) } catch { await stage.close(); throw error }
            await stage.close()
            for o in traced.outputs { rows[o.name, default: []] += out[o.name]! }
            for (i, call) in calls { rows["layer\(i)", default: []] += out[call]! }
        }
        return rows
    }
}
