import Foundation
import Metal
import SiliCore

/// **A program of tiles drawn from its graph**: a tiled VAE's decoder or encoder as the reader traced it, on a batch of
/// tiles (`tiles`, the batch an axis of the graph, every tile its own), run by the engine as it is traced (`GraphTraced`), in
/// the graph's own types whatever its file's format.
/// The tiles are laid and blended by the CPU as published (`Tiling`); a call takes the fewest calls of at most `most`
/// tiles shared evenly (`Tiling.batch`), one graph size at every picture whose tiles share alike; a call's empty slots
/// compute zeros, never read.
///
/// A tile's side is the graph's: its input `[tiles, C, s, s]` and its output `[tiles, C′, s′, s′]`, the larger of `s`
/// and `s′` in pixels, their ratio the latent's pixels a side. The plane it reads and the plane it gives are f32
/// `[C, rows, columns]` of a picture `height × width` (pixels). A video's tile has frames too, `[tiles, C, F, s, s]` to
/// `[tiles, C′, F′, s′, s′]`: its planes are then its channels' frames, `C · F` (the clip `[C, F, rows, columns]`), the
/// tiles laid and blended alike on each.
package struct GraphTiles: Sendable {
    package let program: String
    /// The least overlap of two tiles, in pixels, and the most tiles a call.
    package let overlap: Int, most: Int
    /// The planes and the side of a tile, in and out, the graph's: its channels times its frames.
    package let planesIn: Int, sideIn: Int, planesOut: Int, sideOut: Int
    /// The frames of a tile, in and out: 1 but for a video's.
    package let framesIn: Int, framesOut: Int
    /// A tile's input's axes past the batch, the graph's.
    let shapeIn: [Int]
    /// A tile's pixels a side, and the latent's pixels a side.
    package var tile: Int { max(sideIn, sideOut) }
    package var factor: Int { tile / min(sideIn, sideOut) }

    package init(program: String, overlap: Int, most: Int) throws {
        (self.program, self.overlap, self.most) = (program, overlap, most)
        let traced = try GraphTraced(try PublishedGraph.named(program), sizes: ["tiles": 1])
        let input = try traced.shape(traced.inputs[0]), output = try traced.shape(traced.outputs[0].value)
        guard [4, 5].contains(input.count), output.count == input.count, input[input.count - 2] == input.last!, output[output.count - 2] == output.last!,
              max(input.last!, output.last!) % min(input.last!, output.last!) == 0 else {
            throw ProgramError("\(program): tiles of \(input) to \(output)")
        }
        let planes = { (shape: [Int]) in shape.dropFirst().dropLast(2).reduce(1, *) }
        (planesIn, sideIn, planesOut, sideOut) = (planes(input), input.last!, planes(output), output.last!)
        (framesIn, framesOut) = input.count == 5 ? (input[2], output[2]) : (1, 1)
        shapeIn = Array(input.dropFirst())
    }

    /// **The tiles of a picture `height × width`** (pixels) as this program lays them.
    package func tiling(height: Int, width: Int) -> Tiling { Tiling(height: height, width: width, tile: tile, overlap: overlap, step: factor) }

    /// **The program at a batch of `tiles`**, its weights in `file`.
    package struct Traced: @unchecked Sendable {
        let tiles: GraphTiles
        let traced: GraphTraced
        let file: SafeTensors
        var batch: Int { traced.sizes["tiles"]! }
    }

    /// The program traced at `batch` tiles a call, the weights at `path`.
    package func traced(path: String, batch: Int) throws -> Traced {
        let file = try SafeTensors.vae(path, renaming: PublishedGraph.otherNames(program))
        return Traced(tiles: self, traced: try GraphTraced(try PublishedGraph.named(program), sizes: ["tiles": batch], files: [file]), file: file)
    }

    /// **What the CPU holds beside the stage** for a picture of `tiling`, in floats: the plane in, a batch of tiles in
    /// (f64), two rows of tiles out as given and a batch's as the run reads them back (a tile blends with the one above
    /// and the one on its left), the plane out. Made before the stage's plan, so that its floor counts it.
    func held(_ tiling: Tiling, batch: Int) -> Int {
        let (inCell, outCell) = (tile / sideIn, tile / sideOut), area = tiling.height * tiling.width
        return planesIn * area / (inCell * inCell) + 2 * batch * planesIn * sideIn * sideIn
            + (2 * tiling.across + batch) * planesOut * sideOut * sideOut + planesOut * area / (outCell * outCell)
    }

    /// **Whether the program for `tiling` holds under `budget`**, nothing allocated: `OverBudget` otherwise. Over the floor
    /// the process comes back to, plus what the CPU holds beside it and `beside` bytes its caller holds.
    package func admit(_ t: Traced, _ tiling: Tiling, budget: Int, beside: Int = 0) throws {
        try SiliCore.Stage.admit(try t.traced.declaration(program, again: true), files: [t.file], budget: budget,
                                 floor: SiliCore.Stage.restingFloor() + 4 * held(tiling, batch: t.batch) + beside)
    }

    /// What `open` would specialize, nothing allocated.
    package func prepare(_ t: Traced, budget: Int) throws -> [Preparation] {
        try SiliCore.Stage.prepare(try t.traced.declaration(program, again: true), files: [t.file], budget: budget)
    }

    /// **A pass for pictures of `tiling`'s sides**, its buffers made, then its stage opened under `budget`, over `pending`
    /// bytes its caller will hold beside it that are not allocated yet.
    package func open(_ t: Traced, _ tiling: Tiling, budget: Int, pending: Int = 0) async throws -> Pass {
        guard let device = MTLCreateSystemDefaultDevice() else { throw ProgramError("no Metal device") }
        let pass = Pass(t, tiling)
        pass.stage = try await SiliCore.Stage.open(device, try t.traced.declaration(program, again: true), files: [t.file], budget: budget,
                                                   pending: pending)
        return pass
    }

    /// **A pass, its stage open**: run for each picture of its sides. The plane in is its caller's (`held` counts it).
    package final class Pass: @unchecked Sendable {
        let t: Traced
        package let tiling: Tiling
        package fileprivate(set) var stage: SiliCore.Stage!
        private var tiles: [Double], given: [[Float]], out: [Float]

        fileprivate init(_ t: Traced, _ tiling: Tiling) {
            (self.t, self.tiling) = (t, tiling)
            let g = t.tiles, outCell = g.tile / g.sideOut
            tiles = [Double](repeating: 0, count: t.batch * g.planesIn * g.sideIn * g.sideIn)
            given = [[Float]](repeating: [Float](repeating: 0, count: g.planesOut * g.sideOut * g.sideOut), count: 2 * tiling.across)
            out = [Float](repeating: 0, count: g.planesOut * tiling.height * tiling.width / (outCell * outCell))
        }

        /// **The same stage for a picture of other sides**, its own buffers: this pass where the sides are its.
        package func again(_ other: Tiling) -> Pass {
            guard (other.height, other.width) != (tiling.height, tiling.width) else { return self }
            let pass = Pass(t, other)
            pass.stage = stage
            return pass
        }

        /// **The plane in to the plane out**, tile by tile in row-major order, each blended as given; `finish`, on the
        /// plane out in place before it is handed back (the one plane the plan counts: a mapped copy would be a second).
        package func run(_ input: [Float], finish: (inout [Float]) throws -> Void = { _ in }) async throws -> [Float] {
            let g = t.tiles, inCell = g.tile / g.sideIn, count = g.planesIn * tiling.height * tiling.width / (inCell * inCell)
            precondition(input.count == count, "\(t.traced.graph.name): \(input.count) values for a plane of \(count)")
            var next = 0
            while next < tiling.count {
                let last = min(next + t.batch, tiling.count)
                try await call(next..<last, of: input)
                next = last
            }
            try finish(&out)
            return out
        }

        /// Tiles `range` through the graph in one call, the slots past them zeros; then each blended in order.
        private func call(_ range: Range<Int>, of plane: [Float]) async throws {
            let g = t.tiles, (c, s, inCell) = (g.planesIn, g.sideIn, g.tile / g.sideIn), w = tiling.width / inCell, area = tiling.height / inCell * w
            tiles.withUnsafeMutableBufferPointer { z in
                z.update(repeating: 0)
                plane.withUnsafeBufferPointer { l in
                    for (slot, i) in range.enumerated() {
                        let (y0, x0) = tiling.pixelOrigin(i)
                        let (r0, c0) = (y0 / inCell, x0 / inCell)
                        for k in 0..<c {
                            for y in 0..<s {
                                let from = k * area + (r0 + y) * w + c0, into = ((slot * c + k) * s + y) * s
                                for x in 0..<s { z[into + x] = Double(l[from + x]) }
                            }
                        }
                    }
                }
            }
            let z = HostTensor(element: "float32", shape: [t.batch] + g.shapeIn, real: tiles)
            let values = try await t.traced.run(stage, given: [t.traced.inputs[0]: z], files: [t.file])
            guard let y = values[t.traced.outputs[0].name] else { throw ProgramError("\(t.traced.graph.name): no output") }
            let across = tiling.across, n = g.planesOut * g.sideOut * g.sideOut
            for (slot, k) in range.enumerated() {
                let (i, j) = (k / across, k % across), at = (i % 2) * across + j
                given[at].withUnsafeMutableBufferPointer { d in
                    y.withUnsafeBufferPointer { _ = d.update(fromContentsOf: $0[(slot * n)..<((slot + 1) * n)]) }
                }
                let current = given[at]
                tiling.blend(i, j, current: current, above: i > 0 ? given[((i - 1) % 2) * across + j] : current,
                             left: j > 0 ? given[at - 1] : current, planes: g.planesOut, cell: g.tile / g.sideOut, into: &out)
            }
        }
    }
}
