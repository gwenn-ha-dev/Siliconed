import Foundation
import SiliCore

/// **A one-step restorer drawn from its graph**: a DiT that reads a degraded tile's latent and nothing else — no text, no
/// noise, no seed —, its strength a line of tables its file holds (Kandinsky ImageSR 2.0). One evaluation a tile, the tile's
/// size fixed: its block is declared once, whatever the picture and the strength.
///
/// The restored latent is `x − t · v`, `t` the strength's time, `v` what the DiT answers.
package final class GraphRestorer {
    /// What a restorer is, as data: its graph, the product whose element says the int8 codes, the latent's side of a tile,
    /// the times its tables hold, in their order.
    package struct Kind: Sendable {
        package let graph: String, name: String, codes: String, side: Int, times: [Float]
        package init(graph: String, name: String, codes: String, side: Int, times: [Float]) {
            (self.graph, self.name, self.codes, self.side, self.times) = (graph, name, codes, side, times)
        }

        /// The names of the latent, the time's line and the answer.
        var places: (latent: String, line: String, output: String) {
            get throws {
                let g = try PublishedGraph.named(graph)
                guard let v = g.variants.first, v.outputs.count == 1, v.inputs.count == 2, let x = v.inputs.first(where: { g.roles[$0.name] == "latent" }),
                      let t = v.inputs.first(where: { g.roles[$0.name] == "time" }) else { throw Failure("\(graph): not a latent and a time to one answer") }
                return (x.name, t.name, v.outputs[0].name)
            }
        }
    }

    /// **A restorer to open**: its file and its block, drawn at its tile.
    package struct Plan {
        package let kind: Kind
        let file: SafeTensors, drawn: GraphBlock

        package init(_ kind: Kind, path: String) throws {
            self.kind = kind
            file = try MapWeights.dit(path, marker: kind.codes, of: kind.graph)
            drawn = try GraphBlock.drawn(try PublishedGraph.named(kind.graph), sizes: ["height": kind.side, "width": kind.side], once: [], file: file)
        }

        /// The rows of a tile.
        package var rows: Int { drawn.rows }

        private func declaration(_ a: Arithmetic) throws -> Block.Declaration {
            try drawn.declaration("\(kind.name) (\(a), \(drawn.rows) rows)", emission: a.format.emission, element: a.element, sides: [])
        }

        /// **Whether it would hold** under `budget`, `pending` on the floor (`Arithmetic.admit`).
        package func admit(budget: Int, pending: Int = 0) async throws -> Arithmetic.Admitted {
            try await Arithmetic.admit(file: file, codes: kind.codes, budget: budget, pending: pending, declaration)
        }

        /// **The restorer opened** from what `admit` judged.
        package func open(_ admitted: Arithmetic.Admitted, pending: Int = 0) async throws -> GraphRestorer {
            let (block, arithmetic) = try await Arithmetic.block(admitted, pending: pending)
            try await drawn.size(block)
            try await drawn.computeOnce(block)
            return GraphRestorer(kind, block, drawn, arithmetic, try kind.places)
        }
    }

    package let kind: Kind
    package let block: Block
    package let arithmetic: Arithmetic
    package let drawn: GraphBlock
    private let places: (latent: String, line: String, output: String)

    private init(_ kind: Kind, _ block: Block, _ drawn: GraphBlock, _ arithmetic: Arithmetic, _ places: (latent: String, line: String, output: String)) {
        (self.kind, self.block, self.drawn, self.arithmetic, self.places) = (kind, block, drawn, arithmetic, places)
    }

    /// What it computes in, and its plan.
    package var described: String { "\(arithmetic), " + block.stage.plan.line }

    /// **The DiT's answer to a tile's latent** at time `time`, one its tables hold; `after`: what a check reads of the walk.
    package func evaluate(_ latent: [Float], time: Float, after: (GraphBlock.Item) async throws -> Void = { _ in }) async throws -> [Float] {
        guard let line = kind.times.firstIndex(of: time) else { throw Failure("\(kind.name): no time \(time) in its tables") }
        try await drawn.step(block, given: [places.line: HostTensor(element: "int32", shape: [1], real: [Double(line)])])
        let x = await block.pointer(places.latent)
        _ = latent.withUnsafeBytes { memcpy(x, $0.baseAddress!, $0.count) }
        try await drawn.walk(block, once: false, after: after)
        let y = await block.pointer(places.output).assumingMemoryBound(to: Float.self)
        return Array(UnsafeBufferPointer(start: y, count: latent.count))
    }

    /// **A tile's latent restored**: `x − t · v`.
    package func restored(_ latent: [Float], time: Float) async throws -> [Float] {
        let v = try await evaluate(latent, time: time)
        return zip(latent, v).map { $0 - time * $1 }
    }

    /// Everything let go, and the footprint waited for (`Stage.close`).
    @discardableResult
    package func close() async -> SiliCore.Stage.Settled { await block.close() }
}
