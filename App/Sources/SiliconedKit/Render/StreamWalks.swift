import Foundation
import SiliCore

/// **A stream of the DiT's latent** (`RenderParts.streams`): its values, and the σ its solver walks — a stream of
/// its own where a model steps two latents on two schedules in one evaluation (a video and its sound).
package struct LatentStream: Sendable, Equatable {
    /// The pipeline's name of its scheduler (`PublishedPipeline.streams`), `""` the render's own.
    package let name: String
    package let count: Int
    /// The full schedule, `steps + 1` values ending in 0.
    package let schedule: [Float]

    package init(_ name: String, count: Int, schedule: [Float]) { (self.name, self.count, self.schedule) = (name, count, schedule) }
}

/// **An image's walk over its latent's streams**: one derivative a step for them all, then each stream stepped by its
/// own `SolverWalk`, on its own σ, over its own values, laid one after the other in the streams' order. What the loop
/// steps an image by, and what a check evaluates a step by.
package struct StreamWalks {
    package let streams: [LatentStream]
    /// The values of every stream.
    package let count: Int
    private let walks: [SolverWalk], solver: Solver, start: Int

    /// `start`: the first step run.
    package init(_ streams: [LatentStream], solver: Solver, start: Int = 0, seed: UInt64) {
        (self.streams, self.solver, self.start) = (streams, solver, start)
        count = streams.reduce(0) { $0 + $1.count }
        walks = streams.map { SolverWalk(solver: solver, schedule: $0.schedule, start: start, count: $0.count, seed: seed) }
    }

    /// The derivative `dit` gives of `latent` at step `step` of the schedules, every stream's.
    package func derivative(_ dit: any RenderDenoiser, _ latent: [Float], step: Int) async throws -> [Float] {
        precondition(latent.count == count, "the latent: \(latent.count) values for streams of \(count)")
        let derivative = try await dit.derivative(latent, streams: streams, step: step, solver: solver, first: step == start)
        precondition(derivative.count == count, "the derivative: \(derivative.count) values for streams of \(count)")
        return derivative
    }

    /// Each stream stepped to its next σ.
    package func step(_ latent: inout [Float], derivative: [Float]) {
        latent.withUnsafeMutableBufferPointer { x in
            derivative.withUnsafeBufferPointer { m in
                var at = 0
                for (stream, walk) in zip(streams, walks) {
                    walk.step(latent: x.baseAddress! + at, derivative: m.baseAddress! + at)
                    at += stream.count
                }
            }
        }
    }

    /// The first stream's estimate of the last step (`SolverWalk.estimate`).
    var estimate: UnsafePointer<Float>? { walks[0].estimate }
}
