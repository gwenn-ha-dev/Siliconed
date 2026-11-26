import Foundation
import SiliCore

/// **MiniMax-H3-Image's denoiser**: the refined text once a prompt (`H3ImageRefiner`, its stage let go before the DiT
/// opens), then the DiT's session (`H3ImageSession`), one evaluation a step at that step's point of the curve and head.
package final class H3ImageDenoiser {
    let session: H3ImageSession
    let file: SafeTensors
    /// The six steps' points on the curve (`H3ImageTables.curve`), read once.
    let curve: [[Float]]
    /// The refined text's rows (`refined`): a check's (`boundaries`), nil otherwise.
    package let text: [Float]?
    /// The velocity, its storage made before the stage is planned, so that its floor counts it: each evaluation writes
    /// it in place, and its caller holds none past the next.
    private var velocities: [Float]

    /// `hidden`: the encoder's hidden_states[50] `[T, 5120]`. `boundaries`: the functions that write block 0's inner
    /// boundaries loaded too, and the refined text kept (a check's).
    package init(map path: String, hidden: HostTensor, latentHeight: Int, latentWidth: Int, boundaries: Bool = false) throws {
        let file = try MapWeights.dit(path, marker: H3ImageSession.marker)
        self.file = file
        curve = try H3ImageTables.curve(file, sigmas: H3ImageDenoisingModule(map: path).sigmas(steps: 6))
        let budget = MemoryBudget.machineCeiling()
        let rows = try blocking { try await H3ImageRefiner.refine(hidden, file: file) }.rows
        text = boundaries ? rows : nil
        velocities = [Float](repeating: 0, count: LatentSpace.h3Image.channels / 4 * latentHeight * latentWidth)
        let geometry = H3ImageSession.Geometry(latentHeight: latentHeight, latentWidth: latentWidth, text: hidden.shape[0])
        session = try blocking {
            let session = try await H3ImageSession.open(file: file, geometry: geometry, taps: boundaries, budget: budget)
            await session.setText(rows)
            return session
        }
    }

    /// What the DiT is: its arithmetic and its plan under B.
    package var described: String { "\(session.arithmetic), " + session.stage.plan.line }

    /// What a check reads of an evaluation (`H3ImageDiT.Tap`), true values in f32 written into the check's own buffers
    /// (`tapCounts` values each) — made before the DiT is planned, so that its floor counts them.
    package typealias Taps = [H3ImageDiT.Tap: UnsafeMutableBufferPointer<Float>]

    package static func tapCounts(latentHeight: Int, latentWidth: Int, text: Int) -> [H3ImageDiT.Tap: Int] {
        H3ImageSession.tapCounts(H3ImageSession.Geometry(latentHeight: latentHeight, latentWidth: latentWidth, text: text))
    }

    /// Step `step`'s `model_out` for the latent `[24, h, w]`; `taps`, the boundaries a check reads too.
    package func velocity(_ latent: [Float], step: Int, taps: Taps? = nil) throws -> [Float] {
        let s = UncheckedSendable(session), t = UncheckedSendable(taps), e = curve[step]
        try velocities.withUnsafeMutableBufferPointer { v in
            let out = UncheckedSendable(v)
            try blocking { try await s.value.evaluate(latent, step: step, curve: e, into: out.value, taps: t.value) }
        }
        return velocities
    }

    /// One cycle of its block an evaluation.
    package func expect(evaluations: Int) { session.block.expect(cycles: evaluations) }

    /// Everything let go.
    package func close() { session.close() }
}
