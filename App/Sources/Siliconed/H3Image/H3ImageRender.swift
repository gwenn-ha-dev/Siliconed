import Foundation
import SiliCore

/// **MiniMax-H3-Image's render**: the modular pipeline of diffusers 0.43 (`MiniMaxH3ImageModularPipeline`) in three
/// stages, the sampler Siliconed's own.
///
///     prompt ─ tokenizer, no template ─ ids [T] ─▶ ┌ encoder (Qwen3-VL-32B to layer 50) ┐ ─ hidden [T, 5120]   once a batch
///     hidden ─▶ ┌ refiner ┐ ─ text [T, 5376] ─▶ ┌ DiT session ┐ ─ velocity ─ Euler step (CPU) ─▶ ×6              per image
///     latent [24, H/16, W/16] ─▶ ┌ VAE decoder, tiles of 256 px ┐ ─ pixels [3, H, W]                            per image
///
/// What a port by analogy would miss:
///
///   - **The step is `x += (σᵢ − σᵢ₊₁) · v`**, the velocity toward the data (the scheduler's `step`, in f32): the
///     solver walks `x += (σᵢ₊₁ − σᵢ) · d`, so the DiT hands `d = −v`, the same products to the bit.
///   - **The render's grid is the DiT's, a cell of 32 px** (`LatentSpace.h3Image`, 96 channels), while the noise, the
///     latent and the decoder's input are the VAE's `[24, H/16, W/16]` in planar order: the same count of floats, and the
///     pipeline's noise `randn(1, 24, 1, H/16, W/16)` is the seed's floats in that order. The DiT patches its rows itself.
///   - **The text is the prompt alone**, no template nor special token: its rows are the prompt's tokens.
///   - **Three stages, each planned under B**: the encoder, then the refiner and the DiT after it (the refiner's stage
///     let go before the DiT's opens: `H3ImageDenoiser`), the decoder beside the DiT's last evaluation where B holds both.
package enum H3ImageRender {
    /// **MiniMax-H3-Image's part of the render** (`RenderLoop`): the prompt's tokens, Qwen3-VL-32B's hidden_states[50]
    /// (kept by `RenderCache`), the DiT on the VAE's grid, the decoder.
    struct Parts: RenderParts {
        typealias Decoder = H3ImageVAEDecoder
        private let inputs: RenderInputs<H3ImageTextModule, H3ImageDenoisingModule, NoImageEncoding, H3ImageDecodingModule>
        private var ids: [Int] = [], hidden: HostTensor?

        init(_ request: Request, _ admitted: Admission, model: Model) throws { inputs = try RenderInputs(request, admitted, model: model) }

        var encodes: Bool { false }
        var decoderPath: String { inputs.decoding.path }

        mutating func tokens() throws -> Int {
            ids = try MiniMaxH3Text.admitted(inputs.request.prompt, tokenizer: try Tokenizer(directory: inputs.text.tokenizer))
            return ids.count
        }

        mutating func encode(ahead: Stage.Ahead?) throws -> Bool {
            let (ids, map) = (ids, inputs.text.map)
            var key = RenderCache.Key("H3ImageRender.encode")
            try key.file(map)
            key.integers(ids)
            let (hidden, cached) = try RenderCache.conditioning(key, of: inputs.model) { try H3ImageRender.encode(ids, map: map) }
            self.hidden = hidden
            return cached
        }

        func image(ahead: Stage.Ahead?) throws -> Latent? { nil }

        /// Its text refined before its DiT opens, their stages one after the other.
        var opensAhead: Bool { false }

        /// `height`, `width`: the render's grid (32 px a cell); the DiT's latent is the VAE's, twice as fine.
        func denoiser(height: Int, width: Int) throws -> any RenderDenoiser {
            guard let hidden else { preconditionFailure("the text before the DiT") }
            return try H3ImageDenoiser(map: inputs.denoising.map, hidden: hidden, latentHeight: 2 * height, latentWidth: 2 * width)
        }

        /// The refined text given as the DiT opened (`H3ImageDenoiser`).
        func give(_ dit: any RenderDenoiser) throws {}

        func prepare(height: Int, width: Int) throws -> [Preparation] {
            let file = try MapWeights.dit(inputs.denoising.map, marker: H3ImageSession.marker)
            let geometry = H3ImageSession.Geometry(latentHeight: 2 * height, latentWidth: 2 * width, text: ids.count)
            return try Qwen3Encoder(config: .miniMaxH3, path: inputs.text.map).prepare(tokens: ids.count)
                + MiniMaxH3Refiner.prepare(rows: ids.count, file: file)
                + H3ImageSession.prepare(file: file, geometry: geometry, budget: MemoryBudget.machineCeiling())
        }
    }

    /// **The text**: Qwen3-VL-32B's hidden_states[50] (the output of layer 49, no final norm) over the prompt's tokens,
    /// `[T, 5120]`.
    package static func encode(_ ids: [Int], map path: String) throws -> HostTensor {
        guard let hidden = try Qwen3Encoder(config: .miniMaxH3, path: path).states(ids)["hidden"] else {
            throw ProgramError("h3-image: the encoder gave no hidden state")
        }
        return hidden
    }
}

/// **MiniMax-H3-Image's denoiser**: the refined text once a prompt (`MiniMaxH3Refiner`, its stage let go before the DiT
/// opens), then the DiT's session (`H3ImageSession`), one evaluation a step at that step's point of the curve and head.
package final class H3ImageDenoiser {
    let session: H3ImageSession
    let file: SafeTensors
    /// The six steps' points on the curve (`MiniMaxH3Curve.curve`), read once.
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
        curve = try MiniMaxH3Curve.curve(file, times: MiniMaxH3Curve.times(H3ImageDenoisingModule(map: path).sigmas(steps: 6)))
        let budget = MemoryBudget.machineCeiling()
        let rows = try blocking { try await MiniMaxH3Refiner.refine(hidden, file: file) }.rows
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

extension H3ImageDenoiser: RenderDenoiser {
    /// **`−v`**, the step that σ is in the published schedule: the solver's `x += (σᵢ₊₁ − σᵢ) · d` is the scheduler's
    /// `x += (σᵢ − σᵢ₊₁) · v` to the bit. Its σ are the schedule's own: no Detail (`detailBell` nil), Euler alone.
    package func derivative(_ latent: [Float], sigma: Float, solver: Solver, first: Bool) throws -> [Float] {
        guard let step = H3ImageDenoisingModule.schedule.dropLast().firstIndex(of: sigma) else {
            throw ProgramError("h3-image: σ \(sigma) is not a step of the published schedule")
        }
        var d = try velocity(latent, step: step)
        for i in d.indices { d[i] = -d[i] }
        return d
    }
}
