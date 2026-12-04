import Accelerate
import Foundation
import SiliCore

/// **Z-Image Turbo's render**: `ZImagePipeline` translated into three stages, the sampler Siliconed's own.
///
///     prompt ─ chat template ─ tokenizer ─ ids [L] ─▶ ┌ encoder session ┐ ─ caps [L, 2560] bf16            once a batch
///     seed ─ torch.randn ─ latent f32 ─▶ ┌ DiT session (one evaluation) ┐ ─ velocity ─ −v ─ solver (CPU) ─▶ ×N   per image
///                                       └ latent → bf16, t_freq (CPU), cos/sin (CPU) ┘
///     latent ─▶ ┌ decoder session ┐ ─ pixels [3, H, W]                                                     per image
///
/// What a port by analogy would miss (`pipeline_z_image.py`, in bf16):
///
///   - **The latent stays f32 between steps**; only the DiT's input is brought to bf16 (`latents.to(transformer.dtype)`),
///     its output widened (`.float()`) and **negated** (`noise_pred = −model_out`) before the scheduler's step in f32.
///   - **The DiT is told the inverted time** `(1000 − σ·1000)/1000` in f32 (`FlowMatchSchedule.modelTime`), or the integer
///     timestep under DPM++ and UniPC (`Solver.integerTimestep`), never `1 − σ`.
///   - **The reference's decoder reads the final latent in bf16** (`latents.to(vae.dtype)`) and scales it there, in
///     bf16; here the latent goes in f32 and is scaled in f32 in the decoder's head (`FluxVAE`).
///   - **The three sessions are each planned under B**, a session opened beside the one before it only where B holds
///     both at their peaks (`RenderLoop`, `Stage.beside`): a plan holds its weights.
///
/// An image to start from is encoded once, before the DiT's session comes (`FluxVAEEncoder`), and mixed with each
/// seed's noise at the first step run.
package enum ZImageRender {
    /// **Z-Image's part of the render** (`RenderLoop`): the chat template and Qwen3-4B's states, Flux's encoder for an
    /// image to start from, the DiT told the inverted time and its velocity negated, Flux's decoder.
    struct Parts: TextParts {
        typealias Decoder = FluxVAEDecoder
        typealias Inputs = RenderInputs<ZImageTextModule, ZImageDenoisingModule, FluxEncodingModule, FluxDecodingModule>
        private let inputs: Inputs
        private var ids: [Int] = []
        private(set) var text: HostTensor?

        init(_ request: Request, _ admitted: Admission, model: Model) throws { inputs = try RenderInputs(request, admitted, model: model) }

        static func admit(_ outline: RequestOutline, model: Model) throws {
            _ = try Tokenizer(directory: Inputs.text(of: model).tokenizer).admitChat(user: outline.prompt)
        }

        var encodes: Bool { inputs.start != nil }
        var decoderPath: String { inputs.decoding.path }

        mutating func tokens() throws -> Int {
            let (ids, promptTokens) = try Tokenizer(directory: inputs.text.tokenizer).admitChat(user: inputs.request.prompt)
            self.ids = ids
            return promptTokens
        }

        mutating func encode(ahead: Stage.Ahead?) async throws -> Bool {
            let (ids, map) = (ids, inputs.text.map)
            var key = RenderCache.Key("ZImageRender.encode")
            try key.file(map)
            key.integers(ids)
            let (text, cached) = try await RenderCache.conditioning(key, of: inputs.model) {
                // Its one stage, the DiT opening beside it.
                ahead?.next()
                return try await ZImageRender.encode(ids, map: map)
            }
            self.text = text
            return cached
        }

        func image(ahead: Stage.Ahead?) async throws -> Latent? { try await inputs.image(ahead: ahead) { try await FluxVAEEncoder.latent(of: $0, path: $1.path) } }

        func admitDenoiser(height: Int, width: Int, pending: Int) async throws -> Arithmetic.Admitted {
            let geometry = try ZImageTransformer.Geometry(latentHeight: height, latentWidth: width, capLength: ids.count)
            return try await ZImageTransformer.admit(file: try ZImageDiT.file(inputs.denoising.map), geometry: geometry, loras: inputs.loras, pending: pending)
        }

        func denoiser(_ judged: Arithmetic.Admitted, height: Int, width: Int, pending: Int) async throws -> any RenderDenoiser {
            try await Denoiser(map: inputs.denoising.map, loras: inputs.loras, latentHeight: height, latentWidth: width, capLength: ids.count,
                               pending: pending, admitted: judged)
        }

        func prepare(height: Int, width: Int) throws -> [Preparation] {
            let geometry = try ZImageTransformer.Geometry(latentHeight: height, latentWidth: width, capLength: ids.count)
            return try Qwen3Encoder(config: .zImage, path: inputs.text.map).prepare(tokens: ids.count)
                + (inputs.start.map { try FluxVAEEncoder.prepare(height: $0.image.height, width: $0.image.width, path: $0.encoding.path) } ?? [])
                + ZImageTransformer.prepare(file: try ZImageDiT.file(inputs.denoising.map), geometry: geometry, loras: inputs.loras)
        }
    }

    /// **What the DiT is told**: the inverted time `(1000 − σ·1000)/1000` in f32 (`FlowMatchSchedule.modelTime`), or the
    /// integer timestep's under DPM++ and UniPC.
    package static func modelTime(sigma: Float, solver: Solver, first: Bool) -> Float {
        solver.integerTimestep(sigma, first: first).map { Float(1000 - $0) / 1000 } ?? FlowMatchSchedule.modelTime(sigma: sigma)
    }

    // MARK: - The three stages

    /// **The text**: the encoder over the real tokens, `hidden_states[-2]` back as bf16 values, `[L, 2560]`.
    package static func encode(_ ids: [Int], map path: String) async throws -> HostTensor {
        guard let caps = try await Qwen3Encoder(config: .zImage, path: path).states(ids)["hidden"] else {
            throw ProgramError("the encoder gave no hidden states")
        }
        return caps
    }

    /// **One DiT evaluation**, opened once for a batch: its stage planned under B (`ZImageTransformer.open`), the
    /// caption refined at the first evaluation, the latent and the time's sinusoid given at each. The arithmetic is the
    /// map's and the Neural Engine switch's (`ZImageTransformer.arithmetic`). Let go with it (`Stage.close`).
    package final class Denoiser {
        package var text: HostTensor?
        let dit: ZImageTransformer
        private var prompted = false

        package init(map path: String, loras: LoRAStack = .none, latentHeight: Int, latentWidth: Int, capLength: Int, pending: Int = 0, admitted: Arithmetic.Admitted? = nil) async throws {
            let file = try ZImageDiT.file(path)
            let geometry = try ZImageTransformer.Geometry(latentHeight: latentHeight, latentWidth: latentWidth, capLength: capLength)
            dit = try await ZImageTransformer.open(file: file, geometry: geometry, loras: loras, pending: pending, admitted: admitted)
        }

        /// What the DiT is: its arithmetic and its plan under B.
        package var described: String { "\(dit.arithmetic), " + dit.stage.plan.line }

        /// What a check reads of an evaluation: the oracle's boundaries (`ZImageDiT.Tap`), true values in f32, written
        /// as they pass into the check's buffers (`tapCounts` values each, made before the DiT is planned: its floor
        /// counts them) — the caption's at the first evaluation.
        package typealias Taps = [ZImageDiT.Tap: UnsafeMutableBufferPointer<Float>]

        /// Each boundary's values for a latent `[16, h, w]` and a caption of `capLength` tokens.
        package static func tapCounts(latentHeight: Int, latentWidth: Int, capLength: Int) throws -> [ZImageDiT.Tap: Int] {
            ZImageTransformer.tapCounts(try ZImageTransformer.Geometry(latentHeight: latentHeight, latentWidth: latentWidth, capLength: capLength))
        }

        /// `model_out` for the latent `[16, h, w]` at the told time, widened to f32 (not yet negated).
        package func velocity(_ latent: [Float], time: Float, taps: Taps? = nil) async throws -> [Float] {
            let dit = dit
            if !prompted {
                guard let text else { preconditionFailure("the caption before the first evaluation") }
                try await dit.prompt(text.floats, taps: taps)
                prompted = true
            }
            return try await dit.evaluate(latent, time: time, taps: taps)
        }
    }
}

extension ZImageRender.Denoiser: BlockDenoiser, TextDenoiser {
    /// The pipeline's `noise_pred = −model_out`, at the told time (`ZImageRender.modelTime`).
    package func derivative(_ latent: [Float], sigma: Float, solver: Solver, first: Bool) async throws -> [Float] {
        var negated = try await velocity(latent, time: ZImageRender.modelTime(sigma: sigma, solver: solver, first: first))
        vDSP.multiply(-1, negated, result: &negated)
        return negated
    }

    package var block: Block { dit.block }
}
