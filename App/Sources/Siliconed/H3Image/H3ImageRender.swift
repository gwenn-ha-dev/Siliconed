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
    /// **An image's draws, in the pipeline's order** (`MiniMaxH3ImageEditVaeEncoderStep`, then `prepare_latents`, then
    /// `MiniMaxH3ImageEditPrepareReferenceLatentsStep`): each reference's posterior sample off the request's generator
    /// (its moments' whole grid, then cut to patches), the image's noise `[24, h, w]`, each reference's noise on its cut
    /// grid. `conditions`: each reference noised to 0.999 (`MiniMaxH3Block.noised`), what the DiT holds.
    static func drawn(seed: UInt64, moments: [(values: [Float], height: Int, width: Int)], image count: Int) -> (conditions: [[Float]], image: [Float]) {
        var generator = TorchNoise(seed: seed)
        let clean = moments.map { m in
            H3ImageReferences.patched(MiniMaxH3VAEEncoder.sampled(m.values, noise: &generator), height: m.height, width: m.width).latent
        }
        func draw(_ n: Int) -> [Float] {
            var v = [Float](repeating: 0, count: n)
            v.withUnsafeMutableBufferPointer { generator.fill($0.baseAddress!, count: $0.count) }
            return v
        }
        let image = draw(count)
        return (clean.map { MiniMaxH3Block.noised($0, noise: draw($0.count)) }, image)
    }

    /// **MiniMax-H3-Image's part of the render** (`RenderLoop`): the prompt's tokens after an edit's references,
    /// Qwen3-VL-32B's hidden_states[50] (kept by `RenderCache`), the references' moments, the DiT on the VAE's grid with
    /// the references held, the decoder.
    struct Parts: RenderParts {
        typealias Decoder = H3ImageVAEDecoder
        typealias Inputs = RenderInputs<H3ImageTextModule, H3ImageDenoisingModule, NoImageEncoding, H3ImageDecodingModule>
        private let inputs: Inputs
        /// An edit's references: each one's two copies (`H3ImageReferences.copies`), the VAE's cut to whole cells, and the
        /// sides of its condition latent (whole patches); the encoder that reads them.
        private let vae: [(rgb: [UInt8], height: Int, width: Int)], vision: [Qwen3VLImages.RGB8]
        /// The pictures' sides, as the text counts them: the request's, or the workaround's black (`H3ImageReferences.read`).
        private let sides: [(width: Int, height: Int)]
        private let grids: [(height: Int, width: Int)]
        private let encoding: H3ImageEncodingModule?
        private var ids: [Int] = [], hidden: HostTensor?, presentation: MiniMaxH3Text.Presentation?
        /// Each reference's moments `[48, h, w]` (`MiniMaxH3VAEEncoder.moments`), sampled again for each seed (`drawn`).
        private var moments: [(values: [Float], height: Int, width: Int)] = []

        init(_ request: Request, _ admitted: Admission, model: Model) throws {
            inputs = try RenderInputs(request, admitted, model: model)
            let references = H3ImageReferences.read(request.references, workaround: request.workaround)
            sides = references.map { ($0.width, $0.height) }
            encoding = references.isEmpty ? nil : model.chain.encoding as? H3ImageEncodingModule
            guard references.isEmpty || encoding != nil else { throw EngineError.notOnEngine(model: model.identifier) }
            var vae: [(rgb: [UInt8], height: Int, width: Int)] = [], vision: [Qwen3VLImages.RGB8] = []
            for reference in references {
                try H3ImageReferences.check(width: reference.width, height: reference.height)
                let copies = H3ImageReferences.copies(reference.rgb8)
                vae.append(H3ImageReferences.cells(copies.vae))
                // The processor's resize here, not in `encode`: the text counts its slots on this grid (`tokens`).
                vision.append(Qwen3VLImages.fitted(copies.vision))
            }
            grids = vae.map { (height: $0.height / H3ImageReferences.cell / 2 * 2, width: $0.width / H3ImageReferences.cell / 2 * 2) }
            (self.vae, self.vision) = (vae, vision)
        }

        var encodes: Bool { !vae.isEmpty }
        var decoderPath: String { inputs.decoding.path }

        /// The prompt's tokens, after each reference's label and vision block (`text`).
        mutating func tokens() throws -> Int {
            (ids, presentation) = try Self.text(inputs.request.prompt, references: sides, tokenizer: try Tokenizer(directory: inputs.text.tokenizer))
            return ids.count
        }

        static func admit(_ outline: RequestOutline, model: Model) throws {
            let sides = H3ImageReferences.sides(outline)
            for r in sides { try H3ImageReferences.check(width: r.width, height: r.height) }
            _ = try text(outline.prompt, references: sides, tokenizer: try Tokenizer(directory: Inputs.text(of: model).tokenizer))
        }

        /// The identifiers, and the references' presentation when there are some: each one's label and vision block, its
        /// vision copy's grid in patches of 16 (`H3ImageReferences.visionGrid`) — counted on the references' sides alone.
        static func text(_ prompt: String, references: [(width: Int, height: Int)],
                         tokenizer: Tokenizer) throws -> (ids: [Int], presentation: MiniMaxH3Text.Presentation?) {
            guard !references.isEmpty else { return (try MiniMaxH3Text.admitted(prompt, tokenizer: tokenizer), nil) }
            let p = try MiniMaxH3Text.presented(prompt, grids: references.map { H3ImageReferences.visionGrid(width: $0.width, height: $0.height) },
                                                label: .bare, tokenizer: tokenizer)
            return (p.ids, p)
        }

        mutating func encode(ahead: Stage.Ahead?) async throws -> Bool {
            let (ids, map, presentation) = (ids, inputs.text.map, presentation)
            let pictures = try vision.map { try Qwen3VLImages.pixels($0) }
            var key = RenderCache.Key("H3ImageRender.encode")
            try key.file(map)
            key.integers(ids)
            for picture in pictures {
                key.integers([picture.gridHeight, picture.gridWidth])
                key.floats(picture.values)
            }
            let (hidden, cached) = try await RenderCache.conditioning(key, of: inputs.model) {
                guard let presentation else { return try await MiniMaxH3Text.hidden(ids, map: map) }
                guard let hidden = try await MiniMaxH3Text.states(presentation, pictures: pictures, map: map)["hidden"] else {
                    throw ProgramError("h3-image: the encoder gave no hidden state")
                }
                return hidden
            }
            self.hidden = hidden
            return cached
        }

        /// The references' moments, kept for each seed's sample (`begin`): no latent to start from.
        mutating func image(ahead: Stage.Ahead?) async throws -> Latent? {
            guard let path = encoding?.path else { return nil }
            ahead?.next()
            let pictures = vae.map { (MiniMaxH3VAEEncoder.planes(rgb: $0.rgb, height: $0.height, width: $0.width), $0.height, $0.width) }
            let all = try await MiniMaxH3VAEEncoder.moments(pictures, path: path, budget: MemoryBudget.machineCeiling())
            moments = zip(all, vae).map { ($0, $1.height / H3ImageReferences.cell, $1.width / H3ImageReferences.cell) }
            return nil
        }

        /// An image's references sampled and noised by its seed's draws, around the image's noise (`H3ImageRender.drawn`).
        func begin(_ dit: any RenderDenoiser, seed: UInt64) async throws {
            guard !moments.isEmpty else { return }
            // The DiT `denoiser` opened: H3-Image's own, never another's — its references would go unwritten without a word.
            guard let denoiser = dit as? H3ImageDenoiser else { preconditionFailure("h3-image: the references for another DiT") }
            try await denoiser.hold(H3ImageRender.drawn(seed: seed, moments: moments, image: imageValues).conditions)
        }

        /// The image's noise drawn after the references' posteriors: the seed's first draws are theirs.
        func noise(_ space: LatentSpace, height: Int, width: Int, seed: UInt64) -> [Float] {
            guard !moments.isEmpty else { return Latent.noise(space, height: height, width: width, seed: seed).values }
            return H3ImageRender.drawn(seed: seed, moments: moments, image: imageValues).image
        }

        /// The image's latent values, `[24, H/16, W/16]` as `[96, H/32, W/32]`: the draws between the posteriors and the
        /// references' noise.
        private var imageValues: Int { LatentSpace.h3Image.channels * inputs.admitted.height * inputs.admitted.width }

        /// Its text refined before its DiT opens, their stages one after the other.
        var opensAhead: Bool { false }

        /// `height`, `width`: the render's grid (32 px a cell); the DiT's latent is the VAE's, twice as fine.
        func admitDenoiser(height: Int, width: Int, pending: Int) async throws -> Arithmetic.Admitted {
            let geometry = H3ImageSession.Geometry(latentHeight: 2 * height, latentWidth: 2 * width, text: ids.count,
                                                   references: grids.map { .init(height: $0.height, width: $0.width) },
                                                   pictures: presentation?.blocks ?? [])
            return try await H3ImageSession.admit(file: try MapWeights.dit(inputs.denoising.map, marker: H3ImageSession.marker), geometry: geometry,
                                            loras: inputs.loras, budget: MemoryBudget.machineCeiling(), pending: pending)
        }

        func denoiser(_ judged: Arithmetic.Admitted, height: Int, width: Int, pending: Int) async throws -> any RenderDenoiser {
            guard let hidden else { preconditionFailure("the text before the DiT") }
            return try await H3ImageDenoiser(map: inputs.denoising.map, hidden: hidden, loras: inputs.loras, latentHeight: 2 * height, latentWidth: 2 * width,
                                             references: grids, pictures: presentation?.blocks ?? [], pending: pending, admitted: judged)
        }

        /// The refined text given as the DiT opened (`H3ImageDenoiser`).
        func give(_ dit: any RenderDenoiser) throws {}

        func prepare(height: Int, width: Int) throws -> [Preparation] {
            let file = try MapWeights.dit(inputs.denoising.map, marker: H3ImageSession.marker)
            let geometry = H3ImageSession.Geometry(latentHeight: 2 * height, latentWidth: 2 * width, text: ids.count,
                                                   references: grids.map { .init(height: $0.height, width: $0.width) },
                                                   pictures: presentation?.blocks ?? [])
            // The references' tower on each picture's grid, the workaround's black among them: its click compiled it
            // (`contournement-prepare-au-repos`, 04/12/2026: 4.9 MB written at the first click, the form at rest).
            let towers = sides.map { H3ImageReferences.visionGrid(width: $0.width, height: $0.height) }
            return try Qwen3VLVision.prepare(grids: towers, config: .thirtyTwoB, prefix: "visual.", map: inputs.text.map)
                + Qwen3Encoder(config: .miniMaxH3, path: inputs.text.map).prepare(tokens: ids.count)
                + (encoding.map { try MiniMaxH3VAEEncoder.prepare(path: $0.path, budget: MemoryBudget.machineCeiling()) } ?? [])
                + MiniMaxH3Refiner.prepare(rows: ids.count, file: file, loras: inputs.loras, on: .h3Image)
                + H3ImageSession.prepare(file: file, geometry: geometry, loras: inputs.loras, budget: MemoryBudget.machineCeiling())
        }

        /// Judged before the text, as the VAE is: the references' encoder too, which opens after the 32B encoder — a
        /// refusal of it there would come minutes late on a small Mac.
        func admitDecoder(height: Int, width: Int, budget: Int) throws -> H3ImageVAEDecoder.Admitted {
            if let path = encoding?.path { try MiniMaxH3VAEEncoder.admit(path: path, budget: budget) }
            return try H3ImageVAEDecoder.admit(path: decoderPath, latentHeight: height, latentWidth: width, budget: budget)
        }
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

    /// `hidden`: the encoder's hidden_states[50] `[T, 5120]`; `loras`, on the refiner's and the DiT's products. An edit's:
    /// `references`, each reference's latent sides (even), in packed order; `pictures`, the text's vision blocks (rows from
    /// its first). `boundaries`: the functions that write block 0's inner boundaries loaded too, and the refined text kept
    /// (a check's).
    package init(map path: String, hidden: HostTensor, loras: LoRAStack = .none, latentHeight: Int, latentWidth: Int,
                 references: [(height: Int, width: Int)] = [], pictures: [Range<Int>] = [], boundaries: Bool = false, pending: Int = 0, admitted: Arithmetic.Admitted? = nil) async throws {
        let file = try MapWeights.dit(path, marker: H3ImageSession.marker)
        self.file = file
        curve = try MiniMaxH3Curve.curve(file, times: MiniMaxH3Curve.times(H3ImageDenoisingModule(map: path).sigmas(steps: 6)))
        let budget = MemoryBudget.machineCeiling()
        let rows = try await MiniMaxH3Refiner.refine(hidden, file: file, loras: loras, on: .h3Image).rows
        text = boundaries ? rows : nil
        velocities = [Float](repeating: 0, count: LatentSpace.h3Image.channels / 4 * latentHeight * latentWidth)
        let geometry = H3ImageSession.Geometry(latentHeight: latentHeight, latentWidth: latentWidth, text: hidden.shape[0],
                                               references: references.map { .init(height: $0.height, width: $0.width) }, pictures: pictures)
        let held = !references.isEmpty ? try MiniMaxH3Curve.curve(file, times: [MiniMaxH3Block.heldTime])[0] : nil
        let session = try await H3ImageSession.open(file: file, geometry: geometry, loras: loras, taps: boundaries, budget: budget, pending: pending, admitted: admitted)
        await session.setText(rows)
        if let held { await session.setCurve(condition: held) }
        self.session = session
    }

    /// **An edit's references**, each condition latent `[24, h, w]` in packed order already noised (`MiniMaxH3Block.noised`):
    /// held for every evaluation until the next.
    package func hold(_ conditions: [[Float]]) async throws {
        await session.setConditions(conditions)
    }

    /// What the DiT is: its arithmetic and its plan under B.
    package var described: String { "\(session.arithmetic), " + session.stage.plan.line }

    /// What a check reads of an evaluation (`H3ImageDiT.Tap`), true values in f32 written into the check's own buffers
    /// (`tapCounts` values each) — made before the DiT is planned, so that its floor counts them.
    package typealias Taps = [H3ImageDiT.Tap: UnsafeMutableBufferPointer<Float>]

    package static func tapCounts(latentHeight: Int, latentWidth: Int, text: Int, references: [(height: Int, width: Int)] = []) -> [H3ImageDiT.Tap: Int] {
        H3ImageSession.tapCounts(H3ImageSession.Geometry(latentHeight: latentHeight, latentWidth: latentWidth, text: text,
                                                         references: references.map { .init(height: $0.height, width: $0.width) }))
    }

    /// The rows' rotary positions `(t, h, w)` as the reference lays its rows, `[text | references | image]` (a check's).
    package static func positions(latentHeight: Int, latentWidth: Int, text: Int, references: [(height: Int, width: Int)]) -> [(Double, Double, Double)] {
        let g = H3ImageSession.Geometry(latentHeight: latentHeight, latentWidth: latentWidth, text: text,
                                        references: references.map { .init(height: $0.height, width: $0.width) })
        let all = g.positions()
        return Array(all[g.image..<g.sequence] + all[0..<g.image])
    }

    /// Step `step`'s `model_out` for the latent `[24, h, w]`; `taps`, the boundaries a check reads too.
    package func velocity(_ latent: [Float], step: Int, taps: Taps? = nil) async throws -> [Float] {
        try await session.evaluate(latent, step: step, curve: curve[step], into: &velocities, taps: taps)
        return velocities
    }

    package var block: Block { session.block }

    /// Everything let go.
    package func close() async { await session.close() }
}

extension H3ImageDenoiser: BlockDenoiser {
    /// **`−v`**, the step that σ is in the published schedule: the solver's `x += (σᵢ₊₁ − σᵢ) · d` is the scheduler's
    /// `x += (σᵢ − σᵢ₊₁) · v` to the bit. Its σ are the schedule's own: no Detail (`detailBell` nil), Euler alone.
    package func derivative(_ latent: [Float], sigma: Float, solver: Solver, first: Bool) async throws -> [Float] {
        guard let step = H3ImageDenoisingModule.schedule.dropLast().firstIndex(of: sigma) else {
            throw ProgramError("h3-image: σ \(sigma) is not a step of the published schedule")
        }
        // Negated in the velocity's own storage: a `var` copy of it would be one more latent a step, outside the plan.
        _ = try await velocity(latent, step: step)
        velocities.withUnsafeMutableBufferPointer { v in for i in v.indices { v[i] = -v[i] } }
        return velocities
    }
}
