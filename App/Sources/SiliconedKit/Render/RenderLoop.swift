import Foundation
import SiliCore

/// **The render every family runs**: the stages announced and timed, the text and the image stage once a batch, one
/// DiT for the batch and an image a cell (`Request.Cell`) — its seed's noise, its strength's start, its solver's walk, a
/// step's event and preview, the cancellation read at every one —, the DiT let go, one decoder for the batch, the
/// pictures checked and handed back.
///
/// **The sampler stays on the CPU, between two runs**: the four solvers, the previews and the
/// cancellation read the latent at every step, and a step is a few vector operations on the latent's floats against
/// seconds of evaluation. **A session opens beside the one before it where B holds both** (`Stage.beside`): the DiT
/// beside the family's last stage before it, the decoder beside the DiT's last evaluation, the DiT let go behind it;
/// after it otherwise, as alone.
package enum RenderLoop {
    /// **What a check reads of a render's walk, and gives it** (`silicheck <family> trajectory`): at each step, the
    /// latent to evaluate in place of the walk's (the reference's own at that step, `given`), then what the step was —
    /// its σ, the latent the walk had reached (the first step's is the seed's noise), the derivative the DiT gave. The
    /// render's own session evaluates it: its arithmetic, its ANE's share, its time and sign.
    package final class Probe: @unchecked Sendable {
        package struct Step { package let sigma: Float, walked: [Float], derivative: [Float] }
        let given: (Int) -> [Float]?
        package private(set) var steps: [Step] = []
        package init(given: @escaping (Int) -> [Float]?) { self.given = given }
        func record(_ step: Step) { steps.append(step) }
    }

    /// The probe of the render under way, a check's only.
    @TaskLocal package static var probe: Probe?

    /// **A family's render** (`FamilyTraits.render`): its part made of the request (`RenderParts.init`), then `run`. It
    /// returns no image: each is handed over by its event, and let go.
    package static func render<Parts: RenderParts>(
        _ parts: Parts.Type
    ) -> @Sendable (Request, [Admission], [Request.Cell], Model, Cancellation?, @escaping @Sendable (Engine.Event) -> Void) async throws -> Void {
        { request, admitted, cells, model, cancellation, emit in
            try await run(Parts.self, request, admitted, cells: cells, model: model, cancellation: cancellation, emit: emit)
        }
    }

    /// **What the queue judges of a request before it** (`FamilyTraits.admit`): the family's own `admit`.
    package static func admission<Parts: RenderParts>(_ parts: Parts.Type) -> @Sendable (RequestOutline, Model) throws -> Void {
        { outline, model in try Parts.admit(outline, model: model) }
    }

    /// **What a family's render of `request` would specialize** (`FamilyTraits.prepare`): its part made as the render
    /// makes it, the prompt tokenized, then each stage at the shapes the render opens it — its own (`RenderParts.prepare`),
    /// then the decoder.
    package static func preparation<Parts: RenderParts>(
        _ parts: Parts.Type
    ) -> @Sendable (Request, Admission, Model) throws -> [Preparation] {
        { request, admitted, model in
            var parts = try Parts(request, admitted, model: model)
            _ = try parts.tokens()
            return try parts.prepare(height: admitted.height, width: admitted.width)
                + parts.prepareDecoder(height: admitted.height, width: admitted.width, budget: MemoryBudget.machineCeiling())
        }
    }

    /// `admitted`: each cell's admission, in their order — one grid and one schedule for them all (the cells differ by
    /// seed, solver and strength only), a start and a plan each. **An image lives for its event only** (`Engine.Event.image`):
    /// a batch's kept until its end would stand outside every stage's plan, 12 MB each at 1024².
    package static func run<Parts: RenderParts>(_: Parts.Type, _ request: Request, _ admitted: [Admission], cells: [Request.Cell], model: Model,
                                                cancellation: Cancellation?, emit: (Engine.Event) -> Void) async throws {
        var parts = try Parts(request, admitted[0], model: model)
        let chain = model.chain, denoising = chain.denoising
        let space = denoising.space
        let (height, width, steps) = (admitted[0].height, admitted[0].width, admitted[0].steps)
        let totalStart = Date(), faults = GPUFault.count
        // A decoding taken again (`keeping`): the latents its DiT left, decoded alone.
        if let kept = taken {
            let decoder = try await judged(hash: { try await Preflight.shared(model, cancellation: cancellation) { emit(.warning($0)) } }) {
                try await parts.measureFormats()
                return try parts.admitDecoder(height: height, width: width, budget: MemoryBudget.machineCeiling())
            }
            try await decode(parts, kept, request, admitted, cells: cells, model: model, faults: faults, cancellation: cancellation, emit: emit) {
                try await DecoderSession<Parts.Decoder>(decoder)
            }
            return
        }
        emit(.start(Engine.Plan(images: admitted.map(\.plan), stages: parts.encodes ? [.text, .image, .denoising, .decoding] : [.text, .denoising, .decoding])))

        // ── the text, once ──
        try cancellation.check()
        emit(.stage(.text, image: 0))
        var timings = Engine.Timings()
        let schedule = denoising.sigmas(steps: steps, height: height * space.factor, width: width * space.factor)
        // A walk a stream, each over its own values of the latent and on its own σ.
        let streams = try parts.streams(space, height: height, width: width, schedule: schedule)
        let count = streams.reduce(0) { $0 + $1.count }
        let host = held(values: count, request: request, cells: cells, encodes: parts.encodes)
        // **The DiT and the decoder judged under B before any computation**, each on the floor the process comes back to,
        // once the tokens give the DiT its shapes: a render refused now, not after its text's minutes. The DiT by a task
        // of its own, its functions built and named while the decoder is judged here: what its opening opens, nothing
        // built twice. Then the shared files hashed (`judged`).
        let textStart = Date()
        let (tokens, decoder, judged) = try await judged(hash: { try await Preflight.shared(model, cancellation: cancellation) { emit(.warning($0)) } }) {
            let tokens = try parts.tokens()
            timings.tokenizer = Date().timeIntervalSince(textStart)
            try cancellation.check()
            try await parts.measureFormats()
            let judging = Beside<Parts.Judged>(nil) { [p = UncheckedSendable(parts)] in
                try await p.value.admitDenoiser(height: height, width: width, pending: host)
            }
            let decoder: Parts.Decoder.Admitted
            do {
                decoder = try parts.admitDecoder(height: height, width: width, budget: MemoryBudget.machineCeiling())
            } catch {
                await judging.join()
                throw error
            }
            return (tokens, decoder, try await judging.get())
        }
        // The DiT opened from its judgment on, by a task of its own: its memory beside the family's last stage before it
        // where B holds both (`Stage.Ahead`), after it otherwise. A render that fails meanwhile stops it and waits for it:
        // nothing of it outlives the render. The decoder's judgment opened beside the DiT's last step.
        let ahead = Stage.Ahead()
        let opening = parts.opensAhead ? Beside<any RenderDenoiser>(ahead) { [p = UncheckedSendable(parts), j = UncheckedSendable(judged)] in
            try await p.value.denoiser(j.value, height: height, width: width, pending: host)
        } : nil
        // A cancellation stops the opening at once, wherever the loop is: neither the wait for the DiT (`get`) nor the
        // render's end (`join`) waits for its compilations.
        if let opening { cancellation?.whenCancelled { opening.cancel() } }
        var decoding: Beside<DecoderSession<Parts.Decoder>>?
        // The DiT's close, by a task of its own once its last evaluation is done.
        var leaving: Task<Void, Never>?
        defer {
            ahead.end(cancelled: true)
            await opening?.join()
            await decoding?.join()
            await leaving?.value
        }
        let encoderStart = Date()
        let cached = try await parts.encode(ahead: opening != nil && !parts.encodes ? ahead : nil)
        timings.encoder = Date().timeIntervalSince(encoderStart)
        timings.text = timings.tokenizer + timings.encoder
        emit(.text(tokens: tokens, tokenizer: timings.tokenizer, encoder: timings.encoder, cached: cached))

        // ── the image stage, once: the DiT opens beside it, as beside the text without one ──
        var origin: Latent?
        if parts.encodes {
            try cancellation.check()
            emit(.stage(.image, image: 0))
            let encodingStart = Date()
            origin = try await parts.image(ahead: opening != nil ? ahead : nil)
            timings.encoding = Date().timeIntervalSince(encodingStart)
            emit(.encoding(seconds: timings.encoding))
        }
        // No stage comes now: a DiT still waiting for one opens alone.
        ahead.end()

        // ── the denoising, image by image, one DiT session for the batch ──
        try cancellation.check()
        emit(.stage(.denoising, image: 0))
        let ditStart = Date()
        var dit: (any RenderDenoiser)? = if let opening { try await opening.get(cancellation) } else {
            try await parts.denoiser(judged, height: height, width: width, pending: host)
        }
        try await parts.give(dit!)
        var pending: [KeptLatents.Image] = []
        var imageStart = totalStart
        for (n, cell) in cells.enumerated() {
            let (seed, solver, start, plan) = (cell.seed, cell.solver, admitted[n].start, admitted[n].plan)
            // The evaluations of the cells after this one: what the DiT weighs a move of the ANE's share against.
            let after = admitted[(n + 1)...].reduce(0) { $0 + $1.plan.evaluations }
            try cancellation.check()
            if n > 0 { timings = Engine.Timings(); imageStart = Date() }
            try await parts.begin(dit!, seed: seed)
            let noise = Variation.noise(seed: seed, request.variations) { parts.noise(space, height: height, width: width, seed: $0) }
            precondition(noise.count == count, "the noise: \(noise.count) values for streams of \(count)")
            // img2img: σ_s · ε + (1 − σ_s) · z₀ at the first step run, then the txt2img schedule from there, unchanged.
            var latent = origin.map {
                Latent.start(image: $0, noise: Latent(space: space, height: height, width: width, values: noise), sigma: schedule[start]).values
            } ?? noise
            if n > 0 { emit(.stage(.denoising, image: n)) }
            let denoisingStart = n == 0 ? ditStart : Date()
            let walks = StreamWalks(streams, solver: solver, start: start, seed: seed)
            var done = 0
            for step in start..<(schedule.count - 1) {
                try cancellation.check()
                // The decoder opened beside the batch's last evaluation, where B holds both (`Stage.Ahead.open`) — not
                // for a batch already lost: no image waits for it, and the last latent is not finite.
                if n == cells.count - 1 && step == schedule.count - 2 && (!pending.isEmpty || FiniteImage.isFinite(latent)) {
                    let beside = Stage.Ahead()
                    beside.open()
                    decoding = Beside(beside) { try await DecoderSession<Parts.Decoder>(decoder) }
                }
                let stepStart = Date()
                dit!.expect(evaluations: plan.evaluations - done + after)
                let walked = probe.map { _ in latent }
                if let given = probe?.given(step) {
                    precondition(given.count == count, "a check's latent: \(given.count) values for streams of \(count)")
                    latent = given
                }
                let derivative = try await walks.derivative(dit!, latent, step: step)
                if let walked { probe?.record(Probe.Step(sigma: schedule[step], walked: walked, derivative: derivative)) }
                walks.step(&latent, derivative: derivative)
                done += 1
                emit(.step(image: n, index: done, total: plan.evaluations, sigma: schedule[step],
                           seconds: Date().timeIntervalSince(stepStart), latentGridHeight: height, latentGridWidth: width))
                if request.previews {
                    let projection = space.preview
                    let (ph, pw) = (height * projection.cell, width * projection.cell)
                    // The first stream's frames: a video's latent is `[channels, frames, h, w]`, an image's one frame.
                    let frames = max(1, streams[0].count / (projection.channels * ph * pw))
                    let rgba = derivative.withUnsafeBufferPointer { v in
                        if let estimate = walks.estimate {
                            return projection.apply(x: estimate, v: v.baseAddress!, sigma: 0, height: ph, width: pw, frames: frames)
                        }
                        return latent.withUnsafeBufferPointer {
                            projection.apply(x: $0.baseAddress!, v: v.baseAddress!, sigma: schedule[step + 1], height: ph, width: pw, frames: frames)
                        }
                    }
                    emit(.preview(Engine.Preview(image: n, index: done, total: plan.evaluations, height: ph, width: pw, rgba: rgba)))
                }
            }
            timings.denoising = Date().timeIntervalSince(denoisingStart)
            // A non-finite latent is the DiT's (or what it read), said here: decoded, it would fail at the VAE's stage.
            guard FiniteImage.isFinite(latent) else { emit(.unusable(image: n, stage: .denoising)); continue }
            pending.append(KeptLatents.Image(index: n, latent: latent, timings: timings, elapsed: Date().timeIntervalSince(imageStart)))
        }
        // The DiT closed by a task of its own while the decoder takes the latents (0.13 to 0.32 s, the M1
        // Pro): a decoder opened beside it calls beside its close, one opened after it waits for it.
        if let held = dit.map(UncheckedSendable.init) { leaving = Task { await held.value.close() } }
        dit = nil
        guard !pending.isEmpty else { throw EngineError.nonFiniteImage(stage: .denoising) }
        let kept = KeptLatents(tokens: tokens, images: pending)
        // A net for the fuse alone: a full disk costs the net, not the render.
        if let keeping {
            do { try kept.write(to: keeping) } catch {
                FileHandle.standardError.write(Data("silicore-worker: the latents not kept before their decoding: \(error)\n".utf8))
            }
        }
        // The decoder opened beside stays under the `defer`'s join: a cancellation before its session is taken waits for
        // its opening, which lets it go, rather than leaving it to open past the render.
        let session = decoding
        try await decode(parts, kept, request, admitted, cells: cells, model: model, faults: faults, cancellation: cancellation, emit: emit) {
            if let session { try await session.get() } else { try await DecoderSession<Parts.Decoder>(decoder) }
        }
    }

    /// **The render's judgments under B, then its shared files hashed once** (`hash`: `Preflight.shared`, up to 1.5 GB a
    /// family): a render B refuses (`OverBudget`), or one cancelled, hashes nothing. Any other failure of the judgments —
    /// a file they read, a tokenizer, a decoder's header — hashes them before it goes up, so that a damaged shared file
    /// is removed and said (what `hash` throws) rather than failing every render at the same read.
    static func judged<T>(hash: () async throws -> Void, _ body: () async throws -> T) async throws -> T {
        let value: T
        do {
            value = try await body()
        } catch {
            switch EngineError(error) {
            case .insufficientMemory, .cancelled: throw error
            default:
                try await hash()
                throw error
            }
        }
        try await hash()
        return value
    }

    /// **What the loop holds beside its DiT, in bytes, that its footprint does not show when the DiT is planned**: latents
    /// of `values` floats, the DiT opening before any of them is made (from the tokens on, beside the text) — the seed's
    /// noise and the latent it walks, the derivative a step hands back (an upper bound: a family whose DiT negates its
    /// velocities in their own storage, counted on its floor, hands none of its own), the solver's pages
    /// (`Solver.history`, the most a cell's solver keeps), the latents of the batch's images already denoised, waiting for the decoder, the image to start
    /// from where the render encodes one, and a variation's second draw while the noise is mixed. At MiniMax H3's largest
    /// frames a latent is 14.3 MB: a few of them are past the stage's margin.
    static func held(values: Int, request: Request, cells: [Request.Cell], encodes: Bool) -> Int {
        let latents = 3 + cells.map(\.solver.history).max()! + (cells.count - 1) + (encodes ? 1 : 0)
            + (request.variations.contains { $0.effectiveStrength > 0 } ? 1 : 0)
        return latents * values * MemoryLayout<Float>.size
    }

    /// **Where the worker's render keeps its latents between its DiT and its decoder** (`RenderOrder.keeping`), the
    /// render's own file, nil outside the worker. The fuse stops the process the moment it passes B, and a decoder that
    /// passes it would lose the DiT's minutes with it: the next worker, handed the same call, finds them here and decodes
    /// them alone (`EngineWorker`), in a form that holds (the fuse marked the one it stopped under, `ThisMac.fuse`).
    /// Each image leaves the file once handed over. Set by the worker for each call, which runs one at a time.
    nonisolated(unsafe) package static var keeping: URL?

    /// The latents a worker before left for this render, `nil` for a render from its start.
    static var taken: KeptLatents? { keeping.flatMap(KeptLatents.read) }

    /// **The decoding, image by image, one decoder session**: the latents of `kept`, those its file still holds when
    /// taken again (`keeping`), by the decoder `judged` (`RenderParts.admitDecoder`). No image is handed over once the GPU
    /// failed a call of the render, begun at `faults` (`GPUFault`): it would be wrong, and look whole.
    private static func decode<Parts: RenderParts>(_ parts: Parts, _ kept: KeptLatents,
                                                   _ request: Request, _ admitted: [Admission],
                                                   cells: [Request.Cell], model: Model, faults: Int, cancellation: Cancellation?,
                                                   emit: (Engine.Event) -> Void,
                                                   session: () async throws -> DecoderSession<Parts.Decoder>) async throws {
        let denoising = model.chain.denoising, space = denoising.space
        let (height, width, steps, tokens) = (admitted[0].height, admitted[0].width, admitted[0].steps, kept.tokens)
        var left = kept
        let pending = kept.images
        // Never empty: `run` decodes only once a latent came out finite, and the worker hands a render on to the next
        // worker only while its file still holds a latent (`EngineWorker.Pending.handedOn`).
        precondition(!pending.isEmpty, "a decoding with no latent to decode")
        let first = pending[0]

        // Announced before its session is planned: the plan's seconds are the first image's decoding.
        try cancellation.check()
        emit(.stage(.decoding, image: first.index))
        var decodingStart = Date()
        let decoder = try await session()
        if let warning = decoder.warning { emit(.warning(warning)) }
        var delivered = false
        for (k, image) in pending.enumerated() {
            let n = image.index
            if k > 0 {
                try cancellation.check()
                emit(.stage(.decoding, image: n))
                decodingStart = Date()
            }
            let decoded: Decoded?
            do { decoded = try await decoder.decoded(parts.decoderInput(image.latent), cancellation: cancellation) } catch is FiniteImage.Lost { decoded = nil }
            try await GPUFault.check(since: faults)
            var t = image.timings
            t.decoding = Date().timeIntervalSince(decodingStart)
            t.total = image.elapsed + t.decoding
            emit(.decoding(seconds: t.decoding))
            defer { left.hand(n, to: keeping) }
            guard let decoded else { emit(.unusable(image: n, stage: .decoding)); continue }
            let plan = admitted[n].plan
            var render = Engine.Render(
                model: denoising.model, prompt: request.prompt, seed: cells[n].seed, steps: steps, loras: request.loras,
                image: ImageRGB(pixels: parts.picture(decoded.pixels), height: space.factor * height, width: space.factor * width),
                evaluations: plan.evaluations, startStep: plan.startStep, startSigma: plan.startSigma,
                timings: t, footprints: Engine.Footprints(), tokens: tokens, solver: cells[n].solver,
                variations: request.variations.filter { $0.effectiveStrength > 0 }, modelName: model.card.name,
                isImportedModel: model.card.isImported)
            render.movie = decoded.movie
            render.guidance = request.guidance ?? denoising.defaultGuidance
            emit(.image(index: n, render))
            delivered = true
        }
        if !delivered && kept.handed == 0 { throw EngineError.nonFiniteImage(stage: .decoding) }
    }
}

/// **A piece of the render by a task of its own** (`RenderLoop`): the DiT judged beside the decoder's judgment, the DiT
/// opened beside the text, the decoder beside the DiT's last evaluation, each opening under the opening ahead it binds
/// (`Stage.ahead`; none for a judgment). Its result taken once (`get`), or waited for and let go (`join`, a render that
/// fails meanwhile): nothing holds it past then, not even its task.
final class Beside<T>: @unchecked Sendable {
    private var task: Task<Void, Never>?
    /// Written by the task, read once it is done.
    private var result: Result<T, Error>?

    init(_ ahead: Stage.Ahead?, _ body: @escaping @Sendable () async throws -> T) {
        task = Task { [self] in
            do { result = .success(try await Stage.$ahead.withValue(ahead) { try await body() }) } catch { result = .failure(error) }
        }
    }

    /// Its result; a failure under a raised `cancellation` (the task stopped, `cancel`) is the render's cancellation.
    func get(_ cancellation: Cancellation? = nil) async throws -> T {
        await task?.value
        defer { result = nil }
        do { return try result!.get() } catch {
            try cancellation.check()
            throw error
        }
    }

    /// Stops its task: what it opens is let go as its scope unwinds.
    func cancel() { task?.cancel() }

    func join() async {
        await task?.value
        result = nil
    }
}
