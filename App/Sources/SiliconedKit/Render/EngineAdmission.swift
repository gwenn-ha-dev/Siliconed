import Foundation

/// **What a request is, once the chain has judged it — before any computation, any memory and any file.**
/// Pure: a request and a chain go in; the grid in latent cells, the steps and the starting step and the denoiser's plan
/// come out, each **resolved here once**.
///
///     refusals, in this order    empty prompt · steps outside 1…maximumSteps · img2img (encoder, strength) · last image ·
///                                references ·
///                                the denoiser's own `check` · guidance · solver · a strength that leaves no evaluation
///     then                       the plan (`DenoisingModule.plan`)
///
/// A request the model cannot render is refused for what it is, not for its memory: the preflight (`Preflight`) comes after.
package struct Admission: Sendable {
    package let space: LatentSpace
    /// The latent grid (`request` pixels over the space's factor).
    package let height: Int, width: Int
    package let steps: Int
    /// The guidance scale the steps combine at (`DenoisingModule.guidance`): nil, one call a step.
    package let guidance: Double?
    /// The first step executed (0 in txt2img).
    package let start: Int
    package let plan: DenoisingPlan

    package static func judge(_ request: Request, chain: Chain) throws -> Admission {
        try judge(RequestOutline(request), steps: request.steps, guidance: request.guidance, cell: request.cell, chain: chain)
    }

    /// The judgment itself, on what it reads of a request: its outline (a picture only by its presence and its count),
    /// its steps and its guidance (`nil`: the denoiser's), its cell's solver and strength — the seed is not judged.
    package static func judge(_ outline: RequestOutline, steps: Int?, guidance: Double? = nil, cell: Request.Cell, chain: Chain) throws -> Admission {
        guard !outline.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw Request.Failure.emptyPrompt
        }
        let denoising = chain.denoising, space = denoising.space
        let height = outline.height / space.factor, width = outline.width / space.factor
        let steps = steps ?? denoising.defaultSteps
        guard (1...Request.maximumSteps).contains(steps) else { throw Request.Failure.steps(steps) }
        // **img2img is judged before any computation, too**: an out-of-range strength, a chain
        // without an encoder, a strength that leaves no evaluation all throw here.
        var start = 0
        if outline.start != nil {
            guard chain.encoding != nil else { throw Strength.Failure.withoutEncoder(model: denoising.model) }
            // A frame the denoiser holds has no strength: every step runs (`DenoisingModule.holdsStartImage`).
            if !denoising.holdsStartImage {
                guard cell.strength > 0, cell.strength <= 1 else { throw Strength.Failure.outOfBounds(cell.strength) }
                start = Strength.startStep(steps: steps, strength: cell.strength)
            }
        }
        // A last frame, only where the denoiser holds its frames, from the same encoder.
        if outline.last != nil {
            guard chain.encoding != nil, denoising.holdsStartImage else { throw Request.Failure.lastImage(model: denoising.model) }
        }
        if !outline.references.isEmpty {
            guard chain.encoding != nil, denoising.readsReferences else { throw Request.Failure.references(model: denoising.model) }
        }
        try denoising.check(steps: steps, startImage: outline.start != nil)
        let guidance = try denoising.guidance(guidance)
        guard denoising.solvers.contains(cell.solver) else {
            throw Request.Failure.solver(cell.solver, model: denoising.model)
        }
        let plan = denoising.plan(height: height, width: width, steps: steps, start: start)
        guard plan.evaluations > 0 else {
            // The floor: the last start that keeps an evaluation, `d`, is reached as soon as
            // `N − N·s < d + 1`, i.e. `s > (N − d − 1)/N`.
            let last = (0..<steps).last {
                denoising.plan(height: height, width: width, steps: steps, start: $0).evaluations > 0
            } ?? 0
            throw Strength.Failure.noEvaluation(strength: cell.strength, steps: steps,
                                                floor: Double(steps - last - 1) / Double(steps))
        }
        return Admission(space: space, height: height, width: width, steps: steps, guidance: guidance, start: start, plan: plan)
    }
}

/// **A request before its pictures are decoded**: its prompt, its canvas, and the sides of each picture it brings — what
/// the queue judges (`Admission.outline`), by the rules its render applies (`FamilyTraits.admit`).
package struct RequestOutline: Sendable, Equatable, Hashable {
    package struct Side: Sendable, Equatable, Hashable {
        package let width: Int, height: Int
        package init(width: Int, height: Int) { (self.width, self.height) = (width, height) }
    }
    package var prompt: String
    package var width: Int, height: Int
    /// An edit's references, in their order.
    package var references: [Side]
    /// The image to start from, a video's last frame.
    package var start: Side?, last: Side?
    /// The family's workaround asked (`Request.workaround`).
    package var workaround: Bool
    /// A video's frames asked (`Request.videoFrames`).
    package var videoFrames: Int?

    package init(_ prompt: String, width: Int, height: Int, references: [Side] = [], start: Side? = nil, last: Side? = nil,
                 workaround: Bool = false, videoFrames: Int? = nil) {
        (self.prompt, self.width, self.height, self.references, self.start, self.last) = (prompt, width, height, references, start, last)
        (self.workaround, self.videoFrames) = (workaround, videoFrames)
    }

    /// `request`'s outline: its pictures by their sides.
    package init(_ request: Request) {
        func side(_ image: ImageRGB) -> Side { Side(width: image.width, height: image.height) }
        self.init(request.prompt, width: request.width, height: request.height, references: request.references.map(side),
                  start: request.image.map(side), last: request.lastImage.map(side), workaround: request.workaround,
                  videoFrames: request.videoFrames)
    }
}

extension Admission {
    /// **The queue's door**: `outline` judged on `model` before any picture is decoded, so that a request accepted does not
    /// fail on what it brings — its family's text and pictures (`FamilyTraits.admit`: the prompt past its bound, an edit's
    /// text past its encoder's, a reference under the model's floor), then a short prompt the render will not write out
    /// (`asksWriter`: the request's `rewrite` is set; the writer installed is looked up here) under the family's floor, the
    /// render's own rule (`Engine.written`).
    package static func outline(_ outline: RequestOutline, model: Model, asksWriter: Bool) throws(EngineError) {
        try EngineError.boundary {
            let traits = model.card.traits
            try model.admitFormats()
            try traits.admit(outline, model)
            guard let short = traits.shortPrompt, outline.references.isEmpty else { return }
            let writes = asksWriter && model.library.flatMap { PromptWriter(library: $0, limits: .render) } != nil
            guard !writes else { return }
            let typed = try short.tokens(outline.prompt, model)
            if typed < short.floor { throw Request.Failure.promptTooShort(tokens: typed, min: short.floor) }
        }
    }

    /// **Whether a render that asks the writer has `prompt` written out first**: under its family's threshold, a writer
    /// installed (`Engine.written`).
    package static func writesOut(_ prompt: String, model: Model) -> Bool {
        guard let short = model.card.traits.shortPrompt, model.library.flatMap({ PromptWriter(library: $0) }) != nil,
              let tokens = try? short.tokens(prompt, model) else { return false }
        return tokens < short.below
    }

    /// **The queue's door, the render's own judgment** (`judge`): each cell of `outline` judged on `model` as the render
    /// will judge it — its steps, its guidance, its solver, its starting image's strength. A cell the render would refuse never
    /// enters: a series' train (one call for its cells, `Engine.renderBatch`) is refused whole on any of its cells.
    package static func cells(_ cells: [Request.Cell], of outline: RequestOutline, steps: Int?, guidance: Double?,
                              model: Model) throws(EngineError) {
        try EngineError.boundary {
            for cell in cells { _ = try judge(outline, steps: steps, guidance: guidance, cell: cell, chain: model.chain) }
        }
    }
}
