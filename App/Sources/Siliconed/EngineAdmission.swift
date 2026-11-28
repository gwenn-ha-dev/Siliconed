import Foundation

/// **What a request is, once the chain has judged it — before any computation, any memory and any file.**
/// Pure: a request and a chain go in; the grid in latent cells, the steps and the starting step and the denoiser's plan
/// come out, each **resolved here once**.
///
///     refusals, in this order    empty prompt · steps outside 1…maximumSteps · img2img (encoder, strength) · last image ·
///                                references ·
///                                the denoiser's own `check` · solver · detail · a strength that leaves no evaluation
///     then                       the plan (`DenoisingModule.plan`)
///
/// A request the model cannot render is refused for what it is, not for its memory: the preflight (`Preflight`) comes after.
package struct Admission: Sendable {
    package let space: LatentSpace
    /// The latent grid (`request` pixels over the space's factor).
    package let height: Int, width: Int
    package let steps: Int
    /// The first step executed (0 in txt2img).
    package let start: Int
    package let plan: DenoisingPlan

    package static func judge(_ request: Request, chain: Chain) throws -> Admission {
        guard !request.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw Request.Failure.emptyPrompt
        }
        let denoising = chain.denoising, space = denoising.space
        let height = request.height / space.factor, width = request.width / space.factor
        let steps = request.steps ?? denoising.defaultSteps
        guard (1...Request.maximumSteps).contains(steps) else { throw Request.Failure.steps(steps) }
        // **img2img is judged before any computation, too**: an out-of-range strength, a chain
        // without an encoder, a strength that leaves no evaluation all throw here.
        var start = 0
        // The strength's N is the schedule's length as diffusers' `get_timesteps` reads it (`len(timesteps)`): the
        // steps asked, but fewer where a family's schedule merges σs (MOSS-Image's, snapped to its training grid).
        let scheduled = denoising.sigmas(steps: steps).count - 1
        if request.image != nil {
            guard chain.encoding != nil else { throw Strength.Failure.withoutEncoder(model: denoising.model) }
            // A frame the denoiser holds has no strength: every step runs (`DenoisingModule.holdsStartImage`).
            if !denoising.holdsStartImage {
                guard request.strength > 0, request.strength <= 1 else { throw Strength.Failure.outOfBounds(request.strength) }
                start = Strength.startStep(steps: scheduled, strength: request.strength)
            }
        }
        // A last frame, only where the denoiser holds its frames, from the same encoder.
        if request.lastImage != nil {
            guard chain.encoding != nil, denoising.holdsStartImage else { throw Request.Failure.lastImage(model: denoising.model) }
        }
        if !request.references.isEmpty {
            guard chain.encoding != nil, request.references.count <= denoising.maxReferences else {
                throw Request.Failure.references(request.references.count,
                                                 max: chain.encoding == nil ? 0 : denoising.maxReferences)
            }
        }
        try denoising.check(steps: steps, startImage: request.image != nil)
        guard denoising.solvers.contains(request.solver) else {
            throw Request.Failure.solver(request.solver, model: denoising.model)
        }
        guard request.detail == .normal || denoising.acceptsDetail else {
            throw Request.Failure.detail(model: denoising.model)
        }
        let plan = denoising.plan(height: height, width: width, steps: steps, start: start)
        guard plan.evaluations > 0 else {
            // The floor: the last start that keeps an evaluation, `d`, is reached as soon as
            // `N − N·s < d + 1`, i.e. `s > (N − d − 1)/N`.
            let last = (0..<scheduled).last {
                denoising.plan(height: height, width: width, steps: steps, start: $0).evaluations > 0
            } ?? 0
            throw Strength.Failure.noEvaluation(strength: request.strength, steps: steps,
                                                floor: Double(scheduled - last - 1) / Double(scheduled))
        }
        return Admission(space: space, height: height, width: width, steps: steps, start: start, plan: plan)
    }
}
