// **A plan's steps, rendered one after the other** (`AssistantModel.run`), without the assistant: each step after the first is a job of its own,
// built from the plan and from the image it starts from, ahead of what waits in the queue. The line is not touched: only the first step is
// set in it.

import Foundation
import SiliconedKit

/// **What the renders of a step come to**, listened to from before they are asked: an image may come before their numbers are known.
@MainActor
final class RenderWatch {
    enum End { case image(Entry), stopped, failed(Problem) }

    private let app: AppState
    private var token: UUID?
    private var images: [Int: Entry] = [:], ended: [Int: Issue] = [:]
    private var awaited: Set<Int>?, holds = false
    /// The history when it began to listen: a crop or an enlargement keeps its image's job.
    private let before: Set<Entry.ID>
    private var answer: CheckedContinuation<End, Never>?

    init(_ app: AppState) {
        self.app = app
        before = Set(app.history.map(\.id))
        token = app.subscribe { [weak self] in self?.hear($0) }
    }

    /// Every image of `jobs` that came, in the order they were made.
    func made(of jobs: Set<Int>) -> [Entry] { app.history.reversed().filter { entry in jobs.contains(entry.job) && !before.contains(entry.id) } }

    /// Never awaited: what it listened to was not launched.
    isolated deinit { if let token { app.unsubscribe(token) } }

    /// **Once all of `jobs` have ended**: the first one's image that came. `holding`: the queue is held from that very moment, for the caller
    /// to let go, whatever the end.
    func end(of jobs: Set<Int>, holding: Bool) async -> End {
        (awaited, holds) = (jobs, holding)
        return await withCheckedContinuation { answer = $0; settle() }
    }

    private func hear(_ signal: Signal) {
        switch signal {
        case .image(let job, let entry): if images[job.ordinal] == nil { images[job.ordinal] = entry }
        case .finished(let job, let issue): ended[job.ordinal] = issue; settle()
        default: break
        }
    }

    private func settle() {
        guard let awaited, let answer, awaited.isSubset(of: ended.keys) else { return }
        self.answer = nil
        if let token { app.unsubscribe(token) }
        token = nil
        if holds { app.holdQueue() }
        let ends = awaited.sorted().compactMap { ended[$0] }
        // Stopped by hand, the steps after it are not wanted either, whatever image it left.
        if ends.contains(where: { if case .stopped = $0 { true } else if case .removed = $0 { true } else { false } }) { return answer.resume(returning: .stopped) }
        if let image = awaited.sorted().lazy.compactMap({ self.images[$0] }).first { return answer.resume(returning: .image(image)) }
        for case .failed(let problem) in ends { return answer.resume(returning: .failed(problem)) }
        answer.resume(returning: .stopped)
    }
}

extension AppState {
    /// The size of the picture a step works on.
    typealias Side = (width: Int, height: Int)

    /// **A step's job**, its settings its model's own: what `add` would queue for the command it is told as. `picture`: the image it edits or
    /// starts from — `side` alone, for a job that is only estimated.
    func job(of step: Prepared.Step, side: Side?, picture: ReferenceImage?, ordinal: Int) throws -> Job {
        let plan = step.plan, model = try Model.named(plan.model, in: library), denoising = model.chain.denoising
        let edits = switch plan.source { case .attached(.edit), .step(_, .edit): true; default: false }
        let first = ModelCard.firstFormat(of: step.card)
        var format = plan.shape.format(in: step.card.formats) ?? first
        if let side {
            if edits {
                let f = denoising.editFormat(referenceWidth: side.width, referenceHeight: side.height)
                format = Self.cappedForEditing(RecommendedFormat(f.width, f.height), surface: denoising.editingSurface)
            } else {
                format = StartImage.recommendedFormat(width: side.width, height: side.height, among: step.card.formats, current: first) ?? format
            }
        }
        let installed = library.loras(for: plan.model)
        let stack = plan.loras.compactMap { name in installed.first { $0.name == name }.map { LoRASlot(entering: $0.path) } }
        let stated = stated(by: stack, family: step.card.family), steps = stated?.steps ?? step.card.defaultSteps
        var settings = RenderSettings(identifier: plan.model, modelName: step.card.name, prompt: step.prompt, format: format, steps: steps,
                                      guidance: denoising.defaultGuidance.map { stated?.guidance ?? $0 }, loras: stack, references: edits ? 1 : 0)
        if side != nil, !edits, !denoising.holdsStartImage { settings.strength = StartImage.defaultStrength(for: step.card.family) }
        let seed = Request.drawnSeed()
        var job = Job(ordinal: ordinal, settings: settings, seeds: (0..<plan.count).map { seed &+ UInt64($0) },
                      references: edits ? [picture].compactMap { $0 } : [], previews: previews, defaultSteps: step.card.defaultSteps,
                      plan: Self.plan(denoising, steps: steps, format: format, strength: settings.strength))
        if !edits { job.start = picture }
        return job
    }

    /// **How long each step takes**, at the pace this Mac learned for it; `nil` for one never measured.
    func estimates(of prepared: Prepared) -> [Double?] {
        var sides: [Side?] = []
        return prepared.steps.map { step in
            let side: Side? = switch step.plan.source {
            case .none: nil
            case .attached: prepared.picture.map { ($0.image.width, $0.image.height) }
            case .step(let n, _): sides[n]
            }
            guard let job = try? job(of: step, side: side, picture: nil, ordinal: 0) else { sides.append(side); return nil }
            sides.append((job.settings.format.width, job.settings.format.height))
            let key = Speed.key(job.settings.identifier, job.settings.format, references: side == nil ? 0 : 1, lora: !job.settings.loras.isEmpty, guided: job.settings.guided)
            return job.plan.flatMap { speeds[key]?.duration($0, images: job.seeds.count) }
        }
    }
}
