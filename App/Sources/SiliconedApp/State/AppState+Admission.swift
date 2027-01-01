// `AppState`: the queue's door — a job judged before it enters, so that what it brings never fails it at its render.

import Foundation
import SiliconedKit

extension AppState {
    /// **Each job judged on its model before it enters the queue** (`Admission.outline`): its text and its pictures by the
    /// rules its render applies, on the pictures' sides alone (the prompt past its bound, an edit's text past its encoder's,
    /// a reference under the model's floor, a short prompt that will not be written out), each cell as the render judges it
    /// (`Admission.cells`: its steps, its guidance, its solver, its strength — a series' cells render together, `Job.rendersAs`), and
    /// each picture still there to be read. All or none: the first refusal throws, nothing has entered. What only the render can know — the memory,
    /// the license — stays the engine's.
    ///
    /// The click, `silicontrol add`, `grid`, `again` and a borrower's request all come through `enqueue`, here. Distinct
    /// outlines are judged once: a series of seeds reads its model's tokenizer once per prompt.
    ///
    /// **Off the window's thread**: `tokenizer.json` is read again for each request, never kept, up to 125 ms on an M5 Pro
    /// (`TokenizerOpeningBench`). One request at a time, in the order they came, so that they enter in it. Meanwhile its jobs
    /// are `judging`: the queue's room counts them, and what empties the queue takes them out (`enter`).
    func admit(_ jobs: [Job]) async throws(EngineError) {
        judging += jobs
        let library = library, asksWriter = jobs.map { shortPromptInstruction($0.settings.identifier) != nil }
        let before = door
        let mine = Task { () -> EngineError? in
            _ = await before?.value
            return await Task.detached(priority: .userInitiated) { () -> EngineError? in
                do throws(EngineError) { try Self.judge(jobs, asksWriter: asksWriter, in: library); return nil } catch { return error }
            }.value
        }
        door = mine
        guard let refusal = await mine.value else { return }
        let ids = Set(jobs.map(\.id))
        judging.removeAll { ids.contains($0.id) }
        throw refusal
    }

    /// `asksWriter`: whether each job's short prompt may be written out, this Mac's switch read when it was asked.
    private nonisolated static func judge(_ jobs: [Job], asksWriter: [Bool], in library: Library) throws(EngineError) {
        var models: [ModelRead: Model] = [:], judged: Set<Judged> = []
        for (job, asksWriter) in zip(jobs, asksWriter) {
            for picture in job.references + [job.start, job.end].compactMap({ $0 }) { try present(picture) }
            let s = job.settings
            let outline = RequestOutline(s.modelPrompt ?? s.prompt, width: s.format.width, height: s.format.height,
                                         references: job.references.map(side), start: job.start.map(side),
                                         last: job.end.map(side), workaround: s.workaround, videoFrames: s.videoLength?.frames)
            let read = ModelRead(identifier: s.identifier, weights: s.weights)
            if models[read] == nil { models[read] = try Model.named(s.identifier, in: library, weights: s.weights) }
            let model = models[read]!
            try Admission.cells(job.cells, of: outline, steps: job.requestedSteps, guidance: s.guidance, model: model)
            guard judged.insert(Judged(model: read, outline: outline, asksWriter: asksWriter)).inserted else { continue }
            // A grid's cell of another model has that model's sides: refused here, not at its turn.
            try Format.check(width: s.format.width, height: s.format.height, family: model.card.family)
            try Admission.outline(outline, model: model, asksWriter: asksWriter)
        }
    }

    /// **A refusal said where the gesture was made**: in the line, or by a flash where the line is not (the gallery, a comparison).
    func say(_ error: any Error) { say(Problem(error)) }
    func say(_ p: Problem) {
        problem = p
        if galleryOpen || compares { flash(p.text) } else { announce(p.text) }
    }

    private struct ModelRead: Hashable { let identifier: String, weights: [Component: String] }
    private struct Judged: Hashable {
        let model: ModelRead, outline: RequestOutline, asksWriter: Bool
    }

    private nonisolated static func side(_ r: ReferenceImage) -> RequestOutline.Side { .init(width: r.width, height: r.height) }

    /// **A picture the render will decode, still there**: a file moved or removed since it was chosen, or a subject whose
    /// picture never decoded, refused here rather than at its turn.
    private nonisolated static func present(_ r: ReferenceImage) throws(EngineError) {
        switch r.source {
        case .file(let url) where !FileManager.default.fileExists(atPath: url.path): throw .fileMissing(path: url.path)
        case .subject(nil, let name): throw .imageUnreadable(file: name)
        default: return
        }
    }
}
