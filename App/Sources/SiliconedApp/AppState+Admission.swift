// `AppState`: the queue's door — a job judged before it enters, so that what it brings never fails it at its render.

import Foundation
import Siliconed

extension AppState {
    /// **Each job judged on its model before it enters the queue** (`Admission.outline`): its text and its pictures by the
    /// rules its render applies, on the pictures' sides alone (the prompt past its bound, an edit's text past its encoder's,
    /// a reference under the model's floor, a short prompt that will not be written out), each cell as the render judges it
    /// (`Admission.cells`: its steps, its solver, its strength — a series' cells render together, `Job.rendersAs`), and
    /// each picture still there to be read. All or none: the first refusal throws, nothing has entered. What only the render can know — the memory,
    /// the license — stays the engine's.
    ///
    /// The click, `silicontrol add`, `grid`, `again` and a borrower's request all come through `enqueue`, here. Distinct
    /// outlines are judged once: a series of seeds reads its model's tokenizer once per prompt.
    func admit(_ jobs: [Job]) throws(EngineError) {
        var models: [String: Model] = [:], judged: Set<Judged> = []
        for job in jobs {
            for picture in job.references + [job.start, job.end].compactMap({ $0 }) { try Self.present(picture) }
            let s = job.settings
            let outline = RequestOutline(s.modelPrompt ?? s.prompt, width: s.format.width, height: s.format.height,
                                         references: job.references.map(Self.side), start: job.start.map(Self.side),
                                         last: job.end.map(Self.side), workaround: s.workaround)
            let asksWriter = LabModel.shared.shortPromptInstruction(s.identifier, prompt: s.prompt) != nil
            if models[s.identifier] == nil { models[s.identifier] = try Model.named(s.identifier, in: library) }
            let model = models[s.identifier]!
            try Admission.cells(job.cells, of: outline, steps: job.requestedSteps, model: model)
            guard judged.insert(Judged(model: s.identifier, outline: outline, asksWriter: asksWriter)).inserted else { continue }
            try Admission.outline(outline, model: model, asksWriter: asksWriter)
        }
    }

    /// **A refusal said where the gesture was made**: the window's problem, and its flash.
    func say(_ error: any Error) {
        let p = Problem(error)
        problem = p
        flash(p.text)
    }

    private struct Judged: Hashable {
        let model: String, outline: RequestOutline, asksWriter: Bool
    }

    private static func side(_ r: ReferenceImage) -> RequestOutline.Side { .init(width: r.width, height: r.height) }

    /// **A picture the render will decode, still there**: a file moved or removed since it was chosen, or a subject whose
    /// picture never decoded, refused here rather than at its turn.
    private static func present(_ r: ReferenceImage) throws(EngineError) {
        switch r.source {
        case .file(let url) where !FileManager.default.fileExists(atPath: url.path): throw .fileMissing(path: url.path)
        case .subject(nil, let name): throw .imageUnreadable(file: name)
        default: return
        }
    }
}
