// `MirrorServer`: a client's request, judged as `silicontrol add` would — held, refused, released, admitted.

import AppKit
import Foundation
import ImageIO
import SiliconedKit

extension MirrorServer {
    /// A client that waits for more renders than the queue holds is asking for nothing the queue could give.
    func hold(_ asked: Asked, from identity: Data) {
        guard held.filter({ $0.identity == identity }).count < AppState.maxQueueLength else {
            refuse(.app(.queueFull), asked, to: identity)
            return
        }
        held.append((identity, asked))
        release()
    }

    /// A render is answered with its request number; a series' refusal is said.
    func refuse(_ text: RemoteRefusal, _ asked: Asked, to identity: Data) {
        if let n = asked.request { host.send(.answer(request: n, .refused(text)), to: identity) }
        else { host.send(.refused(text), to: identity) }
    }

    /// The renders whose images are all here, in order: one still waiting holds the same Mac's after it — never
    /// another Mac's, whose queue would otherwise hang on an image that does not come.
    /// One enters after the other, each counted in the queue before the next is judged.
    func release() {
        guard releasing == nil else { return }
        releasing = Task {
            while let (identity, asked, sent) = nextReady() { await enter(asked, images: sent, from: identity) }
            releasing = nil
        }
    }

    /// The first of `held` whose images are all here, taken out of it with them.
    private func nextReady() -> (identity: Data, asked: Asked, images: [UInt32: Data])? {
        var waiting = Set<Data>()
        for i in held.indices {
            let (identity, asked) = held[i]
            let sent = uploads[identity] ?? [:]
            guard !waiting.contains(identity), asked.images.allSatisfy({ $0.blob.map { sent[$0] != nil } ?? true }) else {
                waiting.insert(identity)
                continue
            }
            held.remove(at: i)
            for b in asked.images.compactMap(\.blob) { uploads[identity]?[b] = nil }
            return (identity, asked, sent)
        }
        return nil
    }

    private func enter(_ asked: Asked, images sent: [UInt32: Data], from identity: Data) async {
        do {
            switch asked {
            case .render(let r):
                let job = try admit(r, images: sent, from: identity)
                if job.enlargement != nil { app.enqueue(enlargement: job) } else {
                    let replaced = try replacing(r, of: identity)
                    try await entering(replacing: replaced) { () async throws in
                        try await app.enqueue([job], r.place?.launch ?? .last, replacing: replaced)
                    }
                }
                host.send(.answer(request: r.ordinal, .queued(ordinal: job.ordinal, estimate: app.estimation(job),
                                                              width: job.settings.format.width,
                                                              height: job.settings.format.height)), to: identity)
            case .grid(let g):
                let cells = try await admit(g, images: sent, from: identity)
                if let n = g.request {
                    host.send(.answer(request: n, .gridQueued(grid: cells.run.ordinal, cells: cells.jobs.map(MirrorProjection.remote),
                                                              estimate: app.estimation(of: cells.jobs))),
                              to: identity)
                }
            }
        } catch let e as Refused {
            refuse(.app(e.refusal), asked, to: identity)
        } catch {
            refuse(.engine(EngineError(error)), asked, to: identity)
        }
    }

    /// **What the borrowing Mac's form cannot compute**: an edit's format (the denoiser's rule, capped as
    /// the app caps it), from the models this Mac holds, as its own form would.
    func answer(_ q: RemoteQuote) -> RemoteQuoteAnswer {
        // Numbers from another Mac reach arithmetic that traps on overflow: out of bounds, no format of ours.
        guard q.isSane else { return RemoteQuoteAnswer(quote: q, width: q.width, height: q.height) }
        var f = RecommendedFormat(q.width, q.height)
        if app.readySet.contains(q.model), let first = q.first, first.count == 2, let m = app.model(q.model) {
            let e = m.chain.denoising.editFormat(referenceWidth: first[0], referenceHeight: first[1])
            f = AppState.cappedForEditing(RecommendedFormat(e.width, e.height), surface: m.chain.denoising.editingSurface)
        }
        return RemoteQuoteAnswer(quote: q, width: f.width, height: f.height)
    }

    /// An edit's image or a starting image as this Mac reads it: one of its history, or the bytes sent — a file's decoded as
    /// the file (`ImageRGB(data:)`), an image's PNG to the same `CGImage`.
    func reference(_ r: RemoteReference, images: [UInt32: Data], from identity: Data) throws -> ReferenceImage {
        switch r.origin {
        case .history(let o):
            guard let e = own(o, identity), let ref = app.fromHistory(e) else {
                throw Refused(.imageGone(o))
            }
            return ref
        case .ofImage(let o, let i):
            guard let e = own(o, identity), e.references.indices.contains(i) else {
                throw Refused(.imageGone(o))
            }
            return e.references[i]
        case .startOf(let o):
            guard let e = own(o, identity), let start = e.start else { throw Refused(.imageGone(o)) }
            return start
        case .endOf(let o):
            guard let e = own(o, identity), let end = e.end else { throw Refused(.imageGone(o)) }
            return end
        case .broughtTo(let o):
            guard let e = own(o, identity), let brought = e.brought else { throw Refused(.imageGone(o)) }
            return brought
        case .file(let b):
            guard let d = images[b], let size = ReferenceImage.size(of: d), let vignette = NSImage(data: d) else {
                throw EngineError.imageUnreadable(file: r.name)
            }
            return ReferenceImage(source: .bytes(d), vignette: vignette, name: r.name, width: size.width, height: size.height)
        case .image(let b):
            guard let d = images[b], let cg = AppState.decode(d) else { throw EngineError.imageUnreadable(file: r.name) }
            return ReferenceImage(source: .image(cg), vignette: NSImage(cgImage: cg, size: .zero), name: r.name,
                                  width: cg.width, height: cg.height)
        }
    }

    /// **A request becomes a job here**, as if typed on this Mac: what the engine would refuse later
    /// is refused now, with its sentence.
    private func admit(_ asked: RemoteJob, images: [UInt32: Data], from identity: Data) throws -> Job {
        if let e = asked.enlargement { return try admit(e, images: images, from: identity) }
        var r = asked
        guard app.readySet.contains(r.model), let card = app.cards.first(where: { $0.id == r.model }) else {
            throw EngineError.modelNotInstalled(model: r.model)
        }
        let model = try Model.named(r.model, in: app.library, weights: r.weights ?? [:])
        let denoising = model.chain.denoising
        // A start goes with its strength — without it, a render from noise —, or alone as a frame the model holds
        // (`DenoisingModule.holdsStartImage`).
        let starts = r.start != nil && (r.strength != nil || denoising.holdsStartImage)
        if !starts || denoising.holdsStartImage { r.strength = nil }
        if starts { guard model.chain.acceptsStartImage else { throw EngineError.imageToImageUnsupported(model: r.model) } }
        if let strength = r.strength {
            guard strength > 0, strength <= 1 else { throw EngineError.strengthOutOfRange(strength: strength) }
        }
        if r.end != nil { guard denoising.holdsStartImage, model.chain.acceptsStartImage else { throw EngineError.lastImageUnsupported(model: r.model) } }
        try denoising.check(steps: r.steps, startImage: starts)
        // What the borrower's form offers for this model, from its traits: its word is not the last.
        if r.solver != .euler, !AppState.solverFamilies.contains(card.family) {
            throw Refused(.solverNotOffered(model: card.id, solver: r.solver.rawValue))
        }
        // What costs nothing to judge, before anything is decoded.
        guard app.queued < AppState.maxQueueLength else { throw Refused(.queueFull) }
        guard r.references.isEmpty || denoising.readsReferences else { throw EngineError.referencesUnsupported(model: r.model) }
        guard (1...8).contains(r.seeds.count) else { throw Refused(.seedCount) }
        let references = try r.references.map { try reference($0, images: images, from: identity) }
        let start = try starts ? r.start.map { try reference($0, images: images, from: identity) } : nil
        let end = try r.end.map { try reference($0, images: images, from: identity) }
        // A job that cites named subjects (which stayed on the borrower): the rewrite the model reads, and their
        // pictures last among the references — rebuilt as if the subjects were here. The words alone: an image made again
        // whose short prompt a render had written out.
        let subjects = r.subjectImages ?? 0
        if subjects < 0 || subjects > references.count || (subjects > 0 && r.modelPrompt == nil)
            || r.modelPrompt?.allSatisfy(\.isWhitespace) == true {
            throw Refused(.subjectsIncomplete)
        }
        // Subjects alone make a new image at the size chosen.
        let edits = references.count > subjects
        if edits { Self.deriveFormat(of: &r, from: references[0], by: denoising) }
        try Format.check(width: r.width, height: r.height, family: card.family)
        if edits { try Self.checkSurface(of: r, by: denoising) }
        let installed = Set(app.library.loras(for: r.model).map(\.path))
        if let stray = r.loras.first(where: { !installed.contains($0.path) }) {
            throw Refused(.loraNotInstalled(name: RemoteControl.shortName(stray.path)))
        }
        let plan = AppState.plan(denoising, steps: r.steps, format: RecommendedFormat(r.width, r.height), strength: r.strength)
        var job = MirrorProjection.job(r, ordinal: app.nextJobNumber(), plan: plan)
        job = Job(ordinal: job.ordinal,
                  settings: { var s = job.settings; s.modelName = card.name; s.references = references.count; return s }(),
                  seeds: job.seeds, references: references, previews: job.previews, defaultSteps: card.defaultSteps, plan: plan)
        job.start = start
        job.end = end
        job.owner = identity
        guard published([MirrorProjection.remote(job)], to: identity) else { throw Refused(.tooLarge) }
        return job
    }

    /// No format with an edit (`silicontrol add --ref`, `grid --ref`): image 1's, as this Mac's form derives it.
    static func deriveFormat(of r: inout RemoteJob, from first: ReferenceImage, by denoising: any DenoisingModule) {
        guard r.width == 0, r.height == 0 else { return }
        let f = denoising.editFormat(referenceWidth: first.width, referenceHeight: first.height)
        let capped = AppState.cappedForEditing(RecommendedFormat(f.width, f.height), surface: denoising.editingSurface)
        r.width = capped.width; r.height = capped.height
    }

    /// The app edits up to the denoiser's area (`DenoisingModule.editingSurface`), as on this Mac's own form. After
    /// `Format.check`, which bounds the sides another Mac sent.
    static func checkSurface(of r: RemoteJob, by denoising: any DenoisingModule) throws {
        guard r.width * r.height <= denoising.editingSurface else {
            throw Refused(.editSurface(width: r.width, height: r.height, surface: denoising.editingSurface))
        }
    }

    /// The waiting job a request takes the place of: its own Mac's.
    private func replacing(_ r: RemoteJob, of identity: Data) throws -> Int? {
        guard let n = r.place?.replacing else { return nil }
        guard app.file.contains(where: { $0.ordinal == n && $0.owner == identity }) else { throw Refused(.renderStarted) }
        return n
    }

    /// `enter`, unless the render it was to replace began while the door judged: refused then as one that had begun before
    /// (`replacing`), so that the other Mac's line keeps its changes — a render ends there without a word, a series as cancelled.
    func entering<T>(replacing n: Int?, _ enter: () async throws -> T) async throws -> T {
        func began() -> Bool {
            guard let n else { return false }
            if app.currentJob?.ordinal == n { return true }
            return switch app.completed[n]?.issue { case nil, .removed?: false; default: true }
        }
        do {
            let entered = try await enter()
            if began() { throw Refused(.renderStarted) }
            return entered
        } catch EngineError.cancelled where began() { throw Refused(.renderStarted) }
    }

    /// An enlargement by a restorer of this Mac's: its image's own settings, as the window's (`AppState.enlargementJob`).
    func admit(_ e: RemoteJob.Enlargement, images: [UInt32: Data], from identity: Data) throws -> Job {
        guard let r = Restorer.all.first(where: { $0.id == e.restorer }), app.enlarges(with: r) else {
            throw EngineError.modelNotInstalled(model: e.restorer)
        }
        guard app.queued < AppState.maxQueueLength else { throw Refused(.queueFull) }
        guard AppState.factors(r).contains(e.factor), AppState.creativities(r).contains(e.strength) else { throw Refused(.enlargeFailed) }
        let source: DetailedEnlargement.Source
        if case .history(let o) = e.image.origin {
            guard let entry = own(o, identity) else { throw Refused(.imageGone(o)) }
            source = .entry(entry)
        } else { source = .brought(try reference(e.image, images: images, from: identity)) }
        guard app.detailedRefusal(source) == nil else { throw Refused(.enlargeFailed) }
        var job = app.enlargementJob(source, by: r, factor: e.factor, strength: e.strength)
        job.owner = identity
        guard published([MirrorProjection.remote(job)], to: identity) else { throw Refused(.tooLarge) }
        return job
    }

    /// **Whether what `identity` is sent stays one message with `jobs` in its queue**, and in a series of their own under
    /// `spec`: judged before they enter, for they would be published at every change until they are rendered. `room`: what a
    /// render under way adds to it — its progress, a failure's words by cell.
    func published(_ jobs: [RemoteJob], as spec: RemoteGridSpec? = nil, to identity: Data) -> Bool {
        let room = 128 << 10
        var queue = queueSnapshot(for: identity, Tick(app))
        queue.waiting += jobs
        var messages: [SessionMessage] = [.queue(queue)]
        if let spec, let first = jobs.first {
            messages.append(.series(RemoteSeries(ordinal: 0, spec: spec, job: first, cells: jobs, issues: [:])))
        }
        return messages.allSatisfy { m in (try? WireJSON.encode(m)).map { $0.count + room <= Frame.maximumPayload } ?? false }
    }

    /// **A series becomes cells here**, by `enqueueGrid` as on this Mac's own form: each cell's model ready, its format
    /// and memory judged, the stack's LoRAs installed. The window's series (no request number) is the one published to that Mac.
    private func admit(_ asked: RemoteGridRequest, images: [UInt32: Data], from identity: Data) async throws -> (run: GridRun, jobs: [Job]) {
        var g = asked
        let grid = try g.spec.grid()
        // Before anything is decoded: the cells the queue has room for.
        guard app.queued + grid.cells.count <= AppState.maxQueueLength else { throw Refused(.queueFull) }
        let cells = grid.cells.map { cell in
            var job = g.job
            job.prompt = cell.prompt
            return job
        }
        guard published(cells, as: g.spec, to: identity) else { throw Refused(.tooLarge) }
        let references = try g.job.references.map { try reference($0, images: images, from: identity) }
        // Every cell starts from the image, at the base's strength or its own (a start strength axis), or holds it as its
        // first frame, as the series of this Mac's form does; `enqueueGrid` drops it for a cell whose model does not start
        // from one. Without a strength, only where the base's model holds it.
        let base = (try? Model.named(g.job.model, in: app.library))?.chain.denoising
        let holds = base?.holdsStartImage ?? false
        let edits = references.count > g.job.subjectImages ?? 0
        if edits, let base { Self.deriveFormat(of: &g.job, from: references[0], by: base) }
        let start = try g.job.strength == nil && !holds ? nil : g.job.start.map { try reference($0, images: images, from: identity) }
        // A last frame, refused where the base's model does not hold its frames, as a render alone refuses it; dropped by
        // a cell of another model that does not (`enqueueGrid`).
        if g.job.end != nil, !holds { throw EngineError.lastImageUnsupported(model: g.job.model) }
        let end = try g.job.end.map { try reference($0, images: images, from: identity) }
        var settings = MirrorProjection.settings(g.job)
        if start == nil { settings.strength = nil }
        for id in Set(grid.cells.map { $0.model ?? g.job.model }) {
            guard app.readySet.contains(id), let card = app.cards.first(where: { $0.id == id }) else {
                throw EngineError.modelNotInstalled(model: id)
            }
            try Format.check(width: g.job.width, height: g.job.height, family: card.family)
            // Each cell's step count against its own model's schedules, as `silicontrol grid` judges it.
            let chain = try Model.named(id, in: app.library).chain
            let denoising = chain.denoising
            if id == g.job.model {
                // With no models axis the base model renders every cell: it starts from the image, or the grid is refused.
                if start != nil, !chain.acceptsStartImage, !grid.cells.contains(where: { $0.model != nil }) {
                    throw EngineError.imageToImageUnsupported(model: id)
                }
                settings.modelName = card.name
                // A solver swept with no model axis is the base model's to walk (`silicontrol grid`'s rule).
                if !grid.cells.contains(where: { $0.model != nil }), !AppState.solverFamilies.contains(card.family),
                   let solver = grid.cells.lazy.map({ $0.solver ?? g.job.solver }).first(where: { $0 != .euler }) {
                    throw Refused(.solverNotOffered(model: card.id, solver: solver.rawValue))
                }
            }
            for cell in grid.cells where (cell.model ?? g.job.model) == id {
                try denoising.check(steps: cell.steps ?? card.defaultSteps, startImage: start != nil && chain.acceptsStartImage)
            }
        }
        if edits, let base { try Self.checkSurface(of: g.job, by: base) }
        let installed = Set(app.library.loras(for: g.job.model).map(\.path))
        if let stray = g.job.loras.first(where: { !installed.contains($0.path) }) {
            throw Refused(.loraNotInstalled(name: RemoteControl.shortName(stray.path)))
        }
        // Not opened in this Mac's window: it is that Mac's.
        let replaced = try replacing(g.job, of: identity)
        return try await entering(replacing: replaced) {
            try await app.enqueueGrid(grid, settings: settings, references: references, previews: g.job.previews,
                                      named: false, owner: identity, shows: false, start: start, end: end,
                                      launch: g.job.place?.launch ?? .last, replacing: replaced)
        }
    }

    struct Refused: Error {
        let refusal: AppRefusal
        init(_ refusal: AppRefusal) { self.refusal = refusal }
    }
}
