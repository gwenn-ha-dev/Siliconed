// **`silicontrol` follows the switch** (Render › Compute On): it talks only to this Mac's socket, never
// to the network, but once the window shows another Mac, the commands act on what it shows — the
// other Mac's queue and history (`AppState+Mirror.swift`), as the buttons do. Split from `RemoteControl.swift`.
//
// - `add` is asked of the other Mac, which numbers the jobs and answers each (`RemoteAnswer`): the
//   answer comes before the verdict, so a refusal is the command's own. An edit with no format typed
//   leaves its size to the other Mac (image 1's, by its denoiser's rule).
// - `wait` and `follow` read the signals the mirror gives from what the other Mac publishes.
// - What acts on this Mac — `install` — refuses; `set beta` writes
//   this Mac's preferences and the mirror's copy of them; the window says where it computes.
// - `grid` is asked whole of the other Mac, which
//   makes the cells (`MirrorLink.explore`) and answers with them (`gridQueued`); `wait g2` follows it
//   from what it publishes. `vary` makes this Mac's variations (the same jobs, each answered by the
//   other Mac); `enlarge` asks the other Mac, which enlarges its own pixels and says if it needs Apple's
//   model (`--download` is the consent, as here). A cell's, a variation's or an enlargement's answer has
//   the fields it has here, plus `computing_on`.
// - `add` and `grid` fill the rack as a click would, and the canvas shows the series once published, as on this Mac.
// - **A starting image** (`add --image`, `start-image`) goes with the job, its bytes sent first as an edit's are
//   (`RemoteJob.start`); one of the other Mac's history (`i7`) by its ordinal.
// - **Named subjects stay on this Mac** (`subjects` acts on them, mirrored or not; no refusal): a job
//   that cites them goes with its rewrite and their framed pictures (`namedJob`, `RemoteJob.modelPrompt`).

import AppKit
import Foundation
import SiliconedKit

extension RemoteControl {
    /// The commands a mirror does not take, with the sentence that says why.
    func refuseOnMirror(_ command: String) throws {
        guard let mirror = app.mirror else { return }
        let name = mirror.macName
        switch command {
        case "ask":
            throw Refusal("remote", String(localized: "\(command) acts on this Mac, and the window computes on “\(name)”"),
                          help: String(localized: "Render › Compute On › This Mac, then retry"))
        default:
            break
        }
    }

    /// **`models` on a mirror**: the other Mac's ready models, as it published them (`MirrorCatalog`).
    func mirroredModels() -> [String: Any] {
        let catalog = app.mirrorCatalog
        let list = app.visibleCards.map { f -> [String: Any] in
            var o: [String: Any] = ["id": f.id, "name": f.name, "default_steps": f.defaultSteps,
                                    "formats": f.formats.map { "\($0.width)x\($0.height)" },
                                    "commercial_license": f.license.commercial, "license": f.license.text,
                                    "default": f.id == app.identifier, "ready": app.readySet.contains(f.id)]
            // Unknown until the other Mac has said its library: absent, never false.
            if app.remoteLibrary?.part(f.published) != nil { o["license_accepted"] = app.licenseAccepted(f) }
            if f.isImported { o["not_read"] = (app.occupancy?.imported.first { $0.id == f.id }?.beside ?? []).map(\.rawValue) }
            if !f.isImported, let t = f.turbo { o["turbo"] = Self.turboJSON(t, held: app.turboToOffer(f) == nil) }
            if let t = catalog?.traits[f.id] {
                o["components"] = Self.componentsJSON(t.weights)
                o["start_image"] = t.startsFromImage
                o["last_image"] = t.startsFromImage && t.holdsStartImage
                o["workaround"] = f.family.traits.workaround != nil
                if f.family.traits.video { o["video_seconds"] = f.family.traits.videoLengths.map(\.seconds) }
                o["edit"] = t.readsReferences
                o["default_guidance"] = t.guidance.map { Response.number($0) } ?? NSNull()
                o["loras"] = (catalog?.loras(for: f.id) ?? []).map { ["lora": Self.shortName($0.path), "name": $0.rawName] }
            }
            return o
        }
        return ["ok": true, "models": list, "computing_on": app.mirror?.macName ?? NSNull()]
    }

    /// **`add` on a mirror**: the request read as `add` reads it, judged with what the other Mac
    /// published, then asked of it — one job per alternative of the prompt, at the same seeds.
    func addOnMirror(_ mirror: MirrorLink, _ arguments: [String], cwd: String, _ c: Connection, grid: Bool = false) throws {
        var d = try parse(arguments)
        // A request while the session is down would be dropped, and its command would wait for an answer
        // that cannot come.
        if let down = app.linkBlocker { throw Refusal("link", down) }
        // The rules of `add` here, with what the other Mac published of its models — which judges again.
        try checkUsage(d, grid: grid)
        guard app.readySet.contains(d.model), let card = app.cards.first(where: { $0.id == d.model }) else {
            throw Refusal("model", String(localized: "model \"\(d.model)\" is not ready on “\(mirror.macName)”"), help: readyHelp)
        }
        d.sized(for: card.family)
        let traits = app.mirrorCatalog?.traits[d.model]
        let weights = try Self.places(d.weights, among: traits?.weights ?? WeightChoices(), model: card.name)
        try checkSolver(d.solver, family: card.family, name: card.name)
        if let traits { try checkVideoFormat(d.videoFormat, video: traits.video, name: card.name) }
        let length = try videoLength(d.seconds, family: card.family, name: card.name)
        try checkWorkaround(d, family: card.family, name: card.name)
        guard let prompt = d.prompt, !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw Refusal("usage", String(localized: "empty prompt"))
        }
        let alternatives: PromptAlternatives
        do { alternatives = try PromptAlternatives(prompt) } catch {
            let p = Problem(error)
            throw Refusal("prompt", p.title, help: p.suggestion)
        }
        let start = try startRequest(&d, startsFromImage: traits?.startsFromImage ?? false, edits: traits?.readsReferences ?? false,
                                     name: card.name, formats: card.formats, cwd: cwd)
        let end = try endRequest(&d, holds: (traits?.startsFromImage ?? false) && (traits?.holdsStartImage ?? false), name: card.name,
                                 formats: card.formats, cwd: cwd)

        // The references: files here, or images of the other Mac's history (`i7`), sent by their ordinal.
        var references: [ReferenceImage] = []
        if !d.references.isEmpty {
            guard traits?.readsReferences ?? false else {
                throw Refusal("edit", String(localized: "\(card.name) does no editing by reference (--ref)"),
                              help: String(localized: "models that do have \"edit\": true in \"silicontrol models\""))
            }
            references = try d.references.map { try referenceImage($0, cwd: cwd) }
        }
        // An edit with no format typed: image 1's, derived on the other Mac.
        let typed = d.format.map { RecommendedFormat($0.0, $0.1) }
        let format = typed ?? { let f = defaultFormat(d.model, card: card); return RecommendedFormat(f.0, f.1) }()
        if typed != nil || references.isEmpty {
            do { try Format.check(width: format.width, height: format.height, family: card.family) } catch {
                let p = Problem(error)
                throw Refusal("format", p.title, help: p.suggestion)
            }
        }
        try checkLoRAs(d)
        let available = app.mirrorCatalog?.loras(for: d.model) ?? []
        let stack = try d.loras.map { entry -> LoRASlot in
            guard let l = availableLoRA(entry.name, among: available) else {
                let name = entry.name, list = available.map { Self.shortName($0.path) }.joined(separator: ", ")
                throw Refusal("lora", String(localized: "LoRA \"\(name)\" not found for \(d.model)"),
                              help: available.isEmpty ? String(localized: "no LoRA installed for this model")
                                                   : String(localized: "compatible: \(list)"))
            }
            return LoRASlot(path: l.path, strength: entry.strength)
        }
        // A distilled LoRA's steps and guidance when its name states them, as the rack takes them.
        let stated = app.stated(by: stack, family: card.family)
        let steps = d.steps ?? stated?.steps ?? card.defaultSteps
        if let t = traits { try checkSteps(steps, scheduled: t.steps, defaultSteps: card.defaultSteps) }
        let guidance = try guidance(d.guidance, own: traits?.guidance.map { stated?.guidance ?? $0 }, model: card.name)
        let strength = try startStrength(d, start: start, family: card.family, steps: steps, holds: traits?.holdsStartImage ?? false)
        if !grid { try checkRoom(alternatives.count) }
        var folder: String?
        if let raw = d.folder {
            folder = absolute(raw, cwd)
            try createFolder(folder!)
        }

        let firstNumber = d.seed ?? Request.drawnSeed()
        let variants = alternatives.variants
        // Named subjects (they stay here): each expanded prompt rewritten — refused whole if one is —, and
        // a model that reads no images has none. A grid cites none, as here.
        let reads = traits.map { $0.readsImages && $0.readsReferences } ?? false, citation = traits?.citation ?? .tag
        for v in variants {
            let rewritten = app.rewrite(v.prompt, reads: reads, citation: citation, editImages: references.count)
            if case .failure(let f)? = rewritten {
                if grid { break }
                let p = Problem(f)
                throw Refusal("subject", p.title, help: p.suggestion ?? "silicontrol subjects")
            }
            if !grid { try refuseCitedWorkaround(d, cites: rewritten != nil) }
        }
        if grid {
            if variants.contains(where: { app.rewrite($0.prompt, reads: reads, citation: citation) != nil }) {
                throw Refusal("subject", String(localized: "a grid does not cite named subjects yet"), help: "silicontrol add")
            }
            try addGridOnMirror(mirror, d, prompt: prompt, card: card, format: format, derived: typed == nil && !references.isEmpty, steps: steps, guidance: guidance, stack: stack, weights: weights,
                                references: references, start: start, end: end, strength: strength, seed: firstNumber, folder: folder, c)
            return
        }
        let jobs = variants.map { v -> Job in
            var settings = RenderSettings(identifier: card.id, modelName: card.name, prompt: v.prompt, format: format,
                                          steps: steps, guidance: guidance, loras: stack, references: references.count, solver: d.solver)
            settings.strength = strength
            settings.videoFormat = d.videoFormat
            settings.videoLength = length
            settings.workaround = d.workaround
            settings.weights = weights
            settings.keepsSeed = d.seed != nil
            let used = app.namedJob(v.prompt, settings: &settings, references: references, reads: reads, citation: citation,
                                    holding: traits?.holdsStartImage == true ? [start, end].compactMap { $0 }.count : 0)
            var job = Job(ordinal: 0, settings: settings, seeds: (0..<d.batch).map { firstNumber &+ UInt64($0) },
                          references: used, previews: d.previews ?? app.previews, defaultSteps: card.defaultSteps, plan: nil)
            job.start = start
            job.end = end
            return job
        }

        // Each job is answered by the other Mac; the command answers once all are.
        var answers: [RemoteAnswer?] = Array(repeating: nil, count: jobs.count)
        func answered() {
            guard answers.allSatisfy({ $0 != nil }) else { return }
            let refused = answers.compactMap { a -> String? in if case .refused(let r)? = a { Problem(r).text } else { nil } }
            if let first = refused.first {
                takeBack(answers, mirror)
                finish(c, Response.failure("refused", first))
                return
            }
            let added = zip(answers, variants).map { a, v -> [String: Any] in
                guard case let .queued(o, estimate, _, _)? = a else { return [:] }
                var j = mirror.jobs[o].map { json($0) } ?? ["job": "t\(o)"]
                j["estimate_s"] = estimate.map { Response.number($0, 1) } ?? NSNull()
                if alternatives.hasAlternatives { j["choices"] = v.choices }
                j["computing_on"] = mirror.macName
                return j
            }
            let ordinals = answers.compactMap { a -> Int? in if case let .queued(o, _, _, _)? = a { o } else { nil } }
            if d.wait {
                for var o in added { o["type"] = "added"; emit(c, o) }
                followToEnd(ordinals, folder: folder, c)
            } else if added.count == 1 {
                var o = added[0]
                o["ok"] = true
                finish(c, o)
            } else {
                finish(c, ["ok": true, "jobs": added, "computing_on": mirror.macName])
            }
        }
        // The canvas follows the render, as after « Generate ».
        app.followRenders()
        for (i, job) in jobs.enumerated() {
            do {
                // An edit's own images decide the format; the subjects' pictures never do.
                try mirror.render(job, format: typed != nil || references.isEmpty) { a in
                    answers[i] = a
                    answered()
                }
            } catch {
                throw Refusal("ref", Problem(error).text)
            }
        }
    }

    /// A LoRA of the other Mac, by the name `--lora` was given: its short name, its path, or its own name.
    private func availableLoRA(_ name: String, among available: [LoRACard]) -> LoRACard? {
        available.first { Self.shortName($0.path) == name || $0.path == name || $0.rawName == name }
    }

    // MARK: - grid, vary, enlarge on a mirror

    /// **`grid` on a mirror**: the request `add` checked, its axes read and the grid checked here by the
    /// library (`RenderGrid`, which the other Mac checks again), every cell's step count against the
    /// steps its model published — then the cells are made there, and the command answers with them. `derived`: no format
    /// typed for an edit, image 1's then, found by the other Mac.
    private func addGridOnMirror(_ mirror: MirrorLink, _ d: AddOrder, prompt: String, card: ModelCard, format: RecommendedFormat, derived: Bool,
                                 steps: Int, guidance: Double?, stack: [LoRASlot], weights: [Component: String], references: [ReferenceImage], start: ReferenceImage?,
                                 end: ReferenceImage?, strength: Double?, seed: UInt64, folder: String?, _ c: Connection) throws {
        let available = app.mirrorCatalog?.loras(for: d.model) ?? []
        // A frame the model holds has no strength to vary (`RemoteTraits.holdsStartImage`).
        let holds = app.mirrorCatalog?.traits[d.model]?.holdsStartImage ?? false
        let g = try readGrid(d, prompt: prompt, seed: seed, steps: steps, stack: stack, images: references.count,
                             start: start != nil && !holds,
                             files: app.mirrorCatalog?.traits[d.model]?.weights ?? WeightChoices(), model: card.name) {
            availableLoRA($0, among: available)?.path
        }
        try checkSolverAxis(g, family: card.family, name: card.name)
        for cell in g.cells {
            guard let n = cell.steps, let t = app.mirrorCatalog?.traits[cell.model ?? d.model] else { continue }
            try checkSteps(n, scheduled: t.steps, defaultSteps: nil)
        }
        guard app.queued + g.count <= AppState.maxQueueLength else {
            let n = g.count, max = AppState.maxQueueLength, room = max - app.queued
            throw Refusal("queue_full", String(localized: "\(n) jobs for the grid: the queue has room for \(room) (\(max) jobs)"),
                          help: "silicontrol wait, then retry")
        }
        var settings = RenderSettings(identifier: card.id, modelName: card.name, prompt: prompt, format: format, steps: steps,
                                      guidance: guidance, loras: stack, references: references.count, solver: d.solver)
        settings.strength = strength
        settings.videoFormat = d.videoFormat
        settings.videoLength = try videoLength(d.seconds, family: card.family, name: card.name)
        settings.workaround = d.workaround
        settings.weights = weights
        settings.keepsSeed = d.seed != nil
        // The canvas shows it once the other Mac publishes it (`MirrorLink.explore`), and the line is its recipe.
        let on = mirror.macName
        do {
            try mirror.explore(g, settings: settings, format: !derived, references: references, start: start, end: end,
                               previews: d.previews ?? app.previews) { [self] answer in
                switch answer {
                case .refused(let text):
                    finish(c, Response.failure("refused", Problem(text).text))
                case let .gridQueued(grid, cells, estimate):
                    let added = cells.enumerated().map { i, r -> [String: Any] in
                        var o = json(mirror.jobs[r.ordinal] ?? MirrorProjection.job(r, ordinal: r.ordinal))
                        o["grid"] = "g\(grid)"; o["column"] = i % g.columns; o["row"] = i / g.columns
                        o["computing_on"] = on
                        return o
                    }
                    if d.wait {
                        for var o in added { o["type"] = "added"; emit(c, o) }
                        followMirroredGrid(mirror, grid, folder: folder, sheet: d.sheet, c)
                    } else {
                        finish(c, ["ok": true, "grid": "g\(grid)", "columns": g.columns, "rows": g.rows, "jobs": added,
                                   "estimate_s": estimate.map { Response.number($0, 1) } ?? NSNull(), "computing_on": on])
                    }
                default:
                    finish(c, Response.failure("internal", "unexpected answer"))
                }
            }
        } catch {
            throw Refusal("ref", Problem(error).text)
        }
    }

    /// **`wait g2` and `grid --wait` on a mirror**: each cell's image as it comes (written into `folder` if given), then —
    /// `sheet`, into the same folder — the sheet, drawn here from the cells' images, then the verdict.
    func followMirroredGrid(_ mirror: MirrorLink, _ g: Int, folder: String?, sheet: Bool = true, _ c: Connection) {
        // The state followed, once: the window may switch Mac meanwhile, and the listener must leave the one it joined.
        let app = self.app
        // A `grid`'s are known by its answer, before the series is published; a series of the window by the series alone.
        guard let jobs = mirror.grids[g] ?? app.series[g]?.jobs else {
            finish(c, Response.failure("unknown_job", String(localized: "no grid \("g\(g)") in this session"), help: "silicontrol status"))
            return
        }
        var tallies: [Int: [String: Any]] = [:]
        var told = Set<Int>()
        var concluded = false
        var token: UUID?
        func conclude() {
            guard !concluded, tallies.count == jobs.count else { return }
            concluded = true
            if let token { app.unsubscribe(token) }
            concludeGrid(g, of: app, jobs: jobs, tallies: tallies, folder: sheet ? folder : nil, extra: ["computing_on": mirror.macName], c)
        }
        func image(_ job: Int, _ e: Entry) {
            if jobs.contains(job), told.insert(job).inserted { emitImage(e, folder: folder, c) }
        }
        // What already came (a grid waited for later).
        for n in jobs {
            guard let t = app.completed[n] else { continue }
            tallies[n] = Self.json(t.issue, job: n, images: t.images, warnings: t.warnings)
            if let e = t.images.compactMap({ k in app.history.first { $0.ordinal == k } }).first { image(n, e) }
        }
        conclude()
        guard !concluded else { return }
        token = app.subscribe { [weak self] signal in
            guard self != nil else { return }
            if c.broken { if let token { app.unsubscribe(token) }; return }
            switch signal {
            case let .image(t, e): image(t.ordinal, e)
            case let .finished(t, issue) where jobs.contains(t.ordinal):
                tallies[t.ordinal] = Self.json(issue, job: t.ordinal, images: app.completed[t.ordinal]?.images ?? [],
                                               warnings: app.completed[t.ordinal]?.warnings ?? [])
            default:
                break
            }
            conclude()
        }
    }

    /// **`vary` on a mirror**: jobs with the image's settings and a
    /// variation seed each, an edit's images named by the image (`ofImage`) —, each answered by the other Mac.
    func varyOnMirror(_ mirror: MirrorLink, _ arguments: [String], _ c: Connection) async throws {
        let (e, amount, count) = try varyRequest(arguments)
        guard app.canVary(e) else {
            throw Refusal("model", String(localized: "\(e.name) has no variations: an enlargement or a crop, or its model is not ready"),
                          help: "silicontrol models")
        }
        guard app.queued + count <= AppState.maxQueueLength else {
            throw Refusal("queue_full", String(localized: "the queue is full (\(AppState.maxQueueLength) jobs)"),
                          help: "silicontrol wait, then retry")
        }
        let first = mirror.nextRequest
        let jobs = try await app.vary(e, amount, count: count)
        guard mirror.nextRequest - first == jobs.count else {
            throw Refusal("ref", app.problem?.text ?? String(localized: "This image could not be varied"))
        }
        answerQueued(mirror, from: first, count: jobs.count, c)
    }

    /// **All or none**: one refused, the jobs of the same command the other Mac took are taken back. One it has begun is
    /// stopped — at once if its start was published, else when it is.
    private func takeBack(_ answers: [RemoteAnswer?], _ mirror: MirrorLink) {
        let app = self.app
        var taken = Set(answers.compactMap { a -> Int? in if case let .queued(o, _, _, _)? = a { o } else { nil } }.filter { app.completed[$0] == nil })
        guard !taken.isEmpty, app.linkBlocker == nil else { return }
        var token: UUID?
        token = app.subscribe { signal in
            switch signal {
            case .started(let t) where taken.contains(t.ordinal): app.cancel()
            case .finished(let t, _):
                taken.remove(t.ordinal)
                if taken.isEmpty, let token { app.unsubscribe(token) }
            default: break
            }
        }
        for n in taken.sorted() {
            if app.currentJob?.ordinal == n { app.cancel() } else if let job = mirror.jobs[n] { app.remove(job) }
        }
    }

    /// **The word of the other Mac on `count` jobs a gesture just sent** (from request `first`): the command answers once all are in, with
    /// the jobs as the other Mac numbered them, or the first refusal.
    func answerQueued(_ mirror: MirrorLink, from first: Int, count: Int, single: Bool = false, _ c: Connection) {
        var answers: [RemoteAnswer?] = Array(repeating: nil, count: count)
        mirror.awaiting(from: first) { [self] i, a in
            answers[i] = a
            guard answers.allSatisfy({ $0 != nil }) else { return }
            if case .refused(let text)? = answers.first(where: { if case .refused? = $0 { true } else { false } }) {
                takeBack(answers, mirror)
                finish(c, Response.failure("refused", Problem(text).text))
                return
            }
            let added = answers.map { a -> [String: Any] in
                guard case let .queued(o, _, _, _)? = a else { return [:] }
                var j = mirror.jobs[o].map { json($0) } ?? ["job": "t\(o)"]
                j["computing_on"] = mirror.macName
                return j
            }
            finish(c, ["ok": true, single ? "job" : "jobs": single ? added[0] as Any : added, "computing_on": mirror.macName])
        }
    }

    /// **`enlarge` on a mirror**: the other Mac enlarges its own pixels. Its answer is the new image, or
    /// the need for Apple's model — which `--download` consents to, as here —, or a refusal.
    func enlargeOnMirror(_ mirror: MirrorLink, _ arguments: [String], cwd: String, _ c: Connection) throws {
        if arguments.contains(where: { ["--detailed", "--factor", "--creativity"].contains($0) }) {
            let first = mirror.nextRequest
            _ = try enlargeDetailed(arguments, cwd: cwd)
            // Its file no longer read: nothing was asked.
            guard mirror.nextRequest > first else { throw Refusal("ref", app.problem?.text ?? String(localized: "This image could not be enlarged")) }
            return answerQueued(mirror, from: first, count: 1, single: true, c)
        }
        // Dropped while the session is down: its answer would be waited for without end.
        if let down = app.linkBlocker { throw Refusal("link", down) }
        let (e, download) = try enlargeRequest(arguments)
        if let refusal = app.enlargeRefusal(e) {
            finish(c, Response.failure("refused", refusal))
            return
        }
        mirror.enlargeWaiters[e.ordinal, default: []].append { [self] outcome in
            switch outcome {
            case .done(let result):
                var o = json(result)
                o["computing_on"] = mirror.macName
                finish(c, ["ok": true, "image": o, "computing_on": mirror.macName])
            case .downloadRequired:
                finish(c, Response.failure("download_required", String(localized: "macOS does not have Apple’s enlargement model yet"),
                                           help: "silicontrol enlarge \(e.name) --download"))
            case .refused(let sentence):
                finish(c, Response.failure("refused", sentence))
            }
        }
        mirror.send(.enlarge(e.ordinal, download: download))
    }
}
