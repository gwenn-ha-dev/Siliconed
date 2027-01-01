// **`AppState`: the render** — the queue, the grids, the estimates, a job removed or cancelled. A job's run on the engine
// is in `AppState+Execute.swift`; the state itself is in `AppState.swift`.

import AppKit
import ImageIO
import SiliconedKit
import SwiftUI
import UniformTypeIdentifiers

extension AppState {
    // MARK: Render

    /// **Puts a render in the queue**, and launches it if nothing is running.
    /// **Something varies** (`Series.swift`): the series' grid, one finished image per cell. `workaround`: the family's
    /// (`FamilyTraits.workaround`), its button's, for this render alone.
    /// `launch`: its place among what waits.
    /// `line`: what it takes the line as (`LaunchedLine`), the line as it stands by default.
    /// The task it returns ends once the queue's door has answered (`admit`), with its refusal, said already; `nil`, nothing was asked.
    @discardableResult
    func render(_ launch: GestureOrder.Launch = .last, workaround: Bool = false, as line: LaunchedLine? = nil) -> Task<EngineError?, Never>? {
        guard canRender, !workaround || offersWorkaround else { return nil }
        let line = line ?? launching
        // Changed where it waits, a render keeps the family's workaround it was asked with.
        let amended = amended, workaround = workaround || offersWorkaround && amended?.settings.workaround == true
        commitLine()
        // Everything that reads the state is taken here: the job no longer depends on the form.
        let (firstNumber, variations) = seedAtTheClick()
        let format = outputFormat
        guard let prompts = try? alternatives.get().prompts, (try? carried.get()) != nil else { return nil }
        if case .success(let g?) = seriesGrid(seed: firstNumber) {
            return renderSeries(g, format: format, variations: variations, workaround: workaround, launch: launch, as: line, replacing: amended?.ordinal)
        }
        // The edit's images as the render reads them, decoded once for the whole series.
        let edit = renderReferences
        // One job, one image: a prompt with groups, or a lot, is a series.
        let jobs = prompts.map { expanded in
            var settings = RenderSettings(identifier: identifier, modelName: card?.name ?? identifier, prompt: expanded,
                                          format: format, steps: steps, guidance: guidance, loras: activeLoRAs,
                                          references: edit.count, variations: variations, solver: effectiveSolver)
            settings.videoFormat = effectiveVideoFormat
            settings.videoLength = effectiveVideoLength
            settings.workaround = workaround
            settings.weights = weightChoices.read
            settings.keepsSeed = seedChoice == .same
            // **The subjects the text cites, translated here** (`namedJob`): their pictures after the edit's, the model
            // reading the rewrite, the text kept as typed.
            let (start, end) = (usedStart, usedEnd)
            let used = namedJob(expanded, settings: &settings, references: edit, model: model(identifier),
                                reads: mirror != nil ? readsImages : nil, citation: mirror != nil ? imageCitation : nil,
                                holding: holdsStart ? [start, end].compactMap { $0 }.count : 0)
            // A frame the model holds has no strength (`holdsStart`): the image goes all the same (`Job.start`).
            if start != nil && !holdsStart { settings.strength = startStrength }
            let plan = expectedPlan(steps: steps, format: format, strength: settings.strength)
            var job = Job(ordinal: nextJobNumber(), settings: settings,
                          seeds: [firstNumber],
                          references: used, previews: previews,
                          defaultSteps: card?.defaultSteps, plan: plan)
            job.start = start
            job.end = end
            return job
        }
        return Task {
            do throws(EngineError) { try await enqueue(jobs, launch, as: line, replacing: amended?.ordinal); return nil } catch { say(error); return error }
        }
    }

    /// **The series « Generate » renders**: its grid, each cell a finished image into the history under the series'
    /// tile, the canvas showing the grid as the cells come. In a mirror, the other Mac makes the cells, as it makes a render, and publishes the series back.
    private func renderSeries(_ g: RenderGrid, format: RecommendedFormat, variations: [Variation], workaround: Bool,
                              launch: GestureOrder.Launch, as line: LaunchedLine, replacing: Int?) -> Task<EngineError?, Never>? {
        var settings = RenderSettings(identifier: identifier, modelName: card?.name ?? identifier, prompt: prompt,
                                      format: format, steps: steps, guidance: guidance, loras: activeLoRAs, references: renderReferences.count,
                                      variations: variations, solver: effectiveSolver)
        settings.videoFormat = effectiveVideoFormat
        settings.videoLength = effectiveVideoLength
        settings.workaround = workaround
        settings.weights = weightChoices.read
        settings.keepsSeed = seedChoice == .same
        if usedStart != nil && !holdsStart { settings.strength = startStrength }
        if let mirror {
            do {
                try mirror.explore(g, settings: settings, references: renderReferences, start: usedStart, end: usedEnd, place: .init(launch, replacing: replacing)) { [weak self] in
                    self?.answered($0, line, replacing: replacing)
                }
            }
            catch { say(error) }
            return nil
        }
        // Read now: the form may change while the door judges.
        let (references, previews, start, end) = (renderReferences, previews, usedStart, usedEnd)
        return Task {
            do throws(EngineError) { try await enqueueGrid(g, settings: settings, references: references, previews: previews, named: true, start: start, end: end, launch: launch, as: line, replacing: replacing) }
            catch {
                // « Stop All » while the door judged: nothing to say.
                if error != .cancelled { say(error) }
                return error
            }
            return nil
        }
    }

    /// **A grid enters the queue**: one ordinary job per cell, in the grid's order, and the run that
    /// will lay their images out — the path of a series and of `silicontrol grid`. `settings`:
    /// what the cells share, the prompt as typed. `named`: each cell's `@name`s translated as a render's
    /// are (`namedJob`). `owner`: another Mac's (`MirrorServer`), whose series this window does not open (`shows`).
    /// `start`: the starting image every cell renders from (img2img, at `settings.strength`; a video's first frame,
    /// without) — dropped by a cell whose model does not start from one (a models axis). `end`: a video's last frame,
    /// dropped by a cell whose model does not hold its frames. Throws `.cancelled` where the queue was emptied,
    /// or the render to replace started, while the door judged.
    @discardableResult
    func enqueueGrid(_ grid: RenderGrid, settings: RenderSettings, references: [ReferenceImage], previews: Bool,
                     named: Bool = false, owner: Data? = nil, shows: Bool = true, start: ReferenceImage? = nil,
                     end: ReferenceImage? = nil, launch: GestureOrder.Launch = .last,
                     as line: LaunchedLine? = nil, replacing: Int? = nil) async throws(EngineError) -> (run: GridRun, jobs: [Job]) {
        let jobs = grid.cells.map { cell in
            var s = settings
            s.prompt = cell.prompt
            let card = cards.first { $0.id == (cell.model ?? settings.identifier) }
            // Another model's components are its own: the library's choice for it.
            if let m = cell.model { s.identifier = m; s.modelName = card?.name ?? m; if m != settings.identifier { s.weights = [:] } }
            s = naming(s)
            if let file = cell.dit { s.weights[.dit] = file }
            s.steps = cell.steps ?? card?.defaultSteps ?? settings.steps
            for (i, f) in cell.loraStrengths.enumerated() where s.loras.indices.contains(i) { s.loras[i].strength = f }
            if let l = cell.addedLoRA { s.loras.append(LoRASlot(path: l, strength: cell.addedStrength)) }
            if let solver = cell.solver { s.solver = solver }
            if let strength = cell.startStrength { s.strength = strength }
            var used = cell.image.map { references.indices.contains($0) ? [references[$0]] : [] } ?? references
            s.references = used.count
            let model = try? Model.named(s.identifier, in: library, weights: s.weights)
            // A models axis: a cell of another model renders at its own guidance, as at its own steps.
            if cell.model != nil { s.guidance = model?.chain.denoising.defaultGuidance }
            if let g = cell.guidance { s.guidance = g }
            // A cell whose model does not start from an image renders from noise; one that holds it reads it as image 1.
            let cellStart = start != nil && model?.chain.acceptsStartImage == true ? start : nil
            let holds = model?.chain.denoising.holdsStartImage == true
            let cellEnd = holds && model?.chain.acceptsStartImage == true ? end : nil
            if named {
                used = namedJob(cell.prompt, settings: &s, references: used, model: model, reads: mirror != nil ? readsImages : nil,
                                citation: mirror != nil ? imageCitation : nil, holding: holds ? [cellStart, cellEnd].compactMap { $0 }.count : 0)
            }
            // A models axis: a cell whose sampler walks Euler only renders Euler (its caption says none).
            if let model, !model.chain.denoising.solvers.contains(s.solver) { s.solver = .euler }
            // A frame the cell's model holds has no strength; an img2img cell of a series whose base holds its frame takes
            // its family's.
            if cellStart == nil || holds { s.strength = nil }
            else if s.strength == nil { s.strength = StartImage.defaultStrength(for: model?.card.family ?? card?.family) }
            let plan = model.map { Self.plan($0.chain.denoising, steps: s.steps, format: s.format, strength: s.strength) }
            var job = Job(ordinal: nextJobNumber(), settings: s, seeds: [cell.seed], references: used,
                          previews: previews, defaultSteps: card?.defaultSteps, plan: plan)
            job.start = cellStart
            job.end = cellEnd
            job.owner = owner
            return job
        }
        // Judged before the series exists: a refused cell leaves no grid behind.
        try await admit(jobs)
        // All taken out meanwhile (`clearQueue`): no grid to open on nothing.
        guard judging.contains(where: { waiting in jobs.contains { $0.id == waiting.id } }) else { throw .cancelled }
        guard !startedMeanwhile(replacing, jobs) else { throw .cancelled }
        lastGrid += 1
        var run = GridRun(ordinal: lastGrid, grid: grid, settings: settings, jobs: jobs.map(\.ordinal),
                          references: references.count)
        run.cellJobs = jobs
        run.owner = owner
        series[run.ordinal] = run
        for (i, job) in jobs.enumerated() { gridCells[job.ordinal] = (run.ordinal, i) }
        if let line { left(line, job: nil, follows: false) }
        // The history does not take the canvas from it: the renders are not followed.
        if shows { byItself { shownSeries = run.ordinal; followsRender = false; blank = false } }
        enter(jobs, launch, replacing: replacing)
        return (run, jobs)
    }

    /// **The settings with the file of every component named**: those they name, the library's choice as it is now for the
    /// others. A mirror's stay as they are: the files are the lender's, which names them at its own door.
    private func naming(_ s: RenderSettings) -> RenderSettings {
        guard mirror == nil, readySet.contains(s.identifier), let card = cards.first(where: { $0.id == s.identifier }) else { return s }
        var s = s
        s.weights = library.places(card).merging(s.weights) { _, named in named }
        return s
    }

    /// The grid and the cell a job renders, if it is one.
    func gridPlace(of job: Int) -> (grid: Int, cell: Int)? { gridCells[job] }

    /// **Ready-made jobs enter the queue, in order** — the path of the button, of the remote control and of a borrower:
    /// judged first (`admit`), all or none. In a mirror, the lender judges them as they reach its queue.
    /// `line`: what the line launched, which leaves it once they are in.
    /// `replacing`: the waiting job they take the place of (`amend`).
    func enqueue(_ jobs: [Job], _ launch: GestureOrder.Launch = .last, as line: LaunchedLine? = nil, replacing: Int? = nil) async throws(EngineError) {
        guard !jobs.isEmpty else { return }
        if let mirror {
            // The form is blocked while the link is down; what reaches here by another door is said, not dropped.
            if saysLinkDown() { return }
            do {
                for (i, j) in jobs.enumerated() {
                    try mirror.render(j, place: i == 0 ? .init(launch, replacing: replacing) : nil,
                                      answered: line.map { line in { [weak self] in self?.answered($0, i == 0 ? line : nil, replacing: replacing) } })
                }
            } catch { say(error) }
            return
        }
        let jobs = jobs.map { job in
            var job = job
            job.settings = naming(job.settings)
            return job
        }
        try await admit(jobs)
        if startedMeanwhile(replacing, jobs) { return }
        if let line { left(line, job: jobs[0].ordinal) }
        enter(jobs, launch, replacing: replacing)
    }

    /// **The waiting render `jobs` were to replace started while the door judged them**: said then (`amendedStarts`), the line keeps what
    /// was changed, and `jobs` end here.
    private func startedMeanwhile(_ replaced: Int?, _ jobs: [Job]) -> Bool {
        guard let replaced, !file.contains(where: { $0.ordinal == replaced }) else { return false }
        judging.removeAll { job in jobs.contains { $0.id == job.id } }
        for job in jobs { complete(job, .removed) }
        return true
    }

    /// The other Mac's word on what the line asked it: refused, it is said, and the line stays.
    private func answered(_ a: RemoteAnswer, _ line: LaunchedLine?, replacing: Int?) {
        defer { if case .refused = a {} else if replacing != nil, amending?.job == replacing { amending = nil } }
        switch a {
        case .refused(let r):
            say(Problem(r))
        case .queued(let job, _, _, _): if let line { left(line, job: job) }
        case .gridQueued: if let line { left(line, job: nil, follows: false) }
        }
    }

    /// **Jobs the door let in take their place**; one removed while it was judged (`clearQueue`, `remove`) ends there.
    /// `replacing`: a waiting job whose place they take — its rank, unless `launch` asks for another. Another Mac's go first among its own
    /// jobs, each of the others keeping its turn.
    func enter(_ asked: [Job], _ launch: GestureOrder.Launch, replacing: Int? = nil) {
        let kept = Set(judging.map(\.id)), ids = Set(asked.map(\.id))
        judging.removeAll { ids.contains($0.id) }
        for job in asked where !kept.contains(job.id) { complete(job, .removed) }
        let jobs = asked.filter { kept.contains($0.id) }
        guard !jobs.isEmpty else { return }
        // A new request over an empty queue closes what the last one said; a queue that goes on keeps it (`fail`).
        if !busy { problem = nil }
        let rank = replacing.flatMap { n in file.firstIndex { $0.ordinal == n } }
        let replaced = rank.map { file.remove(at: $0) }
        let owner = jobs[0].owner
        if launch != .last, owner != nil {
            let own = jobs + file.filter { $0.owner == owner }
            file += jobs
            for (i, job) in zip(file.indices.filter { file[$0].owner == owner }, own) { file[i] = job }
        } else {
            file.insert(contentsOf: jobs, at: launch == .last ? rank ?? file.endIndex : 0)
        }
        if let replaced {
            if amending?.job == replaced.ordinal { amending = nil }
            complete(replaced, .removed)
        }
        if inProgress {
            switch launch {
            case .last where replaced != nil: flash(String(localized: "Updated, at its place in the queue"))
            case .last: flash(String(localized: "Added to the queue (\(file.count) waiting)"))
            case .next: flash(String(localized: "Next, right after this image"))
            // Its end calls `next`, which takes the head of the queue.
            case .now: if owner == nil || currentJob?.owner == owner { task?.cancel() }
            }
        }
        next()
    }

    /// **Nothing more starts until it is let go**: the render under way ends, what waits stays in order. For what comes between two
    /// images (`AssistantModel`): a request the writer answers, a step rendered from the image just made. Each hold has its release.
    func holdQueue() { queueHolds += 1 }
    func releaseQueue() { queueHolds -= 1; next() }

    /// Launches the queue's first job if nothing is running. Called again at the end of each render,
    /// succeeded, stopped or failed: the queue empties by itself.
    /// The queue waits for an installation, which reads and writes GBs (`installBlocker`).
    /// A « Fast ×4 » under way is waited for too — memory a render would add to, never counted in its
    /// plan —; it calls `next` when it ends (`enlarged`).
    func next() {
        guard mirror == nil else { return }
        guard currentJob == nil, !file.isEmpty, libraryJob == nil else {
            // The activity ends with the queue, not while its jobs wait for the library.
            if currentJob == nil, file.isEmpty, let a = activity {
                ProcessInfo.processInfo.endActivity(a); activity = nil
            }
            // The queue through, what the form asked for meanwhile is compiled now.
            if currentJob == nil, file.isEmpty, let key = preparedKey { preparedShapes.formUnion(key.shapes) }
            return
        }
        guard enlarging == nil, queueHolds == 0 else { return }
        if activity == nil {
            activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .latencyCritical],
                                                             reason: "Image render")
        }
        let job = file.removeFirst()
        train = [job] + riders(of: job)
        delivered = []; started = [job.id]
        currentJob = job
        if job.enlargement == nil { preparedShapes.insert(shape(of: job)) }   // the worker prepares it before it computes
        fraction = 0; estimatedRemaining = nil; stage = nil; prerenders = [:]
        journal = []   // the warnings shown are this render's, not the last one that had any
        currentStep = 0; totalSteps = 0; batchImage = 0; batchSize = job.seeds.count
        measurements.beginJob(job)
        jobImages = []
        signal(.started(job))
        let said = problem
        task = Task {
            let issue = await executeWhenFree(job) { await self.execute($0) }
            let (last, riders) = (currentJob, train)
            currentJob = nil; prerenders = [:]; task = nil; train = []
            if case .failed(let p) = issue, p.code == EngineError.licenseNotAccepted(model: "").code {
                // **The engine holds the door, the app presents**: the job waits for the answer.
                problem = said
                awaitingLicense.append(job)
                holdForLicense(job.ordinal)
                if licenseRequest == nil, let card = cards.first(where: { $0.id == job.settings.identifier }) {
                    managementOpen = false
                    licenseRequest = LicenseRequest(card: card)
                }
            } else if riders.count > 1 {
                settle(riders, last: last, issue)
            } else {
                complete(job, issue, images: jobImages, warnings: journal)
            }
            next()
        }
    }

    /// **A render of the queue failed, and says so until it is closed**: the queue goes on, and a later success must not
    /// take the words away. One place for them all: the last, which render it was, and how many before it.
    func fail(_ job: Job, _ p: Problem) {
        var p = p
        p.render = job.enlargement != nil ? job.legend : "\(job.settings.modelName) · \(job.settings.format.width) × \(job.settings.format.height)"
        p.failures = (problem?.failures ?? 0) + 1
        problem = p
    }

    /// **The cells that render with `job`**: the queue's next ones, of its series, that are the same render under
    /// another cell (`Job.rendersAs`). They stay in the queue.
    private func riders(of job: Job) -> [Job] {
        guard let grid = gridCells[job.ordinal]?.grid else { return [] }
        return Array(file.prefix(Self.maxTrain - 1).prefix { gridCells[$0.ordinal]?.grid == grid && $0.rendersAs(job) })
    }

    /// **The job of an image of the running call**, made the running one: the one that was goes back to the queue, at
    /// its rank among the train's, unless its image came. `nil`: that job was removed from the queue meanwhile — the
    /// engine still computes its image (a call is not cut short), and nothing is made of it.
    func turn(to image: Int) -> Job? {
        guard train.count > 1, train.indices.contains(image) else { return currentJob }
        let rider = train[image]
        if currentJob?.id == rider.id { return rider }
        guard let at = file.firstIndex(where: { $0.id == rider.id }) else { return nil }
        file.remove(at: at)
        if let was = currentJob, !delivered.contains(was.id), let rank = train.firstIndex(where: { $0.id == was.id }) {
            let ranks = Dictionary(uniqueKeysWithValues: train.enumerated().map { ($1.id, $0) })
            file.insert(was, at: file.firstIndex { (ranks[$0.id] ?? .max) > rank } ?? file.endIndex)
        }
        currentJob = rider
        if started.insert(rider.id).inserted { signal(.started(rider)) }
        return rider
    }

    /// **A train's call ended**: the jobs whose image came have ended already (`execute`); the others, by how it ended.
    /// - stopped: « Stop » stops the running render and the queue continues — the cells not decoded yet with it;
    /// - refused or failed: one request, one answer — every job still open ends with it, none is tried again alone;
    /// - finished: a job still open is one the engine neither gave an image nor said lost (`Event.unusable`), a fault.
    private func settle(_ riders: [Job], last: Job?, _ issue: Issue) {
        if case .stopped = issue {
            if let last, !delivered.contains(last.id) { complete(last, .stopped, warnings: journal) }
            return
        }
        var verdict = issue
        if case .finished = issue {
            verdict = .failed(Problem(EngineError.internalFailure(component: "engine", detail: "the render ended without this job's image")))
        }
        for rider in riders where !delivered.contains(rider.id) {
            guard rider.id == last?.id || file.contains(where: { $0.id == rider.id }) else { continue }
            file.removeAll { $0.id == rider.id }
            if case .failed(let p) = verdict { fail(rider, p) }
            complete(rider, verdict, warnings: journal)
        }
    }

    /// **The user accepted the license**: the library records it (the engine reads it at every render),
    /// and the jobs that waited for it go back to the head of the queue, in their order.
    func acceptLicense(_ card: ModelCard) {
        if mirror != nil { answerLicense(card, accepted: true); return }
        do { try library.acceptLicense(card) } catch {
            problem = Problem(error)
            return
        }
        licenseRequest = nil
        let waiting = awaitingLicense.filter { $0.settings.identifier == card.id }
        awaitingLicense.removeAll { $0.settings.identifier == card.id }
        file.insert(contentsOf: waiting, at: 0)
        presentNextLicense()
        next()
    }

    /// **Declined**: the jobs that waited end with the engine's refusal, as they would have.
    func declineLicense(_ card: ModelCard) {
        if mirror != nil { answerLicense(card, accepted: false); return }
        licenseRequest = nil
        let refused = awaitingLicense.filter { $0.settings.identifier == card.id }
        awaitingLicense.removeAll { $0.settings.identifier == card.id }
        let p = Problem(EngineError.licenseNotAccepted(model: card.id))
        for job in refused { complete(job, .failed(p)) }
        problem = p
        presentNextLicense()
    }

    private func presentNextLicense() {
        guard licenseRequest == nil, let job = awaitingLicense.first,
              let card = cards.first(where: { $0.id == job.settings.identifier }) else { return }
        licenseRequest = LicenseRequest(card: card)
    }

    /// The per-image plan that the chosen model's denoiser foresees for these settings.
    func expectedPlan(steps: Int, format: RecommendedFormat, strength: Double? = nil) -> DenoisingPlan? {
        chain.map { Self.plan($0.denoising, steps: steps, format: format, strength: strength) }
    }

    /// **The per-image plan a denoiser foresees** — the rack's render, a grid's cell, a variation. `strength`: img2img's,
    /// when the render starts from an image — it starts that many steps in (`Strength.startStep`).
    static func plan(_ denoising: any DenoisingModule, steps: Int, format: RecommendedFormat, strength: Double?) -> DenoisingPlan {
        let f = denoising.space.factor
        let start = strength.map { min(steps, Strength.startStep(steps: steps, strength: $0)) } ?? 0
        return denoising.plan(height: format.height / f, width: format.width / f, steps: steps, start: start)
    }

    /// The remaining time of the running render at instant `date`, counted down from the last event.
    /// Before its first step the engine has no pace of its own yet: the pace learned for this
    /// model and format stands in, counted from the job's start — else the render weighed nothing.
    func remaining(at date: Date) -> Double? {
        if let e = estimatedRemaining { return max(0, e - date.timeIntervalSince(remainingInstant)) }
        // Another program's render has no end to count down to.
        guard !machineHeld, let job = currentJob, let planned = estimation(job), let begin = measurements.begin else { return nil }
        // Outlived before the first step (a compilation, a slow read), the pace learned says nothing more: « 0 s left » was false.
        let left = planned - date.timeIntervalSince(begin)
        return left > 0 ? left : nil
    }

    /// **Core AI compiles**: a function the cache of the render under way does not hold (`Engine.Held.compiling`) — a
    /// model's first render, a new size, another share of the Neural Engine —, or what a preparation compiles ahead
    /// (`compilingAhead`), which a render asked meanwhile waits for. What it waits for then is paid once, and no
    /// countdown says it.
    var compilingCoreAI: Bool {
        aheadCompiles || inProgress && (renderCompiles || enlargementCompiles) && !machineHeld
    }

    /// **The time remaining before the queue is empty**, and whether it is complete: the running render
    /// (its own estimate), then each wait at the learned pace for its model and format.
    /// A wait never measured, or a shape still to prepare, makes the estimate partial — a minimum, said as such.
    func remainingInQueue(at date: Date) -> (seconds: Double, isComplete: Bool) {
        let end = queueStarts(at: date).end
        return (end.seconds, end.isComplete)
    }

    /// The planned duration of a waiting job, or `nil` if it was never measured.
    func estimation(_ t: Job) -> Double? {
        if mirror != nil { return mirrorEstimates[t.ordinal] }
        guard let v = speeds[t.speedKey], let plan = t.plan else { return nil }
        return v.duration(plan, images: t.seeds.count)
    }

    /// The planned duration of these jobs together, or `nil` if one was never measured.
    func estimation(of jobs: [Job]) -> Double? {
        var total = 0.0
        for j in jobs {
            guard let e = estimation(j) else { return nil }
            total += e
        }
        return total
    }

    /// Stops the running render; the queue continues. The engine checks for cancellation between the
    /// layers: stopping takes 0.03 to 0.41 s.
    func cancel() { if mirror != nil { tell(.cancel) } else { task?.cancel() } }

    /// Removes a render that is still waiting — in the queue, or for its model's license.
    func remove(_ job: Job) {
        if mirror != nil { tell(.removeJob(job.ordinal)); return }
        if awaitingLicense.contains(where: { $0.id == job.id }) {
            awaitingLicense.removeAll { $0.id == job.id }
            if let id = licenseRequest?.card.id, !awaitingLicense.contains(where: { $0.settings.identifier == id }) {
                licenseRequest = nil
                presentNextLicense()
            }
            complete(job, .removed)
            return
        }
        // Still at the door: said removed as it would have entered (`enter`).
        judging.removeAll { $0.id == job.id }
        guard file.contains(where: { $0.id == job.id }) else { return }
        file.removeAll { $0.id == job.id }
        complete(job, .removed)
    }

    /// Empties the queue and stops the running render.
    func stopAll() {
        if mirror != nil { tell(.stopAll); return }
        clearQueue()
        task?.cancel()
    }

    func clearQueue() {
        if mirror != nil { tell(.clearQueue); return }
        let removedNames = file + awaitingLicense
        file.removeAll()
        judging.removeAll()
        awaitingLicense.removeAll()
        licenseRequest = nil
        for t in removedNames { complete(t, .removed) }
    }

    /// The window closes: nothing must keep occupying the GPU with no view to show it.
    func unmount() {
        toastTask?.cancel()
        clearQueue()
        task?.cancel()
    }
}
