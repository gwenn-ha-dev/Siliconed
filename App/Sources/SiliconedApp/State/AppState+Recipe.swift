// **The line is the recipe of what the canvas shows** — the prompt, the source images, the model, the settings and the seed of the
// image, the render or the series looked at —, until something is changed: then it is a new image, begun from it (`RecipeDesk`).
//
// - **Opening an image compiles, loads and writes nothing**: its recipe is put in the line (`put`) without a word to what follows the
//   line's changes — the settings kept for its model (`keepForm`), the library's choice of files, the preparation (`preparationKey`).
//   They hear of it once it is changed or launched.
// - **A render followed is a recipe too**: changing it prepares the next one, which stays in the line when that render ends and
//   the canvas goes on to its image. A render that ends with no image gives its recipe back, as the image begun.
// - **In the gallery the line waits**: it takes the recipe of the image once it is opened.
// - **Another Mac's window does the same**, with what that Mac publishes.

import AppKit
import SiliconedKit
import SwiftUI

/// **What the canvas shows**, as the line follows it.
enum CanvasPlace: Hashable {
    case nothing, image(Entry.ID), render(Int), series(Int)
}

/// **Everything the line holds**: what a click on « Generate » renders.
struct LineRecipe {
    var model = "", modelName = ""
    var prompt = ""
    var inputs: [InputImage] = []
    var format = ModelCard.recommendedFormats[0]
    var loras: [LoRASlot] = []
    var steps = 8
    var guidance: Double?
    var solver = Solver.euler
    var videoFormat = Movie.Format.hevc
    var videoLength: VideoLength?
    var startStrength: Double?
    var weights: [Component: String] = [:]
    var seedChoice = SeedChoice.random
    /// The seed shown; read by the next render unless `seedChoice` draws another.
    var seed: UInt64 = 42
    var seedShown = false
    var variations: [Variation] = []
    var batch = 1
    var brackets: [Bracket] = []
    var seriesPlaced: [SeriesKey?] = [nil, nil]
}

extension LineRecipe: Equatable {
    /// The same image would come of both, but for a seed drawn: what a view numbers for itself does not count, nor a seed that is not read, nor its variations.
    static func == (a: LineRecipe, b: LineRecipe) -> Bool {
        a.model == b.model && a.prompt == b.prompt && a.format == b.format && a.steps == b.steps && a.guidance == b.guidance
            && a.solver == b.solver && a.videoFormat == b.videoFormat && a.videoLength == b.videoLength && a.startStrength == b.startStrength && a.weights == b.weights
            && a.seedChoice == b.seedChoice && (a.seedChoice == .random || a.seed == b.seed && a.variations == b.variations) && a.batch == b.batch
            && a.brackets == b.brackets && a.seriesPlaced == b.seriesPlaced
            && a.inputs.elementsEqual(b.inputs) { $0.id == $1.id && $0.role == $1.role }
            && a.loras.elementsEqual(b.loras) { $0.path == $1.path && $0.strength == $1.strength && $0.on == $1.on }
    }
}

/// **What the line says of itself**, moved only when it changes: the views read this, not each keystroke's recipe.
struct LineState: Equatable {
    /// What the canvas shows.
    var place = CanvasPlace.nothing
    /// The new image in the line: what it was begun from.
    var begunFrom: CanvasPlace?
    /// A new image was begun, and waits while the line shows another recipe.
    var waits = false

    /// The recipe of something shown, as it was made.
    var untouched: Bool { begunFrom == nil && place != .nothing }
    /// The line says « New image »: begun from something, not from an empty window.
    var saysNew: Bool { begunFrom.map { $0 != .nothing } ?? false }
}

/// What the window's undo manager calls for one image begun: its own target, so that its step leaves the stack alone with it.
final class BegunUndo {
    let replaces: Bool
    init(replaces: Bool) { self.replaces = replaces }
}

/// **The line as « Generate » took it**: once in the queue, the image begun that it was is no more (`AppState.left`).
struct LaunchedLine {
    let begun: Int?
    let recipe: LineRecipe
}

/// « Install » asked from the line: what renders once the model is there.
struct AwaitedInstall {
    /// The published model installed.
    let model: String
    let line: LaunchedLine
    var accepted = false
    /// The other Mac's job that brings it has begun: another one's is not awaited.
    var begun = false
}

extension AppState {
    // MARK: The canvas

    /// The render the canvas shows as it is made.
    var renderShown: Job? { currentJob.flatMap { followsRender || history.isEmpty && !blank ? $0 : nil } }

    /// **What the writer made of the line's prompt, for the render the canvas shows**: read under the prompt while it renders,
    /// not only once the image is there. `nil` once the line says something else.
    var writtenNow: String? {
        guard let job = renderShown, measurements.job?.ordinal == job.ordinal, let text = measurements.written,
              prompt == PromptAlternatives.escaping(job.settings.prompt) else { return nil }
        return text
    }

    var canvasPlace: CanvasPlace {
        if let run = shownRun { return .series(run.ordinal) }
        if let job = renderShown { return .render(job.ordinal) }
        return blank ? .nothing : selectedEntry.map { .image($0.id) } ?? .nothing
    }

    /// **The canvas shows something else**: the line takes its recipe — unless it moved by itself while a new image is prepared.
    func canvasMoved() {
        guard !putting, !galleryOpen else { return }
        let place = canvasPlace
        guard place != desk.place || lineHeld else { return }
        if movesByItself, desk.showsBegun { desk.drift(to: place); sayLine(); return }
        // Another image opened: what is being written is not for it, its prompt the same or not.
        if !movesByItself, place != desk.place { stopRewriting() }
        put(place)
    }

    /// The canvas moves with no gesture of the user's: a render starts, ends, its image comes.
    func byItself(_ move: () -> Void) {
        let was = movesByItself
        movesByItself = true
        defer { movesByItself = was }
        move()
    }

    /// The running render is another, or none.
    func renderChanged(from old: Job?) {
        if currentJob != nil { hasRendered = true }
        amendedStarts()
        if let old, !desk.showsBegun, desk.place == .render(old.ordinal) { leftRender = (old.ordinal, line) }
        // It waited for its model's license, its recipe given back to the line meanwhile: unchanged since, it is this render's.
        if let job = currentJob, let l = licenseLines.removeValue(forKey: job.ordinal) { leave(l) }
        // Under the gallery the canvas says nothing, and the line leaves the render that is over all the same: what is written in it goes
        // on from the render's image, and a recipe given back is told from that of what is shown.
        if galleryOpen, let old, desk.place == .render(old.ordinal) {
            if desk.showsBegun { desk.drift(to: canvasPlace); sayLine() } else { put(canvasPlace) }
        }
        byItself(canvasMoved)
        if let old, let end = completed[old.ordinal] { giveBack(old.ordinal, end.issue, images: end.images) }
    }

    // MARK: The line

    /// The line as it stands.
    var line: LineRecipe {
        LineRecipe(model: identifier, modelName: lineModelName, prompt: prompt, inputs: inputs, format: format, loras: loras, steps: steps,
                   guidance: guidance, solver: solver, videoFormat: videoFormat, videoLength: videoLength, startStrength: chosenStartStrength, weights: weightChoices.read,
                   seedChoice: seedChoice, seed: seed, seedShown: seedShown, variations: variations, batch: batch, brackets: brackets,
                   seriesPlaced: seriesPlaced)
    }

    /// The model's name, even once the library no longer knows it.
    var lineModelName: String { card?.name ?? (strangerName?.model == identifier ? strangerName?.name : nil) ?? identifier }

    /// **The line set whole**, and nothing told of it.
    func take(_ r: LineRecipe) {
        quietly {
            let wasKeeping = keeping
            keeping = false
            defer { keeping = wasKeeping }
            strangerName = (r.model, r.modelName)
            // The files of the recipe before are not this one's.
            if identifier == r.model, !borrowedWeights.isEmpty { borrowedWeights = [:]; readModelCatalog() }
            identifier = r.model
            prompt = r.prompt
            orientation = r.format.orientation
            format = r.format
            // Before the steps: a distilled LoRA brings its own (`followStated`).
            loras = r.loras.map(allowedStrength)
            steps = r.steps
            guidance = r.guidance
            solver = r.solver
            videoFormat = r.videoFormat
            videoLength = r.videoLength
            inputs = r.inputs
            chosenStartStrength = r.startStrength
            batch = r.batch
            brackets = r.brackets
            seriesPlaced = r.seriesPlaced
            // Read from these files, the library's own choice left as it is until this is changed or launched (`began`).
            borrow(r.weights)
            // The variations last: the seed drops them.
            seed = r.seed
            seedChoice = r.seedChoice
            variations = r.variations
            seedShown = r.seedShown
        }
        // Said, not refused: the file chosen now is read in its place.
        let gone = lostWeights(r.weights, of: r.model)
        lineNote = gone.isEmpty ? nil : String(localized: "File not in the library: \(Self.names(gone)). The one chosen is used.")
    }

    /// What the app itself changes in the line is no gesture of the user's.
    func quietly(_ change: () -> Void) {
        let was = putting
        putting = true
        defer { putting = was }
        change()
    }

    /// **The recipe of `place` put in the line**; an image begun waits.
    func put(_ place: CanvasPlace) {
        lineHeld = false
        switch place {
        case .image(let id): if let e = history.first(where: { $0.id == id }) { take(recipe(of: e)) }
        case .render(let ordinal): if let job = currentJob, job.ordinal == ordinal { take(recipe(of: job)) }
        case .series(let ordinal): if let run = series[ordinal] { take(run) }
        // Still there, the line is what it was before anything was written.
        case .nothing: if desk.place == .nothing { take(desk.recipe) } else { takeNothing() }
        }
        desk.look(at: place, recipe: line)
        lineTurns += 1
        sayLine()
    }

    /// The library or the other Mac's catalog was read again under the line.
    func settleLine() {
        guard !putting else { return }
        if desk.showsBegun { _ = desk.move(to: line); sayLine() }
        else if desk.place == .nothing || lineHeld { quietly { borrow(borrowedWeights) }; desk.look(at: desk.place, recipe: line) }
        else { put(desk.place) }
    }

    func recipe(of e: Entry) -> LineRecipe {
        if let image = e.brought { return bare(beside: image) }
        return recipe(e.settings, seed: e.seed, images: e.editImages, start: e.start, end: e.end)
    }

    /// An image nothing rendered: the line's model and its settings, no prompt, the image there without a role.
    private func bare(beside image: ReferenceImage) -> LineRecipe {
        var r = line
        (r.prompt, r.inputs, r.batch, r.brackets, r.seriesPlaced) = ("", [InputImage(shown: image, role: .neutral)], 1, [], [nil, nil])
        (r.startStrength, r.seedChoice, r.variations, r.seedShown) = (nil, .random, [], false)
        return r
    }

    private func recipe(of job: Job) -> LineRecipe {
        if let image = job.enlargement?.source.brought { return bare(beside: image) }
        var r = recipe(job.settings, seed: job.seeds.first ?? 0, images: NamedSubjects.editImages(job.references, subjectImages: job.settings.subjectImages),
                       start: job.start, end: job.end)
        r.batch = max(1, job.seeds.count)
        return r
    }

    private func recipe(_ s: RenderSettings, seed: UInt64, images: [ReferenceImage], start: ReferenceImage?, end: ReferenceImage?) -> LineRecipe {
        var r = LineRecipe(model: s.identifier, modelName: s.modelName, format: s.format, loras: s.loras, steps: s.steps, guidance: s.guidance,
                           solver: s.solver, videoFormat: s.videoFormat, videoLength: s.videoLength, startStrength: s.strength, weights: s.weights, seedChoice: s.keepsSeed ? .same : .random,
                           seed: seed, seedShown: true, variations: s.variations)
        // A job's prompt is an expanded one: its braces are characters, not a series.
        r.prompt = PromptAlternatives.escaping(s.prompt)
        r.inputs = images.enumerated().map { InputImage(shown: $0.element, role: $0.offset == 0 ? .edited : .reference) }
        if let start { r.inputs.append(InputImage(shown: start, role: .start)) }
        if let end { r.inputs.append(InputImage(shown: end, role: .end)) }
        return r
    }

    /// A series: what its cells share, the prompt as typed, and its axes as the line brackets them. What the window does not vary
    /// (models, steps, images) is left out.
    private func take(_ run: GridRun) {
        let first = run.cellJobs.first
        var r = recipe(run.settings, seed: run.grid.base.seed,
                       images: NamedSubjects.editImages(first?.references ?? [], subjectImages: first?.settings.subjectImages ?? 0),
                       start: first?.start, end: first?.end)
        r.prompt = run.settings.prompt
        take(r)
        quietly { setSeries(from: run.grid) }
    }

    /// **Starting from nothing**: the last settings, no prompt, no image.
    private func takeNothing() {
        quietly {
            let wasKeeping = keeping
            keeping = false
            defer { keeping = wasKeeping }
            if mirror == nil, let last = kept.model, readySet.contains(last) {
                if identifier == last { modelChanged() } else { identifier = last }
            }
            prompt = ""
            inputs = []
            chosenStartStrength = nil
            batch = 1
            brackets = []
            seriesPlaced = [nil, nil]
            seedChoice = .random
            variations = []
            seedShown = false
        }
        lineNote = nil
    }

    /// **Something of the line changed**: a new image is begun from what is shown, or goes on, or the recipe is as it was.
    @discardableResult
    func lineMoved() -> RecipeDesk<LineRecipe, CanvasPlace>.Move? {
        guard !putting else { return nil }
        let before = desk.begun?.id
        let move = desk.move(to: line)
        switch move {
        case .same, .goesOn: break
        case .began(let replaced): began(replacing: replaced)
        case .returned: if let before { forgetUndo(before) }
        }
        sayLine()
        if case .returned = move { sayWaiting() }
        return move
    }

    private func began(replacing replaced: RecipeDesk<LineRecipe, CanvasPlace>.Begun?) {
        lineHeld = false
        sayLine()
        if let b = desk.begun { registerBegun(b, replacing: replaced) }
        commitLine()
    }

    /// The model changed by hand, or a preset used: the settings kept for it are the line's.
    func settingsCameBack() {
        guard !putting else { return }
        lineNote = nil
        if lineMoved() == .goesOn { commitLine() }
    }

    /// The line's files and settings are the last ones chosen from now on: it was changed, or launched.
    func commitLine() {
        let asked = borrowedWeights
        borrowedWeights = [:]
        if !asked.isEmpty { quietly { choose(asked) } }
        keepForm(launched: true)
    }

    func sayLine() {
        let now = LineState(place: desk.place, begunFrom: desk.showsBegun ? desk.begun?.place : nil, waits: !desk.showsBegun && desk.begun != nil)
        if now != lineState { lineState = now }
    }

    /// Whether what an import or a download brought may go in the line: not in the recipe of what is looked at, nor where it would begin an
    /// image in the place of the one that waits.
    var lineTakesArrivals: Bool { !lineState.untouched && !lineState.waits }

    // MARK: What comes later

    /// **The line something was asked for**, for what comes once it may hold another: a picture read off the main thread.
    struct LineSpot { let place: CanvasPlace, begun: Int? }
    var lineSpot: LineSpot { LineSpot(place: desk.place, begun: desk.showsBegun ? desk.begun?.id : nil) }

    /// **`change` made to the line of `spot`**: the canvas elsewhere since, it is made there, on a new image that waits. `false`, and nothing
    /// done: that line was launched or is gone, or another image is being written.
    func change(lineOf spot: LineSpot, _ change: () -> Void) -> Bool {
        let here = desk.place
        if let id = spot.begun {
            guard let b = desk.begun, b.id == id else { return false }
            if desk.showsBegun { change(); return true }
            _ = desk.resume()
            take(b.recipe)
        } else {
            // A render followed goes on to its image by itself.
            if case .render = spot.place { change(); return true }
            if here == spot.place { change(); return true }
            guard !desk.showsBegun else { return false }
            switch spot.place {
            case .image(let id) where !history.contains { $0.id == id }: return false
            case .series(let ordinal) where series[ordinal] == nil: return false
            default: put(spot.place)
            }
        }
        change()
        put(here)
        return true
    }

    // MARK: Gestures

    /// **« Back to Its Recipe »**: the new image given up, the line is again that of what is shown. ⌘Z brings it back.
    func backToRecipe() {
        guard desk.showsBegun, let b = desk.begun else { return }
        forgetUndo(b.id)
        desk.back()
        put(canvasPlace)
        let target = BegunUndo(replaces: true)
        begunUndos[b.id] = target
        undoManager?.registerUndo(withTarget: target) { [weak self] _ in MainActor.assumeIsolated { self?.redoBegun(b) } }
        undoManager?.setActionName(String(localized: "Back to Its Recipe"))
    }

    /// **« New Image »**: a blank one, always — no image, no text, the last settings. One already begun waits in its own tile (`resumeImage`):
    /// taken up again here, it opened the image it came from, and « New » showed an old one (28/12).
    func newImage() {
        showLine()
        lineHeld = false
        stopRewriting()
        quietly { goBlank() }
        takeNothing()
        desk.look(at: .nothing, recipe: line)
        lineTurns += 1
        sayLine()
    }

    /// **The image begun, taken up again where it was left**; none, a blank one.
    func resumeImage() {
        showLine()
        guard !desk.showsBegun else { return }
        guard let b = desk.begun else { newImage(); return }
        switch b.place {
        case .image(let id) where history.contains { $0.id == id }: show(id)
        case .series(let ordinal) where series[ordinal] != nil: shownSeries = ordinal
        case .nothing: goBlank()
        default: break
        }
        if let b = desk.resume() { take(b.recipe) }
        lineTurns += 1
        sayLine()
    }

    /// Whether a new image is begun, in the line or waiting.
    var hasBegun: Bool { lineState.begunFrom != nil || lineState.waits }
    /// It has its own tile in the gallery — unless it changes a waiting render, whose tile opens it.
    var begunHasTile: Bool { hasBegun && amending?.begun != desk.begun?.id }
    /// What is written of it.
    var begunPrompt: String { lineState.begunFrom != nil ? prompt : desk.begun?.recipe.prompt ?? "" }

    /// The prompt of what the image begun in the line was begun from — of the waiting render it changes; `nil` when the line says no new image, and when it edits another
    /// image than that recipe did: its text is an instruction, not that prompt changed.
    var promptBefore: String? {
        guard lineState.saysNew || amended != nil, let base = amended != nil ? amending?.recipe : desk.begun?.base else { return nil }
        func edited(_ inputs: [InputImage]) -> InputImage.ID? { inputs.first { $0.role == .edited }?.id }
        return edits && edited(inputs) != edited(base.inputs) ? nil : base.prompt
    }

    /// The line in sight again: out of the gallery, of a comparison, of the image alone.
    func showLine() {
        componentsAway = false
        if compares { unmark() }
        galleryOpen = false
    }

    /// The same, for what is about to go in it: from the gallery, on the image begun when there is one.
    func bringLine() {
        if galleryOpen, hasBegun { resumeImage() } else { showLine() }
    }

    /// **This image on the canvas, its recipe in the line**: what a gesture on it starts from, made in the gallery, on a series' grid or
    /// on one of those compared.
    func open(_ entry: Entry) {
        guard galleryOpen || compares || canvasPlace != .image(entry.id) else { return }
        show(entry.id)
        galleryOpen = false
    }

    private func goBlank() {
        shownSeries = nil
        cropping = nil
        marked = []
        blank = true
        if inProgress { followsRender = false }
    }

    /// **A new image begun after what is shown**, nothing changed yet (`silicontrol reuse`).
    func beginAfterShown() {
        put(canvasPlace)
        if case .began(let replaced) = desk.begin() { began(replacing: replaced) }
    }

    // MARK: A render that waits

    /// The waiting render the line changes: « Generate » is « Update ».
    var amended: Job? {
        guard let a = amending, lineState.begunFrom != nil, desk.showsBegun, desk.begun?.id == a.begun else { return nil }
        return file.first { $0.ordinal == a.job }
    }

    /// Why a waiting render cannot be changed; `nil` when it can.
    func amendRefusal(_ job: Job) -> String? {
        // A followed Mac's queue read again after a cut names its renders without their images.
        if mirror != nil, job.settings.references != job.references.count || job.settings.strength != nil && job.start == nil {
            return String(localized: "This render’s images stayed on the other Mac: remove it, then ask for another.")
        }
        if job.enlargement != nil { return String(localized: "An enlargement has nothing to change: remove it, then ask for another.") }
        if gridCells[job.ordinal] != nil { return String(localized: "This render is part of a series: it changes with the whole series.") }
        return nil
    }

    /// **A waiting render's recipe in the line, to change it where it waits**: an image begun, which « Update » puts in its place in the
    /// queue (`enter`). Until then the render keeps its turn, as it was.
    func amend(_ job: Job) {
        if let reason = amendRefusal(job) { flash(reason); return }
        guard file.contains(where: { $0.id == job.id }) else { return }
        showLine()
        if let a = amending, a.job == job.ordinal, desk.begun?.id == a.begun { resumeImage(); return }
        // Another image written in the line waits, as when an image is opened.
        if desk.showsBegun { put(canvasPlace) }
        take(recipe(of: job))
        if case .same? = lineMoved(), case .began(let replaced) = desk.begin() { began(replacing: replaced) }
        guard let b = desk.begun else { return }
        amending = (b.id, job.ordinal, line)
        lineTurns += 1
    }

    /// **It starts before « Update »**: what was changed is a new image, and it is said; nothing changed, there is none.
    private func amendedStarts() {
        guard let a = amending, currentJob?.ordinal == a.job else { return }
        amending = nil
        guard let b = desk.begun, b.id == a.begun else { return }
        guard b.recipe == a.recipe else {
            flash(String(localized: "That render has started: your changes are a new image"))
            return
        }
        forgetUndo(b.id)
        let shown = desk.showsBegun
        desk.back()
        if shown { put(canvasPlace) } else { sayLine() }
    }

    // MARK: The seed

    /// **One of the two choices of the seed**, as its bubble gives them; the seeds compared are no longer. A line with no seed yet gets one to keep.
    func choose(_ choice: SeedChoice) {
        if varies(.seed) { removeAxis(.seed) }
        if choice == .same, !seedShown { seed = Request.drawnSeed() }
        seedChoice = choice
    }

    /// **The seed of the render launched now, and what its noise is turned by.** A variation is its seed's: another drawn leaves it out.
    func seedAtTheClick() -> (seed: UInt64, variations: [Variation]) {
        seedChoice == .random ? (Request.drawnSeed(), []) : (seed, variations)
    }

    // MARK: Launched

    /// The line, as a launch takes it.
    var launching: LaunchedLine { LaunchedLine(begun: desk.showsBegun ? desk.begun?.id : nil, recipe: line) }

    @discardableResult
    private func leave(_ l: LaunchedLine) -> Bool {
        guard let id = l.begun, desk.leave(id, as: l.recipe) else { return false }
        // The image has its prompt: « Back to Mine » was the line's.
        rewritten = nil
        // What it had replaced can still be brought back.
        if begunUndos[id]?.replaces == false { forgetUndo(id) }
        return true
    }

    /// **What the line asked for is in the queue**: the image begun is no more, and the line is that of the render the canvas
    /// follows — `job`, about to start. Changed while the queue judged it, it stays, as the next one.
    func left(_ l: LaunchedLine, job: Int?, follows: Bool = true) {
        leave(l)
        let move = { self.blank = false; self.followsRender = follows }
        guard !desk.showsBegun else { byItself(move); return }
        // The line is set below: told of a page no longer blank, it would take the recipe of the image under it.
        quietly(move)
        if currentJob == nil, follows, let job {
            // The render starts at once, or once the queue is let go: the line already says what it will, and is read again then.
            if line != l.recipe { take(l.recipe); lineTurns += 1 }
            desk.look(at: .render(job), recipe: line)
            lineHeld = true
            sayLine()
        } else {
            put(canvasPlace)
        }
    }

    /// The canvas goes to the renders, asked by a gesture that is not the line's: what is written there stays.
    func followRenders() {
        byItself {
            blank = false
            followsRender = true
        }
    }

    /// **A render that ended with no image gives its recipe back**: a new image, begun — when nothing else is being prepared and no
    /// other render follows.
    func giveBack(_ job: Int, _ issue: Issue, images: [Int]) {
        licenseLines[job] = nil
        // Out of the queue, however it left it: what changed it is a new image like another, with its tile.
        if amending?.job == job { amending = nil }
        // Gone before it started: the line was already its.
        if lineHeld, desk.place == .render(job) { leftRender = (job, line); put(canvasPlace) }
        guard leftRender?.job == job else { return }
        if case .finished = issue { leftRender = nil; return }
        guard images.isEmpty, file.isEmpty else { leftRender = nil; return }
        giveBack(job)
    }

    @discardableResult
    private func giveBack(_ job: Int) -> LaunchedLine? {
        guard let left = leftRender, left.job == job, !desk.showsBegun else { return nil }
        leftRender = nil
        take(left.recipe)
        // As what is shown already is: only a seed was drawn.
        if case .same? = lineMoved() { put(desk.place); return nil }
        lineTurns += 1
        return launching
    }

    /// The render waits for its model's license: the line keeps its recipe meanwhile.
    func holdForLicense(_ job: Int) {
        if let l = giveBack(job) { licenseLines[job] = l }
    }

    // MARK: ⌘Z

    private func registerBegun(_ b: RecipeDesk<LineRecipe, CanvasPlace>.Begun, replacing replaced: RecipeDesk<LineRecipe, CanvasPlace>.Begun?) {
        guard let undoManager else { return }
        let target = BegunUndo(replaces: replaced != nil), id = b.id
        begunUndos[id] = target
        undoManager.registerUndo(withTarget: target) { [weak self] _ in MainActor.assumeIsolated { self?.undoBegun(id, replaced) } }
        // Undone or redone, the step keeps the name it had: « Back to Its Recipe » is redone under its own.
        guard !undoManager.isUndoing, !undoManager.isRedoing else { return }
        undoManager.setActionName(String(localized: "New Image"))
    }

    /// The window leaves this state: nothing of it is undone any more.
    func forgetUndos() {
        for id in Array(begunUndos.keys) { forgetUndo(id) }
        forgetRemovals()
    }

    private func forgetUndo(_ id: Int) {
        guard let target = begunUndos.removeValue(forKey: id) else { return }
        undoManager?.removeAllActions(withTarget: target)
    }

    /// **⌘Z on an image begun**: the line is the recipe it was begun from, and the one it had replaced waits again.
    private func undoBegun(_ id: Int, _ replaced: RecipeDesk<LineRecipe, CanvasPlace>.Begun?) {
        if let b = desk.begun, b.id == id {
            let shown = desk.showsBegun
            desk.back()
            if shown { put(canvasPlace) }
            let target = begunUndos[id] ?? BegunUndo(replaces: replaced != nil)
            begunUndos[id] = target
            undoManager?.registerUndo(withTarget: target) { [weak self] _ in MainActor.assumeIsolated { self?.redoBegun(b) } }
        } else if let replaced, !desk.showsBegun {
            desk.restore(replaced)
        }
        sayLine()
        sayWaiting()
    }

    /// The new image that had been replaced is back, out of sight: said, with where it is.
    private func sayWaiting() {
        if lineState.waits { flash(String(localized: "The new image you had begun is back, in the gallery")) }
    }

    /// The image begun again, in the line if the canvas still shows what it was begun from.
    private func redoBegun(_ b: RecipeDesk<LineRecipe, CanvasPlace>.Begun) {
        let replaced = desk.begun
        desk.restore(b, replacing: replaced)
        if desk.place == b.place, let b = desk.resume() { take(b.recipe); lineTurns += 1 }
        registerBegun(b, replacing: replaced)
        sayLine()
    }

    // MARK: What is missing

    /// The LoRAs of the line the library does not hold for its model.
    var missingLoRAs: [String] {
        guard missing == nil, mirror == nil || mirrorCatalog != nil else { return [] }
        let there = Set(compatibleLoras.map(\.path))
        return activeLoRAs.map(\.path).filter { !there.contains($0) }.map(loraName)
    }

    /// « Generate » is « Install »: the model can be, and nothing else is in the way.
    var installs: Bool { modelToInstall != nil && linkBlocker == nil && libraryBlocker == nil && installBlocker == nil }

    /// **« Install », in the line**: the Models sheet opens on the model, its license and its size; the image renders once it is there.
    func installThenRender() {
        guard let model = modelToInstall else { return }
        let writes = !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        offerInstall(model)
        awaitedInstall = writes ? AwaitedInstall(model: model.id, line: launching) : nil
    }

    /// **The model is there**: what « Install » was clicked for renders, even with another recipe in the line since.
    func renderInstalled() {
        // Its prompt being written, it renders once that is over (`rewritePrompt`).
        guard let awaited = awaitedInstall, readySet.contains(awaited.model), installBlocker == nil, rewriting == nil else { return }
        awaitedInstall = nil
        let shown = desk.showsBegun ? desk.begun?.id : nil
        if awaited.line.begun == shown, shown != nil || line == awaited.line.recipe { render(); return }
        // Given up since, it does not render; waiting, it does as it was left.
        guard let id = awaited.line.begun, let b = desk.begun, b.id == id else { return }
        let now = line
        take(b.recipe)
        render(as: LaunchedLine(begun: id, recipe: b.recipe))
        take(now)
    }

    /// A job of the other Mac's library begins: the one asked, or a later one — that one failed.
    func awaitedJobBegan() {
        guard awaitedInstall?.accepted == true else { return }
        if awaitedInstall?.begun == true { awaitedInstall = nil } else { awaitedInstall?.begun = true }
    }
}
