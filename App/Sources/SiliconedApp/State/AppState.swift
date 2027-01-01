// **The app's state**: what the user sets, what the render shows, the history.
//
// **Incognito by default**: the history lives in memory and dies with the
// process. Nothing is written to disk without an explicit gesture — "Save", "Copy" —,
// no temporary file, no preference, no log: nothing that Spotlight or recent items
// could find. **The exceptions**, each a gesture of the user: the preferences (UserDefaults) — the
// comparison's curtain, switch or side by side
// (`Curtain.mode`), the beta « Negative LoRA Strengths » switch
// (`negativeLoRAKey`), the file format of the last export (`exportFormatKey`), the folder of « Save Every Image To… », off
// unless the user turns it on — each new image is then written there (`EveryImage`) —, the frames of the main window and of the Prompt Lab's (a place on the screen, nothing of what was made), the Macs paired and the lending switch (`OtherMacs`) — like the system language the app follows —, the licenses accepted, which the library keeps itself (`<local>/accepted-licenses.json`) because its
// engine refuses a render without them, where the library is when the user moved it (`<local>/library-location`,
// `AppState+Place.swift`), and the rack's settings per model with the last model (`<local>/kept-settings.json`,
// `KeptSettings`, issue 21): the LoRAs' file names and strengths, the steps, the solver, the size — settings, never the
// prompt, the seed nor the images. The named subjects (`Subjects.swift`) live in memory, like
// the history.
//
// **The models in front** are the library's families, in the order it declares them (`frontFamilies`): nothing is
// filtered.
//
// **The main thread does no computing**: the engine runs on its queue, and what the app does with
// the pixels — decoding the reference image, encoding the PNG, reducing the thumbnail — goes to a
// detached task. The catalog (ready models, compatible LoRAs, what is missing) is read from disk when
// it changes, never at each drawing of the view.
//
// **All the phrases go through `String(localized:)`** or through a `Text` key: the table is
// `Localizable.xcstrings` (English source, then fr de es it ja zh-Hans), which `tools/app.sh` synchronizes and compiles.
// The engine's refusals are translated case by case in `Problems.swift`.
//
// A client of `Siliconed` from the same package (`import`, never `@testable`): it reaches the library's
// `package` symbols, never its internals. The view is in `MainView.swift`, the window in `MainWindow.swift`, the app in `App.swift`.

import AppKit
import ImageIO
import SiliconedKit
import SwiftUI
import UniformTypeIdentifiers

@MainActor @Observable
final class AppState {
    /// The library: this Mac's, or the one the user moved or opened elsewhere (`AppState+Place.swift`).
    var library: Library
    /// The library's disk is connected (re-read when a volume comes or goes: `watchVolumes`).
    var libraryReachable = true
    @ObservationIgnored var volumeObservers: [NSObjectProtocol] = []
    /// All the known models — the publisher's, then the imported ones (`Library.cards()`).
    var cards: [ModelCard] = []
    /// The ready models (all their files present).
    var readySet: Set<String> = []
    /// Counts the readings of the library (`refreshCatalog`): what follows the library without being one of the
    /// values above — a lender's catalog of LoRAs — observes it, since a value set equal to itself tells no one.
    var libraryRead = 0

    // ── What the app shows ──
    /// **The families in front**, **in the order every list shows them** (the rack's picker, the Models sheet, the
    /// welcome, `silicontrol models`): the library's, as it declares them, a video's among them.
    static let frontFamilies = Family.allCases
    private static let negativeLoRAKey = "negativeLoRAStrengths"
    /// **Negative LoRA strengths** (Experimental): W + s·ΔW with s < 0 pushes the image away from what
    /// the LoRA learned — meant for « slider » LoRAs, trained as a difference to be used from −x to +x;
    /// on an ordinary LoRA it mostly damages the image, hence the switch. The engine takes any finite
    /// strength (`LoRA.materialize` folds it into `down`, sign included): the gate is the app's, for
    /// the rack, a series and `silicontrol` alike. Off, the strengths already set come back to 0.
    var negativeLoRAStrengths = UserDefaults.standard.bool(forKey: AppState.negativeLoRAKey) {
        didSet {
            guard negativeLoRAStrengths != oldValue else { return }
            UserDefaults.standard.set(negativeLoRAStrengths, forKey: Self.negativeLoRAKey)
            if !negativeLoRAStrengths {
                quietly {
                    loras = loras.map(allowedStrength)
                    brackets = brackets.map { b in
                        var b = b
                        b.numbers = b.key == .startStrength ? b.numbers : b.numbers.map { max(0, $0) }
                        b.strength = max(0, b.strength)
                        return b
                    }
                }
                settleLine()
            }
        }
    }
    private static let sizeScalesBetaKey = "sizeScalesBeta"
    /// **Size in two scales, the Beta option** (Settings ▸ Advanced ▸ Beta): off by default. On, the rack's Size menu becomes a
    /// proportion and a resolution (`SizeScales`). Only the rack changes: the sizes, the pencil, `silicontrol` are the same.
    var sizeScalesBeta = UserDefaults.standard.bool(forKey: AppState.sizeScalesBetaKey) {
        didSet { UserDefaults.standard.set(sizeScalesBeta, forKey: Self.sizeScalesBetaKey) }
    }
    private static let assistantKey = "assistant"
    /// **Assistant** (Settings › General, `silicontrol set assistant`), off by default: what is asked in plain words becomes the line's
    /// settings (`AssistantModel`). Shown only with a writer to run it (`offersAssistant`).
    var assistantOn = UserDefaults.standard.bool(forKey: AppState.assistantKey) {
        didSet { UserDefaults.standard.set(assistantOn, forKey: Self.assistantKey) }
    }
    private static let shortPromptsKey = "writesShortPrompts"
    /// **Write Out Short Prompts** (`silicontrol set short-prompts`), on by default: a model that reads only a detailed
    /// description (`FamilyTraits.shortPrompt`) has a prompt under its threshold written out by the writer, as its render's
    /// first stage (`Engine.Stage.writing`). Off, a prompt under the floor is refused.
    var writesShortPrompts = UserDefaults.standard.object(forKey: AppState.shortPromptsKey) as? Bool ?? true {
        didSet { UserDefaults.standard.set(writesShortPrompts, forKey: Self.shortPromptsKey) }
    }

    /// What a render by `identifier` sends the writer for a short prompt (`Request.rewrite`): its family's Rewrite
    /// instruction (`WriterGesture.edits`); `nil` when the switch is off. The engine writes only for a family that
    /// declares the threshold, and only a prompt under it. **An edit** (`editing`: the render brings references) is sent
    /// the family's edit instruction instead, the writer seeing the references; `nil` for a family that has none: the
    /// edit goes as typed. `length`: a video's, which bounds its shots.
    func shortPromptInstruction(_ identifier: String, editing: Bool = false, length: VideoLength? = nil) -> String? {
        guard writesShortPrompts, let family = Family(model: identifier) else { return nil }
        return WriterGesture.shared.edits.sent(family, editing ? .edit : .rewrite).map { family.traits.instruction($0, for: length) }
    }
    /// **Whether the line's prompt will be written out before its render**, by the render's own rule (`Engine.written`): said
    /// in the line before the click (`LineView`). A followed Mac says it of its own: its switch, its tokenizer, its writer.
    func writesOut() async -> Bool {
        guard missing == nil, card?.traits.shortPrompt != nil, !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return false }
        if let mirror { return await mirror.writesOut(prompt, model: identifier, editing: edits) }
        guard shortPromptInstruction(identifier, editing: edits) != nil, let model = model(identifier) else { return false }
        let prompt = prompt
        return await Task.detached(priority: .utility) { Admission.writesOut(prompt, model: model) }.value
    }
    /// What `writesOut` depends on.
    struct WritingKey: Equatable { let prompt: String, model: String, edits: Bool, on: Bool, missing: String?, down: String? }
    var writingKey: WritingKey { .init(prompt: prompt, model: identifier, edits: edits, on: writesShortPrompts, missing: missing, down: linkBlocker) }
    private static let exportFormatKey = "exportFormat"
    /// **The file format the last export used** (PNG, JPEG or HEIC): the next Save and Export open on it.
    var exportFormat = ExportFormat(rawValue: UserDefaults.standard.string(forKey: AppState.exportFormatKey) ?? "") ?? .png {
        didSet { UserDefaults.standard.set(exportFormat.rawValue, forKey: Self.exportFormatKey) }
    }
    /// **Whether the engine may give work to the Neural Engine**: always, but for a diagnosis (`silicontrol set
    /// neural-engine off`, a Neural Engine a macOS update broke). Never kept: the next launch allows it again, so that no
    /// forbidding stays set and forgotten. Pushed to the engine (`CoreAI.neuralEngine`) before any plan reads it — by this
    /// Mac's state alone: a mirror computes nothing, and its creation would allow again what was forbidden here.
    var neuralEngine = true {
        didSet { CoreAI.neuralEngine = neuralEngine }
    }
    /// **Debug live** (`silicontrol set debug-live`, no switch in the window): the renders asked from now on record
    /// their trace — each DiT step's units, busy and idle, step by step; the text encoder's and the decoder's calls; each
    /// stage's opening and close piece by piece (`CoreAI.debugLive`). Off at every launch, never kept: nothing is
    /// measured unless asked.
    var debugLive = false {
        didSet { CoreAI.debugLive = debugLive }
    }
    /// The range of a LoRA's strength slider; a figure typed goes past it (`LoRAStrength`).
    var loraStrengthRange: ClosedRange<Double> { LoRAStrength.slider(negative: negativeLoRAStrengths) }
    /// `slot` with its strength at 0 if negative while the switch is off.
    func allowedStrength(_ slot: LoRASlot) -> LoRASlot {
        var s = slot
        if !negativeLoRAStrengths { s.strength = max(0, s.strength) }
        return s
    }
    /// A grid that sets a negative strength while the switch is off.
    func refusesNegativeStrength(_ g: RenderGrid) -> Bool {
        !negativeLoRAStrengths && g.cells.contains { $0.loraStrengths.contains { $0 < 0 } || ($0.addedLoRA != nil && $0.addedStrength < 0) }
    }
    /// Where a family comes in a list.
    static func displayRank(_ family: Family) -> Int { frontFamilies.firstIndex(of: family) ?? frontFamilies.count }
    /// `items` in the display order of their family, each family's own order kept (the publisher's
    /// model before its imported fine-tunes).
    static func inDisplayOrder<T>(_ items: [T], family: (T) -> Family) -> [T] {
        items.enumerated()
            .sorted { (displayRank(family($0.element)), $0.offset) < (displayRank(family($1.element)), $1.offset) }
            .map(\.element)
    }
    /// The models the list offers: the front families' (and their imported fine-tunes), or all of them.
    var visibleCards: [ModelCard] { Self.inDisplayOrder(cards, family: \.family) }
    /// The visible models ready to render — empty at first launch: the canvas welcomes (`Welcome`).
    var visibleReady: [ModelCard] { visibleCards.filter { readySet.contains($0.id) } }
    /// The first ready model in the lists' order; none ready, the product's default (`Family.default`).
    private var defaultIdentifier: String { visibleReady.first?.id ?? ModelCard.of(.default).id }

    // ── What the user sets ──
    var identifier = "" {
        didSet {
            guard identifier != oldValue else { return }
            // One change of the line, not one per setting that follows.
            quietly {
                // Each family has its own default strength: a strength chosen for one does not follow to another.
                if cards.first(where: { $0.id == oldValue })?.family != card?.family { chosenStartStrength = nil }
                modelChanged()
            }
            settingsCameBack()
            rewritingFollows()
        }
    }
    var prompt = "" {
        didSet {
            lineMoved()
            rewritingFollows()
            describedFollows()
            if prompt != oldValue, problem?.isOfThePrompt == true { problem = nil }
        }
    }
    /// « Rewrite » (`AppState+Rewrite`): the writing under way, and what the last one gave.
    var rewriting: Rewriting?
    var rewritten: Rewritten?
    /// This Mac's library holds a writer.
    var hasWriter = false
    var orientation = RecommendedFormat.Orientation.square { didSet { orientationChanged() } }
    var format = ModelCard.recommendedFormats[0] { didSet { lineMoved(); keepForm() } }
    var loras: [LoRASlot] = [] { didSet { followStated(from: oldValue); lineMoved(); keepForm() } }
    /// **The render's images, each with its role** (`AppState+Inputs.swift`): the image edited and the references
    /// (a model that reads images), the image an img2img starts from (a model that starts from one), the neutral ones waiting
    /// for a role. Brought by the Prompt Lab, a drop, « Edit This Image », ⌘V or the remote control; `references` and
    /// `startImage` read them.
    var inputs: [InputImage] = [] { didSet { lineMoved() } }
    /// **The start's strength** (diffusers' `strength`, `StartImage`): how far the render moves from the image — retouched in the rack
    /// between two renders. In hundredths. The family's default (`StartImage.defaultStrength`) until one is chosen; forgotten
    /// when the rack changes family.
    var startStrength: Double {
        get { chosenStartStrength ?? defaultStartStrength }
        set { chosenStartStrength = newValue }
    }
    var chosenStartStrength: Double? { didSet { lineMoved() } }
    var steps = 8 { didSet { lineMoved(); keepForm() } }
    /// **The guidance scale** (`Request.guidance`), the model's own unless chosen (`defaultGuidance`); `nil` on a model that
    /// does not guide.
    var guidance: Double? { didSet { lineMoved(); keepForm() } }
    /// **A video's codec** (`Movie.Format`), chosen before the render: offered where the form's model makes videos
    /// (`makesVideo`). What a render takes is `effectiveVideoFormat`: HEVC on any other.
    var videoFormat = Movie.Format.hevc { didSet { lineMoved() } }
    var makesVideo: Bool { mirror != nil ? traits?.video ?? false : model(identifier)?.family.traits.video ?? false }
    var effectiveVideoFormat: Movie.Format { makesVideo ? videoFormat : .hevc }
    /// **A video's length** (`Request.videoFrames`), chosen beside the size; `nil`, the shortest of the form's model. What a
    /// render takes is `effectiveVideoLength`: `nil` too where the model does not make that one.
    var videoLength: VideoLength? { didSet { lineMoved() } }
    var videoLengths: [VideoLength] { card?.family.traits.videoLengths ?? [] }
    var effectiveVideoLength: VideoLength? { videoLength.flatMap { videoLengths.dropFirst().contains($0) ? $0 : nil } }
    /// **The workaround the rack's model offers** (`FamilyTraits.workaround`), by its card's family — a lender's too, the
    /// two Macs being the same build.
    var workaround: FamilyTraits.Workaround? { card?.family.traits.workaround }
    /// **Whether its button is offered**: the model has one, and the render reads no picture — an edit, or a text that
    /// cites a subject, already reads its own.
    var offersWorkaround: Bool { workaround != nil && references.isEmpty }
    /// **The solver** (`Solver`), offered on the models whose sampler walks it
    /// (`offeredSolvers`). What a render takes is `effectiveSolver`: a choice the form's model does
    /// not offer is Euler.
    var solver = Solver.euler { didSet { lineMoved(); keepForm() } }
    /// The families whose samplers walk every solver (`FamilyTraits.everySolver`).
    static let solverFamilies = Set(Family.allCases.filter(\.traits.everySolver))
    /// The solvers the rack offers: all four on those families, Euler alone otherwise.
    var offeredSolvers: [Solver] {
        card.map({ Self.solverFamilies.contains($0.family) }) == true ? Solver.allCases : [.euler]
    }
    var effectiveSolver: Solver { offeredSolvers.contains(solver) ? solver : .euler }
    /// **What the next image keeps of the seed** (`SeedChoice`): drawn at random by default. A variation belongs to its
    /// seed: another seed drops it.
    var seedChoice = SeedChoice.random { didSet { lineMoved() } }
    var seed: UInt64 = 42 { didSet { seedShown = true; if seed != oldValue { variations = [] }; lineMoved() } }
    /// Whether the line has a seed to show: none in a line that starts from nothing, until one is set. Set by `seed`, and carried
    /// across a switch of Mac (`copyForm`).
    var seedShown = false
    /// **The variations the line's seed carries** (`Request.variations`) — only ever set by the recipe of a
    /// variation (looked at, or in a PNG). They are their seed's: a render that draws another leaves them out; one that turns
    /// the image's noise adds its own after them.
    var variations: [Variation] = [] { didSet { lineMoved() } }
    var batch = 1 { didSet { lineMoved() } }
    var previews = true
    /// **The named subjects** (`Subjects.swift`): the Prompt Lab's library, in memory. The rack does not read them.
    let subjects: SubjectLibrary
    /// **The knobs bracketed** (`Series.swift`), in the order bracketed — the words are the text's groups, « N images » the lot.
    var brackets: [Bracket] = [] { didSet { lineMoved() } }
    /// Where the hand put the series' axes, `[columns, rows]` (`SeriesLayout`).
    var seriesPlaced: [SeriesKey?] = [nil, nil] { didSet { lineMoved() } }
    /// The knob whose « Bracket… » bubble is open.
    var bracketing: SeriesKey?
    /// **The series whose grid the canvas shows** rather than an image (`SeriesCanvas`): its yellow line's click in the gallery, « Generate »
    /// with something bracketed, `silicontrol grid`. Any image chosen takes the canvas back. Leaving the grid loads the
    /// image the strip marks: a series renders its cells without choosing one, and the canvas would come back empty.
    var shownSeries: Int? {
        didSet {
            // A grid opened fills the canvas, whatever size the hand gave its cells the last time it was shown.
            if shownSeries != oldValue { seriesFit = nil }
            if shownSeries == nil, oldValue != nil { loadSelectedImage() }
            if shownSeries != oldValue { canvasMoved() }
        }
    }
    /// A grid cell's long side on the canvas, in points: the slider, the pinch, ⌘+ ⌘−.
    var exploreCellSide: CGFloat = 220
    /// **How the shown series was last fitted to the canvas** (`SeriesFit`): whether its cells follow the window, and the
    /// side ⌘0 gives back.
    var seriesFit: SeriesFit?
    static let cellSides = SeriesFit.sides
    static func clampedCellSide(_ s: CGFloat) -> CGFloat { SeriesFit.clamped(s) }

    // ── The chosen model's catalog: read from disk when it changes, not at each drawing ──
    /// The chosen model's chain — what the boxes draw. `nil` if it is not installed.
    private(set) var chain: Chain?
    /// The library's LoRAs for the chosen model.
    var compatibleLoras: [LoRACard] = []
    /// **The files each component of the chosen model may be read from, and those it is** (`Library.choices`), read with the
    /// catalog — their headers are on the disk —; in a mirror, the lender's (`RemoteTraits.weights`).
    var weightChoices = WeightChoices() { didSet { lineMoved() } }
    /// What the chosen model is missing (the library's message), or `nil` if it is ready.
    var missing: String?

    /// Re-reads from disk what depends on the chosen model: its chain, its LoRAs, what it is missing.
    func readModelCatalog() {
        if mirror != nil { readMirroredCatalog(); return }
        chain = model(identifier)?.chain
        weightChoices = card.map { library.choices($0) } ?? WeightChoices()
        compatibleLoras = library.loras(for: identifier)
        missing = readySet.contains(identifier) ? nil : card.map { $0.missing(in: library) } ?? String(localized: "\(lineModelName) isn’t in the library.")
    }

    // ── What the render shows ──
    /// The running render; those waiting are `file`, in the order they were requested.
    var currentJob: Job? { didSet { if currentJob?.ordinal != oldValue?.ordinal { renderChanged(from: oldValue) } } }
    /// The figures of the running render and of the last finished one — the Chain inspector.
    var measurements = Measures() {
        // Said where it flips only: Core AI's light reads it (`CoreAIMark`), and the measures move at every event.
        didSet { let c = measurements.compiling(); if c != renderCompiles { renderCompiles = c } }
    }
    /// **The render's own compilation** (`Measures.compiling`, its burst included), as the measures last said it.
    private(set) var renderCompiles = false
    /// The same of an enlargement (`DetailedEnlarge.swift`), kept as long after its last function (`Measures.burst`).
    var enlargementCompiles = false
    /// **Seconds per evaluation**, per model and format, learned in this session (never
    /// written): that is what estimates the queue and the "Generate" button. A pair never rendered has
    /// no estimate.
    var speeds: [String: Speed] = [:]
    var file: [Job] = []
    /// The jobs at the queue's door, not in it yet (`admit`), and the last request's turn there.
    var judging: [Job] = []
    @ObservationIgnored var door: Task<EngineError?, Never>?
    /// What the queue's room counts (`maxQueueLength`).
    var queued: Int { file.count + judging.count }
    var inProgress: Bool { currentJob != nil }
    /// The running job waits for another program's render to end (`executeWhenFree`); in a mirror, the lender's does.
    var machineHeld = false
    /// The jobs that waited so: their time from the request is not the render's (`silicontrol measure`).
    @ObservationIgnored var heldJobs: Set<Int> = []
    /// What the render is doing, in words, where no step is counted.
    /// « step 5/8 », or « tile 3/9 » of an enlargement; `nil` outside the denoising.
    var stepWords: String? {
        guard stage == .denoising, totalSteps > 0 else { return nil }
        return currentJob?.enlargement == nil ? String(localized: "step \(currentStep)/\(totalSteps)") : String(localized: "tile \(currentStep)/\(totalSteps)")
    }
    var stageWords: String {
        machineHeld ? String(localized: "Waiting for another program’s render to finish") : stage?.label ?? String(localized: "Preparing…")
    }
    /// **What a preparation compiles now** (`AppState+Prepare.swift`): outside any render, or before the render that waits
    /// for it; kept to the burst's last moment (`preparationTold`). Its count moves with each function; whether there is
    /// one (`aheadCompiles`) only where it flips: the window's band reads that.
    var compilingAhead: WorkerPreparation? {
        didSet { if (compilingAhead != nil) != aheadCompiles { aheadCompiles = compilingAhead != nil } }
    }
    private(set) var aheadCompiles = false
    /// The shapes this Mac was asked to prepare, or rendered, since the launch or the last erasure (`preparationWait`).
    var preparedShapes: Set<PreparationShape> = []
    /// The form's key last prepared, and its pause under way (`AppState+Prepare.swift`).
    @ObservationIgnored var preparedKey: PreparationKey?
    @ObservationIgnored var preparation: Task<Void, Never>?
    /// The end of a preparation's burst, said once it lasted (`preparationTold`).
    @ObservationIgnored var preparationEnd: Task<Void, Never>?
    /// When `compilingAhead` last moved (`preparationTold`: its count, at most twice a second).
    @ObservationIgnored var aheadSaid = Date.distantPast
    /// A render is running or waiting: installations (several GB) and removing a model wait.
    var busy: Bool { inProgress || !file.isEmpty || !judging.isEmpty }
    /// Who holds the queue between two images (`holdQueue`).
    @ObservationIgnored var queueHolds = 0
    var fraction = 0.0
    /// The time remaining at the last step or decoding, and when: between two events (a Krea 2
    /// step lasts 35 s), `remaining(at:)` counts it down instead of letting the predicted end slide.
    var estimatedRemaining: Double?
    var remainingInstant = Date()
    var stage: Engine.Stage?
    var currentStep = 0
    var totalSteps = 0
    var batchImage = 0
    var batchSize = 1
    /// **The last pre-render of each job under way**, by job: in a train of seeds (a series' cells rendered in one call) the
    /// engine passes from one cell to the next before the first's image is decoded — each cell keeps its own pre-render
    /// in its place until its image comes, never the next cell's.
    var prerenders: [Int: CGImage] = [:]
    /// The running job's pre-render.
    var preview: CGImage? { currentJob.flatMap { prerenders[$0.ordinal] } }
    var history: [Entry] = [] {
        didSet {
            // Emptied, the window is the first one again.
            if history.isEmpty, !oldValue.isEmpty { hasRendered = false; blank = false }
            canvasMoved()
        }
    }
    var selection: Entry.ID? {
        didSet {
            guard selection != oldValue else { return }
            loadSelectedImage()
            // An image chosen (or a finished render followed): the canvas shows it, not the grid.
            if selection != nil { shownSeries = nil; cropping = nil }
            canvasMoved()
        }
    }
    /// **The images marked in the strip**, beyond the one shown: ⌘-click adds or removes one, ⇧-click
    /// and ⇧-arrow mark a run, ⌘A marks all. Meaningful from two on — what Export, Copy, Share and
    /// Remove then act on (`targets`); a plain click or a new image clears it.
    var marked: Set<Entry.ID> = [] { didSet { if marked != oldValue { loadCompared() } } }
    /// **Two to four images marked are shown side by side** on the canvas — to choose between seeds —,
    /// decoded once per marking, like the chosen image.
    var compared: [(entry: Entry, image: CGImage)] = []
    static let maxCompared = 4
    /// **An image against its image 1** (« Compare with Original », in its menu): the original under the output, at
    /// the output's size. Stays on from one such image to the next; an image made from none shows alone.
    var comparesOriginal = false { didSet { loadOriginal() } }
    var original: (id: Entry.ID, image: CGImage)?
    var showsOriginal: Bool {
        comparesOriginal && marked.count <= 1 && original != nil && original?.id == selectedEntry?.id
    }
    /// Any image the model read can be the original — an edit's or a named subject's, framed as it was
    /// sent: « @ana as a western comic » keeps the picture's framing as an edit does.
    /// An enlargement's original is the image it was made from, stretched to its size.
    /// In a mirror, an edit's images stayed on the other Mac (`.remote`): no original to lay under it.
    func canCompareOriginal(_ e: Entry) -> Bool {
        (e.references.contains { switch $0.source { case .remote, .lost: false; default: true } } || e.enlargedFrom != nil)
    }
    /// « Compare with Original » is offered: on the image looked at, never in the gallery.
    func offersOriginal(of e: Entry) -> Bool { !galleryOpen && selectedEntry?.id == e.id && canCompareOriginal(e) }
    /// The height of the gallery's rows (the slider at its head); in memory, like the rest.
    var thumbnailSide: Double = 190
    /// **The gallery over the canvas** (`Gallery`): the whole session, the image seen from further back.
    var galleryOpen = false {
        didSet {
            guard oldValue != galleryOpen else { return }
            nothingChosen = galleryOpen && (blank || shownSeries != nil)
            guard !galleryOpen else { return }
            // What is marked is the gallery's: an image opened is one image, unless « Compare » asked for several (`compareMarked`).
            if !comparing { marked = [] }
            comparing = false
            loadCompared()
            canvasMoved()
        }
    }
    /// **Nothing is chosen in the gallery** — a click between the images, Esc —: `selection` stays, as what the canvas goes back to.
    var nothingChosen = false
    /// « Compare »: the gallery closes on what is marked.
    @ObservationIgnored var comparing = false
    /// How far the gallery is scrolled, for `silicontrol gesture`.
    @ObservationIgnored var galleryScrolled: CGFloat = 0
    /// The fingers' gap against what it was as they came down; `nil` with no pinch under way (`AppState+Zoom`).
    @ObservationIgnored var pinched: CGFloat?
    /// The gallery's own part of a pinch: it follows the fingers, then goes to the end they chose (`GalleryView`).
    @ObservationIgnored var galleryPinch: (CGFloat) -> Void = { _ in }
    /// ↑ ↓ in the gallery: the tile above or below, which only its layout knows.
    @ObservationIgnored var galleryRow: (_ up: Bool) -> Void = { _ in }
    @ObservationIgnored var galleryPinchEnded: (_ open: Bool) -> Void = { _ in }
    /// The image's zoom as the pinch began: only one begun on the whole image zooms out to the gallery.
    @ObservationIgnored var pinchedFrom: CGFloat = 1
    /// Where a ⇧-run starts: the last image clicked without ⇧.
    var anchor: Entry.ID?
    /// **The images with a star**, and whether the gallery shows them alone (`AppState+Stars`).
    var starred: Set<Entry.ID> = []
    var starsOnly = false
    /// **The images that left the app** — saved, exported, written by `silicontrol save`. The others
    /// exist only in this process: quitting asks before losing them.
    var saved: Set<Entry.ID> = []
    /// The images Save Every Image To… could not write, with why (`saveIfAsked`): what the remote control says of them.
    var saveFailures: [Entry.ID: String] = [:]
    /// What writes an image, a video or a sound the user exports: a test's in its place.
    @ObservationIgnored var writeFile: @Sendable (Data, URL, Data.WritingOptions) throws -> Void = { try $0.write(to: $1, options: $2) }
    var unsaved: [Entry] { history.filter { !saved.contains($0.id) } }
    /// The window's undo manager: removing images from the history is undone with ⌘Z.
    weak var undoManager: UndoManager?
    /// The canvas's zoom on the chosen image (1: fitted) — the pinch, and ⌘+ ⌘− ⌘0.
    var zoom: CGFloat = 1
    /// **How far the zoom goes, in the image's pixels**: up to `Zoom.pointsPerPixel` points of the screen for one of
    /// its pixels, whatever the window — set by the view that shows it (`Zoom.limit`).
    var zoomLimit: CGFloat = Zoom.pointsPerPixel
    /// **The canvas follows the running render** — its preview, then each image it makes —, until a
    /// history image is chosen during it (`show`): the history is browsed while the render goes on, its
    /// images join the strip without taking the canvas. « Generate » and the live thumbnail follow it
    /// again (`BackButton`).
    var followsRender = true { didSet { if followsRender != oldValue { canvasMoved() } } }
    /// **Nothing on the canvas**, images in the gallery all the same: a new image started from nothing (`newImage`).
    var blank = false { didSet { if blank != oldValue { canvasMoved() } } }
    /// A render was launched since the launch: the line has left the middle of the window for its foot.
    var hasRendered = false

    // ── The line and what the canvas shows (`AppState+Recipe.swift`) ──
    /// Whose recipe the line holds, and the new image begun.
    @ObservationIgnored var desk = RecipeDesk(at: CanvasPlace.nothing, recipe: LineRecipe())
    /// What the views read of it.
    var lineState = LineState()
    /// Counts the recipes put in the line: the text field forgets the undo steps of the text before.
    var lineTurns = 0
    /// What of the recipe shown could not be put in the line.
    var lineNote: String?
    /// The app sets the line itself: no image is begun. True while the state is made.
    @ObservationIgnored var putting = true
    /// The canvas moves by itself (`byItself`).
    @ObservationIgnored var movesByItself = false
    /// The line is that of a render about to start, which the canvas does not show yet (`left`).
    @ObservationIgnored var lineHeld = false
    /// The files of the recipe shown that are not those the library reads: chosen once it is changed or launched (`commitLine`).
    @ObservationIgnored var borrowedWeights: [Component: String] = [:]
    /// The name a recipe gives its model: the library may no longer know it.
    @ObservationIgnored var strangerName: (model: String, name: String)?
    /// **The waiting render the image begun `begun` will take the place of**, and its recipe as the line took it (`amend`).
    var amending: (begun: Int, job: Int, recipe: LineRecipe)?
    /// The recipe of the render that just left the canvas, given back to the line if no image came of it.
    @ObservationIgnored var leftRender: (job: Int, recipe: LineRecipe)?
    /// The recipes of the renders that wait for a license.
    @ObservationIgnored var licenseLines: [Int: LaunchedLine] = [:]
    @ObservationIgnored var begunUndos: [Int: BegunUndo] = [:]
    /// The images removed that ⌘Z brings back, oldest first (`delete`).
    @ObservationIgnored var removals: [Removal] = []
    /// « Install » clicked in the line: what renders once the model is there.
    @ObservationIgnored var awaitedInstall: AwaitedInstall?
    /// The chosen image, decoded from its PNG — the only full-size image the app keeps.
    var selectedImage: (id: Entry.ID, image: CGImage)?
    // **The decodings are off the main thread** (`Entry.decoded`): each loader keeps its task, a
    // newer request cancels the older, and a result lands only if it is still the one asked for. The
    // canvas keeps what it showed until then — tens of milliseconds.
    @ObservationIgnored var comparedLoad: Task<Void, Never>?
    @ObservationIgnored var selectedLoad: Task<Void, Never>?
    @ObservationIgnored var originalLoad: Task<Void, Never>?
    var journal: [String] = []
    /// The last refusal or failure, translated (`Problems.swift`); closed by the user.
    var problem: Problem?
    /// **The license the engine asked for** — the sheet that shows it (`LicenseSheet.swift`).
    var licenseRequest: LicenseRequest?
    /// The jobs whose model's license the engine refused: they wait for the user's answer — out of the
    /// queue, so `silicontrol status` lists them apart (`"waiting_for_license"`).
    var awaitingLicense: [Job] = []
    /// **The family whose installation the Models sheet offers**: its license and its place on disk
    /// shown, waiting for « Accept and Install » — nothing is downloaded before.
    var installOffer: InstallOffer?
    /// The restorer whose installation the Models sheet offers (`DetailedEnlarge.swift`).
    var restorerOffer: RestorerOffer?
    /// How far « Detailed » may go from its image, 0 to 8.
    var creativity = UserDefaults.standard.object(forKey: AppState.creativityKey) as? Int ?? Restorer.all[0].strength {
        didSet { UserDefaults.standard.set(creativity, forKey: Self.creativityKey) }
    }
    struct InstallOffer: Equatable {
        /// The published model to install.
        let model: ModelCard
        /// The stack to install, chosen in the panel: the one rendered (else the preselected one) unless the
        /// user picks another.
        var stack: Stack
        /// Its family's writer alone (`Installer.installWriter`), not the model.
        var writer = false
        /// Files already in the library the model is to render with once installed (`install --vae FILE`).
        var places: [Component: String] = [:]
        /// Its turbo LoRA with it (`TurboLoRA`), where one is offered: the panel's box.
        var turbo = false
        /// That LoRA alone: the model is installed.
        var turboAlone = false
    }
    /// The model whose turbo LoRA was asked of the lender, in a mirror (`poseAwaitedTurbo`).
    @ObservationIgnored var turboAwaited: TurboAwaited?
    /// **The « Use this model » link being answered** (`HubSheet`): the repository, its files judged.
    var hubOffer: HubOffer?
    /// **Space moves the components aside** — the line, the band's buttons —: the image alone
    /// in the window, never a second viewer. Space or Esc brings them back.
    var componentsAway = false
    /// **Information asked** (⌘I): how the image was computed, over it (`InformationPanel`). It stays from one image to the next.
    private(set) var information = false
    /// One image is there to say it of, or the one being rendered.
    var hasInformation: Bool { !galleryOpen && !blank && !compares && shownSeries == nil && cropping == nil && (selectedEntry != nil || currentJob != nil) }
    /// It is on the canvas: the image alone (Space) hides it with the rest.
    var showsInformation: Bool { information && hasInformation && !componentsAway }
    /// The icon, ⌘I, Esc and `silicontrol information`. Shown from the image alone, it brings the controls back.
    func show(information shown: Bool) {
        information = shown
        if shown { componentsAway = false }
    }
    var toast: String?
    /// The button beside it, if it offers something.
    var toastOffer: ToastOffer?
    /// An installation or a move of the library in progress (several minutes, several GB): its title, and what it says.
    var libraryJob: String?
    var libraryJobJournal: [String] = []
    /// Where an installation in progress is (`Installer.Progress`); `nil` before its first file, and for a move.
    var libraryJobProgress: Installer.Progress?
    /// What the job in progress is, by identifiers: what a borrowing Mac is told (`RemoteLibraryJob`).
    var libraryJobTask: RemoteLibraryJob.Task = .other
    /// An installation is under way on this Mac: quitting stops it, and says so.
    var installationRuns: Bool {
        guard libraryJob != nil else { return false }
        return switch libraryJobTask {
        case .installing, .installingTool, .downloadingTurbo: true
        default: false
        }
    }
    /// In a mirror: the other Mac's library and the installation under way there (`MirrorLibrary.swift`).
    var remoteLibrary: RemoteLibrary?
    var remoteLibraryJob: RemoteLibraryJob?
    /// In a mirror: a removal asked waits for a click on the lender (`RemoteLibraryNews.confirming`).
    var remoteConfirming = false
    /// The token of the job in progress: "Stop" cuts a download in the middle.
    var libraryJobCancellation: Cancellation?
    /// **What this Mac's compilations weigh** (`CoreAI.compiled`), Settings ▸ Macs ▸ This Mac's; `nil` before the first
    /// read (`weighCompiled`).
    var compiledBytes: Int?
    /// An erasure of the compilations sent to the engine and not yet over (`eraseCompiled`).
    var erasingCompiled = false
    /// What the library occupies — the "Models" sheet; re-read with the catalog, off the main thread (`readOccupancy`). Shown,
    /// and published to a borrowing Mac: never what a decision reads, which looks at the disk itself (`Library.part`).
    var occupancy: Library.Occupancy?
    /// The latest read of `occupancy` asked: an earlier one that returns after it is dropped.
    @ObservationIgnored var occupancyReads = 0
    /// The LoRAs the library holds, each with its file's bytes — the "Models" sheet's; re-read with the catalog. Empty in a
    /// mirror: the other Mac's are its own to remove.
    var installedLoRAs: [(card: LoRACard, bytes: Int)] = []
    /// The "Models" sheet is open (⇧⌘M, or an installation offered: `offerInstall`).
    var managementOpen = false {
        // Closed without a word to the installation: nothing is awaited of it.
        didSet { if !managementOpen, awaitedInstall?.accepted == false { awaitedInstall = nil } }
    }

    var task: Task<Void, Never>?
    var toastTask: Task<Void, Never>?
    /// **No App Nap during a render**: in the background (another app in the foreground, or
    /// the app opened by `silicontrol open`), macOS throttles the app — 64 s instead of 44
    /// for a measured 512². Held from the first job launched until the queue is empty.
    var activity: NSObjectProtocol?

    // ── What the remote control reads (`RemoteControl.swift`) ──
    private(set) var lastJob = 0
    var lastImage = 0
    /// **« Enlarge »** (`Enlarge.swift`): the image being enlarged, and the model's download (0…1)
    /// while macOS fetches it.
    var enlarging: Entry.ID?
    var enlargeDownload: Double?
    /// **The crop being made** (`CropEditor.swift`): the frame over an image of the history or an edit's reference.
    var cropping: CropSession?
    /// The session's finished jobs, their outcome, their images (even removed from the history
    /// since) and the engine's warnings during their render — the job without its pictures (`Job.ended`), which each would hold to the
    /// end of the session: `wait t3` afterwards still returns the answer.
    private(set) var completed: [Int: (job: Job, issue: Issue, images: [Int], warnings: [String])] = [:]
    var jobImages: [Int] = []
    /// **The jobs the running engine call renders, one image each, in its images' order** — the running job alone, or
    /// with the cells of its series that follow it in the queue and are the same render under another cell — seed,
    /// solver, starting image's strength (`riders`, `Job.rendersAs`): the text once, one DiT session, then one decoder
    /// session, as a lot. Measured on Z-Image at 512²,
    /// four seeds, text already kept: 6.13 s a cell alone, 5.0–5.1 s an image of a lot (M5 Pro).
    /// **Each stays its own job**: the one whose image the engine works on is `currentJob`, the others wait in `file`
    /// (`turn`) — a job is never out of both before it ends, which is what a mirror reads.
    var train: [Job] = []
    /// Of `train`, the jobs whose image came (they have ended) and those told as started.
    var delivered: Set<Job.ID> = []
    var started: Set<Job.ID> = []
    /// As many images as a lot (the rack's stepper): no image comes before the last denoising of a train.
    static let maxTrain = 8
    /// **The session's series**, ended or not, and which cell each of their jobs is — an image of the history is a
    /// cell by its job (`cell(of:)`).
    var series: [Int: GridRun] = [:]
    var gridCells: [Int: (grid: Int, cell: Int)] = [:]
    var lastGrid = 0
    /// Who listens to the signals, by token. Called on the main thread, in order.
    private var subscribers: [UUID: (Signal) -> Void] = [:]

    func subscribe(_ listener: @escaping (Signal) -> Void) -> UUID {
        let token = UUID()
        subscribers[token] = listener
        return token
    }
    func unsubscribe(_ token: UUID) { subscribers[token] = nil }
    /// In a mirror left: whoever still listens would hold it, and hear nothing.
    func forgetListeners() { subscribers = [:] }
    func signal(_ s: Signal) { for listener in subscribers.values { listener(s) } }

    /// In a mirror whose lender restarted: the ends it told were numbered by a process that is gone.
    func forgetCompletedJobs() { completed = [:] }

    func complete(_ t: Job, _ issue: Issue, images: [Int] = [], warnings: [String] = []) {
        completed[t.ordinal] = (t.ended, issue, images, warnings.map(Library.withoutHome))
        signal(.finished(t, issue))
        if let at = gridCells[t.ordinal], let run = series[at.grid], run.issues[at.cell] == nil {
            series[at.grid]!.issues[at.cell] = issue
            if series[at.grid]!.isComplete { signal(.gridEnded(series[at.grid]!)) }
        }
        giveBack(t.ordinal, issue, images: images)
    }

    func nextJobNumber() -> Int { lastJob += 1; return lastJob }

    /// A prompt's alternatives queue one render each, up to `PromptAlternatives.maxCombinations`:
    /// the queue holds that many, so that the largest series fits in an empty queue.
    static let maxQueueLength = PromptAlternatives.maxCombinations

    // ── A mirror (`AppState+Mirror.swift`) ──
    /// Set on the instance that shows another Mac: its actions go there instead of running here.
    @ObservationIgnored var mirror: MirrorLink?
    /// What the other Mac published of its models.
    var mirrorCatalog: MirrorCatalog?
    /// The other Mac's chip, memory and ready models (`MirrorMachine.swift`).
    var mirrorMachine: RemoteMachine?
    /// What the other Mac renders for others (itself, other Macs): how many, and for how long (`nil`: unknown).
    var othersQueued = 0
    var othersSeconds: Double?
    /// **Why nothing can be sent now**, in a mirror: the session with the other Mac is not joined (connecting,
    /// lost and tried again, refused). A request made then would be dropped without a word (`RemoteLink.send`),
    /// so « Generate » waits for the link (`blocker`). `nil`: joined.
    var linkBlocker: String?
    /// What the other Mac answered to the form's questions (`quoted`).
    var mirrorQuotes: [RemoteQuote: RemoteQuoteAnswer] = [:]
    /// What the other Mac estimates each waiting job of this Mac's takes, by ordinal (`RemoteStatistics`):
    /// the speeds learned there are not a plan's to compute here.
    var mirrorEstimates: [Int: Double] = [:]

    /// **The state of another Mac**, shown here (`AppState+Mirror.swift`): nothing read from this Mac's
    /// library but the named subjects, which stay with the user (this Mac's own library, shared: `silicontrol
    /// subjects` and the chips act on the same ones in either view); no warm-up.
    init(mirroring link: MirrorLink, library: Library, subjects: SubjectLibrary) {
        self.library = library
        self.subjects = subjects
        mirror = link
        // Joined only when its `connected` comes (`linkChanged`).
        linkBlocker = String(localized: "Connecting to “\(link.macName)”…")
        link.down = linkBlocker
        cards = ModelCard.allCards
        identifier = defaultIdentifier
        putting = false
        settleLine()
    }

    init(library: Library) {
        self.library = library
        libraryReachable = library.isReachable
        subjects = SubjectLibrary(library: library)
        cards = library.cards()
        readySet = Set(library.models().map(\.id))
        // The last model, if it still renders (`KeptForm.reopened`); its settings come back with it (`modelChanged`).
        kept = library.keptForm()
        readPresets()
        let known = cards
        identifier = kept.reopened(ready: readySet, accepted: { id in known.first { $0.id == id }.map(library.isLicenseAccepted) ?? false })
            ?? defaultIdentifier
        keeping = true
        CoreAI.neuralEngine = neuralEngine
        readEditors()
        watchVolumes()
        readOccupancy()
        readInstalledLoRAs()
        putting = false
        settleLine()
    }

    // MARK: Catalog

    /// The installed models that edit, read once per catalog: where « Edit with… » sends an image.
    private(set) var editingModels: Set<String> = []
    func readEditors() {
        editingModels = readySet.filter { model($0)?.chain.denoising.readsReferences ?? false }
    }

    /// **The models, read once per catalog**: `Model.named` reads the map headers on disk, and the
    /// views ask for the chosen model at every drawing (the solvers, the formats). Emptied by `refreshCatalog`.
    @ObservationIgnored var modelsRead: [String: Model?] = [:]

    /// **The presets of this Mac** (`AppState+Presets.swift`), and the name of the one chosen last. `presetsUnread`: their file is there
    /// and does not read — nothing is written over it.
    var presets = PresetShelf()
    var chosenPreset: String?
    var presetsUnread = false
    /// The window's presets go with it from one state to the next.
    func takePresets(of other: AppState) {
        (presets, presetsUnread, chosenPreset) = (other.presets, other.presetsUnread, other.chosenPreset)
    }
    func readPresets() {
        let shelf = library.presets()
        (presets, presetsUnread, chosenPreset) = (shelf ?? PresetShelf(), shelf == nil, nil)
    }

    /// **The rack's settings kept per model, and the last model** (`KeptForm`, issue 21): read from the library at launch,
    /// changed with the rack (`keepForm`), written a moment after (`keepWrite`).
    @ObservationIgnored var kept = KeptForm()
    /// Whether a change of the rack is kept: not while the state is made, nor while `modelChanged` puts a model's settings back.
    @ObservationIgnored var keeping = false
    @ObservationIgnored var keepWrite: Task<Void, Never>?

    /// **B, this Mac's memory budget** (`MemoryBudget.budget`: ¾ · RAM − 2 GiB, or
    /// `SILICONED_MEMORY_BUDGET_GB`), read once: it depends on the RAM and nothing else, so what this
    /// Mac cannot do is known ahead and greyed out where it is chosen — the size, the images — never
    /// discovered at the click, and never different from one minute to the next.
    /// B: this Mac's, or the lending Mac's in a mirror (`AppState+Mirror.swift`). This Mac's is the user's, set in
    /// Settings (`memoryBudget`), else the default.
    var memoryCeiling = MemoryBudget.budget

    // MARK: B (`AppState+Budget.swift`)

    /// Counts the changes of the user's B: the slider follows.
    var memoryBudgetChanges = 0
}
