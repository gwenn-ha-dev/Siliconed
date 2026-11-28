// The chosen model's catalog and what it decides about the form: the
// refusals, the XY grid defaults and the per-stage estimates. Split from `AppState.swift`.

import AppKit
import ImageIO
import Siliconed
import SwiftUI
import UniformTypeIdentifiers

extension AppState {
    // MARK: Catalog

    var card: ModelCard? { cards.first { $0.id == identifier } }
    var formats: [RecommendedFormat] { card?.formats ?? ModelCard.recommendedFormats }
    var orientationFormats: [RecommendedFormat] { formats.filter { $0.orientation == orientation } }
    func loraCard(_ path: String) -> LoRACard? { compatibleLoras.first { $0.path == path } }
    var canAddLoRA: Bool { loras.count < Self.maxLoRA && !compatibleLoras.isEmpty }
    /// How many references the chosen model reads (0: it does no editing).
    var maxReferences: Int { mirror != nil ? traits?.maxReferences ?? 0 : chain?.denoising.maxReferences ?? 0 }
    var editingPossible: Bool { maxReferences > 0 }
    var editors: [ModelCard] { visibleReady.filter { editingModels.contains($0.id) } }
    func model(_ id: String) -> Model? {
        // A mirror reads nothing from this Mac's disk: its models are the other Mac's.
        guard mirror == nil else { return nil }
        if let known = modelsRead[id] { return known }
        let m = try? Model.named(id, in: library)
        modelsRead[id] = .some(m)
        return m
    }
    /// The model's encoder sees the images (`TextFormat.readsImages`), so the prompt can name them
    /// (`<image1>`, `<image2>`… in its template).
    var promptNamesImages: Bool { mirror != nil ? traits?.readsImages ?? false : chain?.text.output.readsImages ?? false }

    /// **The format the render will have**: when editing, the one the denoiser derives from image 1
    /// (`DenoisingModule.editFormat`, the rule the developer's command line applies too), the chosen one
    /// otherwise — references or cited subjects without an image to edit included (`framingImage`).
    var outputFormat: RecommendedFormat {
        // In a mirror, the other Mac's answer; the chosen format while it is asked (« Generate » waits).
        if let q = editQuote { return quoted(q).map { RecommendedFormat($0.width, $0.height) } ?? format }
        guard let first = framingImage, let denoising = chain?.denoising else { return format }
        let f = denoising.editFormat(referenceWidth: first.width, referenceHeight: first.height)
        return Self.cappedForEditing(RecommendedFormat(f.width, f.height), surface: denoising.editingSurface)
    }

    /// The denoiser's `editingSurface`; 1024² in a mirror, where no chain is read here (the other Mac caps its own quote).
    var editingSurface: Int { chain?.denoising.editingSurface ?? 1024 * 1024 }

    /// **An edit's area, in the app: the denoiser's** (`DenoisingModule.editingSurface`, 1024² by default). Its own rule
    /// already lands under it; only an image elongated enough that its short side is raised to the floor goes beyond — its
    /// long side then gives way, to a multiple of 32, the short side kept.
    nonisolated static func cappedForEditing(_ f: RecommendedFormat, surface: Int) -> RecommendedFormat {
        guard f.width * f.height > surface else { return f }
        if f.width >= f.height { return RecommendedFormat(surface / f.height / 32 * 32, f.height) }
        return RecommendedFormat(f.width, surface / f.width / 32 * 32)
    }

    /// Why "Generate" is grayed out, or `nil`: the app does not try what the request would refuse
    /// (the memory is the engine's to refuse, `EngineError.insufficientMemory`).
    var blocker: String? { blocker(reading: seriesReading) }

    /// `blocker`, on a reading of the series the caller already made (`seriesReading`): a body that also shows how many
    /// images the click makes reads the series once, not once per sentence — each reading builds the grid again.
    /// The reason of an empty text: the field's placeholder says it already, and the foot of the column does not repeat it
    /// (`GenerateControls`); the button's help still does.
    static let writeAPrompt = String(localized: "Write a prompt.")

    func blocker(reading series: @autoclosure () -> (blocker: String?, renders: Int)) -> String? {
        if let reason = linkBlocker { return reason }
        if let reason = libraryBlocker { return reason }
        if let reason = installBlocker { return reason }
        if missing != nil { return String(localized: "This model isn’t installed.") }
        if prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            // Describe fills the text only when it ends: while it writes, the text is empty and the prompt is coming.
            let lab = LabModel.shared
            return lab.isWriting && lab.rack === self ? String(localized: "The writer is writing the prompt.") : Self.writeAPrompt
        }
        if case .failure(let e) = alternatives { return Problem(e).text }
        // An unknown `@name`, too many images, a mention inside a group: said before the click (`LabInputs.carry`).
        if case .failure(let refusal) = carried { return refusal.sentence }
        // Three things varying, a bracket the library refuses (`Series.swift`).
        let series = series()
        if let reason = series.blocker { return reason }
        if file.count >= Self.maxQueueLength { return String(localized: "The queue is full.") }
        let n = series.renders
        if file.count + n > Self.maxQueueLength {
            let room = Self.maxQueueLength - file.count
            return String(localized: "This series makes \(String(n)) renders: the queue has room for \(String(room)).")
        }
        if let q = editQuote, quoted(q) == nil, let mirror {
            return String(localized: "Asking “\(mirror.macName)” for the edit’s size…")
        }
        if mirror != nil, let t = traits, !t.steps.contains(steps) {
            let accepted = t.steps.map(String.init).formatted(.list(type: .or))
            return String(localized: "This model renders in \(accepted) steps, not \(steps).")
        }
        if let denoising = chain?.denoising, (try? denoising.check(steps: steps, startImage: false)) == nil {
            let accepted = acceptedSteps.map(String.init).formatted(.list(type: .or))
            return String(localized: "This model renders in \(accepted) steps, not \(steps).")
        }
        if let reason = startBlocker { return reason }
        return nil
    }

    /// **The step counts the chosen model has a schedule for**, asked of its denoiser
    /// (`DenoisingModule.check`) rather than known here: all of them for most, 8 alone for
    /// Qwen-Image-2.1-Turbo. Read when "Generate" is greyed out for that reason, never at each drawing.
    var acceptedSteps: [Int] {
        if mirror != nil { return traits?.steps ?? [] }
        guard let denoising = chain?.denoising else { return [] }
        return (1...50).filter { (try? denoising.check(steps: $0, startImage: false)) != nil }
    }
    var canRender: Bool { blocker == nil }

    /// **The prompt's alternatives** (`{library|greenhouse}`), parsed at each reading: a few
    /// microseconds, and the form never holds a stale parse. A prompt without a group is one prompt.
    var alternatives: Result<PromptAlternatives, EngineError> {
        Result { () throws(EngineError) in try PromptAlternatives(prompt) }
    }

    // ── The XY grid ──

    /// A model as the user knows it: its card's name, or its identifier.
    func modelName(_ identifier: String) -> String { cards.first { $0.id == identifier }?.name ?? identifier }

    /// The LoRAs the render will take — chosen, and switched on —, in the stack's order: what a LoRA axis indexes.
    var activeLoRAs: [LoRASlot] { loras.filter { !$0.path.isEmpty && $0.on } }

    /// The prompt's `{…}` groups — each an axis of the series (none when it does not parse).
    var promptGroups: [[String]] { (try? PromptAlternatives(prompt, limit: .max).groups) ?? [] }

    /// A LoRA as the user knows it: its card's name (`LoRACard.name(path:)`), whatever model the rack holds — not looked up
    /// among the rack's LoRAs, where an Anima grid still shown after reusing a MOSS-Image would find none and print the file.
    func loraName(_ path: String) -> String { LoRACard.name(path: path) }

    /// The series, one axis per line — the tooltip of the render count.
    var seriesHelp: String {
        let layout = seriesLayout
        return zip([String(localized: "Columns"), String(localized: "Rows")], layout.axes)
            .map { "\($0): \(axisWords($1))" }.joined(separator: "\n")
    }

    /// **What the render will cost as it is set**, if it has already been measured in the session at
    /// this format: never a constant, never another machine. `renders`: the series' (`seriesRenders`), read by the caller.
    func plannedCost(renders: Int) -> Double? {
        let withLoRA = !activeLoRAs.isEmpty
        let format = outputFormat
        let images = sentImages
        guard let v = speeds[Speed.key(identifier, format, references: images, lora: withLoRA)] else { return nil }
        guard let plan = expectedPlan(steps: steps, format: format, strength: usedStart.map { _ in startStrength }) else { return nil }
        // A series: one image per cell, each the cost of one (same model, format and plan, near enough).
        return Double(renders) * v.duration(plan, images: 1)
    }

    /// **One stage's share of that cost**, per image — what the rack writes under each box. Learned
    /// like the whole (`speeds`): `nil` until this model has rendered at this size in the session.
    func stageEstimate(_ stage: Engine.Stage) -> Double? {
        let withLoRA = !activeLoRAs.isEmpty
        let format = outputFormat
        let images = sentImages
        guard let v = speeds[Speed.key(identifier, format, references: images, lora: withLoRA)] else { return nil }
        switch stage {
        case .writing: return nil
        case .text: return v.text
        case .image: return v.image
        case .decoding: return v.decoding
        case .denoising:
            guard let plan = expectedPlan(steps: steps, format: format, strength: usedStart.map { _ in startStrength }) else { return nil }
            return Double(plan.evaluations) * v.full
        }
    }

    /// **Under a box, its time**: what the stage just took when it is done in the render on screen;
    /// otherwise the estimate learned on this Mac. `measured` says which.
    /// No image goes: the image encoder costs nothing, and says no figure.
    func stageCost(_ stage: Engine.Stage) -> (seconds: Double?, measured: Bool) {
        if stage == .image, sentImages == 0 { return (nil, false) }
        if state(of: stage) == .done, let s = stageSeconds[stage] { return (s, true) }
        return (stageEstimate(stage), false)
    }

    /// The rack's light for a stage of the chosen model.
    func state(of stage: Engine.Stage) -> StageState {
        stageModel == identifier ? stageStates[stage] ?? .idle : .idle
    }

    func modelChanged() {
        readModelCatalog()
        let wasKeeping = keeping
        keeping = false
        defer { keeping = wasKeeping; keepForm() }
        // **The settings kept for this model come back** (issue 21), read against the library as it is now, without a word
        // (`KeptSettings.restored`): a LoRA gone is left out, a solver no longer offered is Euler, a size refused the model's
        // first. A model never kept keeps what the rack holds, as before.
        if mirror == nil, let card, let k = kept.models[identifier] {
            let r = k.restored(on: card, available: compatibleLoras, offered: offeredSolvers, chooseSteps: stepsBeta,
                               negativeStrengths: negativeLoRAStrengths, accepts: acceptsSteps)
            loras = r.loras.map { LoRASlot(path: $0.path, strength: $0.strength, on: $0.on) }
            steps = r.steps
            solver = r.solver
            format = RecommendedFormat(r.width, r.height)
            orientation = format.orientation
        } else {
            // A LoRA from another model would be refused at render (`LoRA.Failure.wrongTarget`).
            let valid = Set(compatibleLoras.map(\.path))
            loras.removeAll { !$0.path.isEmpty && !valid.contains($0.path) }
            steps = card?.defaultSteps ?? 8
        }
        // A role the new model does not offer becomes neutral, never another: the image stays, waiting (`LabInputs.conforming`).
        conformInputs()
        // A size typed by hand stays while the new model takes it (`Format.check(…, family:)`: each family has its multiple
        // and its largest side) — and this Mac's memory, or the footer says so and offers the largest that fits. A size of
        // the table the new model does not offer goes too (`SizeScales.offers`: H3-Image's 4K is no Z-Image size), even
        // one typed by hand that falls on it.
        let offered = card.map { c in sizeCell.map { SizeScales.offers($0, family: c.family) } ?? true } ?? true
        if !offered || (try? checkFormat(width: format.width, height: format.height)) == nil {
            format = formats[0]; orientation = format.orientation
        }
    }

    /// Whether the chosen model has a schedule for `steps` (`DenoisingModule.check`); `false` when it is not installed.
    func acceptsSteps(_ steps: Int) -> Bool { (try? chain?.denoising.check(steps: steps, startImage: false)) != nil }

    /// The steps kept for the chosen model, if it has a schedule for them — what Choose Steps switched on brings back.
    var keptSteps: Int? { kept.models[identifier].map(\.steps).flatMap { acceptsSteps($0) ? $0 : nil } }

    /// **The rack's settings, kept for the chosen model** (`KeptSettings`): at each change, written to the library half a
    /// second after the last one — a strength dragged writes once, not at each of its values —, and at quit (`flushKept`).
    /// Not in a mirror (its models and LoRAs are the other Mac's), nor while the library's disk is away (its LoRAs would
    /// read as gone, and be forgotten).
    func keepForm() {
        guard keeping, mirror == nil, libraryReachable, card != nil else { return }
        let rack = RackSettings(loras: loras.map { RackSettings.LoRA(path: $0.path, strength: $0.strength, on: $0.on) },
                                steps: steps, solver: solver, width: format.width, height: format.height)
        let k = KeptSettings(rack, keeping: kept.models[identifier], chooseSteps: stepsBeta, negativeStrengths: negativeLoRAStrengths)
        guard kept.models[identifier] != k || kept.model != identifier else { return }
        kept.models[identifier] = k
        kept.model = identifier
        keepWrite?.cancel()
        keepWrite = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(500))
            guard let self, !Task.isCancelled else { return }
            flushKept()
        }
    }

    /// Writes what is kept now, if a write is waiting: at quit, before another library is read.
    func flushKept() {
        guard let pending = keepWrite else { return }
        pending.cancel()
        keepWrite = nil
        try? library.keep(kept)
    }

    /// **The chosen model's format rules** (`Format.check(…, family:)`, the engine's preflight); the
    /// general ones when no model is chosen.
    func checkFormat(width: Int, height: Int) throws(EngineError) {
        if let family = card?.family { try Format.check(width: width, height: height, family: family) }
        else { try Format.check(width: width, height: height) }
    }

    /// The multiple a typed side must be, and the longest side, for the chosen model — what the size
    /// field announces, so that it never suggests a size the model refuses.
    var formatMultiple: Int { card.map { Format.multiple(for: $0.family) } ?? Format.multiple }
    var formatMaximumSide: Int { card.map { Format.maximumSide(for: $0.family) } ?? Format.maximumSide }
    var formatMinimumArea: Int { card.map { Format.minimumArea(for: $0.family) } ?? 0 }
    var formatMaximumArea: Int? { card.flatMap { Format.maximumArea(for: $0.family) } }
    var formatMaximumRatio: Int? { card?.family.traits.maximumRatio }

    /// **A size typed by hand** (`832x1216`, `1024`): read by `Format.parse`, judged by `Format.check` —
    /// the engine's own rules (sides ≥ 512, multiples of 16, at most 8192 px a side; no area ceiling, B decides), and the
    /// model's (its family's multiple and largest side). The refusal, translated.
    func setCustomFormat(_ text: String) -> Problem? {
        let typed = text.trimmingCharacters(in: .whitespaces)
        // `21:9@1.5` (issue 21), or `3:4@2K`: the sides `silicontrol add` takes for the same words, at the model's multiple.
        let scale = SizeScales.looksLikeScale(typed) ? (try? SizeScales.parse(typed))?.sides(multiple: formatMultiple) : nil
        guard let (w, h) = scale ?? Format.parse(typed) else {
            return Problem(EngineError.formatUnreadable(text: text))
        }
        do { try checkFormat(width: w, height: h) } catch { return Problem(error) }
        let f = RecommendedFormat(w, h)
        orientation = f.orientation
        format = f
        return nil
    }

    // ── Size in two scales (Beta): the cells are `SizeScales`'; this is only what the rack asks of them ──

    /// The table cell the form's size is, `nil` for a size typed by hand or from the default menu that is not in the table.
    var sizeCell: SizeCell? { SizeScales.cell(matching: format) }

    /// **Whether the rack offers a cell**: what the chosen model renders and its recipe reaches (`SizeScales.offers`: the
    /// preflight's rules, its largest side and smallest area, and no larger than the card's largest size). A size the model
    /// refuses, or is not made for, is not offered, not even greyed.
    func offers(_ cell: SizeCell) -> Bool {
        card.map { SizeScales.offers(cell, family: $0.family) } ?? true
    }

    /// Takes the cell as the form's size, as a click on the default menu would.
    func selectScale(_ ratio: SizeRatio, _ resolution: SizeResolution) {
        guard let cell = SizeScales.cell(ratio, resolution) else { return }
        useFormat(cell.format)
    }

    /// The sizes the picker offers: the model's for this orientation, and the one typed by hand.
    var pickerFormats: [RecommendedFormat] {
        orientationFormats.contains(format) ? orientationFormats : orientationFormats + [format]
    }

    func orientationChanged() {
        guard format.orientation != orientation, let first = orientationFormats.first else { return }
        format = first
    }

    /// The way forward the footer offers: the size chosen as the picker would.
    func useFormat(_ f: RecommendedFormat) {
        orientation = f.orientation
        format = f
    }
}
