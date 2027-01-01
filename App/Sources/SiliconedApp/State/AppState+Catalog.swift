// The chosen model's catalog and what it decides about the form: the
// refusals, the XY grid defaults and the per-stage estimates. Split from `AppState.swift`.

import AppKit
import ImageIO
import SiliconedKit
import SwiftUI
import UniformTypeIdentifiers

extension AppState {
    // MARK: Catalog

    var card: ModelCard? { cards.first { $0.id == identifier } }
    var formats: [RecommendedFormat] { card?.formats ?? ModelCard.recommendedFormats }
    var orientationFormats: [RecommendedFormat] { formats.filter { $0.orientation == orientation } }
    func loraCard(_ path: String) -> LoRACard? { compatibleLoras.first { $0.path == path } }
    /// Whether the chosen model edits by reference (`DenoisingModule.readsReferences`).
    var editingPossible: Bool { mirror != nil ? traits?.readsReferences ?? false : chain?.denoising.readsReferences ?? false }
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

    /// The denoiser's `editingSurface`; in a mirror, the lender's (`RemoteTraits.editingSurface`: no chain is read here).
    var editingSurface: Int { (mirror != nil ? traits?.editingSurface : chain?.denoising.editingSurface) ?? 1024 * 1024 }

    /// `Format.cappedForEditing` on the app's format.
    nonisolated static func cappedForEditing(_ f: RecommendedFormat, surface: Int) -> RecommendedFormat {
        let c = Format.cappedForEditing(width: f.width, height: f.height, surface: surface)
        return RecommendedFormat(c.width, c.height)
    }

    /// Why "Generate" is grayed out, or `nil`: the app does not try what the request would refuse
    /// (the memory is the engine's to refuse, `EngineError.insufficientMemory`).
    var blocker: String? { blocker(reading: seriesReading) }

    /// `blocker`, on a reading of the series the caller already made (`seriesReading`): a body that also shows how many
    /// images the click makes reads the series once, not once per sentence — each reading builds the grid again.
    /// The reason of an empty text: the field's placeholder says it already, and the line does not repeat it
    /// (`LineView`); the button's help still does.
    static let writeAPrompt = String(localized: "Write a prompt.")
    /// The reason of « Rewrite » under way: the text that comes says it already.
    static let promptBeingWritten = String(localized: "The prompt is being rewritten.")

    func blocker(reading series: @autoclosure () -> (blocker: String?, renders: Int)) -> String? {
        if let reason = linkBlocker { return reason }
        if let reason = libraryBlocker { return reason }
        if let reason = installBlocker { return reason }
        if missing != nil {
            return card == nil ? String(localized: "\(lineModelName) isn’t in the library.") : String(localized: "\(lineModelName) isn’t installed.")
        }
        let gone = missingLoRAs
        if !gone.isEmpty { return String(localized: "LoRA not in the library: \(gone.formatted(.list(type: .and))).") }
        if prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { return Self.writeAPrompt }
        if rewriting != nil { return Self.promptBeingWritten }
        if case .failure(let e) = alternatives { return Problem(e).text }
        // An unknown `@name`, too many images, a mention inside a group: said before the click (`LabInputs.carry`).
        if case .failure(let refusal) = carried { return refusal.sentence }
        // Three things varying, a bracket the library refuses (`Series.swift`).
        let series = series()
        if let reason = series.blocker { return reason }
        if queued >= Self.maxQueueLength { return String(localized: "The queue is full.") }
        let n = series.renders
        if queued + n > Self.maxQueueLength {
            let room = Self.maxQueueLength - queued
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

    /// **What the render will cost as it is set**, if it has already been measured in the session at
    /// this format: never a constant, never another machine. `renders`: the series' (`seriesRenders`), read by the caller.
    func plannedCost(renders: Int) -> Double? {
        let withLoRA = !activeLoRAs.isEmpty
        let format = outputFormat
        let images = sentImages
        guard let v = speeds[Speed.key(identifier, format, references: images, lora: withLoRA, guided: RenderSettings.guides(guidance),
                                        frames: effectiveVideoLength?.frames)] else { return nil }
        guard let plan = expectedPlan(steps: steps, format: format, strength: usedStart.map { _ in startStrength }) else { return nil }
        // A series: one image per cell, each the cost of one (same model, format and plan, near enough).
        return Double(renders) * v.duration(plan, images: 1)
    }

    /// **What an image of `card` would cost once it is chosen**, with the settings kept for it: learned in the session, or `nil`.
    func costOnceChosen(_ card: ModelCard) -> Double? {
        if card.id == identifier { return plannedCost(renders: 1) }
        // Source images are read differently by each model: nothing learned says it.
        guard inputs.isEmpty, let k = kept.models[card.id], let denoising = model(card.id)?.chain.denoising else { return nil }
        let format = RecommendedFormat(k.width, k.height)
        let key = Speed.key(card.id, format, references: 0, lora: k.loras.contains(where: \.on), guided: RenderSettings.guides(k.guidance))
        return speeds[key]?.duration(Self.plan(denoising, steps: k.steps, format: format, strength: nil), images: 1)
    }

    /// **Far fewer steps than the model is made for, and no LoRA to make up for them**: the model's own count, for the line to
    /// say it before the click; `nil` otherwise.
    var stepsWanted: Int? {
        guard let own = card?.defaultSteps, steps * 2 < own, activeLoRAs.isEmpty else { return nil }
        return own
    }

    /// Quiet: its caller says what the line became (`settingsCameBack`, `put`).
    func modelChanged() {
        borrowedWeights = [:]
        readModelCatalog()
        let wasKeeping = keeping
        keeping = false
        defer { keeping = wasKeeping }
        // **The settings kept for this model come back** (issue 21), read against the library as it is now, without a word
        // (`KeptSettings.restored`): a LoRA gone is left out, a solver no longer offered is Euler, a size refused the model's
        // first. A model never kept keeps what the rack holds, as before.
        // In a mirror, only a preset used there is kept, and never written.
        if let card, let k = kept.models[identifier] {
            let r = k.restored(on: card, available: compatibleLoras, files: weightChoices.files, offered: offeredSolvers,
                               negativeStrengths: negativeLoRAStrengths, accepts: acceptsSteps, defaultGuidance: defaultGuidance)
            loras = r.loras.map { LoRASlot(path: $0.path, strength: $0.strength, on: $0.on) }
            steps = r.steps
            guidance = r.guidance
            solver = r.solver
            format = RecommendedFormat(r.width, r.height)
            orientation = format.orientation
            borrow(Dictionary(r.weights.map { ($0.component, $0.place) }) { a, _ in a })
        } else {
            // A LoRA from another model would be refused at render (`LoRA.Failure.wrongTarget`).
            let valid = Set(compatibleLoras.map(\.path))
            // The turbo LoRA of another model of the family stays with that model; any other distilled one keeps its steps.
            loras.removeAll { !$0.path.isEmpty && (!valid.contains($0.path) || isAnothersTurbo($0.path)) }
            steps = recipeSteps
            guidance = recipeGuidance
        }
        // A role the new model does not offer becomes neutral, never another: the image stays, waiting (`LabInputs.conforming`).
        conformInputs()
        // A size typed by hand stays while the new model takes it (`Format.check(…, family:)`: each family has its multiple
        // and its largest side) — and this Mac's memory, or the footer says so and offers the largest that fits. A size of
        // the table the new model does not offer goes too (`SizeScales.offers`: H3-Image's 4K is no Z-Image size), even
        // one typed by hand that falls on it.
        let offered = card.map { c in SizeScales.cell(matching: format).map { SizeScales.offers($0, family: c.family) } ?? true } ?? true
        if !offered || (try? checkFormat(width: format.width, height: format.height)) == nil {
            format = formats[0]; orientation = format.orientation
        }
    }

    /// Whether the chosen model has a schedule for `steps` (`DenoisingModule.check`); `false` when it is not installed.
    func acceptsSteps(_ steps: Int) -> Bool {
        mirror != nil ? traits?.steps.contains(steps) ?? false : (try? chain?.denoising.check(steps: steps, startImage: false)) != nil
    }

    /// **The chosen model's own guidance scale** (`DenoisingModule.defaultGuidance`, a lender's `RemoteTraits.guidance`):
    /// `nil` when it does not guide, or is not installed — the rack then has no Guidance line.
    var defaultGuidance: Double? { mirror != nil ? traits?.guidance : chain?.denoising.defaultGuidance }

    /// **What the stack's distilled LoRA states of its steps** (`StatedRecipe`): the first one switched on whose file's name
    /// says it, read from its path — a lender's LoRA too.
    func stated(by stack: [LoRASlot], family: Family? = nil) -> StatedRecipe? {
        guard let family = family ?? card?.family else { return nil }
        return stack.lazy.filter { $0.on && !$0.path.isEmpty }
            .compactMap { StatedRecipe(name: LoRACard.rawName(path: $0.path))?.walked(by: family) }.first
    }
    /// **The steps and the guidance of the rack's recipe**: its distilled LoRA's, else the model's own.
    var recipeSteps: Int { stated(by: loras)?.steps ?? card?.defaultSteps ?? 8 }
    var recipeGuidance: Double? { defaultGuidance.map { stated(by: loras)?.guidance ?? $0 } }

    /// **A distilled LoRA brings its steps and its guidance**, whatever the rack held: switching it on asks for them, and a count
    /// left from before (8 on H3, whose turbo is made for 4) kept the image from it. It takes them back when it leaves or is
    /// switched off, only while the rack holds them: a number chosen since stays.
    func followStated(from before: [LoRASlot]) {
        let was = stated(by: before), now = stated(by: loras)
        guard was != now else { return }
        if let now { steps = now.steps } else if let own = card?.defaultSteps, steps == was?.steps { steps = own }
        if let own = defaultGuidance {
            if let now { guidance = now.guidance } else if guidance == was?.guidance { guidance = own }
        }
    }

    /// The rack as it is kept, for its model and in a preset.
    var keptRack: KeptSettings {
        let rack = RackSettings(loras: loras.map { RackSettings.LoRA(path: $0.path, strength: $0.strength, on: $0.on) },
                                steps: steps, guidance: guidance, solver: solver, width: format.width, height: format.height, weights: weightChoices.chosen)
        return KeptSettings(rack, keeping: kept.models[identifier], negativeStrengths: negativeLoRAStrengths)
    }

    /// **The rack's settings, kept for the chosen model** (`KeptSettings`): at each change, written to the library half a
    /// second after the last one — a strength dragged writes once, not at each of its values —, and at quit (`flushKept`).
    /// Not in a mirror (its models and LoRAs are the other Mac's), nor while the library's disk is away (its LoRAs would
    /// read as gone, and be forgotten).
    /// Nor of a recipe only looked at: `launched`, it was rendered, or changed.
    func keepForm(launched: Bool = false) {
        guard keeping, launched || !putting && !lineState.untouched, mirror == nil, libraryReachable, card != nil else { return }
        let k = keptRack
        guard kept.models[identifier] != k || kept.model != identifier else { return }
        kept.models[identifier] = k
        kept.model = identifier
        writeKept()
    }

    /// `kept` written half a second after its last change.
    func writeKept() {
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

    /// The table cell the form's size is, as the two menus show it: `nil` for a size not in the table, or in it but not offered
    /// to the chosen model (`4096` typed for Z-Image, a 4K cell its menus do not list) — « Custom », as any size typed by hand.
    var sizeCell: SizeCell? { SizeScales.cell(matching: format).flatMap { offers($0) ? $0 : nil } }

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
