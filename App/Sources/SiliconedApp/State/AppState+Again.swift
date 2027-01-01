// `AppState`: an image made again — varied, redone — and the recipe a PNG carries, taken by the line.

import AppKit
import ImageIO
import SiliconedKit
import SwiftUI
import UniformTypeIdentifiers

extension AppState {
    /// Whether this image can be varied: an ordinary history image of an installed model,
    /// no installation running.
    func canVary(_ entry: Entry) -> Bool { varyRefusal(entry) == nil }

    /// **Why no variation of this image can be made**; `nil` when one can.
    func varyRefusal(_ entry: Entry) -> String? {
        if let installBlocker { return installBlocker }
        if let reason = noOwnSeed(entry) { return reason }
        if !readySet.contains(entry.settings.identifier) {
            return String(localized: "\(entry.settings.modelName) isn’t installed: install it to vary this image")
        }
        return nil
    }

    /// An image cut or enlarged from another: a variation is the other's.
    func noOwnSeed(_ entry: Entry) -> String? {
        if let reason = noRecipe(entry) { return reason }
        if entry.enlarged != nil { return String(localized: "An enlargement has no seed of its own: vary the image it was made from") }
        if entry.cropped != nil { return String(localized: "A crop has no seed of its own: vary the image it was cut from") }
        return nil
    }

    /// An image brought in and enlarged: nothing rendered it.
    func noRecipe(_ entry: Entry) -> String? {
        entry.brought == nil ? nil : String(localized: "This image comes from one you brought in: it has no recipe to render again")
    }

    /// **« Variations » of an image, and `silicontrol vary`**: cousins of a history image — exactly its settings (model, prompt, LoRA,
    /// size, steps, seed, edit images), each with a variation seed drawn at random at `strength`
    /// (`Variation.Amount`, its strength for the model's family), ordinary jobs whose images join the history.
    /// **As many as the line's « N images »** (`batch`, 1 by default): at Qwen's ~200 s an edit, a fixed
    /// four made one click a quarter of an hour.
    ///
    /// **A variation of a variation turns the clicked image's noise**, not its parent's: the new
    /// variation is appended to the image's own (`Request.variations` applies them in order). The
    /// strength is the new request's; the origin is the image clicked — what the user sees and likes.
    /// The line is not touched: a variation is the image's, not the next recipe's.
    @discardableResult
    func vary(_ entry: Entry, _ amount: Variation.Amount, count: Int? = nil) async throws(EngineError) -> [Job] {
        guard canVary(entry), let family = cards.first(where: { $0.id == entry.settings.identifier })?.family else { return [] }
        let strength = amount.strength(for: family)
        followRenders()
        let jobs = (0..<(count ?? batch)).map { _ in
            var settings = entry.settings
            settings.keepsSeed = false
            settings.variations.append(Variation(seed: Request.drawnSeed(), strength: strength))
            return again(entry, settings)
        }
        try await enqueue(jobs)
        return jobs
    }

    /// **« Render Again »**: the image's own request once more — its settings, its seed, its size, its images — into the
    /// queue, as a variation goes. A new image begun in the line stays there.
    /// The task it returns: as `render`'s.
    @discardableResult
    func redo(_ entry: Entry) -> Task<Void, Never>? { redo(entry, others: nil) }

    /// `others`: as many more of it instead, each its own seed — a variation's turn was of the seed it had.
    func redo(_ entry: Entry, others: Int?) -> Task<Void, Never>? {
        if let installBlocker { problem = Problem(installBlocker); return nil }
        if let reason = noRecipe(entry) { problem = Problem(reason); return nil }
        guard readySet.contains(entry.settings.identifier) else {
            problem = Problem(EngineError.modelNotInstalled(model: entry.settings.identifier))
            return nil
        }
        // Another file in its place would give another image under the same seed: refused, as `vary` is.
        let gone = lostWeights(entry.settings.weights, of: entry.settings.identifier)
        guard gone.isEmpty else {
            problem = Problem(String(localized: "File not in the library: \(Self.names(gone))."))
            return nil
        }
        followRenders()
        var settings = entry.settings
        if others != nil { settings.variations = [] }
        let drawn = Request.drawnSeed(), job = again(entry, settings, seeds: others.map { (0..<$0).map { drawn &+ UInt64($0) } })
        return Task { do { try await enqueue([job]) } catch { say(error) } }
    }

    /// The request that made `entry`, under `settings`: its seed, its images, a job of its own.
    private func again(_ entry: Entry, _ settings: RenderSettings, seeds: [UInt64]? = nil) -> Job {
        let plan = (try? Model.named(settings.identifier, in: library, weights: settings.weights)).map {
            Self.plan($0.chain.denoising, steps: settings.steps, format: settings.format, strength: settings.strength)
        }
        var job = Job(ordinal: nextJobNumber(), settings: settings, seeds: seeds ?? [entry.seed], references: entry.references,
                      previews: previews, defaultSteps: cards.first { $0.id == settings.identifier }?.defaultSteps, plan: plan)
        job.start = entry.start
        job.end = entry.end
        return job
    }

    /// Of the files a recipe of `model` names, those the library holds no more, of the model the rack shows.
    func lostWeights(_ weights: [Component: String], of model: String) -> [String] {
        guard let card, card.id == model, readySet.contains(card.id) else { return [] }
        return Component.allCases.compactMap { c in
            guard let place = weights[c], !(c == .dit && card.isImported), !weightChoices.of(c).contains(where: { $0.place == place }) else { return nil }
            return place
        }
    }

    static func names(_ places: [String]) -> String { places.map { ($0 as NSString).lastPathComponent }.formatted(.list(type: .and)) }

    /// The line takes these settings, read in a file.
    private func restoreSettings(_ r: RenderSettings) {
        identifier = r.identifier
        // The job's prompt is an expanded one: its braces are characters, not a series.
        prompt = PromptAlternatives.escaping(r.prompt)
        orientation = r.format.orientation
        format = r.format
        // The stack before the steps: setting it may bring a distilled LoRA's (`followStated`).
        loras = r.loras.map(allowedStrength)
        steps = r.steps
        guidance = r.guidance
        solver = r.solver
        videoFormat = r.videoFormat
        videoLength = r.videoLength
        borrow(r.weights)
    }

    /// **The recipe of a PNG Siliconed wrote**: the line takes what its metadata says (`Engine.Render.Recipe`), a new image
    /// begun as by any other change, and the seed is fixed. What cannot come back is said (a `Problem`), and the rest is restored anyway.
    /// `false` when the file is not a PNG written by Siliconed: the drop keeps its usual meaning.
    ///
    /// Incognito: the file is only read — no panel, no recent item, no copy.
    func restoreSettings(fromPNG url: URL) -> Bool {
        guard url.isFileURL, url.pathExtension.lowercased() == "png",
              let data = try? Data(contentsOf: url, options: .mappedIfSafe) else { return false }
        return restoreSettings(fromPNG: data, file: url.lastPathComponent)
    }

    /// Whether these bytes are a PNG Siliconed wrote: what offers « Take This File’s Recipe » on an image of the line.
    static func isRecipe(_ data: Data) -> Bool { Engine.Render.Recipe(metadata: PNG.text(data)) != nil }

    /// The same, from the bytes — an image of the line; `file` names it in the notes.
    func restoreSettings(fromPNG data: Data, file: String) -> Bool {
        var read = false
        // One change of the line, not one per setting.
        quietly { read = takeRecipe(of: data, file: file) }
        guard read else { return false }
        lineTurns += 1
        settingsCameBack()
        return true
    }

    private func takeRecipe(of data: Data, file: String) -> Bool {
        guard let recipe = Engine.Render.Recipe(metadata: PNG.text(data)) else { return false }
        var notes: [String] = []

        // The PNG names a published model (a fine-tune writes the one it is rendered as, `ModelCard.published`): the form's
        // model if it is that one or rendered as it, otherwise the publisher's card, otherwise an imported one.
        let ready = visibleCards.filter { $0.published.id == recipe.model && readySet.contains($0.id) }
        let target = ready.first { $0.id == identifier } ?? ready.first { !$0.isImported } ?? ready.first
        if target == nil, let model = recipe.model {
            // Steps and LoRAs belong to that model: the form's stay.
            let name = cards.first { $0.id == model }?.name ?? model
            notes.append(String(localized: "\(name) isn’t installed: its steps and LoRAs are left out."))
        }

        var stack: [LoRASlot] = loras
        if let target {
            stack = []
            var lost: [String] = []
            for entry in recipe.loras {
                if let found = library.lora(entry.path, for: target.id) {
                    stack.append(LoRASlot(path: found.path, strength: entry.strength))
                } else {
                    lost.append(entry.path)
                }
            }
            if !lost.isEmpty {
                let names = lost.formatted(.list(type: .and))
                notes.append(String(localized: "LoRA not found: \(names)."))
            }
            if !negativeLoRAStrengths, stack.contains(where: { $0.strength < 0 }) {
                notes.append(String(localized: "A negative LoRA strength comes back as 0: turn on Settings › Advanced › Negative LoRA Strengths."))
            }
        }

        // The size if the model it goes to renders it (`Format.check(…, family:)`), the form's otherwise.
        var restoredFormat = format
        let family = (target ?? card)?.family ?? .default   // no model at all: the default family's rules
        if let w = recipe.width, let h = recipe.height, (try? Format.check(width: w, height: h, family: family)) != nil {
            restoredFormat = RecommendedFormat(w, h)
        }
        if recipe.sourceImageMissing {
            notes.append(String(localized: "The image it started from isn’t in the file (img2img)."))
        }
        if !recipe.unreadable.isEmpty {
            let keys = recipe.unreadable.formatted(.list(type: .and))
            notes.append(String(localized: "Unreadable in the file: \(keys)."))
        }

        // **The file carries no edit's images**: those the rack holds would be edited under another image's prompt, at the
        // size image 1 sets — not the image the file describes. They stay, set aside (neutral), as a model change leaves them.
        if inputs.contains(where: { $0.role == .edited || $0.role == .reference }) {
            for i in inputs.indices where inputs[i].role == .edited || inputs[i].role == .reference { inputs[i].role = .neutral }
            notes.append(String(localized: "The images the line was editing are set aside: a PNG doesn’t carry an edit’s images."))
        }

        // The guidance on the model it goes to, if that one guides: the file's in the rack's range, else the model's own.
        var restoredGuidance = guidance
        if let target {
            let own = (try? Model.named(target.id, in: library))?.chain.denoising.defaultGuidance
            restoredGuidance = own
            if own != nil, let g = recipe.guidance {
                if AddOrder.guidances.contains(g) { restoredGuidance = g }
                else { notes.append(String(localized: "Made at a guidance of \(g.formatted()), outside 1 to 10: the model’s own is used.")) }
            }
        }

        // The file each component was read from, where the library still holds one of that name in that format.
        var weights: [Component: String] = [:]
        if let target, !recipe.weights.isEmpty {
            let choices = library.choices(target)
            var lost: [String] = []
            for c in Component.allCases {
                guard let file = recipe.weights[c] else { continue }
                if let found = choices.file(named: file.name, format: file.format, c) { weights[c] = found.place } else { lost.append(file.name) }
            }
            if !lost.isEmpty {
                let names = lost.formatted(.list(type: .and))
                notes.append(String(localized: "File not in the library: \(names). The one chosen is used."))
            }
        }

        let model = target ?? card
        var restored = RenderSettings(identifier: model?.id ?? identifier, modelName: model?.name ?? "",
                                       prompt: recipe.prompt ?? prompt, format: restoredFormat,
                                       steps: target == nil ? steps : (recipe.steps ?? target!.defaultSteps),
                                       guidance: restoredGuidance, loras: stack, solver: recipe.solver)
        restored.weights = weights
        restored.videoLength = (model?.family.traits.videoLengths ?? []).dropFirst().first { $0.frames == recipe.frames }
        restoreSettings(restored)
        // The workaround is a button's, for one render: the rack keeps no switch of it.
        if recipe.workaround, let w = model?.family.traits.workaround {
            notes.append(String(localized: "Made with the workaround: click “\(String(localized: w.label))” to render it again."))
        }
        if recipe.solver != .euler, !offeredSolvers.contains(recipe.solver) {
            notes.append(String(localized: "Made with the \(recipe.solver.choice) solver, which this model doesn’t offer: Euler will be used."))
        }
        if let s = recipe.seed { seed = s; seedChoice = .same }
        // An img2img's strength comes back to the rack; its image is not in the file (said above): the one carried, if any, stays.
        if let s = recipe.strength { startStrength = StartImage.snapped(s) }
        // A variation is its seed's: without the seed, there is nothing to vary.
        variations = recipe.seed == nil ? [] : recipe.variations
        flash(String(localized: "Settings of \(file) restored"))
        if !notes.isEmpty {
            problem = Problem(String(localized: "Not everything came back from \(file)."),
                              suggestion: notes.joined(separator: "\n"))
        }
        return true
    }
}
