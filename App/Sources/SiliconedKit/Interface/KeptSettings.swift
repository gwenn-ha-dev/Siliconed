import Foundation

// **The rack's settings, kept per model** (issue 21): a step-distilled LoRA and its 4 steps on Krea 2 come back when the rack
// returns to Krea 2, and at the next launch, which reopens the last model. Kept: each model's LoRAs (their file names, their
// strengths, whether each is on), its steps, its guidance, its solver, its size, the file each of its components is read from; and the last model. Never the prompt, the seed, the
// images: settings, not what was made — the LoRAs' names are already on disk, in the library's folders.
//
// **Everything is read again against the library on the way back** (`KeptSettings.restored`), without a word: a file may
// have gone between two sessions. A model gone or not ready → the first ready one; a LoRA gone → left out, the others stay;
// a file gone, or no longer in the format it had → the library's choice stays; a solver no longer offered → Euler; a size the model refuses → its first size. A negative
// strength, which a Beta switch gates (Negative LoRA Strengths), is kept as it was while the
// switch is off and comes back only once it is on (`KeptSettings.init(_:keeping:…)`).

/// **The settings of one model as the rack holds them**: the LoRAs by their path in this library.
package struct RackSettings: Equatable, Sendable {
    package struct LoRA: Equatable, Sendable {
        package var path: String
        package var strength: Double
        package var on: Bool
        package init(path: String, strength: Double, on: Bool) { self.path = path; self.strength = strength; self.on = on }
    }
    package var loras: [LoRA]
    package var steps: Int
    /// The guidance scale (`Request.guidance`): `nil` on a model that does not guide.
    package var guidance: Double?
    package var solver: Solver
    package var width: Int
    package var height: Int
    /// The file each component is read from.
    package var weights: [WeightsFile]
    package init(loras: [LoRA], steps: Int, guidance: Double? = nil, solver: Solver, width: Int, height: Int, weights: [WeightsFile] = []) {
        self.weights = weights
        self.loras = loras; self.steps = steps; self.guidance = guidance; self.solver = solver; self.width = width; self.height = height
    }
}

/// **The settings of one model as they are kept**: the LoRAs by their file's name, which a library moved to another disk
/// keeps — a path would not.
package struct KeptSettings: Codable, Equatable, Sendable {
    package struct LoRA: Codable, Equatable, Sendable {
        package var file: String
        package var strength: Double
        package var on: Bool
    }
    package var loras: [LoRA]
    package var steps: Int
    /// Absent from a file kept before the guidance was: the model's own.
    package var guidance: Double?
    package var solver: Solver
    package var width: Int
    package var height: Int
    /// The file each component is read from, and its format. Absent from a file kept before it was: the library's choice;
    /// taken out when the family's files are chosen elsewhere (an installation, « Switch to … »).
    package var weights: [WeightsFile]?

    /// **The rack's settings, to be kept**, over what was kept before for the same model: what a Beta switched off hides is
    /// left as it was — a negative strength without Negative LoRA Strengths (the rack shows it at 0).
    package init(_ rack: RackSettings, keeping previous: KeptSettings?, negativeStrengths: Bool) {
        loras = rack.loras.filter { !$0.path.isEmpty }.map { slot in
            let file = (slot.path as NSString).lastPathComponent
            var strength = slot.strength
            if !negativeStrengths, strength == 0, let before = previous?.loras.first(where: { $0.file == file }), before.strength < 0 {
                strength = before.strength
            }
            return LoRA(file: file, strength: strength, on: slot.on)
        }
        steps = rack.steps
        guidance = rack.guidance
        solver = rack.solver
        width = rack.width
        height = rack.height
        weights = rack.weights.isEmpty ? previous?.weights : rack.weights
    }

    /// **What the rack takes back on `card`**, read against the library as it is now: the LoRAs `available` for it (a file gone
    /// is left out, the others keep their order), a solver among those `offered` (else Euler), the steps the model `accepts`
    /// (else its recipe's), the guidance in the rack's range on a model that guides
    /// (`defaultGuidance`, its own: else that one), the files still among the library's `files` in the format they had, a size `Format.check` and the size table let it render (else its first).
    package func restored(on card: ModelCard, available: [LoRACard], files: [WeightsFile] = [], offered: [Solver],
                          negativeStrengths: Bool, accepts: (Int) -> Bool, defaultGuidance: Double?) -> RackSettings {
        let slots = loras.compactMap { kept -> RackSettings.LoRA? in
            guard let lora = available.first(where: { ($0.path as NSString).lastPathComponent == kept.file }) else { return nil }
            return RackSettings.LoRA(path: lora.path, strength: negativeStrengths ? kept.strength : max(0, kept.strength), on: kept.on)
        }
        let first = ModelCard.firstFormat(of: card)
        var (w, h) = (width, height)
        let cell = SizeScales.cell(matching: RecommendedFormat(w, h))
        if (try? Format.check(width: w, height: h, family: card.family)) == nil
            || cell.map({ !SizeScales.offers($0, family: card.family) }) == true {
            (w, h) = (first.width, first.height)
        }
        return RackSettings(loras: slots,
                            // Kept before the guidance was, on a model that guides: the count of the distillation it was then
                            // rendered with (MOSS-Image's 8), which without it leaves the image unfinished. A LoRA on may be such a one: its count stays.
                            steps: accepts(steps) && (guidance != nil || defaultGuidance == nil || slots.contains(where: \.on)) ? steps : card.defaultSteps,
                            guidance: defaultGuidance.map { own in
                                guard let g = guidance, AddOrder.guidances.contains(g) else { return own }
                                return g
                            },
                            solver: offered.contains(solver) ? solver : .euler,
                            width: w, height: h, weights: (weights ?? []).filter(files.contains))
    }
}

/// **What the library keeps of the rack**: the last model, and each model's settings.
package struct KeptForm: Codable, Equatable, Sendable {
    package var model: String?
    package var models: [String: KeptSettings]
    package init(model: String? = nil, models: [String: KeptSettings] = [:]) { self.model = model; self.models = models }

    /// **The model to reopen at launch**: the last one, if it renders — `ready` (all its files there) and its license
    /// `accepted`; `nil` otherwise, and the app takes its first ready model.
    package func reopened(ready: Set<String>, accepted: (String) -> Bool) -> String? {
        guard let model, ready.contains(model), accepted(model) else { return nil }
        return model
    }
}

extension Library {
    /// `<local>/kept-settings.json` — the rack's settings per model (`KeptForm`), this Mac's as the licenses accepted are.
    package var keptSettingsFile: String { local.appendingPathComponent("kept-settings.json").path }

    /// What is kept; empty if the file is absent or no longer reads — the rack then opens on its defaults.
    package func keptForm() -> KeptForm {
        guard let data = FileManager.default.contents(atPath: keptSettingsFile),
              let form = try? JSONDecoder().decode(KeptForm.self, from: data) else { return KeptForm() }
        return form
    }

    /// Writes what is kept, at once (atomically): a launch reads the whole file or the one before.
    package func keep(_ form: KeptForm) throws {
        try FileManager.default.createDirectory(at: local, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(form).write(to: URL(fileURLWithPath: keptSettingsFile), options: .atomic)
    }
}
