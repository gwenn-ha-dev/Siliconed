// The line's settings from the terminal: `set model|steps|guidance|size|seed|images|solver|lora`, and a knob's values
// bracketed without its bubble (`bracket KNOB VALUES`, `bracket KNOB off`).

import Foundation
import SiliconedKit

extension RemoteControl {
    /// **`set model|steps|guidance|size|seed|images|solver [VALUE]`**: the line's setting of that name, through the property its
    /// control is bound to; alone, it is read. What the control would not offer is refused, and nothing changes.
    func setKnob(_ knob: SetOrder.Knob, _ value: SetOrder.KnobValue?) throws -> [String: Any] {
        let previous = knobJSON(knob)
        switch (knob, value) {
        case (_, nil): break
        case (.model, .word(let id)?):
            guard app.visibleReady.contains(where: { $0.id == id }) else {
                throw Refusal("model", String(localized: "no installed model \"\(id)\""), help: "silicontrol models")
            }
            app.identifier = id
        case (.steps, .count(let n)?): app.steps = n
        case (.steps, .standard?): app.steps = app.recipeSteps
        case (.guidance, let v?):
            guard let own = app.recipeGuidance else {
                let model = app.card?.name ?? app.identifier
                throw Refusal("guidance", String(localized: "\(model) doesn’t guide"), help: String(localized: "\"default_guidance\" in \"silicontrol models\""))
            }
            if case .scale(let g) = v { app.guidance = g } else { app.guidance = own }
        case (.size, .word(let text)?):
            guard !app.edits else { throw Refusal("format", String(localized: "An edit takes its size from image 1."), help: "silicontrol lab") }
            if let p = app.setCustomFormat(text) { throw Refusal("format", p.title, help: p.suggestion) }
        case (.seed, .seed(let s)?): app.choose(.same); app.seed = s
        case (.seed, .next(let choice)?): app.choose(choice)
        case (.images, .count(let n)?): app.setImages(n)
        case (.solver, .solver(let s)?):
            try checkSolver(s, family: app.card?.family, name: app.card?.name ?? app.identifier)
            app.solver = s
        default: throw Refusal("usage", SetOrder.usage(of: knob.rawValue), help: "silicontrol help set")
        }
        return ["ok": true, knob.rawValue: knobJSON(knob), "previous": previous]
    }

    /// A setting as the line shows it: a seed drawn at each render is `null`, as is the guidance of a model that has none.
    private func knobJSON(_ knob: SetOrder.Knob) -> Any {
        switch knob {
        case .model: app.identifier
        case .steps: app.steps
        case .guidance: app.guidance.map { Response.number($0) } ?? NSNull()
        case .size: "\(app.outputFormat.width)x\(app.outputFormat.height)"
        case .seed: seedJSON
        case .images: app.batch
        case .solver: app.effectiveSolver.rawValue
        }
    }

    /// The seed the next image takes, as `set seed` reads it: a number kept, `null` for one drawn.
    var seedJSON: Any {
        switch app.seedChoice {
        case .random: NSNull()
        case .same: NSNumber(value: app.seed)
        }
    }

    /// **`set lora [NAME STRENGTH|on|off|remove]`**: the stack's card of that LoRA — its slider, its switch, its ✕ —, or
    /// « Add » for one the model has and the stack does not. Alone, the stack is read.
    func setLoRA(_ name: String?, _ change: SetOrder.LoRAChange?) throws -> [String: Any] {
        if let name, let change {
            let slot = app.loras.firstIndex { answers($0.path, to: name) }
            switch (slot, change) {
            case (let i?, .remove):
                let path = app.loras[i].path
                app.loras.remove(at: i)
                app.removeAxis(.loraStrength(path))
            case (let i?, .on(let on)): app.loras[i].on = on
            case (let i?, .strength(let f)): try accepts(f); app.loras[i].strength = f
            case (nil, .strength(let f)):
                try accepts(f)
                app.loras.append(LoRASlot(path: try offeredLoRA(name), strength: f))
            case (nil, .on(true)): app.loras.append(LoRASlot(entering: try offeredLoRA(name)))
            case (nil, _): throw notInStack(name)
            }
        }
        return ["ok": true, "loras": rackSettings()["loras"] ?? []]
    }

    private func answers(_ path: String, to word: String) -> Bool {
        !path.isEmpty && (path == word || Self.shortName(path) == word || app.loraName(path) == word)
    }

    private func accepts(_ strength: Double) throws {
        guard LoRAStrength.accepts(strength, negative: app.negativeLoRAStrengths) else {
            throw Refusal("lora", String(localized: "negative LoRA strengths are off"),
                          help: String(localized: "turn on Settings › Advanced › Negative LoRA Strengths (⌘,)"))
        }
    }

    /// A LoRA the model has, by its name: what « Add » lists.
    private func offeredLoRA(_ name: String) throws -> String {
        if let l = app.compatibleLoras.first(where: { answers($0.path, to: name) }) { return l.path }
        let list = app.compatibleLoras.map { Self.shortName($0.path) }.joined(separator: ", "), id = app.identifier
        throw Refusal("lora", String(localized: "LoRA \"\(name)\" not found for \(id)"),
                      help: list.isEmpty ? String(localized: "no LoRA installed for this model") : String(localized: "compatible: \(list)"))
    }

    func notInStack(_ name: String) -> Refusal {
        let list = app.loras.filter { !$0.path.isEmpty }.map { Self.shortName($0.path) }
        return Refusal("lora", String(localized: "No LoRA \"\(name)\" in the line's stack") + (list.isEmpty ? "" : ": " + list.joined(separator: ", ")))
    }

    // MARK: - A knob bracketed

    /// A knob of `bracket` as the series names it, and as the answer does.
    func seriesKey(_ knob: GestureOrder.BracketKnob) throws -> (key: SeriesKey, name: String) {
        switch knob {
        case .solver: return (.solver, "solver")
        case .guidance: return (.guidance, "guidance")
        case .seed: return (.seed, "seed")
        case .weights: return (.weights, "dit")
        case .start: return (.startStrength, "start")
        case .compareLoRAs: return (.comparedLoRAs, "loras")
        case .lora(let word):
            guard let slot = app.loras.first(where: { answers($0.path, to: word) }) else { throw notInStack(word) }
            return (.loraStrength(slot.path), "lora " + Self.shortName(slot.path))
        }
    }

    /// **`bracket KNOB VALUES`**: what the bubble's « Bracket » does with these values, on the axis it would propose; **`bracket
    /// KNOB off`**: the axis' ✕. The values are those of `grid`'s axis of the same name, held to the bubble's own bounds.
    func bracket(_ knob: GestureOrder.BracketKnob, values: [String]?) throws -> [String: Any] {
        let (key, name) = try seriesKey(knob)
        guard let values else {
            app.removeAxis(key)
            return ["ok": true, "bracketing": NSNull(), "series": seriesJSON()]
        }
        guard app.applies(key), app.canBracket(key) else { throw noBracket() }
        let slot = app.seriesLayout.slot(of: key) ?? app.seriesLayout.freeSlot
        let bad = Refusal("bracket", String(localized: "These values do not make a series here: two or more, each one this setting takes."),
                          help: "silicontrol help bracket")
        func numbers(in range: ClosedRange<Double>) throws -> [Double] {
            let read = values.compactMap(Double.init)
            guard read.count == values.count, Set(read).count == read.count, read.count > 1, read.allSatisfy(range.contains) else { throw bad }
            return read
        }
        var b = app.draftBracket(key)
        switch knob {
        case .guidance: b.numbers = try numbers(in: AddOrder.guidances)
        case .seed:
            let read = values.compactMap(UInt64.init)
            guard read.count == values.count, Set(read).count == read.count, read.count > 1 else { throw bad }
            b.seeds = read
        case .start: b.numbers = try numbers(in: 0.01...1)
        case .lora: b.numbers = try numbers(in: LoRAStrength.taken(negative: app.negativeLoRAStrengths))
        case .solver:
            let read = values.compactMap { Solver(rawValue: $0.lowercased()) }
            guard read.count == values.count, Set(read).count == read.count, read.count > 1, read.allSatisfy(app.offeredSolvers.contains) else { throw bad }
            b.solvers = read
        case .weights:
            let model = app.card?.name ?? app.identifier
            let read = try values.map { try Self.file($0, .dit, among: app.weightChoices, model: model).place }
            guard Set(read).count == read.count, read.count > 1 else { throw bad }
            b.files = read
        case .compareLoRAs:
            let read = try values.map { $0.lowercased() == "none" ? "" : try offeredLoRA($0) }
            guard Set(read).count == read.count, read.count > 1 else { throw bad }
            b.loras = read
        }
        app.setBracket(b, at: slot)
        app.bracketing = nil
        return ["ok": true, "bracketing": NSNull(), "bracketed": name, "series": seriesJSON()]
    }

    func noBracket() -> Refusal {
        Refusal("bracket", String(localized: "This setting has no ± to open under the current model and settings."), help: "silicontrol help bracket")
    }
}
