// What `silicontrol set` asks of the app that is a decision, not a gesture — kept here, pure, so that the tests read it
// and the window and the command cannot disagree: the arguments of `set` and the Beta options by name.
//
// The gestures themselves are the app's (`AppState`): a command calls the function the button calls.

import Foundation
import Measurement

// MARK: - The Beta options

/// **The switches of Settings › Advanced › Beta**, by the name `silicontrol set beta` gives them.
package enum BetaOption: String, CaseIterable, Sendable {
    case sizeScales = "size-scales"
    case negativeLoRA = "negative-lora"

    /// The name as typed: the canonical one, or the setting's own label slugged (`size-in-two-scales`).
    package init?(argument: String) {
        let word = argument.lowercased()
        switch word {
        case "size-in-two-scales": self = .sizeScales
        case "negative-lora-strengths": self = .negativeLoRA
        default: self.init(rawValue: word)
        }
    }

    /// The key of the option in the remote control's JSON (`size_scales`).
    package var key: String { rawValue.replacingOccurrences(of: "-", with: "_") }

    package static var names: String { allCases.map(\.rawValue).joined(separator: ", ") }
}

// MARK: - The arguments of set

/// **`set …`**, read, every subcommand: the Beta options, Save Every Image To… (`save-images`: a folder, or `off`; a folder
/// named `off` is `./off`), the memory limit, the file of each component, and this Mac's switches. Alone, a subcommand reads what it sets.
package enum SetOrder: Equatable, Sendable {
    /// `set beta OPTION on|off`.
    case beta(BetaOption, on: Bool)
    /// `set beta`: reads them all.
    case betaList
    /// `set save-images FOLDER|off`: the folder as typed (relative to the caller's directory), `nil` for off.
    case saveImages(folder: String?)
    /// `set save-images`: reads it.
    case saveImagesState
    /// `set memory [GB|default]`: B as typed, in GiB, or the default; `nil` reads it. This Mac's range is the app's to judge.
    case memory(Memory?)
    /// `set neural-engine|updates|preview|debug-live|short-prompts|assistant [on|off]`: one of this Mac's switches; `nil` reads it.
    case toggle(Toggle, on: Bool?)

    /// `set text-encoder|dit|vae [FILE]`: the file the window's model reads that component from, as the rack's menus choose
    /// it; `nil` reads it.
    case weights(Component, file: String?)
    /// `set model|steps|guidance|size|seed|images|solver [VALUE]`: one of the line's settings; `nil` reads it.
    case knob(Knob, KnobValue?)
    /// `set lora [NAME STRENGTH|on|off|remove]`: a LoRA of the line's stack; without a name, the stack is read.
    case lora(String?, LoRAChange?)

    /// The line's settings, by the name `set` gives them.
    package enum Knob: String, CaseIterable, Sendable { case model, steps, guidance, size, seed, images, solver }

    package enum KnobValue: Equatable, Sendable {
        /// The model's own (`default`).
        case standard
        /// `seed`: a number to keep; `next`: what the next image keeps of the line's seed.
        case count(Int), scale(Double), seed(UInt64), next(SeedChoice), solver(Solver)
        /// What the app reads: a model's identifier, a size as its field takes it.
        case word(String)
    }

    package enum LoRAChange: Equatable, Sendable { case strength(Double), on(Bool), remove }

    package enum Memory: Equatable, Sendable {
        case standard
        case gigabytes(Double)
    }

    /// The switches `set` turns on and off, by the name it gives them.
    package enum Toggle: String, CaseIterable, Sendable {
        case neuralEngine = "neural-engine", updates, preview, debugLive = "debug-live", shortPrompts = "short-prompts", assistant
    }

    package enum Failure: Error, Equatable, Sendable {
        /// The associated value is the usage line of the subcommand, or all of `set`'s.
        case usage(String)
        case unknownBeta(String)
        /// `set` takes no flag: a word of two dashes is refused, by name — a folder whose name begins with `--` goes after a
        /// lone `--` (`set save-images -- --renders`).
        case unknownFlag(String)
    }

    /// Each subcommand's usage, in the order `help set` gives them.
    package static let usages: [(name: String, usage: String)] = ["beta", "neural-engine", "save-images", "updates", "memory", "preview", "debug-live", "short-prompts", "assistant", "text-encoder", "dit", "vae",
                                                                     "model", "steps", "guidance", "size", "seed", "images", "solver", "lora"].map { name in
        let argument = switch name {
        case "beta": "[OPTION on|off]"
        case "save-images": "[FOLDER|off]"
        case "memory": "[GB|default]"
        case "text-encoder", "dit", "vae": "[FILE]"
        case "model": "[ID]"
        case "steps", "guidance": "[N|default]"
        case "size": "[WxH|3:4@2K]"
        case "seed": "[N|random|same]"
        case "images": "[N]"
        case "solver": "[NAME]"
        case "lora": "[NAME STRENGTH|on|off|remove]"
        default: "[on|off]"
        }
        return (name, "set \(name) \(argument)")
    }

    /// All of `set`.
    package static let usage = usages.map(\.usage).joined(separator: " · ")

    package static func usage(of what: String) -> String { usages.first { $0.name == what }?.usage ?? usage }

    /// `on` or `off`, the word every switch takes; `nil` for any other.
    package static func onOff(_ word: String) -> Bool? {
        switch word {
        case "on": true
        case "off": false
        default: nil
        }
    }

    /// A figure, its decimals after a point or a comma, as `add` reads them.
    private static func number(_ word: String) -> Double? {
        Double(word.replacingOccurrences(of: ",", with: ".")).flatMap { $0.isFinite ? $0 : nil }
    }

    /// A setting's value, within the bounds its control has whatever the model; `nil` for what does not read.
    private static func value(_ word: String, of knob: Knob) -> KnobValue? {
        switch knob {
        case .model, .size: .word(word)
        case .steps where word == "default", .guidance where word == "default": .standard
        case .steps: Int(word).flatMap { (1...Request.maximumSteps).contains($0) ? .count($0) : nil }
        case .guidance: number(word).flatMap { AddOrder.guidances.contains($0) ? .scale($0) : nil }
        case .seed: SeedChoice(rawValue: word).map(KnobValue.next) ?? UInt64(word).map(KnobValue.seed)
        case .images: Int(word).flatMap { AddOrder.batches.contains($0) ? .count($0) : nil }
        case .solver: Solver(rawValue: word.lowercased()).map(KnobValue.solver)
        }
    }

    package static func parse(_ arguments: [String]) -> Result<SetOrder, Failure> {
        let words: [String]
        switch Flags.scan(arguments) {
        case .success(let f): words = f.allWords
        case .failure(.unknownFlag(let flag)), .failure(.flagWithoutValue(let flag)): return .failure(.unknownFlag(flag))
        }
        guard let what = words.first else { return .failure(.usage(usage)) }
        let rest = Array(words.dropFirst())
        let refused = Result<SetOrder, Failure>.failure(.usage(usage(of: what)))
        switch what {
        case "beta":
            if rest.isEmpty { return .success(.betaList) }
            guard rest.count == 2, let on = onOff(rest[1]) else { return refused }
            guard let option = BetaOption(argument: rest[0]) else { return .failure(.unknownBeta(rest[0])) }
            return .success(.beta(option, on: on))
        case "save-images":
            switch rest.count {
            case 0: return .success(.saveImagesState)
            case 1: return .success(.saveImages(folder: rest[0] == "off" ? nil : rest[0]))
            default: return refused
            }
        case "memory":
            switch rest.count {
            case 0: return .success(.memory(nil))
            case 1 where rest[0] == "default": return .success(.memory(.standard))
            case 1:
                guard let gb = Double(rest[0]), gb.isFinite, gb > 0 else { return refused }
                return .success(.memory(.gigabytes(gb)))
            default: return refused
            }
        case let name where Component(argument: name) != nil:
            guard rest.count <= 1 else { return refused }
            return .success(.weights(Component(argument: name)!, file: rest.first))
        case let name where Knob(rawValue: name) != nil:
            let knob = Knob(rawValue: name)!
            guard let word = rest.first else { return .success(.knob(knob, nil)) }
            guard rest.count == 1, let value = value(word, of: knob) else { return refused }
            return .success(.knob(knob, value))
        case "lora":
            if rest.isEmpty { return .success(.lora(nil, nil)) }
            guard rest.count == 2 else { return refused }
            if let on = onOff(rest[1]) { return .success(.lora(rest[0], .on(on))) }
            if rest[1] == "remove" { return .success(.lora(rest[0], .remove)) }
            guard let f = number(rest[1]) else { return refused }
            return .success(.lora(rest[0], .strength(f)))
        default:
            guard let toggle = Toggle(rawValue: what) else { return .failure(.usage(usage)) }
            switch rest.count {
            case 0: return .success(.toggle(toggle, on: nil))
            case 1:
                guard let on = onOff(rest[0]) else { return refused }
                return .success(.toggle(toggle, on: on))
            default: return refused
            }
        }
    }
}
