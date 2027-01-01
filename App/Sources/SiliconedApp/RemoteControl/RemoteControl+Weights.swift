// The file each component is read from, from the terminal: `set text-encoder|dit|vae`, and the flags of those names that
// `add`, `grid` and `install` take.

import Foundation
import SiliconedKit

extension RemoteControl {
    /// **`set text-encoder|dit|vae [FILE]`**: the file the window's model reads that component from, as its menu in the rack
    /// chooses it; alone, it is read, with the files there are.
    func setWeights(_ c: Component, _ word: String?) throws -> [String: Any] {
        guard let card = app.card else { throw Refusal("model", String(localized: "no model is chosen"), help: "silicontrol models") }
        let previous = Self.fileJSON(app.weightChoices.file(c))
        if let word {
            if let reason = app.weightsRefusal { throw Refusal("busy", reason, help: "silicontrol wait, then retry") }
            let file = try Self.file(word, c, among: app.weightChoices, model: card.name)
            let kept = app.problem
            app.problem = nil
            app.read([c: file.place])
            if let p = app.problem { throw Refusal(p.code ?? "write", p.text) }
            app.problem = kept
        }
        return ["ok": true, "model": card.id, c.key: Self.fileJSON(app.weightChoices.file(c)), "previous": previous,
                "files": app.weightChoices.of(c).map { Self.fileJSON($0) }]
    }

    /// The files named for each component, found among `choices`.
    static func places(_ named: [Component: String], among choices: WeightChoices, model: String) throws -> [Component: String] {
        try Dictionary(uniqueKeysWithValues: named.map { c, word in (c, try file(word, c, among: choices, model: model).place) })
    }

    /// The one file `word` designates: none, or several, is refused with those there are.
    static func file(_ word: String, _ c: Component, among choices: WeightChoices, model: String) throws -> WeightsFile {
        let found = choices.files(word, c)
        if found.count == 1 { return found[0] }
        // Two files of one name are told apart by their place.
        let list = choices.of(c).map { f in choices.of(c).filter { $0.name == f.name }.count > 1 ? f.place : f.name }.joined(separator: ", ")
        throw Refusal("weights", found.isEmpty ? String(localized: "no \(c.argument) file \"\(word)\" for \(model)")
                                               : String(localized: "\"\(word)\" names several \(c.argument) files of \(model)"),
                      help: list.isEmpty ? "silicontrol import" : String(localized: "files: \(list)"))
    }

    /// `{"file": …, "format": …, "place": …}`; null without a file.
    static func fileJSON(_ f: WeightsFile?) -> Any {
        guard let f else { return NSNull() }
        return ["file": f.name, "format": f.format?.label ?? NSNull(), "place": f.place] as [String: Any]
    }

    /// The three components of a model, for `models`: the file read, and those there are.
    static func componentsJSON(_ choices: WeightChoices) -> [String: Any] {
        Dictionary(uniqueKeysWithValues: Component.allCases.map { c in
            (c.key, ["read": fileJSON(choices.file(c)), "files": choices.of(c).map { fileJSON($0) }] as [String: Any])
        })
    }
}
