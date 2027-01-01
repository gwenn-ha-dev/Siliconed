// **What changes from one recipe to another**: the words of the comparison (`ComparisonBar`), of the tags of its two sides
// (`Curtain.tags`) and of `silicontrol compare`.

import Foundation
import SiliconedKit

/// One thing two images were not made alike with, in the user's words.
struct RecipeChange: Equatable {
    enum What: String { case size, model, prompt, steps, guidance, solver, loras, weights, start, images, variation, seed }
    let what: What
    /// The prompt: only the words that change (`PromptChange`), empty on the side that has none.
    let from: String, to: String

    /// **Everything that differs**, the prompt first and the seed last. Empty: the same recipe at the same seed.
    static func between(_ a: Entry, _ b: Entry, loraName: (String) -> String) -> [RecipeChange] {
        var found: [RecipeChange] = []
        func differ<T: Equatable>(_ what: What, _ key: (Entry) -> T, _ words: (T) -> String) {
            let (x, y) = (key(a), key(b))
            if x != y { found.append(RecipeChange(what: what, from: words(x), to: words(y))) }
        }
        if let c = PromptChange(a.settings.prompt, b.settings.prompt) { found.append(RecipeChange(what: .prompt, from: c.from, to: c.to)) }
        differ(.model, \.settings.modelName) { $0 }
        differ(.size, { [$0.width, $0.height] }) { Figures.size($0[0], $0[1]) }
        // Compared as said: a slot's identity is not the LoRA's.
        differ(.loras, { e in
            let used = e.settings.loras.filter { !$0.path.isEmpty && $0.on }
            return used.isEmpty ? String(localized: "No LoRA")
                : used.map { loraName($0.path) + " " + Figures.strength($0.strength) }.joined(separator: ", ")
        }) { $0 }
        differ(.steps, \.settings.steps) { String(localized: "\($0) steps") }
        // Another model has another guidance, solver and files: its name says it.
        if a.settings.identifier == b.settings.identifier {
            differ(.guidance, \.settings.guidance) { g in String(localized: "guidance \((g ?? 1).formatted())") }
            differ(.solver, \.settings.solver) { $0.label }
            differ(.weights, { $0.settings.weights[.dit] ?? "" }) { $0.isEmpty ? String(localized: "weights") : GridWords.file($0) }
        }
        differ(.start, \.settings.strength) { s in s.map { String(localized: "start \(StartWords.percent($0))") } ?? String(localized: "No starting image") }
        differ(.images, \.settings.references, references)
        differ(.variation, \.settings.variations) { v in
            v.last.map { String(localized: "Variation \(String($0.seed))") } ?? String(localized: "No variation")
        }
        differ(.seed, \.seed) { String(localized: "Seed \(String($0))") }
        return found
    }

    /// Beyond this many characters the words themselves are not read at a glance: « the prompt ».
    private static let longest = 60

    /// The change in a few words, inside a sentence. A seed's number says nothing: that it changes does.
    var words: String {
        switch what {
        case .seed: String(localized: "the seed")
        case .prompt where max(from.count, to.count) > Self.longest: String(localized: "the prompt")
        case .prompt where from.isEmpty: String(localized: "“\(to)” is added")
        case .prompt where to.isEmpty: String(localized: "“\(from)” is taken out")
        case .prompt: String(localized: "“\(from)” becomes “\(to)”")
        // A size is not cut at the end of a line.
        case .size: String(localized: "\(Self.whole(from)) becomes \(Self.whole(to))")
        default: String(localized: "\(from) becomes \(to)")
        }
    }

    /// The whole sentence.
    static func sentence(_ changes: [RecipeChange]) -> String {
        guard !changes.isEmpty else { return String(localized: "Nothing changes: the same recipe, at the same seed.") }
        return String(localized: "What changes: \(changes.map(\.words).formatted(.list(type: .and)))")
    }

    private static func whole(_ size: String) -> String { size.replacingOccurrences(of: " ", with: "\u{A0}") }

    private static func references(_ n: Int) -> String {
        switch n {
        case 0: String(localized: "No reference")
        case 1: String(localized: "1 reference")
        default: String(localized: "\(String(n)) references")
        }
    }
}
