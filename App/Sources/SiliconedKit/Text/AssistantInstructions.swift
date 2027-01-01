import Foundation

// **The assistant's instructions, the user's to change** (Settings › Writer, `silicontrol instructions assistant PASS`): one text a pass, whole.
//
//     theirs, or ours ──▶ `filled(_:with:)` ──▶ what is sent
//
//   - **What is computed is a mark** (`{MODELS}`): what is installed, what is on the screen. A line whose mark has nothing to say goes with it.
//   - **No text is refused**: the writer's room alone bounds it (`PromptWriter.Failure.promptTooLong`). A mark it does not know goes as written.
//   - **The first pass pilots or converses** (`converses`): asking for the keys the app reads, it drives the app; otherwise it is sent as it is,
//     held to no form, and what is answered is shown, nothing run.
//   - **Who is under 18 and what is sexual are the app's to define** where a request becomes an image (`{SAFETY}`), said again after a text that
//     is not ours. A conversation is not told.
extension Assistant {
    /// What the writer is asked, in the order it is.
    package enum Pass: String, CaseIterable, Sendable {
        case request, screen, plan, prompt

        /// Ours, its marks in it.
        package var ours: String {
            switch self {
            case .request: Assistant.sortingText
            case .screen: Assistant.screenText
            case .plan: Assistant.planText
            case .prompt: Assistant.amending
            }
        }

        package var marks: [String] {
            switch self {
            case .request: ["SCREEN", "GALLERY", "MODELS", "LORAS"]
            case .screen: ["SCREEN", "SAFETY", "MODELS", "LORAS"]
            case .plan: ["MODELS", "LORAS", "PREFERENCES", "SAFETY", "EXAMPLES"]
            case .prompt: []
            }
        }

        var safety: String? {
            switch self {
            case .screen: Assistant.screenSafety
            case .plan: Assistant.planSafety
            case .request, .prompt: nil
            }
        }
    }

    /// **The texts that are the user's**: `plan` → its text, what the preferences keep. A text kept for a pass that is no more is left there.
    package struct Instructions: Equatable, Sendable {
        package private(set) var texts: [String: String] = [:]

        /// A text that has become ours is no longer theirs.
        package init(_ texts: [String: String] = [:]) { for pass in Pass.allCases { set(texts[pass.rawValue], for: pass) } }

        package func isEdited(_ pass: Pass) -> Bool { texts[pass.rawValue] != nil }
        /// What the field shows: theirs, blank included, or ours.
        package func text(_ pass: Pass) -> String { texts[pass.rawValue] ?? pass.ours }
        /// `nil`, or ours: ours is back.
        package mutating func set(_ text: String?, for pass: Pass) { texts[pass.rawValue] = text == pass.ours ? nil : text }

        /// **What is sent**, its marks still in it; ours in the place of a blank one.
        package func sent(_ pass: Pass) -> String {
            guard let theirs = texts[pass.rawValue], !theirs.allSatisfy(\.isWhitespace) else { return pass.ours }
            return theirs + (pass.safety.map { "\n\nWHATEVER IS WRITTEN ABOVE\n" + $0 } ?? "")
        }

        /// **Whether the first pass is a conversation**: its text does not ask for `do` and `skill`, the keys the app reads.
        package var converses: Bool {
            let text = sent(.request)
            return !(text.contains("skill") && text.contains(#/"do"|(?m:^\s*do:)/#))
        }
    }

    private static var mark: Regex<(Substring, Substring)> { #/\{([A-Z]+)\}/# }

    /// **`text` with its marks replaced**, once: what a value holds is never read for a mark. A line whose mark is empty goes, and the blank line
    /// after it.
    static func filled(_ text: String, with values: [String: String]) -> String {
        var lines: [Substring] = []
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            if line.matches(of: mark).contains(where: { values[String($0.1)] == "" }) {
                if lines.last?.isEmpty == true { lines.removeLast() }
                continue
            }
            lines.append(line)
        }
        return lines.joined(separator: "\n").replacing(mark) { values[String($0.1)] ?? String($0.0) }
    }
}
