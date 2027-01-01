// What `silicontrol rewrite` and `describe` ask of the app that is a decision, not a gesture — kept here, pure, so that the
// tests read it: their arguments, and the model the writer writes for.

import Measurement

/// **`rewrite "<text>" [--for ID]` and `describe <image> [--for ID]`**, read. The subject is the text (one argument, in quotes,
/// like `add`'s prompt) or the image (a history name `i7`, or a path); what it names is the app's to resolve.
package struct WriterOrder: Equatable, Sendable {
    package typealias Gesture = PromptWriterInstructions.Gesture

    package enum Failure: Error, Equatable, Sendable {
        /// Not the syntax; the associated value is the usage line.
        case usage(String)
        case unknownFlag(String)
        case flagWithoutValue(String)
        case emptyText

        init(_ failure: Flags.Failure) {
            switch failure {
            case .unknownFlag(let flag): self = .unknownFlag(flag)
            case .flagWithoutValue(let flag): self = .flagWithoutValue(flag)
            }
        }
    }

    package var gesture: Gesture
    package var subject: String
    /// `--for`: a model id or a family, as typed.
    package var target: String?

    package static func usage(_ gesture: Gesture) -> String {
        switch gesture {
        case .rewrite: "rewrite \"<text>\" [--for ID]"
        case .describe: "describe <image|i7> [--for ID]"
        }
    }

    /// A text that begins with `--` (`--ar 16:9 a cat`) is written after a lone `--` (`Flags`).
    package static func parse(_ gesture: Gesture, _ arguments: [String]) -> Result<WriterOrder, Failure> {
        let flags: Flags
        switch Flags.scan(arguments, valued: ["--for"]) {
        case .success(let f): flags = f
        case .failure(let failure): return .failure(Failure(failure))
        }
        guard (flags.values["--for"]?.count ?? 0) <= 1, flags.allWords.count == 1, let subject = flags.allWords.first else {
            return .failure(.usage(usage(gesture)))
        }
        if gesture == .rewrite, subject.allSatisfy(\.isWhitespace) { return .failure(.emptyText) }
        return .success(WriterOrder(gesture: gesture, subject: subject, target: flags.value("--for")))
    }

    /// **The family the writer writes for**: the one `--for` names (a model's id or a family's), among the families
    /// installed — `nil` when it names none of them; without it, the window's model's if installed, else the first installed.
    package static func family(_ word: String?, rack: Family?, installed: [Family], modelFamily: (String) -> Family?) -> Family? {
        guard let word else { return rack.flatMap { installed.contains($0) ? $0 : nil } ?? installed.first }
        let family = Family(rawValue: word) ?? modelFamily(word)
        return family.flatMap { installed.contains($0) ? $0 : nil }
    }
}

/// **`instructions …`**, read: Settings › Writer from the terminal. Without a kind, the list (of one family with `--for`); with one, that
/// instruction, shown or changed. `assistant`: the preferences the assistant is told, or one of its own instructions. `--for` names any family, installed or not: the
/// instructions are the app's, not the library's.
package struct InstructionOrder: Equatable, Sendable {
    package enum Subject: Equatable, Sendable {
        case one(PromptWriterInstructions.Kind), assistant, pass(Assistant.Pass)
        var isAssistant: Bool { if case .one = self { false } else { true } }
    }
    package enum Change: Equatable, Sendable {
        case set(String)
        /// A path as typed.
        case file(String)
        case restore
    }

    package var subject: Subject?
    package var target: String?
    package var change: Change?

    package static let usage = "instructions [rewrite|describe|edit|assistant [request|screen|plan|prompt]] [--for ID] [--set \"<text>\" | --file PATH | --restore]"

    package static func parse(_ arguments: [String]) -> Result<InstructionOrder, WriterOrder.Failure> {
        let flags: Flags
        switch Flags.scan(arguments, valued: ["--for", "--set", "--file"], switches: ["--restore"]) {
        case .success(let f): flags = f
        case .failure(let failure): return .failure(WriterOrder.Failure(failure))
        }
        let changes = (flags.values["--set"] ?? []).map(Change.set) + (flags.values["--file"] ?? []).map(Change.file)
            + flags.switches.map { _ in Change.restore }
        let words = flags.allWords
        guard (flags.values["--for"]?.count ?? 0) <= 1, changes.count <= 1, words.count <= (words.first == "assistant" ? 2 : 1) else { return .failure(.usage(usage)) }
        var order = InstructionOrder(target: flags.value("--for"), change: changes.first)
        if let word = words.first {
            guard let subject = word == "assistant" ? (words.count == 1 ? .assistant : Assistant.Pass(rawValue: words[1]).map(Subject.pass)) : PromptWriterInstructions.Kind(rawValue: word).map(Subject.one) else { return .failure(.usage(usage)) }
            order.subject = subject
        }
        // A change names what it changes; the assistant writes for no model.
        if order.change != nil && order.subject == nil || order.target != nil && order.subject?.isAssistant == true { return .failure(.usage(usage)) }
        if case .set(let text)? = order.change, text.allSatisfy(\.isWhitespace) { return .failure(.emptyText) }
        return .success(order)
    }
}
