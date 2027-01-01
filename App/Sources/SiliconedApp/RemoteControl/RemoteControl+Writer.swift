// `rewrite` and `describe`: the writer's two gestures, from the terminal, by the function the line's button calls (`WriterGesture`);
// `lab rewrite` and `lab describe`: the line's own (`AppState+Rewrite`).
//
// **Incognito**: the text goes out on the socket only — theirs in the line too. A client that hangs up cancels the gesture.

import AppKit
import SiliconedKit
import SilicontrolHelp

extension RemoteControl {
    /// `rewrite "<text>" [--for ID]` and `describe <image|i7> [--for ID]`.
    func writing(_ gesture: WriterOrder.Gesture, _ arguments: [String], cwd: String, _ c: Connection) throws {
        let order: WriterOrder
        switch WriterOrder.parse(gesture, arguments) {
        case .success(let parsed): order = parsed
        case .failure(let failure): throw Self.refusal(failure, help: gesture.rawValue)
        }
        let app = app
        if app.mirror != nil, let down = app.linkBlocker { throw Refusal("link", down) }
        if let refusal = WriterGesture.shared.refusal(app) { throw Self.refusal(refusal) }
        let library = local.library
        guard app.mirror == nil ? PromptWriter.family(in: library) != nil : app.hasWriter else { throw Self.refusal(.absent(on: app.mirror?.macName)) }
        let family = try writerTarget(order.target)
        var image: (data: Data, name: String, ordinal: Int?)?
        if gesture == .describe { image = try describedImage(order.subject, cwd: cwd) }
        let text = gesture == .rewrite ? order.subject.trimmingCharacters(in: .whitespacesAndNewlines) : nil
        // A Rewrite for a family that writes its edits out, images to edit in the line: the text is the edit's instruction. The line's
        // starting image is its own model's: a text written for another does not start from it.
        var ask = WriterGesture.Order(gesture: gesture, family: family, text: text, image: image?.data,
                                      editing: gesture == .rewrite ? app.editInputs : [],
                                      starting: gesture == .rewrite && family == app.card?.family ? app.writtenFrom : nil, library: library,
                                      length: family == app.card?.family ? app.effectiveVideoLength : nil)
        if let link = app.mirror {
            ask.link = link
            ask.picture = image.map { ReferenceImage(source: .bytes($0.data), vignette: NSImage(), name: $0.name, width: 0, height: 0, ordinal: $0.ordinal) }
        }

        emit(c, ["type": "started", "gesture": gesture.rawValue, "for": family.rawValue])
        let task = WriterGesture.shared.begin(ask) { [self] in emitWriting($0, c) }
        Task { @MainActor [self] in
            do {
                let written = try await task.value
                var o: [String: Any] = ["ok": true, "gesture": gesture.rawValue, "for": family.rawValue, "text": written.text, "tokens": written.tokens]
                if let image { o["image"] = image.name }
                finish(c, o)
            } catch {
                finish(c, Self.failure(WriterRefusal(error)))
            }
        }
        // A client that hangs up before the end takes the gesture with it: the stream's end cancels the worker's call.
        c.whenGone { task.cancel() }
    }

    /// **`lab rewrite`, `lab describe`**: « Rewrite » or « Describe » clicked in the line (`click`), the lines those of `rewrite`, the answer once
    /// the prompt is replaced.
    func writeLine(_ gesture: WriterOrder.Gesture, _ c: Connection,
                   click: (AppState, @escaping @MainActor (PromptWriter.Event) -> Void) throws(WriterRefusal) -> Task<WriterGesture.Written, Error>) throws {
        let app = app
        if let refusal = gesture == .rewrite ? app.rewriteRefusal : app.describeRefusal { throw Self.refusal(refusal) }
        emit(c, ["type": "started", "gesture": gesture.rawValue, "for": app.card?.family.rawValue ?? app.identifier])
        let task: Task<WriterGesture.Written, Error>
        do { task = try click(app) { [self] in emitWriting($0, c) } } catch { throw Self.refusal(error) }
        let writing = app.rewriting?.task
        Task { @MainActor [self] in
            do {
                let written = try await task.value
                finish(c, ["ok": true, "tokens": written.tokens, "lab": labJSON()])
            } catch {
                finish(c, Self.failure(WriterRefusal(error)))
            }
        }
        c.whenGone { writing?.cancel() }
    }

    /// **`instructions …`**: Settings › Writer (`WriterGesture.edits`, `wishes`). This Mac's, as its writer is: allowed in another Mac's window.
    func instructions(_ arguments: [String], cwd: String) throws -> [String: Any] {
        let order: InstructionOrder
        switch InstructionOrder.parse(arguments) {
        case .success(let parsed): order = parsed
        case .failure(let failure): throw Self.refusal(failure, help: "instructions")
        }
        let writer = WriterGesture.shared
        func new(_ change: InstructionOrder.Change) throws -> String? {
            switch change {
            case .restore: return nil
            case .set(let text): return text
            case .file(let path):
                let full = absolute(path, cwd)
                guard let text = try? String(contentsOfFile: full, encoding: .utf8) else {
                    throw Refusal("unreadable", String(localized: "cannot read \(full) as UTF-8 text"))
                }
                guard !text.allSatisfy(\.isWhitespace) else { throw Self.refusal(.emptyText, help: "instructions") }
                return text
            }
        }
        if order.subject == .assistant {
            if let change = order.change {
                let text = try new(change)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                guard text.count <= Assistant.mostWishes else {
                    throw Refusal("usage", String(localized: "\(text.count) characters: at most \(Assistant.mostWishes)"), help: "silicontrol help instructions")
                }
                writer.wishes = text
            }
            return ["ok": true, "kind": "assistant", "text": writer.wishes, "instruction": local.assistantTold]
        }
        func row(_ pass: Assistant.Pass) -> [String: Any] { ["for": "assistant", "kind": pass.rawValue, "edited": writer.assistant.isEdited(pass)] }
        if case .pass(let pass)? = order.subject {
            if let change = order.change {
                writer.assistant.set(try new(change), for: pass)
            }
            return row(pass).merging(["ok": true, "text": writer.assistant.text(pass)]) { a, _ in a }
        }
        let family = try order.target.map { word in
            guard let f = Family(rawValue: word) ?? local.cards.first(where: { $0.id == word })?.family else {
                throw Refusal("model", String(localized: "unknown model: \"\(word)\""), help: String(localized: "models: \(Family.allCases.map(\.rawValue).joined(separator: ", "))"))
            }
            return f
        }
        func row(_ f: Family, _ k: PromptWriterInstructions.Kind) -> [String: Any] {
            ["for": f.rawValue, "kind": k.rawValue, "edited": writer.edits.isEdited(f, k)]
        }
        guard case .one(let kind)? = order.subject else {
            return ["ok": true, "instructions": (family.map { [$0] } ?? Family.allCases).flatMap { f in PromptWriterInstructions.Kind.of(f).map { row(f, $0) } } + (family == nil ? Assistant.Pass.allCases.map(row) : [])]
        }
        let target = try family ?? writerTarget(nil)
        guard let sent = writer.edits.sent(target, kind) else {
            throw Refusal("model", String(localized: "\(target.name) has no instruction for an edit: its edits go as typed."), help: "silicontrol instructions")
        }
        guard let change = order.change else { return row(target, kind).merging(["ok": true, "text": sent]) { a, _ in a } }
        writer.edits.set(try new(change), for: target, kind)
        return row(target, kind).merging(["ok": true, "text": writer.edits.sent(target, kind) ?? ""]) { a, _ in a }
    }

    /// **`lora note NAME PHRASE`**: the line under a LoRA in the Models sheet; an empty phrase erases it. This Mac's, as its writer is.
    func loraNote(_ arguments: [String]) throws -> [String: Any] {
        guard arguments.count == 3, arguments[0] == "note" else {
            throw Refusal("usage", "lora note <name> <phrase>", help: "silicontrol help lora")
        }
        let word = arguments[1], text = arguments[2].trimmingCharacters(in: .whitespacesAndNewlines)
        guard text.count <= Assistant.mostNote else {
            throw Refusal("usage", String(localized: "\(text.count) characters: at most \(Assistant.mostNote)"), help: "silicontrol help lora")
        }
        guard let card = local.library.loras().first(where: { Self.shortName($0.path) == word || $0.path == word || $0.name == word }) else {
            throw Refusal("lora", String(localized: "LoRA not found: \(word)."), help: "silicontrol models")
        }
        WriterGesture.shared.setNote(Assistant.note(text), of: card.rawName)
        return ["ok": true, "lora": Self.shortName(card.path), "name": card.name, "note": Assistant.note(text)]
    }

    func emitWriting(_ event: PromptWriter.Event, _ c: Connection) {
        switch event {
        case .waiting: emit(c, ["type": "waiting_for_machine"])
        case .loading(let fraction): emit(c, ["type": "loading", "fraction": Response.number(fraction, 3)])
        case .text(let text): emit(c, ["type": "text", "text": text])
        case .finished, .cancelled: break
        }
    }

    /// Refused before it began.
    static func refusal(_ r: WriterRefusal) -> Refusal { Refusal(r.code, r.problem.title, help: r.help) }
    /// Refused or failed since.
    static func failure(_ r: WriterRefusal) -> [String: Any] {
        Response.failure(r.code, r.problem.title, help: r.help ?? r.problem.suggestion, detail: r.problem.detail)
    }

    /// The family a gesture writes for: `--for`, among the installed models' — else the window's model's, else the first.
    private func writerTarget(_ word: String?) throws -> Family {
        let app = app, cards = app.cards
        var installed: [Family] = []
        for card in cards where app.readySet.contains(card.id) && !installed.contains(card.family) { installed.append(card.family) }
        let rack = cards.first { $0.id == app.identifier }?.family
        guard let family = WriterOrder.family(word, rack: rack, installed: installed, modelFamily: { id in cards.first { $0.id == id }?.family }) else {
            guard word != nil else {
                throw Refusal("model_absent", String(localized: "No image model is installed to write for."), help: "silicontrol models")
            }
            let names = installed.map(\.rawValue).joined(separator: ", ")
            throw Refusal("model", String(localized: "unknown model: \"\(word ?? "")\""), help: String(localized: "models: \(names)"))
        }
        return family
    }

    /// The image to describe: its bytes as they are — a history image (`i7`), else a file macOS reads.
    private func describedImage(_ word: String, cwd: String) throws -> (data: Data, name: String, ordinal: Int?) {
        if let entry = image(word) { return (entry.png, entry.name, entry.isHereAlone ? nil : entry.ordinal) }
        let path = absolute(word, cwd)
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)), SubjectPictures.upright(data) != nil else {
            if word.first == "i", Int(word.dropFirst()) != nil {
                throw Refusal("unknown_image", String(localized: "no image \"\(word)\" in the history"), help: "silicontrol history")
            }
            throw Refusal("ref", String(localized: "image unreadable or missing: \(path)"))
        }
        return (data, path, nil)
    }

    /// `help`: the command whose page the refusal points to (`rewrite`, `describe`).
    static func refusal(_ failure: WriterOrder.Failure, help command: String) -> Refusal {
        let help = "silicontrol help \(command)"
        switch failure {
        case .usage(let line): return Refusal("usage", line, help: help)
        // `rewrite` takes a text, which may begin with `--`.
        case .unknownFlag(let flag): return command == "rewrite" ? unknownFlag(flag, text: true)
                                                                 : Refusal("usage", String(localized: "unknown flag: \(flag)"), help: help)
        case .flagWithoutValue(let flag): return Refusal("usage", String(localized: "\(flag) expects a value"), help: help)
        case .emptyText: return Refusal("usage", String(localized: "empty text"), help: help)
        }
    }
}
