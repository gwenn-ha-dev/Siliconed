// `ask "<what you want>" [--image IMAGE]`: the assistant from the terminal (`AppState+Assistant`), each step said as the command that renders it.
//
// - **Nothing renders**: the terminal launches; "start" says whether the request asked for it. The steps after the first need the image before them.

import Foundation
import SiliconedKit

extension RemoteControl {
    func ask(_ arguments: [String], cwd: String, _ c: Connection) throws {
        let flags = try Self.flags(arguments, valued: ["--image"], text: true)
        let usage = "ask \"<what you want>\" [--image IMAGE]"
        guard flags.allWords.count == 1, let wanted = flags.allWords.first?.trimmingCharacters(in: .whitespacesAndNewlines), !wanted.isEmpty,
              (flags.values["--image"]?.count ?? 0) <= 1 else { throw Refusal("usage", usage, help: "silicontrol help ask") }
        if let refusal = WriterGesture.shared.refusal(app) { throw Self.refusal(refusal) }
        guard PromptWriter.family(in: app.library) != nil else { throw Self.refusal(.absent) }
        guard !app.visibleReady.isEmpty else {
            throw Refusal("model_absent", String(localized: "No image model is installed to write for."), help: "silicontrol models")
        }
        let picture = try flags.value("--image").map { try pictured($0, cwd: cwd) }

        emit(c, ["type": "started", "gesture": "ask"])
        let work = Task { @MainActor [self] in
            do {
                var steps: [[String: Any]] = []
                let prepared = try await app.prepare(wanted, picture: picture) { [self] news in
                    switch news {
                    case .wrote(let event): emitWriting(event, c)
                    case .planned: break
                    case .prompted(let step):
                        let said = json(step.plan, card: step.card, prompt: step.prompt, picture: picture?.word)
                        steps.append(said)
                        emit(c, ["type": "step", "step": steps.count].merging(said) { a, _ in a })
                    }
                }
                if let refusal = app.outdated(prepared) { throw refusal }
                app.mount(prepared)
                finish(c, ["ok": true, "say": prepared.say, "start": prepared.starts, "steps": steps, "lab": labJSON()])
            } catch {
                finish(c, Self.failure(WriterRefusal(error)))
            }
        }
        c.whenGone { work.cancel() }
    }

    private func json(_ step: Assistant.Step, card: ModelCard, prompt: String, picture: String?) -> [String: Any] {
        var command = ["add", "--model", step.model]
        for lora in step.loras { command += ["--lora", lora] }
        if step.count > 1 { command += ["--batch", String(step.count)] }
        let source: (word: String, use: Assistant.Source.Use)? = switch step.source {
        case .none: nil
        case .attached(let use): picture.map { ($0, use) }
        case .step(let n, let use): ("step \(n + 1)", use)
        }
        if let source { command += [source.use == .edit ? "--ref" : "--image", source.word] }
        command += ["--", prompt]
        // A picture gives its proportions.
        let format = source == nil ? step.shape.format(in: card.formats) : nil
        if let format { command.append("\(format.width)x\(format.height)") }
        var o: [String: Any] = ["model": step.model, "loras": step.loras, "count": step.count, "english": step.english, "prompt": prompt, "command": command]
        if let format { (o["width"], o["height"]) = (format.width, format.height) }
        if let source { (o["from"], o["use"]) = (source.word, source.use.rawValue) }
        return o
    }

    private func pictured(_ word: String, cwd: String) throws -> AssistantPicture {
        if let entry = image(word) {
            guard let r = app.fromHistory(entry) else { throw Refusal("ref", String(localized: "image unreadable or missing: \(word)")) }
            return AssistantPicture(word: word, image: r, bytes: entry.png)
        }
        let path = absolute(word, cwd)
        guard let r = ReferenceImage.file(URL(fileURLWithPath: path)) else {
            if word.first == "i", Int(word.dropFirst()) != nil {
                throw Refusal("unknown_image", String(localized: "no image \"\(word)\" in the history"), help: "silicontrol history")
            }
            throw Refusal("ref", String(localized: "image unreadable or missing: \(path)"))
        }
        return AssistantPicture(word: path, image: r, bytes: nil)
    }
}
