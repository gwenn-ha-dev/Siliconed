import Foundation
import SiliCore
import SiliconedKit

// `silicheck write REQUESTS.jsonl OUT.jsonl [--presence P] [--tokens N]` — the installed writer on requests of one's own: what a
// system prompt is worked out with, before the app carries it. Nothing is judged. One request a line, {"id", "user"} and
// "system", or "for", a family: the app's own « Rewrite » instruction for it; or "models", {id: its LoRAs' names}, "notes", {a LoRA: what it does}, "attached" and "wishes": a
// plan of the assistant's (`Assistant`) — or, with "shown" {"model", "shape", "prompt"}, what it makes of a request about that image (`Assistant.Change`), and
// with "gallery", the numbers of its images, the last on the screen, the app's skills it is sorted into (`Assistant.Sorted`), and
// with "amend" that image's prompt changed as "user" says —, those models said installed, its answer with each step's words as the app takes them ("english"), or "refused" when the app would not take it.
// One answer a line, {"id", "text", "tokens", "prompt_tokens", "seconds"}. An id already in OUT is not written again;
// `--reread` writes nothing: each answer of OUT read again as the app reads it today.

enum WriterRuns {
    struct Request: Decodable {
        let id: String, user: String
        let system: String?, target: String?
        let models: [String: [String]]?, notes: [String: String]?, attached: Int?, wishes: String?
        let shown: Shown?, amend: Bool?, gallery: [Int]?
        struct Shown: Decodable { let model: String, shape: Assistant.Shape, prompt: String, loras: [String]? }
        enum CodingKeys: String, CodingKey { case id, user, system, models, notes, attached, wishes, shown, amend, gallery, target = "for" }

        /// The assistant's models, in the catalog's order.
        var told: [Assistant.Model]? {
            models.map { given in ModelCard.allCards.compactMap { card in given[card.id].map { Assistant.Model(card, loras: $0, notes: notes ?? [:]) } } }
        }
        var asked: String { amend == true ? Assistant.amend(shown?.prompt ?? "", user) : shown != nil || gallery != nil ? Assistant.asked(on: gallery != nil ? Assistant.toSort(user) : user, of: user, interface: "fr") : models == nil ? user : Assistant.request(user, attached: attached ?? 0) }
        var onScreen: Assistant.Shown? {
            shown.map { s in .init(model: s.model, name: ModelCard.allCards.first { $0.id == s.model }?.name ?? s.model, shape: s.shape, loras: s.loras ?? [], prompt: s.prompt) }
        }
        func plan(of text: String) -> Assistant.Plan? {
            return told.flatMap { try? Assistant.plan(text, models: $0, attached: attached ?? 0, request: user) }
        }
        func calls(of text: String) -> String? {
            guard gallery != nil, let sorted = try? Assistant.sorted(text, request: user) else { return nil }
            return (try? JSONSerialization.data(withJSONObject: sorted.calls.map(\.told), options: .sortedKeys)).map { String(decoding: $0, as: UTF8.self) }
        }
        func refusal(of text: String) -> String? {
            guard let told else { return nil }
            if gallery != nil { do { _ = try Assistant.sorted(text, request: user); return nil } catch { return "\(error)" } }
            if let onScreen { do { _ = try Assistant.change(text, on: onScreen, models: told, request: user); return nil } catch { return "\(error)" } }
            do { _ = try Assistant.plan(text, models: told, attached: attached ?? 0, request: user); return nil } catch { return "\(error)" }
        }
        /// What the app holds the answer to.
        var form: AnswerForm? {
            guard amend != true, system == nil, let told else { return nil }
            if gallery != nil { return Assistant.sortingForm(told) }
            if let onScreen { return Assistant.changeForm(on: onScreen, for: told, request: user) }
            return Assistant.planForm(told)
        }
        func instruction() throws -> String {
            if amend == true { return Assistant.amending }
            if let system { return system }
            if let told, let gallery { return Assistant.sorting(.init(shown: gallery.last, images: gallery, models: told, recipe: true), request: user) }
            if let told, let onScreen { return Assistant.instruction(on: onScreen, for: told, request: user) }
            if let told { return Assistant.instruction(for: told, request: user, wishes: wishes ?? "") }
            guard let family = target.flatMap(Family.init(rawValue:)) else { throw UsageError("\(id): neither a system nor a known family") }
            return PromptWriterInstructions.instruction(for: family, .rewrite)
        }
    }
    struct Answer: Codable {
        let id: String, text: String, tokens: Int, seconds: Double
        let promptTokens: Int, refused: String?, english: [String]?
        /// The skills the app reads in it, as JSON.
        let calls: String?
        enum CodingKeys: String, CodingKey { case id, text, tokens, seconds, refused, english, calls, promptTokens = "prompt_tokens" }
    }

    static let usage = "silicheck write REQUESTS.jsonl OUT.jsonl [--presence P] [--tokens N] [--free] [--reread]"

    static func run(_ arguments: [String]) async -> Int32 {
        var words: [String] = [], limits = PromptWriter.Limits()
        var rest = arguments[...], free = false, reread = false
        while let word = rest.popFirst() {
            switch word {
            case "--presence":
                guard let value = rest.popFirst().flatMap(Float.init) else { print(usage); return 64 }
                limits.presence = value
            case "--tokens":
                guard let value = rest.popFirst().flatMap({ Int($0) }), value > 0 else { print(usage); return 64 }
                limits.newTokens = value
            // The answer held to no form.
            case "--free": free = true
            case "--reread": reread = true
            default: words.append(word)
            }
        }
        guard words.count == 2 else { print(usage); return 64 }
        if reread {
            do {
                let requests = Dictionary(uniqueKeysWithValues: try lines(words[0]).map { try JSONDecoder().decode(Request.self, from: $0) }.map { ($0.id, $0) })
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
                var read = Data()
                for a in try lines(words[1]).map({ try JSONDecoder().decode(Answer.self, from: $0) }) {
                    guard let request = requests[a.id] else { continue }
                    read += try encoder.encode(Answer(id: a.id, text: a.text, tokens: a.tokens, seconds: a.seconds, promptTokens: a.promptTokens,
                                                      refused: request.refusal(of: a.text), english: request.plan(of: a.text)?.steps.map(\.english),
                                                      calls: request.calls(of: a.text))) + Data("\n".utf8)
                }
                try read.write(to: URL(fileURLWithPath: words[1]))
                return 0
            } catch { print("write: \(error)"); return 1 }
        }
        guard let writer = PromptWriter(limits: limits) else { print("the writer is not installed"); return 2 }
        do {
            let requests = try lines(words[0]).map { try JSONDecoder().decode(Request.self, from: $0) }
            let out = URL(fileURLWithPath: words[1])
            if !FileManager.default.fileExists(atPath: out.path) { try Data().write(to: out) }
            let done = Set(try lines(words[1]).map { try JSONDecoder().decode(Answer.self, from: $0).id })
            let handle = try FileHandle(forWritingTo: out)
            defer { try? handle.close() }
            try handle.seekToEnd()
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
            // The layers' weights each stage kept at its close: fewer than all, the others are read again at every token.
            let heard = Stages.observe { event in
                if case let .closed(plan, seconds, kept) = event {
                    print(String(format: "  %@: %.1f s, %d of %d groups kept, P %.2f GiB", plan.declaration.name, seconds, kept, plan.declaration.groups.count, Double(plan.p) / 1_073_741_824))
                }
            }
            defer { heard.cancel() }
            for request in requests where !done.contains(request.id) {
                let instruction = try request.instruction()
                let asked: PromptWriter.Request = request.models == nil && request.amend != true ? .rewrite(text: request.asked, instruction: instruction)
                    : .plan(text: request.asked, instruction: instruction, form: free ? nil : request.form)
                let read = try writer.prompt(asked).ids.count, started = Date()
                for try await event in writer.write(asked) {
                    guard case let .finished(text, tokens) = event else { continue }
                    let answer = Answer(id: request.id, text: text, tokens: tokens, seconds: Date().timeIntervalSince(started), promptTokens: read,
                                        refused: request.refusal(of: text), english: request.plan(of: text)?.steps.map(\.english), calls: request.calls(of: text))
                    try handle.write(contentsOf: try encoder.encode(answer) + Data("\n".utf8))
                    print(String(format: "%@ · %d + %d tokens · %.1f s", request.id, read, tokens, answer.seconds))
                }
            }
            return 0
        } catch {
            print("write: \(error)")
            return 1
        }
    }

    private static func lines(_ path: String) throws -> [Data] {
        try String(contentsOfFile: path, encoding: .utf8).split(separator: "\n").map { Data($0.utf8) }
    }
}
