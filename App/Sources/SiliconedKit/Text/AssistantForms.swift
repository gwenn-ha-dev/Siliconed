import Foundation

// **The form of each of the assistant's answers** (`AnswerForm`), beside the system prompt that asks for it: its fields in their order, and the
// values that are a closed list — a model, its LoRAs, a shape, a skill.
//
//   - **A model and its LoRAs are written together**: a LoRA is then always one of the model's.
//   - **What the app refuses by its reason can still be written**: an image or a picture that is not there, a video no model makes. Kept from
//     it, the writer would have taken another in its place, without a word.
extension Assistant {
    private static func steps(_ word: String) -> AnswerForm { .then([.word("\"\(word)"), .whole, .word("\"")]) }

    /// The form of `sorted(_:)`'s answer.
    package static func sortingForm(_ models: [Model]) -> AnswerForm {
        let image = steps("i"), images: AnswerForm = .then([.word("["), image, .many(.then([.word(", "), image])), .word("]")])
        let target: AnswerForm = .one([.names(["shown", "all", "starred", "unstarred", "result", "named"] + models.map { "made by \($0.id)" }), image, steps("last "), images, .null])
        let loras = models.flatMap(\.loras).reduce(into: [String]()) { if !$0.contains($1) { $0.append($1) } }
        let settings: [(String, AnswerForm)] = [("steps", .whole), ("guidance", .number), ("seed", .one([.whole, .names(["same", "random"])]))]
            + (loras.isEmpty ? [] : [("lora", .names(loras)), ("strength", .number)])
        let count = ("count", AnswerForm.maybe(.whole)), made: [(String, AnswerForm)] = [("makes", .names(["image", "video"])), ("of", .text), ("later", .bool)]
        func fields(_ skill: Skill) -> [(String, AnswerForm)] {
            switch skill {
            case .make, .change: made + settings
            case .crop: [("ratio", .then([.word("\""), .whole, .word(":"), .whole, .word("\"")]))]
            case .enlarge: [("detailed", .bool), ("factor", .maybe(.whole))]
            case .vary: [("how", .names(["subtle", "strong"])), count]
            case .again: [("same", .bool), count]
            case .star: [("off", .bool)]
            case .save: [("to", .maybe(.names(["desktop", "downloads", "pictures"]))), ("format", .maybe(.text))]
            case .remove, .undo, .stop: []
            }
        }
        let calls = Skill.allCases.map { skill in
            AnswerForm.object(first: [("skill", .names([skill.rawValue])), ("on", skill == .stop ? .names(["running", "queue"]) : target)], any: fields(skill))
        }
        return .object([("language", .text), ("kind", .names(["question", "order", "other"])), ("do", .list(.one(calls))), ("say", .text)])
    }

    /// The form of `plan(_:models:attached:request:)`'s answer. A launch is said where there is something to make, and only there.
    package static func planForm(_ models: [Model]) -> AnswerForm {
        func made(_ kind: String, _ model: AnswerForm, _ loras: [String]) -> AnswerForm {
            .then([.word("{\"makes\": \"\(kind)\", \"model\": "), model, .word(", \"loras\": "), loras.isEmpty ? .word("[]") : .list(.names(loras))])
        }
        let absent = [("video", true), ("image", false)].filter { kind in !models.contains { $0.video == kind.1 } }.map { made($0.0, .null, []) }
        let choices = models.map { made($0.video ? "video" : "image", .names([$0.id]), $0.loras) } + absent
        let rest = AnswerForm.object([("shape", .names(Shape.allCases.map(\.rawValue))), ("count", .whole), ("from", .one([.null, .names(["attached"]), steps("step ")])),
                                      ("purpose", .maybe(.text)), ("english", .text)])
        guard case .then(let fields) = rest else { return rest }
        // The object's own bracket is the choice's.
        let step: AnswerForm = .then([.one(choices), .word(", \"shape\": ")] + fields.dropFirst(2))
        func answer(_ launch: [(String, AnswerForm)], _ steps: AnswerForm) -> AnswerForm {
            .object([("language", .text)] + launch + [("say", .text), ("minor", .bool), ("sexual", .bool), ("steps", steps)])
        }
        return .one([answer([("verb", .text), ("launch", .names(["now", "later"]))], .then([.word("["), step, .many(.then([.word(", "), step])), .word("]")])),
                     answer([], .word("[]"))])
    }

    /// The form of `change(_:on:models:request:)`'s answer: about something new, nothing more is asked.
    package static func changeForm(on shown: Shown, for models: [Model], request: String) -> AnswerForm {
        let named = named(models, on: shown, request: request)
        let lora: [(String, AnswerForm)] = named.isEmpty ? [] : [("lora", .maybe(.names(named + ["none"])))]
        return .one([.object([("begins", .text), ("about", .names([Change.About.new.rawValue]))]),
                     .object([("begins", .text), ("about", .names([Change.About.same, .retouch, .video].map(\.rawValue))), ("minor", .bool), ("sexual", .bool), ("english", .maybe(.text)),
                              ("shape", .maybe(.names(Shape.allCases.map(\.rawValue)))), ("count", .maybe(.whole)), ("another", .bool), ("model", .maybe(.names(models.map(\.id))))]
                             + lora + [("launch", .names(["now", "later"])), ("say", .text)])])
    }

}
