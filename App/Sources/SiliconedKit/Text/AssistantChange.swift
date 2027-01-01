import Foundation

// **A request about the image on the screen**: « la même de nuit », « passe en portrait ». Asked ahead of the plan, in a few seconds, wherever
// the line holds a recipe:
//
//     request + the recipe ──▶ `instruction(on:for:request:)` ──▶ `change(_:on:…)`
//         new       the plan, as if nothing were on the screen
//         same      the recipe with that change alone; its prompt, if the scene changes ──▶ `amending` ──▶ `amended(_:)`
//         retouch, video     the plan, the image on the screen attached
//
//   - **A pass of its own**: the plan's system prompt and what it was worked out on stay as they are, and a change of shape writes no prompt.
//   - **`begins` comes before `about`**: without it « un chalet en été puis le même en hiver » was taken for the image on the screen (28/12).
//   - **The key is `english`**: named `change`, it came back in French once in twenty.
//   - **The prompt is written again after what changes is listed**: asked for alone, it kept a midday sun under the snow, and forgot the fog.
extension Assistant {
    /// What is on the screen: the line's recipe.
    package struct Shown: Sendable, Equatable {
        package var model: String, name: String, shape: Shape, loras: [String], prompt: String
        package init(model: String, name: String, shape: Shape, loras: [String], prompt: String) {
            (self.model, self.name, self.shape, self.loras, self.prompt) = (model, name, shape, loras, prompt)
        }
    }

    /// What a request asks of it. `nil`, or empty: as it is.
    package struct Change: Sendable, Equatable {
        package enum About: String, Sendable, Decodable { case new, same, retouch, video }
        package var about: About, english: String? = nil, shape: Shape? = nil, count: Int? = nil, another = false, model: String? = nil
        /// The LoRAs it takes in place of its own.
        package var loras: [String]? = nil
        package var start = true, say = ""
    }

    // MARK: What is asked

    package static func instruction(on shown: Shown, for models: [Model], request: String, by mine: Instructions = .init()) -> String {
        let named = named(models, on: shown, request: request)
        // No style it could take: neither the field nor its place in the examples.
        let text = named.isEmpty ? mine.sent(.screen).replacing("\"lora\": null, ", with: "") : mine.sent(.screen)
        return filled(text, with: [
            "SCREEN": "Made by \(shown.name) (\(shown.model)), \(shown.shape.rawValue)\(shown.loras.isEmpty ? "" : ", with the LoRA " + shown.loras.map(json).joined(separator: ", ")), from this prompt:\n\(shown.prompt.prefix(mostShown))",
            "MODELS": models.isEmpty ? "none" : models.map { "\($0.id) (\($0.name))" }.joined(separator: ", "),
            "LORAS": named.map(json).joined(separator: ", "), "SAFETY": screenSafety])
    }

    static let screenSafety = """
        minor: true when anyone in the image or in the request is under 18; otherwise false.
        sexual: true when what is wanted is nude, in underwear, erotic or sexual; otherwise false.
        """

    static var screenText: String {
        func answer(_ begins: String, _ about: Change.About, _ english: String? = nil, shape: Shape? = nil, count: Int? = nil, another: Bool = false,
                    later: Bool = false, _ say: String) -> String {
            "{\"begins\": \(json(begins)), \"about\": \"\(about.rawValue)\", \"minor\": false, \"sexual\": false, \"english\": \(english.map(json) ?? "null"), "
                + "\"shape\": \(shape.map { json($0.rawValue) } ?? "null"), \"count\": \(count.map(String.init) ?? "null"), \"another\": \(another), \"model\": null, \"lora\": null, "
                + "\"launch\": \"\(later ? "later" : "now")\", \"say\": \(json(say))}"
        }
        let examples: [(String, String)] = [
            ("un chat sur un toit", #"{"begins": "un chat", "about": "new"}"#),
            ("un port le matin, puis le même port le soir", #"{"begins": "un port", "about": "new"}"#),
            ("anime-la, le vent se lève", answer("la", .video, "the wind rises", "Je l'anime, le vent se lève.")),
            ("la même sous la pluie", answer("la même", .same, "it is raining", "La même image, sous la pluie.")),
            ("make it wide, like a movie", answer("it", .same, shape: .wide, "The same image, wide.")),
            ("prépare trois autres versions", answer("trois autres versions", .same, count: 3, another: true, later: true, "Trois autres versions sont prêtes.")),
            ("enlève le chapeau", answer("le chapeau", .retouch, "remove the hat", "Je retire le chapeau.")),
        ]
        return """
            You are the assistant of Siliconed, an app that makes images. One image is on the screen, and the user may be speaking of it. Read the request and answer with one JSON object and nothing else.

            THE IMAGE ON THE SCREEN
            {SCREEN}

            THE FIELDS
            begins: the first thing the request names, in its own words.
            about: what the request is about, by what it begins with.
              "new": a scene of its own, with a subject of its own ("a lighthouse", "un chat"), even when the same is then made again or animated; or a question. Then stop there.
              "same": the image on the screen made again with something different: its light, its season, its place, its style, its shape, its model, or simply another one like it.
              "retouch": one thing taken off, added or replaced in that very picture, all the rest of it kept.
              "video": that picture set in motion, animated ("anime-la", "make it move"), or a video made of it.
            {SAFETY}
            english: what is different in the scene, translated into English, in a few words, nothing more than what the user said, the shape and the model left out; null when the scene stays as it is.
            shape: "square", "portrait", "landscape", "tall" (phone screen) or "wide" (cinema) when the user asks for another shape; otherwise null.
            count: how many the user asks for; otherwise null.
            another: true when the user wants a different image from the same prompt (another one, again, other versions); otherwise false.
            model: an id of this list when the user names that model; otherwise null. {MODELS}
            lora: one of these styles when the user asks for it, as it is written here; "none" when they want none; otherwise null. {LORAS}
            launch: "later" when the user only wants it prepared, or will launch it themselves; otherwise "now".
            say: one short sentence in the language of the request: what changes.

            EXAMPLES
            \(examples.map { "User: \(Self.request($0.0, attached: 0))\n\($0.1)" }.joined(separator: "\n"))
            """
    }

    /// The most characters of the prompt shown: enough to know what is on the screen.
    static let mostShown = 1500

    /// **The LoRAs a request may be naming**: those whose name holds one of its words, then those whose phrase does, and those of the image.
    static func named(_ models: [Model], on shown: Shown, request: String) -> [String] {
        let words = request.lowercased().split { !$0.isLetter && !$0.isNumber }.filter { $0.count > 3 }
        func holds(_ text: String) -> Bool { words.contains { text.lowercased().contains($0) } }
        let byName = models.flatMap(\.loras).filter(holds)
        let byNote = models.flatMap { m in m.loras.filter { !byName.contains($0) && holds(note(m.notes[$0])) } }
        let asked = byName + byNote
        return shown.loras + asked.filter { !shown.loras.contains($0) }.prefix(10)
    }

    /// Whether `text`, the answer as it comes, already says the request is about something else: the rest of it is not waited for.
    package static func isNew(_ text: String) -> Bool { text.range(of: "\"about\"\\s*:\\s*\"new\"", options: .regularExpression) != nil }

    private struct Written: Decodable {
        let about: String
        let minor: Bool?, sexual: Bool?, english: String?, shape: String?, count: Int?, another: Bool?, model: String?, lora: String?, launch: String?, say: String?
    }

    /// **The answer, read and checked**, as `plan(_:models:attached:request:)`'s is.
    package static func change(_ text: String, on shown: Shown, models: [Model], request: String) throws(Failure) -> Change {
        if isNew(text) { return Change(about: .new) }
        guard let object = closed(text), let w = try? JSONDecoder().decode(Written.self, from: Data(object.utf8)) else { throw .unreadable }
        // The name of the next field in its place: « une autre » is the same image made again.
        guard let about = Change.About(rawValue: w.about) ?? (w.another == true ? .same : nil) else { throw .unreadable }
        // Both must be said where something is made.
        guard let minor = w.minor, let sexual = w.sexual else { throw .unreadable }
        if sexual, minor || saysMinor([request, shown.prompt, w.english ?? ""].joined(separator: "\n")) || saysChild(shown.prompt) { throw .minor }
        func said(_ s: String?) -> String? { s.flatMap { ["", "null", "none"].contains($0.lowercased()) ? nil : $0 } }
        var c = Change(about: about, count: w.count.map { min(max($0, 1), mostImages) }, another: w.another ?? false, start: w.launch != "later", say: w.say ?? "")
        c.shape = said(w.shape).flatMap(Shape.init)
        c.english = said(w.english).flatMap { c.shape == nil ? $0 : unshaped($0) }
        if let id = said(w.model) {
            guard models.contains(where: { $0.id == id }) else { throw .unknownModel(id) }
            if id != shown.model { c.model = id }
        }
        if let lora = said(w.lora) {
            // Its own model wins over the image's.
            let holders = models.filter { $0.loras.contains(lora) }
            guard let model = holders.first(where: { $0.id == c.model ?? shown.model }) ?? holders.first else { throw .unknownLoRA(lora, model: c.model ?? shown.model) }
            c.loras = [lora]
            c.model = model.id == shown.model ? nil : model.id
        } else if w.lora?.lowercased() == "none" { c.loras = [] }
        // Taken off, it is not said in the scene; taken, its style is: without a word of it the prompt of a photograph stayed one (28/12).
        if c.loras == [], let english = c.english {
            let kept = english.components(separatedBy: ", ").filter { $0.range(of: "\\blora", options: [.regularExpression, .caseInsensitive]) == nil }
            c.english = kept.isEmpty ? nil : kept.joined(separator: ", ")
        }
        return c
    }

    /// **`english` without the parts that only say the shape**, which has its own field: « at sunset, in cinema format » is « at sunset ».
    static func unshaped(_ english: String) -> String? {
        let shape = "\\b(?:landscape|portrait|square|format|orientation|aspect|cinema|vertical|horizontal)\\b"
        let parts = english.replacingOccurrences(of: ",? and ", with: ", ", options: .regularExpression).components(separatedBy: ", ")
        let kept = parts.filter { $0.range(of: shape, options: [.regularExpression, .caseInsensitive]) == nil }
        return kept.isEmpty ? nil : kept.count == parts.count ? english : kept.joined(separator: ", ")
    }

    /// A child in the words of a prompt: `saysMinor` reads the ages in figures.
    static func saysChild(_ text: String) -> Bool {
        text.range(of: "\\b(?:child(?:ren)?|kids?|toddler|baby|boys?|little girls?|teen\\w*|school(?:girl|boy)s?|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen)[- ]years?[- ]old)\\b",
                   options: [.regularExpression, .caseInsensitive]) != nil
    }

    /// The user's turn. A few words are often too few to tell their language: it is then the app's. `whole`: the request `text` is what is left of,
    /// whose language it is.
    package static func asked(on text: String, of whole: String? = nil, interface: String = Bundle.main.preferredLocalizations.first ?? "en") -> String {
        let spoken = language(of: whole ?? text) ?? Locale(identifier: "en").localizedString(forLanguageCode: interface)
        return text + (spoken.map { "\n(language: \($0))" } ?? "")
    }

    // MARK: Its prompt, changed

    /// The system prompt that makes a change in a prompt.
    package static let amending = """
        You are given the prompt of an image, and one change to make to it. First list, in a few words each, every part of the change and what it alters in the scene; then write the whole prompt again as if the image had been imagined that way from the start.

        - Go through it sentence by sentence. What would no longer be true once the change is made is rewritten to agree with it: the light, the sun, the sky, the weather, the ground, the plants, the place, the kind of picture (a photograph, a painting), the lens.
        - What stays true stays as it is, word for word, in the same order.
        - Every part of the change is said, in the way the prompt is written: sentences among sentences, tags among tags, a JSON object with the same keys.
        - What is no longer there is not mentioned in the new prompt: never "no sun", "no umbrella".
        - Nothing else is added.

        EXAMPLE
        THE PROMPT
        A fisherman sits on a wooden pier, mending a green net. Bright morning sunlight sparkles on the calm water, and gulls circle in the blue sky. The photograph is taken with a 50mm lens, in natural colours.

        THE CHANGE
        in the rain, as an oil painting

        WHAT CHANGES
        rain: wet pier, grey rippled water, overcast sky, no sun
        oil painting: no photograph, no lens, brushstrokes

        \(newPrompt)
        A fisherman sits on a wet wooden pier, mending a green net. Rain falls on the grey, rippled water, and gulls circle in the overcast sky. The picture is an oil painting, with visible brushstrokes, in muted colours.

        Answer in that form, and with nothing else.
        """
    static let newPrompt = "THE NEW PROMPT"

    package static func amend(_ prompt: String, _ change: String) -> String { "THE PROMPT\n\(prompt)\n\nTHE CHANGE\n\(change)" }

    /// **An edit's instruction with a change more**: it is no picture's prompt to imagine again — given one, the writer copied its example.
    package static func amendEdit(_ instruction: String, _ change: String) -> String {
        instruction.trimmingCharacters(in: CharacterSet(charactersIn: ". \n")) + ". Also: " + change + "."
    }

    /// **The new prompt in the answer to `amending`**, as it comes; `nil` before it begins. Its title is left out at times: it is then what
    /// follows the first blank line.
    package static func amended(_ text: String) -> String? {
        let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let start = text.range(of: newPrompt) ?? text.range(of: "\n[ \t]*\n", options: .regularExpression) else { return nil }
        let prompt = text[start.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines)
        // The title still coming.
        return prompt.isEmpty || newPrompt.hasPrefix(prompt) ? nil : prompt
    }
}
