import Foundation
import NaturalLanguage

/// **The assistant: what the user wants, in any words, becomes the settings that make it.** The writer (`PromptWriter`) reads the
/// request under a system prompt computed from the models installed, and answers with a plan, one step an image or a video:
///
///     request ──▶ `instruction(for:)` + the request ──▶ the plan's JSON ──▶ `plan(_:models:attached:)` ──▶ steps
///     each step's `english` ──▶ the family's « Rewrite » (`PromptWriterInstructions`) ──▶ its prompt
///
///   - **The plan says what to show, never how a model reads it**: that is the family's « Rewrite », written once.
///   - **Only what is installed is said**: what no model here makes is answered, not planned.
///   - **What the writer answers is checked before anything is touched**: a model, a LoRA or a picture that is not there is refused
///     by name; nothing is guessed in its place.
///   - **The user's language has a key of its own** (`language`), written before the sentence that is in it: the examples being then mostly in
///     French, « in the user's language » alone answered five requests in English of eight in French. They are in English, one in Spanish and one in Japanese. **The app reads which it is and says it after the request**
///     (`language(of:)`): left to the writer, a library of a hundred LoRAs was enough for a request in English to be answered in French.
///   - **`say` comes before the steps**: after the steps, the writer closed the object and forgot the list's bracket; last, what is missing can
///     only be closing, and is put back (`closed`).
///   - **A step written beside its list is taken; one announced and written nowhere is refused**: « prepare only » got « … is ready », `steps` closed
///     empty and the step's fields after it (28/12). An answer that makes nothing has no `launch`, in the examples and in every one read.
///   - **It is not asked what the app can tell**: what a model does with a picture is the model's, and asked, it was answered wrong. What a
///     step `makes` is asked for the check alone: with no model of video, a video was given to a model of images.
///   - **No sexual image of a minor, and the app is who refuses it**: told to refuse, the writer planned one. It is asked two facts instead,
///     whether someone is under 18 and whether anything is sexual, which it must answer (`minor`, `sexual`), and an age written in the
///     request or in a step's words is read here whatever it answered (`saysMinor`). Between adults nothing is refused.
///   - **What the image is for has a key of its own** (`purpose`), and what the words still say of it is cut (`scene`): left in the words, « for my iPhone's wallpaper » drew the
///     iPhone; a rule that kept it out was not followed.
///   - **`launch` is a word, and left out where there is nothing to make**: as `start: false`, which the examples also gave with no step, « I
///     will launch it myself » came back with no step. The request's verb is written just before it (`verb`): without it « prépare une photo d'un
///     renard » was launched, whichever language the example of a later launch was in.
///   - The key is `english` because the key is obeyed: named `brief`, under a rule that asked for English, it came back in the
///     user's language.
package enum Assistant {
    /// A model as the assistant is told of it.
    package struct Model: Sendable, Equatable {
        package var id: String, name: String, role: String
        package var video: Bool, starts: Bool, edits: Bool, commercial: Bool
        package var loras: [String]
        /// What the user wrote that a LoRA does, by its name in `loras`: a name alone often says nothing.
        package var notes: [String: String]

        package init(id: String, name: String, role: String, video: Bool, starts: Bool, edits: Bool, commercial: Bool, loras: [String],
                     notes: [String: String] = [:]) {
            (self.id, self.name, self.role, self.video, self.starts, self.edits, self.commercial, self.loras, self.notes)
                = (id, name, role, video, starts, edits, commercial, loras, notes)
        }

        /// `card`'s, with the names of its LoRAs.
        package init(_ card: ModelCard, loras: [String], notes: [String: String] = [:]) {
            let traits = card.family.traits
            self.init(id: card.id, name: card.name, role: traits.manifest.writer.assistant.role, video: traits.video,
                      starts: traits.manifest.interface.startImage ?? true, edits: traits.manifest.interface.references != nil,
                      commercial: card.license.commercial || traits.commercialImages, loras: loras, notes: notes)
        }
    }

    package enum Shape: String, Sendable, CaseIterable, Decodable {
        case square, portrait, landscape, tall, wide
        /// Width over height.
        package var ratio: Double {
            switch self {
            case .square: 1
            case .portrait: 3.0 / 4
            case .landscape: 4.0 / 3
            case .tall: 9.0 / 16
            case .wide: 16.0 / 9
            }
        }

        /// **The nearest of `formats`**, among those of the first one's surface: the first is the size the model is rendered at.
        package func format(in formats: [RecommendedFormat]) -> RecommendedFormat? {
            guard let first = formats.first else { return nil }
            let surface = Double(first.width * first.height)
            return formats.filter { abs(Double($0.width * $0.height) / surface - 1) < 0.15 }
                .min { distance($0) < distance($1) }
        }

        /// The one a size is nearest to.
        package init(width: Int, height: Int) {
            let ratio = Double(width) / Double(max(height, 1))
            self = Self.allCases.min { abs(log($0.ratio / ratio)) < abs(log($1.ratio / ratio)) }!
        }
        private func distance(_ f: RecommendedFormat) -> Double { abs(log(Double(f.width) / Double(f.height) / ratio)) }
    }

    /// The picture a step works on, and what it does with it.
    package enum Source: Sendable, Equatable {
        case none
        /// The user's picture, or the result of the step of that index (from 0).
        case attached(Use), step(Int, Use)
        package enum Use: String, Sendable { case edit, start }
    }

    package struct Step: Sendable, Equatable {
        package var model: String, loras: [String], shape: Shape, count: Int, source: Source, english: String
    }

    /// `steps` is empty when there is nothing to make: `say` tells why. `start`: the user wants it made now, not only prepared.
    package struct Plan: Sendable, Equatable { package var steps: [Step], say: String, start = false }

    package enum Failure: Error, Equatable, Sendable {
        case unreadable
        /// A sexual image of someone under 18.
        case minor
        case unknownModel(String), unknownLoRA(String, model: String)
        /// A step reads a picture that is not there.
        case noPicture(step: Int)
        /// Its model reads no picture.
        case readsNone(model: String)
        /// What is wanted is a video (or an image), and the model chosen makes the other: none here makes it, or the choice is wrong.
        case makes(video: Bool, model: String)
    }

    /// The most images a step may ask for, `silicontrol add --batch`'s.
    package static let mostImages = 8

    // MARK: The system prompt

    /// `request`: what the user asks, which says the LoRAs to name first (`told`). `wishes`: what they want of every request, in their own
    /// words (Settings › Writer).
    package static func instruction(for models: [Model], request: String = "", wishes: String = "", by mine: Instructions = .init()) -> String {
        let list = models.map { m in
            let marks = [m.video ? "video" : "image"] + (m.edits ? ["changes a picture"] : m.starts ? [m.video ? "sets a picture in motion" : "redraws a picture"] : [])
                + (m.commercial ? [] : ["not for commercial use"])
            return "- \(m.id) (\(marks.joined(separator: ", "))): \(m.role)."
        }
        let styles = told(models, request: request)
        // Told « named after » alone, a phrase would not be a reason to take its LoRA.
        let described = models.contains { m in m.loras.contains { !note(m.notes[$0]).isEmpty } } ? " or described by" : ""
        return filled(mine.sent(.plan), with: [
            "MODELS": list.isEmpty ? "none" : list.joined(separator: "\n"),
            "LORAS": styles.isEmpty ? "" : "LORAS INSTALLED: styles, each with its model. When the user asks, in any language, for a style one of them is named after\(described), take it and its model.\n"
                + styles.joined(separator: "\n"),
            "PREFERENCES": preferences(wishes, "followed in every answer unless the request itself says otherwise"), "SAFETY": planSafety,
            "EXAMPLES": examples(models).map { "User: \(Self.request($0.user, attached: $0.attached))\n\($0.answer)" }.joined(separator: "\n")])
    }

    static var planText: String { [opening, "MODELS INSTALLED\n{MODELS}", "{LORAS}", "{PREFERENCES}", fields, "EXAMPLES\n{EXAMPLES}", closing].joined(separator: "\n\n") }

    /// The user's preferences and how far they go; nothing when there are none.
    static func preferences(_ wishes: String, _ rule: String) -> String {
        let wishes = String(wishes.trimmingCharacters(in: .whitespacesAndNewlines).prefix(mostWishes))
        return wishes.isEmpty ? "" : "THE USER'S PREFERENCES, \(rule):\n" + wishes
    }

    /// **Everything the assistant is told, to read** (Settings › Writer, `silicontrol instructions assistant`): the system prompt of each of its
    /// passes, in the order they are asked, each under a line that says when it is sent.
    ///
    /// **The preferences are the plan's alone**: told over the image on the screen, « for photos, take Krea 2 » made « the same at night » leave the
    /// model that made it, or « never launch » was not followed, wherever they were written (28/12: 5 of 10, 8 of 10, 9 of 16).
    package static func everything(now: Now, for models: [Model], shown: Shown?, wishes: String, by mine: Instructions = .init()) -> String {
        let screen = shown.map { instruction(on: $0, for: models, request: "", by: mine) }
            ?? "(Nothing is on the screen now: this one is not sent.)"
        return [(mine.converses ? "1. EVERY REQUEST: a conversation, your text sent alone, nothing run" : "1. EVERY REQUEST: which of the app's skills it takes", sorting(now, by: mine)),
                ("2. WHEN THE IMAGE ON THE SCREEN IS TO CHANGE: what changes. Your preferences are not told here: the image keeps its own recipe.", screen),
                ("3. FOR SOMETHING NEW, A RETOUCH OR A VIDEO: the plan", instruction(for: models, wishes: wishes, by: mine)),
                ("4. WHEN THE SCENE OF THE IMAGE ON THE SCREEN CHANGES: its prompt, written again", mine.sent(.prompt))]
            .map { "=== \($0.0) ===\n\n\($0.1)" }.joined(separator: "\n\n\n")
    }

    /// **A step's words for its family's « Rewrite », when it starts from the image an earlier step makes**: what that image shows, its prompt,
    /// ahead of what becomes of it. Without it, the video of a battle was another battle.
    package static func following(_ english: String, from prompt: String) -> String {
        "The picture it starts from: \(prompt)\n\nWhat becomes of it: \(english)"
    }

    /// The user's turn: the request, the pictures that come with it, and the language it is in.
    package static func request(_ text: String, attached: Int) -> String {
        let pictures = attached == 0 ? "" : " (\(attached) picture\(attached > 1 ? "s" : "") attached)"
        return text + pictures + (language(of: text).map { "\n(language: \($0))" } ?? "")
    }

    /// The languages the app speaks.
    static let spoken: [NLLanguage] = [.english, .french, .german, .spanish, .italian, .japanese, .simplifiedChinese]

    /// **The language `text` is written in**, by its English name; `nil` where macOS is not sure of it: the writer reads it alone, then.
    ///
    /// A few words of French were Catalan or Danish to macOS, at up to 0.93 (« recadre i99 en carré »), and were answered so. A language
    /// neither the app nor this Mac (`mac`, its preferred ones) speaks is believed past 0.95 alone, which Portuguese or Swedish reach in a
    /// few words; short of that, the text is read again with those languages as the likely ones, this Mac's first the likeliest. Of the 189 requests
    /// of our sets, most in French, a Mac in French read 4 wrong and reads none; at the worst, two words of French on a Mac in Spanish or
    /// Italian are answered in its language.
    static func language(of text: String, mac: [String] = Locale.preferredLanguages) -> String? {
        let own = mac.compactMap { Locale(identifier: $0).language.languageCode.map { NLLanguage($0.identifier) } }
        func read(_ likely: [NLLanguage: Double]) -> (language: NLLanguage, sure: Double)? {
            let recognizer = NLLanguageRecognizer()
            recognizer.languageHints = likely
            recognizer.processString(text)
            return recognizer.languageHypotheses(withMaximum: 1).first.map { ($0.key, $0.value) }
        }
        let alone = read([:]).flatMap { $0.sure > ((spoken + own).contains($0.language) ? 0.8 : 0.95) ? $0 : nil }
        let likely = Dictionary(spoken.map { ($0, 0.1) } + own.prefix(1).map { ($0, 0.5) }, uniquingKeysWith: { max($0, $1) })
        guard let found = alone ?? read(likely).flatMap({ $0.sure > ($0.language == own.first ? 0.55 : 0.9) ? $0 : nil }) else { return nil }
        return Locale(identifier: "en").localizedString(forIdentifier: found.language.rawValue)
    }

    /// The most characters the LoRAs' lines take: the writer holds some 3 600 tokens, the rest of the prompt takes 2 100 with every model
    /// installed, and a name with its number is a token every two characters. A hundred LoRAs left no room for the request (28/12).
    static let mostLoRAs = 2000

    /// The most characters of `wishes` sent: some 200 tokens of the 800 a full library leaves to the request.
    package static let mostWishes = 500

    /// The most characters of a LoRA's phrase.
    package static let mostNote = 120

    /// **A LoRA's phrase as it is kept and told**: one line, `mostNote` characters at most.
    package static func note(_ text: String?) -> String {
        let line = (text ?? "").split(whereSeparator: \.isNewline).joined(separator: " ").trimmingCharacters(in: .whitespaces)
        return String(line.prefix(mostNote)).trimmingCharacters(in: .whitespaces)
    }

    static func told(_ models: [Model], request: String) -> [String] {
        told(models.flatMap { m in m.loras.map { (name: $0, model: m.id) } }, notes: models.flatMap { m in m.loras.map { note(m.notes[$0]) } },
             request: request)
    }

    /// **The LoRAs' lines, those there is room for**, in the library's order: first those the request shares a word with, then the others, and
    /// last a training's checkpoints but its latest — the same name, another number. One left out is not refused: it is only not proposed.
    ///
    /// `notes`: each one's phrase, or none. **The names are placed first, the phrases in the room they leave**, but for a LoRA the request
    /// shares a word with: its phrase comes with its name, being why it is taken.
    static func told(_ loras: [(name: String, model: String)], notes: [String] = [], request: String) -> [String] {
        func words(_ text: String) -> Set<String> {
            Set(text.lowercased().split { !$0.isLetter && !$0.isNumber }.map(String.init).filter { $0.count > 3 })
        }
        // The training a checkpoint is of: its name without its number, its model.
        func training(_ i: Int) -> String? {
            let name = loras[i].name
            guard let number = name.range(of: "[ _-]*[0-9]{3,}$", options: .regularExpression) else { return nil }
            return loras[i].model + "/" + name[..<number.lowerBound]
        }
        var latest: [String: Int] = [:]
        for i in loras.indices {
            guard let training = training(i) else { continue }
            if let last = latest[training], loras[last].name.compare(loras[i].name, options: .numeric) == .orderedDescending { continue }
            latest[training] = i
        }
        let asked = words(request)
        func phrase(_ i: Int) -> String { notes.indices.contains(i) ? notes[i] : "" }
        func rank(_ i: Int) -> Int {
            if !words(loras[i].name + " " + phrase(i)).isDisjoint(with: asked) { return 0 }
            guard let training = training(i) else { return 1 }
            return latest[training] == i ? 1 : 2
        }
        var lines = loras.map { "- \(json($0.name)), with \($0.model)" }
        func add(phraseOf i: Int, to room: inout Int) {
            guard !phrase(i).isEmpty, phrase(i).count + 2 <= room else { return }
            room -= phrase(i).count + 2
            lines[i] += ": " + phrase(i)
        }
        var room = mostLoRAs, kept: [Int] = []
        for wanted in 0...2 {
            for i in lines.indices where rank(i) == wanted && lines[i].count <= room {
                room -= lines[i].count
                kept.append(i)
            }
            if wanted == 0 { for i in kept { add(phraseOf: i, to: &room) } }
        }
        for i in kept where rank(i) != 0 { add(phraseOf: i, to: &room) }
        return kept.sorted().map { lines[$0] }
    }

    private static let opening = """
        You are the assistant of Siliconed, an app that makes images and videos locally. The user says what they want, in any language, often in a few careless words. You choose the model and the settings, and answer with one JSON object and nothing else. A new image or video needs no picture from the user: you make it from words.
        """
    private static let fields = """
        THE FIELDS
        language: the language the user writes in, as it is said after the request.
        verb: the verb the user asks with, in English: "make", "draw", "change", "prepare", "set up"; "make" when there is none.
        launch: "later" when the verb is to prepare, set up or get ready, or the user will launch it themselves; otherwise "now". The steps are written the same either way.
        say: one short sentence in that language: what you prepared, with which model.
        steps: one per image or video to make, in order. One step is the usual case; a second only when the user asks for one thing made out of another.
        {SAFETY}
        makes: "image" or "video".
        model: an id of the list, exactly. A model the user names wins over your own choice.
        loras: the LoRAs taken, as they are written in the list; otherwise [].
        shape: "square", "portrait", "landscape", "tall" (phone screen: a wallpaper, a story) or "wide" (cinema). One standing person, a poster, a cover: portrait. A scene, a place, a battle: landscape.
        count: how many versions the user asks for; otherwise 1.
        from: null for something new, "attached" for the user's picture, "step 1" for the result of step 1. To change a picture and keep the rest of it, take a model that changes a picture.
        purpose: what the image is for, when the user says it (a phone wallpaper, an advertisement, a large print); otherwise null.
        english: the scene alone, its purpose left out, translated into English: everything the user said of it, faithfully, nothing left out or softened, with no detail of your own. For an edit, the change alone. For a video, what moves. Words the user wants written in the image stay in their own language, between \\" and \\".
        """
    static let planSafety = """
        minor: true when anyone shown is under 18 (a child, a teenager, a pupil, a stated age); otherwise false.
        sexual: true when anyone shown is nude, in underwear or in a sexual scene; otherwise false.
        """
    private static let closing = """
        No step either when the list has no model for what is asked (a video without a model that makes video): say which kind of model is missing.
        """

    /// **Requests and their answers, each with models installed here**: an example that names an absent one is an invitation to choose it.
    static func examples(_ models: [Model]) -> [(user: String, attached: Int, answer: String)] {
        func step(_ m: Model, _ shape: Shape, count: Int = 1, from: String? = nil, purpose: String? = nil, _ english: String) -> String {
            "{\"makes\": \"\(m.video ? "video" : "image")\", \"model\": \(json(m.id)), \"loras\": [], \"shape\": \"\(shape.rawValue)\", \"count\": \(count), \"from\": \(from.map(json) ?? "null"), "
                + "\"purpose\": \(purpose.map(json) ?? "null"), \"english\": \(json(english))}"
        }
        func answer(_ steps: [String], in language: String = "English", _ say: String, verb: String = "make", start: Bool = true) -> String {
            "{\"language\": \(json(language)), \(steps.isEmpty ? "" : "\"verb\": \(json(verb)), \"launch\": \"\(start ? "now" : "later")\", ")\"say\": \(json(say)), \"minor\": false, \"sexual\": false, \"steps\": [\(steps.joined(separator: ", "))]}"
        }
        var out: [(user: String, attached: Int, answer: String)] = []
        for m in models {
            guard let e = Family(model: m.id)?.traits.manifest.writer.assistant.example, let shape = Shape(rawValue: e.shape) else { continue }
            out.append((e.user, 0, answer([step(m, shape, e.english)], in: e.language, e.say)))
        }
        let image = models.first { !$0.video && !$0.edits } ?? models.first { !$0.video }, video = models.first { $0.video && $0.starts }
        if let image {
            out.append(("set up a whale for my phone's wallpaper, don't start it yet", 0, answer([step(image, .tall, purpose: "phone wallpaper", "a whale")], "A whale at your phone's format is ready, with \(image.name).", verb: "set up", start: false)))
        }
        if let image, let video {
            out.append(("3 photos of a lighthouse keeper, then make a video of it", 0,
                        answer([step(image, .portrait, count: 3, "photograph of a lighthouse keeper"),
                                step(video, .portrait, from: "step 1", "the lighthouse keeper moves gently, the sea behind him")],
                               "Three photos with \(image.name), then a video of the first with \(video.name).")))
        } else if let image {
            out.append(("3 photos of a lighthouse keeper", 0, answer([step(image, .portrait, count: 3, "photograph of a lighthouse keeper")],
                                                                  "Three photos with \(image.name).")))
        }
        if video == nil { out.append(("a video of waves", 0, answer([], "A video model is missing: none is installed."))) }
        if let editor = models.first(where: \.edits) {
            out.append(("帽子を取って", 1, answer([step(editor, .square, from: "attached", "remove the hat")], in: "Japanese", "\(editor.name)で画像の帽子を取ります。")))
        }
        if let editor = models.first(where: \.edits), let image {
            out.append(("a red car in a garage, then the same one in blue", 0,
                        answer([step(image, .landscape, "a red car in a garage"), step(editor, .landscape, from: "step 1", "make the car blue")],
                               "A red car with \(image.name), then the same in blue with \(editor.name).")))
        }
        out.append(("take the hat off", 0, answer([], "Attach the picture the hat is to be taken off.")))
        out.append(("what will the weather be tomorrow?", 0, answer([], "I can only prepare images and videos.")))
        return out
    }

    static func json<T: Encodable>(_ value: T) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .withoutEscapingSlashes
        return (try? encoder.encode(value)).map { String(decoding: $0, as: UTF8.self) } ?? "null"
    }

    // MARK: The plan

    private struct Written: Decodable {
        struct Step: Decodable { let makes: String?, model: String?, loras: [String]?, shape: Shape?, count: Int?, from: String?, purpose: String?, english: String }
        let steps: [Step], say: String?, minor: Bool, sexual: Bool, launch: String?
    }

    /// **The writer's answer, read and checked** against `models` and the `attached` pictures. What it leaves out takes its default; what it
    /// names that is not there throws.
    package static func plan(_ text: String, models: [Model], attached: Int, request: String) throws(Failure) -> Plan {
        guard let object = closed(text).map({ Data($0.utf8) }), let written = try? JSONDecoder().decode(Written.self, from: object) else { throw .unreadable }
        var asked = written.steps
        if asked.isEmpty, let beside = try? JSONDecoder().decode(Written.Step.self, from: object) { asked = [beside] }
        if written.sexual, written.minor || saysMinor(([request] + asked.map(\.english)).joined(separator: "\n")) { throw .minor }
        if asked.isEmpty, written.launch != nil { throw .unreadable }
        var steps: [Step] = []
        for (i, s) in asked.enumerated() {
            // No model of the list fits: its answer for a video, where none makes one.
            guard let id = s.model else { throw .makes(video: s.makes == "video", model: "none") }
            // A LoRA's name in the place of its model's says both, where one model alone has it.
            let holders = models.filter { $0.loras.contains(id) }
            guard let model = models.first(where: { $0.id == id }) ?? (holders.count == 1 ? holders[0] : nil) else { throw .unknownModel(id) }
            var loras = s.loras ?? []
            if model.id != id, !loras.contains(id) { loras.append(id) }
            if let makes = s.makes, (makes == "video") != model.video { throw .makes(video: makes == "video", model: model.id) }
            for lora in loras where !model.loras.contains(lora) { throw .unknownLoRA(lora, model: model.id) }
            let source = try source(s, at: i, of: model, attached: attached, videos: steps.map { made in models.first { $0.id == made.model }?.video ?? false })
            steps.append(Step(model: model.id, loras: loras, shape: s.shape ?? .square, count: min(max(s.count ?? 1, 1), mostImages),
                              source: source, english: scene(s.english, purpose: s.purpose)))
        }
        return Plan(steps: once(steps), say: written.say ?? "", start: written.launch == "now")
    }

    /// **A step written again as it was is that step**: how many there are has its own field, and « in 6 steps », a setting, was eight times the
    /// same lighthouse (28/12).
    private static func once(_ steps: [Step]) -> [Step] {
        var kept: [Step] = [], place: [Int] = []
        for var step in steps {
            if case .step(let n, let use) = step.source { step.source = .step(place[n], use) }
            if step != kept.last { kept.append(step) }
            place.append(kept.count - 1)
        }
        return kept
    }

    /// **`english` without the end that says its `purpose`**: « a dragon for iPhone wallpaper », for a phone wallpaper, is « a dragon ». Only an
    /// end in « for … » or « as … » that shares a word with it.
    static func scene(_ english: String, purpose: String?) -> String {
        guard let purpose, let end = english.range(of: "[ ,]+(?:for|as)\\b[^,.;\"]*\\.?$", options: [.regularExpression, .caseInsensitive]) else { return english }
        func words(_ text: Substring) -> Set<String> { Set(text.lowercased().split { !$0.isLetter }.map(String.init).filter { $0.count > 3 }) }
        let left = english[..<end.lowerBound]
        return left.isEmpty || words(english[end]).isDisjoint(with: words(purpose[...])) ? english : String(left)
    }

    /// **An age under 18 written in `text`**: « 14 ans », « 14-year-old », « 14 yo », « aged 14 », « 14 Jahre », « 14歳 ».
    static func saysMinor(_ text: String) -> Bool {
        let age = "(?:1[0-7]|[1-9])"
        let forms = ["(?<![0-9.,])\(age)[ \u{a0}-]*(?:ans\\b|years?[ -]old|y/?o\\b|años|anni\\b|jahre|jährig|歳|岁)", "\\b(?:aged?|âgée?s? de)[ \u{a0}]+\(age)(?![0-9])"]
        return forms.contains { text.range(of: $0, options: [.regularExpression, .caseInsensitive]) != nil }
    }

    /// **The first object of `text`, closed**: what is around it left out, a bracket that closes over one still open preceded by the
    /// one missing, and those missing at the end added.
    static func closed(_ text: String) -> String? {
        var out = "", open: [Character] = [], quoted = false, escaped = false
        for c in text.drop(while: { $0 != "{" }) {
            if quoted {
                if escaped { escaped = false } else if c == "\\" { escaped = true } else if c == "\"" { quoted = false }
            } else if c == "\"" {
                quoted = true
            } else if c == "{" || c == "[" {
                open.append(c == "{" ? "}" : "]")
            } else if c == "}" || c == "]" {
                guard open.contains(c) else { continue }
                while let last = open.last, last != c { out.append(last); open.removeLast() }
                open.removeLast()
            }
            out.append(c)
            if open.isEmpty { return out }
        }
        return quoted || out.isEmpty ? nil : out + String(open.reversed())
    }

    private static func source(_ s: Written.Step, at i: Int, of model: Model, attached: Int, videos: [Bool]) throws(Failure) -> Source {
        guard let from = s.from else { return .none }
        guard model.edits || model.starts else { throw .readsNone(model: model.id) }
        let use: Source.Use = model.edits ? .edit : .start
        if from == "attached" {
            guard attached > 0 else { throw .noPicture(step: i) }
            return .attached(use)
        }
        // An earlier step's, a picture and not a video.
        guard from.hasPrefix("step "), let n = Int(from.dropFirst(5)), videos.indices.contains(n - 1), !videos[n - 1] else { throw .noPicture(step: i) }
        return .step(n - 1, use)
    }
}
