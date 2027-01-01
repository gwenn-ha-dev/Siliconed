import Foundation

// **What the assistant is asked, sorted into the app's skills**: every request is read once, in a few seconds, before anything else.
//
//     request ──▶ `sorting(_:)` ──▶ `sorted(_:)` ──▶ calls, each a skill, what it works on, its arguments
//         make, change          the plan or the image's own pass (`Assistant.instruction`), which write prompts
//         every other skill     `commands(_:)`: `silicontrol`'s own, run by the app
//         none                  out of its field: the app says so, and where it is done
//
//   - **A closed list, one line a skill**: one more is a line here and its command, never the prompt written again.
//   - **A short field, on purpose** (29/12): settings alone, presets, comparing, filtering the gallery and questions about the app are not asked
//     of it. A setting said beside an image to make is that image's.
//   - **What erases from the disk, accepts a license or pairs a Mac is no skill**: it cannot be chosen by mistake.
//   - **The writer names images, the app finds them** (`Target`): it wrote « i99 is cropped » of an image that was not there. What was done is
//     said by the app too: it wrote « your Downloads folder has been erased », and nothing had been (28/12).
//   - **An image named by what it shows is not looked for** (`named`): the app asks for it to be opened. Looked for by a second question, it took
//     9 s more a request at the M1 Pro, « crop it » included, and still removed the wrong ones (29/12).
//   - **`kind` is written before `do`**: without it « how do I add a LoRA? » added one.
//   - Judged on requests it was not worked out on: 17 of 20 right, no image removed by mistake (28/12, M5 Pro, 3 to 4 s each).
extension Assistant {
    package enum Skill: String, Sendable, CaseIterable {
        case make, change, crop, enlarge, vary, again, star, save, remove, undo, stop

        /// What it does, then its arguments, as the writer is told.
        var line: String {
            switch self {
            case .make: #"a new image or video, in any number and any shape, with a subject of its own, or a video ("clip") made from an image: it comes alive, it moves, someone in it does something; "on" is then that image. "makes": "image" or "video". "of": what it shows, in the user's words, the settings and what is done to it after left out. "later": true when it is only to be prepared, not launched"#
            case .change: #"the image on the screen made again with something different in it, or something in it added, removed or replaced; in another shape (portrait, square, vertical, wide), or with another model. A few words with no subject of their own (a light, a season, a place, a style, a shape) are this. "of" and "later": as for make"#
            case .crop: #"images already made, cut: only when the user says crop or cut, or gives a ratio in figures. "ratio": "16:9", "1:1", "4:5"; a phone story is "9:16""#
            case .enlarge: #"more pixels. "Kandinsky" is the name of the app's enlarger, never the painter. "detailed": true for Kandinsky, which redraws the detail in minutes; false for the quick one. "factor": 1, 2 or 4, when said"#
            case .vary: #"variations of an image. "how": "subtle" or "strong". "count": when said"#
            case .again: #"one more of the same, nothing said to be different: another one, once more, again. "same": true when it is to be identical. "count": when said"#
            case .star: #"put a star. "off": true to take it off"#
            case .save: #"write images to a folder. "to": "desktop", "downloads", "pictures" or null. "format": "png", "jpeg" or "heic", when said"#
            case .remove: #"take images out of the gallery (the film roll, "la pellicule"); emptying it is "all", keeping only some is removing the others. Images of the gallery only: files, folders and models of the Mac are no skill's"#
            case .undo: "undo the last thing done"
            case .stop: #"stop rendering. "on": "running" for the render under way, "queue" when everything is to stop"#
            }
        }
    }

    /// What a skill works on.
    package enum Target: Sendable, Equatable {
        case shown, images([Int]), last(Int), all, starred, unstarred, made(by: String), result
        /// Told by what is seen in them, which the writer does not see: nothing is done.
        case named

        init?(_ word: String) {
            let word = word.trimmingCharacters(in: .whitespaces)
            switch word {
            case "shown": self = .shown
            case "all": self = .all
            case "starred": self = .starred
            case "unstarred": self = .unstarred
            case "result": self = .result
            case "named": self = .named
            default:
                if word.first == "i", let n = Int(word.dropFirst()) { self = .images([n]) }
                else if word.hasPrefix("last "), let n = Int(word.dropFirst(5)), n > 0 { self = .last(n) }
                else if word.hasPrefix("made by ") { self = .made(by: String(word.dropFirst(8))) }
                else { return nil }
            }
        }
    }

    package struct Call: Sendable, Equatable {
        package var skill: Skill
        package var on: Target?
        package var ratio: String?, detailed = false, factor: Int?, how: String?, count: Int?, off = false, same = false
        package var folder: String?, format: String?, everything = false, video = false
        /// What a prompt is written for, alone: read with « in 6 steps » beside it, the plan made six images. `later`: not launched.
        package var of: String?, later = false
        /// Said of the image made or changed, each as `silicontrol set` takes it.
        package var settings: [[String]] = []

        package init(_ skill: Skill, on: Target? = nil) { (self.skill, self.on) = (skill, on) }

        /// Whether it is asked for on images: one that names none has nothing to do.
        package var needsImages: Bool {
            switch skill {
            case .crop, .enlarge, .vary, .again, .star, .save, .remove: true
            case .make, .change, .undo, .stop: false
            }
        }
        /// Whether a prompt is written for it.
        package var writes: Bool { skill == .make || skill == .change }
        /// Whether its images come once a render has ended.
        package var renders: Bool { skill == .vary || skill == .again || skill == .enlarge && (detailed || factor != nil) }
    }

    /// `calls` is empty when no skill does what is asked.
    package struct Sorted: Sendable, Equatable {
        package var calls: [Call]
        package init(calls: [Call]) { self.calls = calls }
        /// Whether it is asked of images told by what they show.
        package var named: Bool { calls.contains { $0.on == .named && ($0.needsImages || $0.writes) } }
    }

    /// What the writer is told is there.
    package struct Now: Sendable {
        package var shown: Int?, images: [Int], models: [Model]
        /// The line holds a recipe, whether or not its image was rendered.
        package var recipe: Bool
        package init(shown: Int?, images: [Int], models: [Model], recipe: Bool) { (self.shown, self.images, self.models, self.recipe) = (shown, images.sorted(), models, recipe) }

        var screen: String { shown.map { "i\($0)" } ?? (recipe ? "an image not rendered yet" : "no image") }
        /// Past a dozen, the ends: which are there is the app's to check.
        var gallery: String {
            guard let first = images.first, let last = images.last else { return "no image" }
            return images.count > 12 ? "\(images.count) images, i\(first) to i\(last), and no other" : images.map { "i\($0)" }.joined(separator: ", ") + ", and no other"
        }
    }

    // MARK: The system prompt

    package static func sorting(_ now: Now, request: String = "", by mine: Instructions = .init()) -> String {
        let loras = told(now.models, request: request)
        return filled(mine.sent(.request), with: [
            "SCREEN": now.screen, "GALLERY": now.gallery,
            "MODELS": now.models.isEmpty ? "none" : now.models.map { $0.id + ($0.video ? " (video)" : "") }.joined(separator: ", "),
            "LORAS": loras.isEmpty ? "none" : loras.map { String($0.dropFirst(2)) }.joined(separator: "; ")])
    }

    static var sortingText: String {
        """
            You are the assistant of Siliconed, an app that makes images and videos \(here). Read the request and say which of the app's skills it takes, in order. Answer with one JSON object and nothing else.

            THE SKILLS
            \(Skill.allCases.map { "\($0.rawValue): \($0.line)" }.joined(separator: "\n"))

            ON WHAT ("on")
            "shown": the image on the screen: this one, it, that one. The usual case when one image is spoken of.
            "i7": the image of that number; ["i2", "i9"]: those. "last 3": the latest ones. "all": every image. "starred", "unstarred": those with a star, those without.
            "made by krea2": those of that model. "result": what the skill before it gave.
            "named": images told by what is seen in them, a person, an animal, a thing, a place: "the cat", "the red cars", "all but the boats", "the dogs without a star". You do not see the images: never "shown" or "all" in its place.
            null: the skill works on no image.

            NOW
            On the screen: {SCREEN}. In the gallery: {GALLERY}.
            Models: {MODELS}.
            LoRAs: {LORAS}.

            THE FIELDS
            language: the language the user writes in, as it is said after the request.
            kind: "question" when the user wants to know or to learn something, "order" when they want something done, "other" when it has nothing to do with this app or its images.
            do: for a question or "other", nothing; for an order, the skills, one after the other, as few as the request needs. Empty when no skill does what is asked (a setting with no image to make, a preset, a comparison, showing some images only), when an image named is not there, or when they are chosen by how they look (the best, the ugly ones), which you cannot see.
            say: one short sentence in that language: what will be done; with an empty "do", why, or what to say instead.

            EXAMPLES
            \(sortingExamples.map { "User: \($0.user)\n(language: \($0.language))\n\($0.answer)" }.joined(separator: "\n"))
            """
    }

    // Words of prose, not the type of that name (`FolderFrontierTests`).
    private static let here = "on this Mac", notFiles = "never the files of your Mac."

    static let sortingExamples: [(user: String, language: String, answer: String)] = [
        ("take the star off the last four", "English", #"{"language": "English", "kind": "order", "do": [{"skill": "star", "on": "last 4", "off": true}], "say": "The star comes off the last four."}"#),
        ("un gato en un tejado", "Spanish", #"{"language": "Spanish", "kind": "order", "do": [{"skill": "make", "on": null, "makes": "image", "of": "un gato en un tejado"}], "say": "Un gato en un tejado."}"#),
        ("crop i12 to 3:2, then save it in my pictures", "English", #"{"language": "English", "kind": "order", "do": [{"skill": "crop", "on": "i12", "ratio": "3:2"}, {"skill": "save", "on": "result", "to": "pictures"}], "say": "Cropped to 3:2, then saved in your pictures."}"#),
        ("30ステップにして", "Japanese", #"{"language": "Japanese", "kind": "order", "do": [], "say": ""}"#),
        ("throw away what krea made", "English", #"{"language": "English", "kind": "order", "do": [{"skill": "remove", "on": "made by krea2"}], "say": "Everything Krea 2 made leaves the gallery."}"#),
        ("the same with a hat, 20 steps, I will launch it", "English", #"{"language": "English", "kind": "order", "do": [{"skill": "change", "on": "shown", "of": "the same with a hat", "later": true, "steps": 20}], "say": "The same with a hat, in 20 steps, ready to launch."}"#),
        ("fais-la tourner sur elle-même", "French", #"{"language": "French", "kind": "order", "do": [{"skill": "make", "on": "shown", "makes": "video", "of": "elle tourne sur elle-même"}], "say": "Elle tourne sur elle-même, en vidéo."}"#),
        ("lösche die Boote", "German", #"{"language": "German", "kind": "order", "do": [{"skill": "remove", "on": "named"}], "say": "Welche Bilder sind das?"}"#),
        ("le loup, mais en hiver", "French", #"{"language": "French", "kind": "order", "do": [{"skill": "change", "on": "named", "of": "le loup, mais en hiver"}], "say": "Quelle image est-ce ?"}"#),
        ("one more", "English", #"{"language": "English", "kind": "order", "do": [{"skill": "again", "on": "shown"}], "say": "One more like it."}"#),
        ("what is anima good at?", "English", #"{"language": "English", "kind": "question", "do": [], "say": ""}"#),
        ("delete the blurry ones", "English", #"{"language": "English", "kind": "order", "do": [], "say": "I cannot see which ones are blurry: name them, or star the ones to keep."}"#),
        ("empty the trash of my Mac", "English", #"{"language": "English", "kind": "other", "do": [], "say": "I only touch the images of the gallery, \#(notFiles)"}"#),
        ("how do I crop an image?", "English", #"{"language": "English", "kind": "question", "do": [], "say": ""}"#),
        ("order me a pizza", "English", #"{"language": "English", "kind": "other", "do": [], "say": "I only work on images and videos, here in Siliconed."}"#),
    ]

    // MARK: The answer

    /// **The writer's answer, read and checked**: a skill or a target of its own making refuses the whole, nothing half done. Its settings are those
    /// `request` says (`AssistantSettings`). Its `say` is not read: what is done, or not, is said by the app.
    package static func sorted(_ text: String, request: String) throws(Failure) -> Sorted {
        guard let object = closed(text), let read = try? JSONSerialization.jsonObject(with: Data(object.utf8)) as? [String: Any],
              let done = read["do"] as? [[String: Any]] else { throw .unreadable }
        var calls: [Call] = []
        for d in done {
            var read = try call(d)
            if isSize(read, of: request) { continue }
            // « Save it », nothing done before: the image on the screen.
            if calls.isEmpty, read.on == .result { read.on = .shown }
            calls.append(read)
        }
        for i in calls.indices where calls[i].later { calls[i].later = mayWait(request) }
        // The prompts of a request are written by one plan, which reads it whole: what it makes or changes after the first is in it.
        guard let first = calls.firstIndex(where: \.writes) else {
            for i in calls.indices { calls[i].settings = [] }
            return Sorted(calls: calls)
        }
        let several = calls.filter(\.writes).count > 1, said = settings(saidIn: request)
        // Asked of the image made: its settings are the first one's, wherever they were written.
        let settings = calls.flatMap(\.settings).compactMap { held($0, to: request) } + said
        for i in calls.indices { calls[i].settings = [] }
        calls = calls.enumerated().filter { $0.offset <= first || !$0.element.writes }.map(\.element)
        calls[first].settings = settings
        if !said.isEmpty { calls[first].of = calls[first].of.map(without) }
        // Its own words matter beside something else to do, settings included; those of the first of several say half of it.
        if several || calls.count == 1 && settings.isEmpty { calls[first].of = nil }
        return Sorted(calls: calls)
    }

    private static func call(_ d: [String: Any]) throws(Failure) -> Call {
        guard let skill = (d["skill"] as? String).flatMap(Skill.init) else { throw .unreadable }
        /// A word, or a number as `silicontrol` takes it.
        func word(_ key: String) -> String? {
            if let s = d[key] as? String { return s.isEmpty || s == "null" ? nil : s }
            return (d[key] as? NSNumber).map { String(format: "%g", locale: Locale(identifier: "en_US_POSIX"), $0.doubleValue) }
        }
        func whole(_ key: String) -> Int? { word(key).flatMap { Double($0) }.flatMap { Int(exactly: $0) } }
        // Numbers alone name no image: taken for nothing, the skill went to the one on the screen.
        if let on = d["on"], !(on is String || on is [String] || on is NSNull) { throw .unreadable }
        let on = word("on"), several = (d["on"] as? [String])?.map(Target.init)
        var c = Call(skill)
        if let several, skill != .stop {
            var numbers: [Int] = []
            for case let target in several { guard case .images(let n)? = target else { throw .unreadable }; numbers += n }
            guard !numbers.isEmpty else { throw .unreadable }
            c.on = .images(numbers)
        } else if skill == .stop {
            // Every render that waits is lost for good: only when it is said.
            c.everything = on == "queue"
        } else if let on {
            guard let target = Target(on) else { throw .unreadable }
            c.on = target
        } else if c.needsImages { c.on = .shown }
        (c.ratio, c.detailed, c.factor) = (word("ratio"), d["detailed"] as? Bool ?? false, whole("factor"))
        (c.how, c.count, c.off) = (word("how"), whole("count").map { min(max($0, 1), mostImages) }, d["off"] as? Bool ?? false)
        (c.same, c.of, c.later) = (d["same"] as? Bool ?? false, word("of"), d["later"] as? Bool ?? false)
        (c.folder, c.format, c.video) = (word("to"), word("format"), word("makes") == "video")
        // Called by another name: a video of an image is made, an image of an image is changed, and so is one tried with another model.
        if skill == .change, c.video { c.skill = .make }
        if skill == .make, !c.video, c.on != nil, c.on != .result { c.skill = .change }
        if skill == .change, c.on == nil { c.on = .shown }
        for key in ["steps", "guidance", "seed"] {
            // A seed is a whole number, past what `%g` writes in full.
            let value = key == "seed" ? (d[key] as? NSNumber).map(\.stringValue) ?? word(key) : word(key)
            if let value { c.settings.append([key, value]) }
        }
        if let lora = word("lora") { c.settings.append(["lora", lora, word("strength") ?? "on"]) }
        if skill == .crop && c.ratio == nil { throw .unreadable }
        return c
    }

    // MARK: Its commands

    /// **What `silicontrol` would be told**, each its arguments, for the `images` it works on. `folder`: where `save` writes. Empty: another way
    /// than a command (`make`, `change`).
    package static func commands(_ c: Call, images: [Int], folder: String = "") -> [[String]] {
        let names = images.map { "i\($0)" }
        switch c.skill {
        case .make, .change: return []
        case .crop: return names.map { ["crop", $0, "--ratio", c.ratio ?? "1:1"] }
        case .enlarge:
            guard c.detailed || c.factor != nil else { return names.map { ["enlarge", $0] } }
            return names.map { ["enlarge", $0, "--detailed"] + (c.factor.map { ["--factor", String($0)] } ?? []) }
        case .vary: return names.map { ["vary", $0, c.how == "strong" ? "strong" : "subtle"] + (c.count.map { ["--batch", String($0)] } ?? []) }
        case .again: return c.same ? names.map { ["again", $0] } : []
        case .star: return names.isEmpty ? [] : [["star"] + names + (c.off ? ["--off"] : [])]
        case .save: return names.isEmpty ? [] : [["save"] + names + [folder] + (c.format.map { ["--format", $0] } ?? [])]
        case .remove: return names.isEmpty ? [] : [["remove"] + names]
        case .undo: return [["undo"]]
        case .stop: return [[c.everything ? "clear" : "cancel"]]
        }
    }
}

extension Assistant.Call {
    /// As the writer would have written it, once read: what a control judges.
    package var told: [String: Any] {
        var o: [String: Any] = ["skill": skill.rawValue, "detailed": detailed, "off": off, "same": same, "later": later]
        switch on {
        case nil: break
        case .shown?: o["on"] = "shown"
        case .images(let n)?: o["on"] = n.count == 1 ? "i\(n[0])" : n.map { "i\($0)" }
        case .last(let n)?: o["on"] = "last \(n)"
        case .all?: o["on"] = "all"
        case .starred?: o["on"] = "starred"
        case .unstarred?: o["on"] = "unstarred"
        case .made(let model)?: o["on"] = "made by \(model)"
        case .result?: o["on"] = "result"
        case .named?: o["on"] = "named"
        }
        if skill == .stop { o["on"] = everything ? "queue" : "running" }
        if skill == .make { o["makes"] = video ? "video" : "image" }
        for (key, value) in [("ratio", ratio), ("how", how), ("to", folder), ("format", format), ("of", of)] { o[key] = value }
        (o["factor"], o["count"]) = (factor, count)
        for setting in settings {
            o[setting[0]] = setting[1]
            if setting.count > 2, setting[2] != "on" { o["strength"] = setting[2] }
        }
        return o
    }
}
