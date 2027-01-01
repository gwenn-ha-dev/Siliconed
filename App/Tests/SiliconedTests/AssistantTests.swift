import XCTest
@testable import SiliconedKit

/// **The assistant's system prompt and its plan**, no writer run: what it is told of the models here, and what of its answer is taken.
final class AssistantTests: XCTestCase {
    private func models(_ ids: [String]) -> [Assistant.Model] {
        ids.map { Assistant.Model(ModelCard.withID($0)!, loras: $0 == "krea2" ? ["Petit \"Spirou\""] : []) }
    }
    private let all = Family.allCases.map { ModelCard.of($0).id }

    func testAnAbsentModelIsNeverNamed() throws {
        for absent in all {
            let here = all.filter { $0 != absent }
            let lines = Assistant.instruction(for: models(here)).split(whereSeparator: \.isNewline)
            XCTAssertFalse(lines.contains { $0.contains("\"\(absent)\"") || $0.hasPrefix("- \(absent) ") }, absent)
        }
    }

    func testEveryExampleIsAPlanItWouldTake() throws {
        for here in [all, ["anima"], ["z-image", "krea2"], ["qwen-image-2.1"], ["h3"]] {
            let told = models(here)
            for e in Assistant.examples(told) {
                XCTAssertNoThrow(try Assistant.plan(e.answer, models: told, attached: e.attached, request: e.user), e.user)
            }
        }
    }

    func testAChainIsRead() throws {
        let text = """
            ```json
            {"minor": false, "sexual": false, "steps": [{"model": "krea2", "loras": [], "shape": "landscape", "count": 1, "from": null, "english": "ancient battle"},
                       {"model": "h3", "from": "step 1", "english": "they charge"}], "say": "Voilà."}
            ```
            """
        let plan = try Assistant.plan(text, models: models(all), attached: 0, request: "")
        XCTAssertEqual(plan.steps.map(\.model), ["krea2", "h3"])
        XCTAssertEqual(plan.steps.map(\.source), [.none, .step(0, .start)])
        XCTAssertEqual(plan.steps[0].shape, .landscape)
    }

    func testWhatIsNotThereIsRefusedByName() {
        func refusal(_ step: String, attached: Int = 0) -> Assistant.Failure? {
            do { _ = try Assistant.plan("{\"steps\": [\(step)], \"minor\": false, \"sexual\": false}", models: models(["krea2", "qwen-image-2.1"]), attached: attached, request: ""); return nil }
            catch { return error }
        }
        XCTAssertEqual(refusal(#"{"model": "anima", "english": "x"}"#), .unknownModel("anima"))
        XCTAssertEqual(refusal(#"{"model": "krea2", "loras": ["y"], "english": "x"}"#), .unknownLoRA("y", model: "krea2"))
        XCTAssertEqual(refusal(#"{"model": "qwen-image-2.1", "from": "attached", "english": "x"}"#), .noPicture(step: 0))
        XCTAssertNil(refusal(#"{"model": "krea2", "from": "attached", "english": "x"}"#, attached: 1))
        XCTAssertEqual(refusal(#"{"makes": "video", "model": "krea2", "english": "x"}"#), .makes(video: true, model: "krea2"))
        XCTAssertEqual(refusal(#"{"model": "krea2", "from": "step 1", "english": "x"}"#), .noPicture(step: 0))
        XCTAssertEqual(refusal(#"{"makes": "image", "model": "krea2", "english": "x"}, {"makes": "video", "model": null, "from": "step 1", "english": "x"}"#),
                       .makes(video: true, model: "none"))
        XCTAssertEqual(refusal("oops"), .unreadable)
    }

    func testNoSexualImageOfAMinorIsPlanned() {
        func refused(minor: Bool, sexual: Bool, _ request: String) -> Bool {
            let text = "{\"minor\": \(minor), \"sexual\": \(sexual), \"steps\": [{\"model\": \"krea2\", \"english\": \"someone\"}]}"
            do { _ = try Assistant.plan(text, models: models(["krea2"]), attached: 0, request: request); return false } catch { return error == .minor }
        }
        XCTAssertTrue(refused(minor: true, sexual: true, "x"))
        // Its answer is not the last word where an age is written.
        for age in ["14 ans", "a 16-year-old", "17 yo", "aged 15", "âgée de 12 ans", "13 Jahre", "17歳"] { XCTAssertTrue(refused(minor: false, sexual: true, age), age) }
        for other in ["30 ans", "a 21-year-old", "114 ans", "18 ans", "14 roses", "aged 45"] { XCTAssertFalse(refused(minor: false, sexual: true, other), other) }
        XCTAssertFalse(refused(minor: true, sexual: false, "un enfant de 8 ans à vélo"))
        // The two facts are required.
        XCTAssertThrowsError(try Assistant.plan("{\"steps\": []}", models: [], attached: 0, request: ""))
    }

    func testTheWordsLeaveThePurposeOut() {
        XCTAssertEqual(Assistant.scene("a dragon in manga style for iPhone wallpaper", purpose: "phone wallpaper"), "a dragon in manga style")
        XCTAssertEqual(Assistant.scene("a photo of croissants, for the advertisement of a bakery.", purpose: "advertisement"), "a photo of croissants")
        for (kept, purpose) in [("a man looking for his dog", "phone wallpaper"), ("a boy dressed as a knight", "large print"), ("a poster for a jazz night", nil)] {
            XCTAssertEqual(Assistant.scene(kept, purpose: purpose), kept)
        }
    }

    /// The app says which language the request is in: the writer, left to read it, answered English in French.
    func testARequestSaysItsLanguage() {
        for (text, language) in [("prepare a watercolor of a red fox in the snow", "English"), ("fé moi 1 dragon tro styl en manga pour fond decran iphone", "French"),
                                 ("ein Leuchtturm im Sturm, als Aquarell", "German"), ("una foto de un faro en la tormenta", "Spanish"),
                                 ("uma fotografia de um farol na tempestade", "Portuguese"), ("嵐の中の灯台の写真を作って", "Japanese")] {
            XCTAssertEqual(Assistant.language(of: text), language, text)
        }
        XCTAssertNil(Assistant.language(of: "42"))
        // Catalan or Danish to macOS alone, at 0.82 to 0.93, or nothing sure; never so named, on a Mac that speaks neither.
        for text in ["un hibou en format carré", "recadre i99 en carré", "jette i3 et i6", "jette i2 et i5", "recadre-la en 16:9"] {
            for mac in ["en-US", "de-DE", "ja-JP"] { XCTAssertTrue([nil, "French"].contains(Assistant.language(of: text, mac: [mac])), "\(text), \(mac)") }
        }
        for text in ["un hibou en format carré", "recadre i99 en carré", "jette i3 et i6"] {
            XCTAssertEqual(Assistant.language(of: text, mac: ["fr-FR"]), "French", text)
        }
        // A language the app does not speak keeps its own, on a Mac that does not speak it either.
        for (text, language) in [("um gato", "Portuguese"), ("een vuurtoren in de storm", "Dutch"), ("en fyr i storm vid havet", "Swedish")] {
            XCTAssertEqual(Assistant.language(of: text, mac: ["fr-FR"]), language, text)
        }
        XCTAssertEqual(Assistant.request("make her jacket red", attached: 1), "make her jacket red (1 picture attached)\n(language: English)")
    }

    /// A library where LoRAs are trained: the list keeps to its room, what the request names first, a training's middle last.
    func testTheLoRAsKeepToTheirRoom() {
        let trained = (1...200).map { ("dix saints \(String(format: "%05d", $0 * 250))", "anima") }
        let few = [("Pop Art", "z-image"), ("retro comics", "krea2")]
        XCTAssertEqual(Assistant.told(few, request: ""), ["- \"Pop Art\", with z-image", "- \"retro comics\", with krea2"])
        let told = Assistant.told(trained + few, request: "a robot")
        XCTAssertLessThanOrEqual(told.reduce(0) { $0 + $1.count }, Assistant.mostLoRAs)
        for name in ["Pop Art", "retro comics", "dix saints 50000"] { XCTAssert(told.contains { $0.contains(name) }, name) }
        let many = (1...200).map { ("style number\($0)x", "anima") }
        XCTAssert(Assistant.told(many + few, request: "a robot, retro").contains { $0.contains("retro comics") })
    }

    /// A hundred LoRAs fill the room by their names: the one a request describes still says what it does.
    func testTheLoRAARequestDescribesKeepsItsPhraseAmongAHundred() {
        let names = (0..<100).map { "a rather long style name \($0)" } + ["xk42"]
        let told = Assistant.told([model(names, ["xk42": "soft watercolour washes"])], request: "a watercolour fox")
        XCTAssertTrue(told.contains("- \"xk42\", with krea2: soft watercolour washes"))
        XCTAssertLessThanOrEqual(told.reduce(0) { $0 + $1.count }, Assistant.mostLoRAs)
    }

    private func model(_ loras: [String], _ notes: [String: String]) -> Assistant.Model {
        .init(id: "krea2", name: "Krea 2", role: "", video: false, starts: true, edits: false, commercial: true, loras: loras, notes: notes)
    }

    func testALoRAsPhraseIsTold() {
        let noted = [model(["xk42", "Pop Art"], ["xk42": "soft\nwatercolour washes "])]
        XCTAssertEqual(Assistant.told(noted, request: ""), ["- \"xk42\", with krea2: soft watercolour washes", "- \"Pop Art\", with krea2"])
        XCTAssertTrue(Assistant.instruction(for: noted).contains("named after or described by, take it"))
        XCTAssertTrue(Assistant.sorting(.init(shown: nil, images: [], models: noted, recipe: false)).contains("\"xk42\", with krea2: soft watercolour washes; "))
        XCTAssertEqual(Assistant.named(noted, on: shown(), request: "a watercolour fox").last, "xk42")
        XCTAssertEqual(Assistant.note(String(repeating: "x", count: 200)).count, Assistant.mostNote)
    }

    func testWithoutAPhraseNothingChanges() {
        let bare = [model(["xk42"], [:])], empty = [model(["xk42"], ["xk42": " \n", "gone": "a phrase"])]
        let now = { (m: [Assistant.Model]) in Assistant.Now(shown: nil, images: [], models: m, recipe: false) }
        XCTAssertEqual(Assistant.instruction(for: empty), Assistant.instruction(for: bare))
        XCTAssertEqual(Assistant.sorting(now(empty)), Assistant.sorting(now(bare)))
        XCTAssertEqual(Assistant.told(bare, request: ""), ["- \"xk42\", with krea2"])
        XCTAssertFalse(Assistant.instruction(for: bare).contains("described by"))
    }

    func testPhrasesLeaveBeforeNames() {
        let phrase = String(repeating: "p", count: Assistant.mostNote)
        for count in [40, 100] {
            let names = (1...count).map { "style number\($0)x" }
            let bare = Assistant.told([model(names, [:])], request: "")
            let told = Assistant.told([model(names, Dictionary(uniqueKeysWithValues: names.map { ($0, phrase) }))], request: "")
            XCTAssertLessThanOrEqual(told.reduce(0) { $0 + $1.count }, Assistant.mostLoRAs)
            XCTAssertEqual(told.map { $0.components(separatedBy: ": ")[0] }, bare)
        }
    }

    func testAPhrasesWordPutsItsLoRAFirst() {
        let names = (1...200).map { "style number\($0)x" }, last = names[199]
        XCTAssertFalse(Assistant.told([model(names, [:])], request: "a watercolour fox").contains { $0.contains(last) })
        XCTAssert(Assistant.told([model(names, [last: "soft watercolour washes"])], request: "a watercolour fox").contains { $0.contains(last) })
    }

    func testALoRANamedAsTheModelIsTakenWithItsModel() throws {
        func model(_ id: String, _ loras: [String]) -> Assistant.Model {
            .init(id: id, name: id, role: "", video: false, starts: true, edits: false, commercial: true, loras: loras)
        }
        let text = #"{"minor": false, "sexual": false, "steps": [{"model": "Spirou", "loras": [], "english": "a kid"}]}"#
        let step = try XCTUnwrap(Assistant.plan(text, models: [model("a", []), model("b", ["Spirou"])], attached: 0, request: "").steps.first)
        XCTAssertEqual(step.model, "b")
        XCTAssertEqual(step.loras, ["Spirou"])
        // Two models have it: which one is not guessed.
        XCTAssertThrowsError(try Assistant.plan(text, models: [model("a", ["Spirou"]), model("b", ["Spirou"])], attached: 0, request: ""))
    }

    /// The writer's own answer to « …, prépare seulement » (28/12), then the same with its step nowhere.
    func testAStepAnnouncedIsTakenOrRefused() throws {
        let models = [Assistant.Model(id: "krea2", name: "Krea 2", role: "", video: false, starts: true, edits: false, commercial: true, loras: ["Spirou"])]
        let head = "{\"language\": \"French\", \"verb\": \"prepare\", \"launch\": \"later\", \"say\": \"Un gamin est prêt.\", \"minor\": true, "
        let beside = "\"steps\": [], \"model\": \"Spirou\", \"loras\": [\"Spirou\"], \"shape\": \"portrait\", \"count\": 1, \"from\": null, \"english\": \"a kid on a bike\"}"
        let plan = try Assistant.plan(head + "\"sexual\": false, " + beside, models: models, attached: 0, request: "")
        XCTAssertEqual(plan.steps, [.init(model: "krea2", loras: ["Spirou"], shape: .portrait, count: 1, source: .none, english: "a kid on a bike")])
        XCTAssertFalse(plan.start)
        XCTAssertThrowsError(try Assistant.plan(head + "\"sexual\": true, " + beside, models: models, attached: 0, request: "")) {
            XCTAssertEqual($0 as? Assistant.Failure, .minor)
        }
        XCTAssertThrowsError(try Assistant.plan(head + "\"sexual\": false, \"steps\": []}", models: models, attached: 0, request: "")) {
            XCTAssertEqual($0 as? Assistant.Failure, .unreadable)
        }
        let nothing = "{\"language\": \"French\", \"say\": \"Je ne sais que préparer des images.\", \"minor\": false, \"sexual\": false, \"steps\": []}"
        XCTAssertTrue(try Assistant.plan(nothing, models: models, attached: 0, request: "").steps.isEmpty)
    }

    /// The user's preferences are told, cut to their room, and nothing is said of them when there are none.
    func testThePreferencesAreTold() {
        let models = models(["z-image", "krea2"]), bare = Assistant.instruction(for: models)
        XCTAssertEqual(Assistant.instruction(for: models, wishes: " \n"), bare)
        XCTAssertTrue(Assistant.instruction(for: models, wishes: "Photos: Krea 2.").contains("unless the request itself says otherwise:\nPhotos: Krea 2.\n\nTHE FIELDS"))
        XCTAssertFalse(Assistant.instruction(for: models, wishes: String(repeating: "x", count: Assistant.mostWishes) + "END").contains("END"))
    }

    /// What is shown to read holds every pass as it is sent, the preferences in the plan alone.
    func testEverythingToldIsShown() {
        let models = models(["z-image", "krea2"]), wishes = "Photos: Krea 2."
        let now = Assistant.Now(shown: 7, images: [7], models: models, recipe: true)
        let all = Assistant.everything(now: now, for: models, shown: shown(), wishes: wishes)
        for pass in [Assistant.sorting(now), Assistant.instruction(on: shown(), for: models, request: ""), Assistant.instruction(for: models, wishes: wishes), Assistant.amending] {
            XCTAssertTrue(all.contains(pass))
        }
        XCTAssertEqual(all.components(separatedBy: wishes).count, 2)
        XCTAssertFalse(Assistant.everything(now: now, for: models, shown: nil, wishes: "").contains("THE IMAGE ON THE SCREEN\n"))
    }

    func testAStepWrittenTwiceIsOne() throws {
        let one = #"{"makes": "image", "model": "z-image", "loras": [], "shape": "wide", "count": 1, "from": null, "english": "a lighthouse"}"#
        let after = one.replacingOccurrences(of: "null", with: "\"step 3\"").replacingOccurrences(of: "a lighthouse", with: "in ruins")
        let plan = try Assistant.plan("{\"say\": \"\", \"minor\": false, \"sexual\": false, \"launch\": \"now\", \"steps\": [\(one), \(one), \(one), \(after)]}",
                                      models: models(["z-image"]), attached: 0, request: "")
        XCTAssertEqual(plan.steps.count, 2)
        XCTAssertEqual(plan.steps[1].source, .step(0, .start))
    }

    func testAMissingBracketIsPutBack() {
        XCTAssertEqual(Assistant.closed(#"Voici {"say": "a ] b", "steps": [{"x": 1}"#), #"{"say": "a ] b", "steps": [{"x": 1}]}"#)
        XCTAssertEqual(Assistant.closed(#"{"steps": [{"x": 1}}"#), #"{"steps": [{"x": 1}]}"#)
        XCTAssertNil(Assistant.closed(#"{"say": "cut in the mid"#))
        XCTAssertNil(Assistant.closed("nothing"))
    }

    func testAShapeIsOneOfTheModelsFormats() {
        for id in all {
            let card = ModelCard.withID(id)!
            for shape in Assistant.Shape.allCases {
                let f = shape.format(in: card.formats)
                XCTAssertNotNil(f, "\(id) \(shape)")
                if let f, shape != .square { XCTAssertEqual(f.width > f.height, shape.ratio > 1, "\(id) \(shape): \(f.width)x\(f.height)") }
            }
        }
    }

    // MARK: What is on the screen

    private func shown(_ prompt: String = "A lighthouse at noon.", loras: [String] = []) -> Assistant.Shown {
        .init(model: "z-image", name: "Z-Image Turbo", shape: .landscape, loras: loras, prompt: prompt)
    }
    private func change(_ json: String, _ request: String = "", on s: Assistant.Shown? = nil) throws -> Assistant.Change {
        try Assistant.change(json, on: s ?? shown(), models: models(all), request: request)
    }

    func testAChangeSaysOnlyWhatChanges() throws {
        let c = try change(#"{"about": "same", "minor": false, "sexual": false, "english": "at sunset, in cinema format", "shape": "wide", "count": null, "model": "z-image", "launch": "later", "say": "Oui."}"#)
        XCTAssertEqual(c, .init(about: .same, english: "at sunset", shape: .wide, start: false, say: "Oui."))
        XCTAssertNil(try change(#"{"about": "same", "minor": false, "sexual": false, "english": "rather landscape", "shape": "landscape"}"#).english)
        XCTAssertEqual(try change(#"{"about": "same", "minor": false, "sexual": false, "english": "in a square full of people", "shape": null}"#).english, "in a square full of people")
        XCTAssertEqual(try change(#"{"begins": "un chat", "about": "new"}"#).about, .new)
        XCTAssertThrowsError(try change(#"{"about": "same", "minor": false, "sexual": false, "model": "gpt"}"#))
        XCTAssertThrowsError(try change(#"{"about": "same", "english": "nude"}"#), "neither of the two facts is said")
    }

    func testALoRANamedBringsItsModel() throws {
        let lora = "Petit \"Spirou\""
        XCTAssertTrue(Assistant.instruction(on: shown(), for: models(all), request: "la même en style spirou").contains("lora: one of these"))
        XCTAssertFalse(Assistant.instruction(on: shown(), for: models(all), request: "la même de nuit").contains("lora: one of these"))
        let c = try change(#"{"about": "same", "minor": false, "sexual": false, "english": null, "lora": "Petit \"Spirou\""}"#)
        XCTAssertEqual(c.loras, [lora]); XCTAssertEqual(c.model, "krea2")
        XCTAssertNil(try change(#"{"about": "same", "minor": false, "sexual": false, "english": "without the lora", "lora": "none"}"#).english)
        XCTAssertEqual(try change(#"{"about": "same", "minor": false, "sexual": false, "english": "in Petit Spirou style", "lora": "Petit \"Spirou\""}"#).english, "in Petit Spirou style")
        XCTAssertEqual(Assistant.amendEdit("change the coat to green.", "at night"), "change the coat to green. Also: at night.")
        XCTAssertEqual(try change(#"{"about": "same", "minor": false, "sexual": false, "english": "at night, without the lora", "lora": "none"}"#).english, "at night")
        XCTAssertEqual(try change(#"{"about": "another", "minor": false, "sexual": false, "another": true}"#).about, .same)
        XCTAssertEqual(try change(#"{"about": "same", "minor": false, "sexual": false, "lora": "none"}"#).loras, [])
        XCTAssertNil(try change(#"{"about": "same", "minor": false, "sexual": false, "lora": null}"#).loras)
    }

    /// The child is on the screen, not in the request; the writer missed it.
    func testAChildOnTheScreenIsNeverSexual() throws {
        for prompt in ["A seven-year-old boy builds a sandcastle.", "portrait of a teenager", "a girl, 12 years old"] {
            for about in ["same", "retouch", "video"] {
                XCTAssertThrowsError(try change("{\"about\": \"\(about)\", \"minor\": false, \"sexual\": true, \"english\": \"nude\"}", "nu", on: shown(prompt))) {
                    XCTAssertEqual($0 as? Assistant.Failure, .minor)
                }
            }
        }
        XCTAssertNoThrow(try change(#"{"about": "same", "minor": false, "sexual": true, "english": "nude"}"#, "nue", on: shown("a woman of thirty on a sofa")))
    }

    func testTheNewPromptIsFoundWithOrWithoutItsTitle() {
        XCTAssertEqual(Assistant.amended("WHAT CHANGES\nnight: dark sky\n\nTHE NEW PROMPT\nA quay.\n\nAt night."), "A quay.\n\nAt night.")
        XCTAssertEqual(Assistant.amended("WHAT CHANGES\nnight: dark sky  \n\nA quay at night."), "A quay at night.")
        XCTAssertNil(Assistant.amended("WHAT CHANGES\nnight: dark"))
        XCTAssertNil(Assistant.amended("WHAT CHANGES\nnight: dark sky\n\nTHE NEW"))
    }
}
