import XCTest
@testable import SiliconedKit

/// **A request sorted into the app's skills** (`AssistantSkills`): what is told, what is read, and the commands it comes to.
final class AssistantSkillsTests: XCTestCase {
    /// `request`: every figure these tests write.
    private func calls(_ done: String, _ request: String = "lora, 6, 12, 3.5, 0.6, 12345678901, later") throws -> [Assistant.Call] {
        try Assistant.sorted("{\"kind\": \"order\", \"do\": [\(done)], \"say\": \"Oui.\"}", request: request).calls
    }
    private func commands(_ done: String, _ images: [Int] = []) throws -> [[String]] {
        try calls(done).flatMap { Assistant.commands($0, images: images, folder: "/d") }
    }

    func testEveryExampleIsOneItWouldTake() throws {
        for e in Assistant.sortingExamples { XCTAssertNoThrow(try Assistant.sorted(e.answer, request: e.user), e.user) }
        let now = Assistant.Now(shown: 7, images: [2, 1, 7], models: [], recipe: true)
        let told = Assistant.sorting(now)
        XCTAssertTrue(told.contains("On the screen: i7. In the gallery: i1, i2, i7, and no other."))
        for skill in Assistant.Skill.allCases { XCTAssertTrue(told.contains("\n\(skill.rawValue): ")) }
        XCTAssertTrue(Assistant.sorting(.init(shown: nil, images: Array(1...40), models: [], recipe: false)).contains("On the screen: no image. In the gallery: 40 images, i1 to i40"))
    }

    /// Every command is one `silicontrol` reads.
    func testItsCommandsAreSilicontrols() throws {
        XCTAssertEqual(try commands(#"{"skill": "remove", "on": "unstarred"}"#, [3, 1]), [["remove", "i3", "i1"]])
        XCTAssertEqual(try commands(#"{"skill": "crop", "on": "all", "ratio": "16:9"}"#, [2, 1]), [["crop", "i2", "--ratio", "16:9"], ["crop", "i1", "--ratio", "16:9"]])
        XCTAssertEqual(try commands(#"{"skill": "enlarge", "on": "i7", "detailed": true, "factor": 4}"#, [7]), [["enlarge", "i7", "--detailed", "--factor", "4"]])
        XCTAssertEqual(try commands(#"{"skill": "enlarge", "on": "shown", "detailed": false}"#, [7]), [["enlarge", "i7"]])
        XCTAssertEqual(try commands(#"{"skill": "save", "on": "starred", "to": "desktop", "format": "jpeg"}"#, [7]), [["save", "i7", "/d", "--format", "jpeg"]])
        XCTAssertEqual(try commands(#"{"skill": "stop", "on": "queue"}, {"skill": "stop", "on": "running"}"#), [["clear"], ["cancel"]])
        // What waits is lost for good: only when it is said.
        XCTAssertEqual(try commands(#"{"skill": "stop", "on": null}"#), [["cancel"]])
        XCTAssertThrowsError(try Assistant.sorted(#"{"do": [{"skill": "star", "on": [2, 9]}], "say": ""}"#, request: ""))
        XCTAssertEqual(try commands(#"{"skill": "remove", "on": "unstarred"}"#), [], "no image, no command")
    }

    func testWhatItIsAskedOn() throws {
        func target(_ on: String) throws -> Assistant.Target? { try calls("{\"skill\": \"star\", \"on\": \(on)}").first?.on }
        XCTAssertEqual(try target("null"), .shown)
        XCTAssertEqual(try target("\"result\""), .shown, "nothing was done before")
        XCTAssertEqual(try target("\"last 3\""), .last(3))
        XCTAssertEqual(try target("\"i12\""), .images([12]))
        XCTAssertEqual(try target("[\"i3\", \"i6\"]"), .images([3, 6]))
        XCTAssertThrowsError(try target("[\"i3\", \"ugly\"]"))
        XCTAssertEqual(try target("\"made by krea2\""), .made(by: "krea2"))
    }

    /// « Star the cat »: said of the images a skill works on, and of nothing else.
    func testAnImageToldByWhatItShowsIsNotLookedFor() throws {
        func named(_ done: String) throws -> Bool { try Assistant.sorted("{\"do\": [\(done)], \"say\": \"\"}", request: "6").named }
        XCTAssertTrue(try named(#"{"skill": "star", "on": "named"}"#))
        XCTAssertTrue(try named(#"{"skill": "crop", "on": "shown", "ratio": "1:1"}, {"skill": "remove", "on": "named"}"#))
        XCTAssertTrue(try named(#"{"skill": "make", "on": "named", "makes": "video"}"#))
        XCTAssertFalse(try named(#"{"skill": "star", "on": "shown"}"#))
    }

    func testAVideoOfAnImageIsMade() throws {
        let call = try XCTUnwrap(calls(#"{"skill": "change", "on": "i5", "makes": "video"}"#).first)
        XCTAssertEqual(call.skill, .make)
        XCTAssertEqual(call.on, .images([5]))
    }

    /// One plan reads the whole request: what is made or changed after the first is its own, the rest stays.
    func testOnePlanWritesAll() throws {
        let read = try calls(#"{"skill": "make", "on": null, "makes": "image"}, {"skill": "change", "on": "result"}, {"skill": "save", "on": "result"}"#)
        XCTAssertEqual(read.map(\.skill), [.make, .save])
        XCTAssertEqual(try calls(#"{"skill": "make", "on": "shown", "makes": "image"}"#).map(\.skill), [.change])
        XCTAssertEqual(try commands(#"{"skill": "again", "on": "i2", "same": true}"#, [2]), [["again", "i2"]])
    }

    /// The plan reads the subject alone when something else is asked beside it, and the whole request otherwise.
    func testTheSubjectIsReadAlone() throws {
        let make = #"{"skill": "make", "on": null, "makes": "image", "of": "a lighthouse", "later": true}"#
        let beside = try XCTUnwrap(calls(make.dropLast() + #", "steps": 6}"#).first)
        XCTAssertEqual(beside.of, "a lighthouse")
        XCTAssertTrue(beside.later)
        XCTAssertNil(try calls(make).first?.of)
        XCTAssertNil(try calls(make + #", {"skill": "change", "on": "result", "of": "in ruins"}, {"skill": "star", "on": "result"}"#).first?.of)
    }

    /// The settings said of an image are its own, whichever of the written ones they came in; with none to make, nothing is set.
    func testSettingsAreTheImagesOwn() throws {
        let read = try calls(#"{"skill": "make", "on": null, "makes": "image", "of": "a lighthouse", "steps": 6}"#)
        XCTAssertEqual(read.map(\.skill), [.make])
        XCTAssertEqual(read.first?.settings, [["steps", "6"]])
        XCTAssertEqual(read.first?.of, "a lighthouse")
        let two = try calls(#"{"skill": "make", "on": null, "steps": 6}, {"skill": "change", "on": "result", "guidance": 3.5}, {"skill": "star", "on": "result"}"#)
        XCTAssertEqual(two.map(\.settings), [[["steps", "6"], ["guidance", "3.5"]], []])
        XCTAssertEqual(try calls(#"{"skill": "star", "on": "shown", "steps": 6}"#).first?.settings, [])
    }

    /// The size and the solver are read in the request, whatever the writer made of it.
    func testTheAppReadsTheSizeAndTheSolver() throws {
        let make = #"{"skill": "make", "on": null, "makes": "image", "of": "un phare en 1536 × 1024"}"#
        let read = try calls(make, "un phare en 1536 × 1024")
        XCTAssertEqual(read.map(\.skill), [.make])
        XCTAssertEqual(read.first?.settings, [["size", "1536x1024"]])
        XCTAssertEqual(read.first?.of, "un phare")
        XCTAssertEqual(try calls(#"{"skill": "make", "on": null, "steps": 8}"#, "832 mal 1216, 8 steps, dpm++ 2m").first?.settings, [["steps", "8"], ["size", "832x1216"], ["solver", "dpmpp-2m"]])
        // A size or a solver alone, with no image to make, is out of its field.
        XCTAssertEqual(try calls("", "règle la taille sur 1536x1024"), [])
        XCTAssertEqual(try calls(#"{"skill": "crop", "on": "shown", "ratio": "1:1"}"#, "crop it to 1024x1024").map(\.skill), [.crop])
        for (request, solver) in [("remets le solveur euler", "euler"), ("use the Euler a sampler", "euler-ancestral"), ("euler ancestral", "euler-ancestral"), ("UniPC", "unipc")] {
            XCTAssertEqual(Assistant.settings(saidIn: request), [["solver", solver]], request)
        }
        for request in ["un portrait d'Euler", "un hibou en format carré", "en 16:9", "Euler a un chat", "2 by 4"] { XCTAssertEqual(Assistant.settings(saidIn: request), [], request) }
        for command in [["size", "1536x1024"], ["solver", "dpmpp-2m"]] { if case .failure(let e) = SetOrder.parse(command) { XCTFail("\(e)") } }
    }

    /// The writer reads neither, unless they are what the request is about; no figure of a size is taken for another setting.
    func testTheWriterReadsNoSize() throws {
        for (request, read) in [("un phare sous l'orage en 1536 × 1024", "un phare sous l'orage"), ("a cat on a roof, 768 by 1344 pixels, 8 steps", "a cat on a roof, 8 steps"),
                                ("1280×720で桜の下の猫を描いて", "桜の下の猫を描いて"), ("un phare dans la brume avec dpm++ 2m", "un phare dans la brume"),
                                ("un portrait d'Euler", "un portrait d'Euler"), ("règle la taille sur 1536 × 1024", "règle la taille sur 1536 × 1024"),
                                ("passe le solveur sur unipc", "passe le solveur sur unipc"), ("1536x1024", "1536x1024")] { XCTAssertEqual(Assistant.toSort(request), read) }
        XCTAssertEqual(try calls(#"{"skill": "make", "on": null, "steps": 1024, "guidance": 1536}"#, "a fox, set the size to 1024x1536").first?.settings, [["size", "1024x1536"]])
        XCTAssertEqual(try calls(#"{"skill": "crop", "on": "shown", "ratio": "1536:1024"}"#, "règle la taille sur 1536 × 1024"), [])
        XCTAssertEqual(try calls(#"{"skill": "change", "on": "shown", "of": "la même avec le solveur dpmpp-2m"}"#, "la même avec le solveur dpmpp-2m").first?.of, "la même")
    }

    /// An image is held back, and a seed kept, only where the request says so.
    func testAnImageWaitsOnlyWhenAsked() throws {
        let make = #"{"skill": "make", "on": null, "later": true, "seed": "same"}"#
        for request in ["cinq hiboux sur une branche", "a fox in the snow", "ein Fuchs im Schnee", "雪の中の狐"] {
            let read = try calls(make, request)
            XCTAssertEqual(read.map(\.skill), [.make], request)
            XCTAssertEqual(read.last?.later, false, request)
        }
        for request in ["prépare un hibou", "get a fox ready", "a fox, I will launch it", "un château, je lancerai moi-même", "bereite einen Fuchs vor, starte nicht", "狐を準備して"] {
            XCTAssertEqual(try calls(make, request).last?.later, true, request)
        }
        XCTAssertEqual(try calls(make, "a fox, keep the same seed").first?.settings, [["seed", "same"]])
        XCTAssertTrue(Assistant.asked(on: "make it winter", of: "make it winter in 1344x768 please", interface: "fr").hasSuffix("(language: English)"))
    }

    /// What nobody asked for is not set.
    func testASettingOfItsOwnMakingIsLeftOut() throws {
        let make = #"{"skill": "make", "on": null, "steps": 20, "guidance": 7.5, "lora": "flat_color", "strength": 0.8}"#
        XCTAssertEqual(try calls(make, "un chat en vingt étapes").first?.settings, [["steps", "20"]])
        XCTAssertEqual(try calls(make, "twenty steps, flat color at 80%").first?.settings, [["steps", "20"], ["lora", "flat_color", "0.8"]])
        XCTAssertEqual(try calls(make, "ajoute la LoRA, guidage 7,5").first?.settings, [["guidance", "7.5"], ["lora", "flat_color", "on"]])
        XCTAssertEqual(try calls(make, "un chat").first?.settings, [])
        for (language, words) in [("de", "zwanzig Schritte"), ("es", "veinte pasos"), ("it", "venti passi"), ("ja", "二十ステップ"), ("zh", "二十步")] {
            XCTAssertTrue(Assistant.says(words, ["steps", "20"]), language)
        }
    }

    /// A target or a skill of its own making: nothing is done, of the others either.
    func testWhatIsNotThereIsRefused() {
        for done in [#"{"skill": "remove", "on": "downloads"}"#, #"{"skill": "uninstall", "on": null}"#, #"{"skill": "star", "on": "shown"}, {"skill": "remove", "on": "ugly"}"#,
                     #"{"skill": "crop", "on": "all"}"#, #"{"skill": "show", "on": "starred"}"#, #"{"skill": "set", "on": null, "steps": 6}"#, #"{"skill": "answer", "on": null}"#, #"{"skill": "star", "on": "last 0"}"#] {
            XCTAssertThrowsError(try calls(done), done)
        }
        XCTAssertThrowsError(try Assistant.sorted("nothing", request: ""))
    }

    /// The one way to say a request is out of its field: no skill, whatever it says.
    func testOutOfItsFieldIsNoSkill() throws {
        XCTAssertEqual(try Assistant.sorted(#"{"kind": "question", "do": [], "say": "Sure."}"#, request: "how do I add a LoRA?").calls, [])
    }
}
