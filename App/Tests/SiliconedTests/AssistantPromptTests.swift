import AppKit
import SwiftUI
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

extension OneAtATime {
/// **The assistant's prompt** (`AssistantModel`, `AppState+Assistant`), a writer of the test's in the engine's place: what it does to the
/// line, when it goes, what it keeps.
@MainActor @Suite(.serialized) final class AssistantPromptTests {
    typealias Window = LineRecipeTests.Window

    private var asked: [WriterGesture.Order] = []
    private var answer: WriterGesture.Events.Continuation?
    private let engine = WriterGesture.shared.write
    private let assistant = AssistantModel()

    init() {
        assistant.farewell = .milliseconds(30)
        WriterGesture.shared.write = { [weak self] order, _, _ in
            let (stream, continuation) = WriterGesture.Events.makeStream()
            self?.asked.append(order)
            self?.answer = continuation
            return stream
        }
    }

    isolated deinit {
        WriterGesture.shared.write = engine
        UserDefaults.standard.removeObject(forKey: "assistant")
    }

    private func window() throws -> Window {
        let w = Window(), app = w.app
        app.readySet = ["z-image", "anima"]
        app.missing = nil
        app.occupancyReads += 1
        app.hasWriter = true
        app.assistantOn = true
        w.undo.groupsByEvent = true
        try w.image(1, "a quay")
        return w
    }

    private func until(_ what: String, _ holds: () -> Bool) async throws {
        for _ in 0..<400 where !holds() { try await Task.sleep(for: .milliseconds(5)) }
        #expect(holds(), "\(what)")
    }

    /// The writer's next answer, once it is asked for the `n`th time.
    private func writes(_ n: Int, _ text: String) async throws {
        try await until("asked \(n)") { self.asked.count == n && self.answer != nil }
        answer?.yield(.text(text))
        answer?.yield(.finished(text: text, tokens: 9))
        answer = nil
    }

    /// The request is sorted into these skills first.
    private func sorts(_ done: String, say: String = "Voilà.") async throws {
        try await until("sorted") { self.asked.count == 1 && self.answer != nil }
        #expect(asked[0].planning?.contains("THE SKILLS") == true)
        answer?.yield(.finished(text: "{\"kind\": \"order\", \"do\": [\(done)], \"say\": \"\(say)\"}", tokens: 9))
        (answer, asked) = (nil, [])
    }
    private func elsewhere() async throws { try await sorts(#"{"skill": "make", "on": null, "makes": "image"}"#) }
    private func changes() async throws { try await sorts(#"{"skill": "change", "on": "shown"}"#) }

    private static func change(_ about: String, _ fields: String, start: Bool = true) -> String {
        "{\"about\": \"\(about)\", \"minor\": false, \"sexual\": false, \(fields), \"launch\": \"\(start ? "now" : "later")\", \"say\": \"Voilà.\"}"
    }

    /// « La même de nuit »: the prompt alone, the seed kept; what it lists first is not seen in the line.
    @Test func theSameChangedKeepsAllTheRest() async throws {
        let w = try window(), app = w.app
        let before = app.line
        ask(w, "la même de nuit, je lancerai")
        try await changes()
        try await writes(1, Self.change("same", #""english": "at night""#, start: false))
        try await until("the prompt is asked") { self.asked.count == 2 && self.answer != nil }
        #expect(asked[1].text?.contains("a quay") == true && asked[1].text?.hasSuffix("at night") == true)
        answer?.yield(.text("WHAT CHANGES\nnight: no sun"))
        try await Task.sleep(for: .milliseconds(30))
        #expect(app.rewriting?.text == "")
        try await writes(2, "WHAT CHANGES\nnight: no sun\n\nTHE NEW PROMPT\na quay at night")
        try await until("done") { !self.assistant.works }
        var wanted = before
        (wanted.prompt, wanted.seedChoice) = ("a quay at night", .same)
        #expect(app.line == wanted && app.line.seed == 7 && !app.busy)
        #expect(app.lineState.saysNew, "a new image, begun from it")
        #expect(assistant.thread.last?.answer == "Voilà.")
    }

    /// « Passe en portrait »: nothing is written but the answer.
    @Test func aShapeAloneWritesNoPrompt() async throws {
        let w = try window(), app = w.app
        ask(w, "passe en portrait")
        try await changes()
        try await writes(1, Self.change("same", #""english": null, "shape": "portrait""#, start: false))
        try await until("done") { !self.assistant.works }
        #expect(asked.count == 1 && app.prompt == "a quay" && app.identifier == "z-image" && app.format.width < app.format.height)
        #expect(app.seedChoice == .same && app.seed == 7)
    }

    /// « Quatre autres »: other seeds, the rest as it is.
    @Test func othersDrawTheirSeed() async throws {
        let w = try window(), app = w.app
        ask(w, "quatre autres")
        try await changes()
        try await writes(1, Self.change("same", #""english": null, "count": 4, "another": true"#, start: false))
        try await until("done") { !self.assistant.works }
        #expect(app.batch == 4 && app.seedChoice == .random && app.prompt == "a quay")
    }

    /// « Enlève le chapeau »: here nothing changes a picture, so the image is made again; a video is planned, the image attached.
    @Test func aPictureGoesToThePlan() async throws {
        let w = try window(), app = w.app
        ask(w, "enlève le bateau")
        try await changes()
        try await writes(1, Self.change("retouch", #""english": "remove the boat""#, start: false))
        try await until("amended") { self.asked.count == 2 }
        #expect(asked[1].text?.hasSuffix("remove the boat") == true)
        assistant.stop()
        try await until("stopped") { !self.assistant.works }
        #expect(app.prompt == "a quay" && app.lineState.untouched)
        asked = []
        assistant.draft = "anime-la"
        assistant.submit(app)
        try await sorts(#"{"skill": "make", "on": "shown", "makes": "video"}"#)
        try await until("planned") { self.asked.count == 1 }
        #expect(asked[0].text?.contains("(1 picture attached)") == true)
        assistant.stop()
        try await until("stopped") { !self.assistant.works }
    }

    /// A picture brought is not sorted, goes to the plan attached, and comes back with its request on ⌘.; closing forgets it.
    @Test func aPictureBroughtGoesStraightToThePlan() async throws {
        let w = try window(), app = w.app
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).png")
        try #require(app.history.first).png.write(to: file)
        defer { try? FileManager.default.removeItem(at: file) }
        assistant.show(app)
        await assistant.attach(.file(file), app).value
        #expect(assistant.picture?.image.name == file.lastPathComponent && assistant.notice == nil)
        assistant.draft = "enlève le chapeau"
        assistant.submit(app)
        #expect(assistant.picture == nil && assistant.thread.last?.vignette != nil)
        try await until("planned") { self.asked.count == 1 && self.answer != nil }
        #expect(asked[0].planning?.contains("THE SKILLS") == false && asked[0].text?.contains("(1 picture attached)") == true)
        assistant.stop()
        try await until("stopped") { !self.assistant.works }
        #expect(assistant.draft == "enlève le chapeau" && assistant.picture?.image.name == file.lastPathComponent)
        assistant.close()
        assistant.show(app)
        #expect(assistant.draft.isEmpty && assistant.picture == nil)
    }

    /// The last brought takes the place; what cannot be read is said, and takes none.
    @Test func oneReadablePictureTheLast() async throws {
        let w = try window(), app = w.app
        let png = try #require(app.history.first).png
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).png")
        try png.write(to: file)
        defer { try? FileManager.default.removeItem(at: file) }
        assistant.show(app)
        await assistant.attach(.png(png), app).value
        #expect(assistant.picture?.bytes == png)
        await assistant.attach(.file(file), app).value
        let kept = try #require(assistant.picture)
        #expect(kept.image.name == file.lastPathComponent)
        await assistant.attach(.file(URL(fileURLWithPath: "/nowhere/notes.txt")), app).value
        #expect(assistant.picture?.image.id == kept.image.id && assistant.notice?.contains("notes.txt") == true)
        assistant.removePicture()
        #expect(assistant.picture == nil)
    }

    private func ask(_ w: Window, _ words: String) {
        assistant.show(w.app)
        assistant.draft = words
        assistant.submit(w.app)
    }

    private static func plan(start: Bool, _ steps: String...) -> String {
        "{\"say\": \"Voilà.\", \"minor\": false, \"sexual\": false, \(steps.isEmpty ? "" : "\"launch\": \"\(start ? "now" : "later")\", ")\"steps\": [\(steps.joined(separator: ", "))]}"
    }
    private static let lighthouse = #"{"makes": "image", "model": "anima", "loras": [], "shape": "portrait", "count": 1, "from": null, "english": "a lighthouse"}"#

    @Test func onlyPreparedTheLineIsSetAndItGoes() async throws {
        let w = try window(), app = w.app
        WriterGesture.shared.wishes = "Toujours en tempête."
        defer { WriterGesture.shared.wishes = "" }
        ask(w, "prépare un phare")
        #expect(assistant.open && assistant.works && assistant.draft.isEmpty && assistant.shown.count == 1)
        #expect(app.prompt == "a quay")
        try await elsewhere()
        try await writes(1, Self.plan(start: false, Self.lighthouse))
        #expect(asked[0].planning?.contains("Toujours en tempête.") == true)
        try await until("the prompt comes in the line") { app.rewriting != nil }
        #expect(app.prompt == "a quay" && app.identifier == "z-image", "nothing changed yet")
        #expect(assistant.doing == .writing && app.blocker == AppState.promptBeingWritten)
        try await writes(2, "A lighthouse in a storm.")
        try await until("done") { !self.assistant.works }
        #expect(app.prompt == "A lighthouse in a storm." && app.identifier == "anima" && app.rewriting == nil)
        #expect(app.outputFormat.width < app.outputFormat.height)
        #expect(!app.busy, "prepared, not launched")
        #expect(assistant.thread.last?.answer == "Voilà.")
        try await until("it goes") { !self.assistant.open }
        #expect(!assistant.waits)
    }

    /// Asked for now, it goes through « Generate »: here the test's library holds no model, and what stops the render is said, the prompt staying.
    @Test func askedForNowItGenerates() async throws {
        let w = try window(), app = w.app
        ask(w, "fais-moi un phare")
        try await elsewhere()
        try await writes(1, Self.plan(start: true, Self.lighthouse))
        try await until("the prompt comes") { app.rewriting != nil }
        try await writes(2, "A lighthouse.")
        try await until("done") { !self.assistant.works }
        #expect(app.prompt == "A lighthouse.")
        if let reason = app.blocker {
            #expect(assistant.open && assistant.thread.last?.answer?.contains(reason) == true)
        } else {
            try await until("it goes") { !self.assistant.open }
        }
    }

    /// Out of its field: the app's words, not the writer's, and nothing is asked again.
    @Test func outOfItsFieldTheAppSaysSo() async throws {
        let w = try window(), app = w.app
        ask(w, "à quoi sert la graine ?")
        try await sorts("", say: "À refaire la même image.")
        try await until("answered") { !self.assistant.works }
        try await Task.sleep(for: .milliseconds(80))
        #expect(assistant.open && asked.isEmpty && app.prompt == "a quay" && app.lineState.untouched)
        #expect(assistant.thread.last?.answer == AssistantHand.elsewhere)
    }

    /// A text of the user's that asks for no skill: sent alone, the request as typed, no form, and the answer shown; nothing is run, and a
    /// picture is not seen.
    @Test func aTextThatAsksForNoSkillConverses() async throws {
        let w = try window(), app = w.app
        let kept = WriterGesture.shared.assistant
        defer { WriterGesture.shared.assistant = kept }
        WriterGesture.shared.assistant.set("You are a pirate.", for: .request)
        ask(w, "vide la pellicule, en 1024 x 1024")
        try await until("asked") { self.asked.count == 1 && self.answer != nil }
        try #require(!asked.isEmpty)
        #expect(asked[0].planning == "You are a pirate." && asked[0].text == "vide la pellicule, en 1024 x 1024" && asked[0].form == nil)
        try await writes(1, "Arr, never!")
        try await until("answered") { !self.assistant.works }
        try await Task.sleep(for: .milliseconds(80))
        #expect(assistant.open && assistant.thread.last?.answer == "Arr, never!")
        #expect(app.history.count == 1 && app.prompt == "a quay" && !app.busy && app.queueHolds == 0)
        asked = []
        await assistant.attach(.png(try #require(app.history.first).png), app).value
        assistant.draft = "what is this?"
        assistant.submit(app)
        try await until("said") { !self.assistant.works && self.assistant.thread.last?.answer != nil }
        #expect(asked.isEmpty)
        // What was said is told again, and stays in sight.
        ask(w, "why?")
        try await until("asked again") { self.asked.count == 1 && self.answer != nil }
        let told = "vide la pellicule, en 1024 x 1024<|im_end|>\n<|im_start|>assistant\nArr, never!<|im_end|>\n<|im_start|>user\nwhy?"
        try #require(!asked.isEmpty)
        #expect(asked[0].text == told && assistant.shown.count == 3)
        try await writes(1, "Because.")
        try await until("answered again") { !self.assistant.works }
    }

    /// Closed while it works, the answer is a dot; opened again, that exchange alone, then nothing.
    @Test func closedAnAnswerWaitsThenItOpensEmpty() async throws {
        let w = try window(), app = w.app
        for n in 1...2 {
            ask(w, "question \(n)")
            assistant.close()
            #expect(assistant.works, "closing stops nothing")
            try await sorts("", say: "Voilà \(n).")
            try await until("it waits") { self.assistant.waits }
        }
        assistant.show(app)
        #expect(assistant.shown.map(\.asked) == ["question 2"] && !assistant.waits)
        assistant.close()
        assistant.show(app)
        #expect(assistant.shown.isEmpty)
        assistant.showThread()
        #expect(assistant.shown.count == 2)
    }

    @Test func stoppedNothingChangesAndTheRequestIsBack() async throws {
        let w = try window(), app = w.app
        ask(w, "un phare")
        try await elsewhere()
        try await writes(1, Self.plan(start: true, Self.lighthouse))
        try await until("the prompt comes") { app.rewriting != nil && self.answer != nil }
        assistant.stop()
        try await until("stopped") { !self.assistant.works }
        #expect(app.prompt == "a quay" && app.identifier == "z-image" && app.rewriting == nil && app.lineState.untouched && app.problem == nil)
        #expect(assistant.open && assistant.draft == "un phare" && assistant.thread.isEmpty && !WriterGesture.shared.running)
    }

    /// The line typed in while its prompt comes: it is the user's, and the assistant lets go of it.
    @Test func aPromptChangedMeanwhileIsKept() async throws {
        let w = try window(), app = w.app
        ask(w, "un phare")
        try await elsewhere()
        try await writes(1, Self.plan(start: true, Self.lighthouse))
        try await until("the prompt comes") { app.rewriting != nil }
        app.prompt = "a quay at night"
        try await until("stopped") { !self.assistant.works }
        #expect(app.prompt == "a quay at night" && app.identifier == "z-image")
    }

    @Test(arguments: [false, true]) func severalStepsWaitForReturn(closed: Bool) async throws {
        let w = try window(), app = w.app
        ask(w, "un phare, puis un autre d'après lui")
        try await elsewhere()
        try await writes(1, Self.plan(start: true, Self.lighthouse, Self.lighthouse.replacingOccurrences(of: "null", with: "\"step 1\"")))
        try await writes(2, "A lighthouse.")
        try await writes(3, "Another.")
        try await until("done") { !self.assistant.works }
        #expect(assistant.open && assistant.thread.last?.steps.count == 2 && assistant.thread.last?.hint != nil && !app.busy)
        #expect(app.prompt == "A lighthouse.")
        #expect(app.blocker == nil)
        assistant.submit(app)
        #expect(assistant.thread.last?.hint == nil, "Return took it")
        // The test's library holds no model: the first step is refused, and that is said where it was announced. Closed by then, a dot.
        if closed { assistant.close() }
        try await until("refused") { self.assistant.thread.last?.steps.map(\.state) == [.failed, .waiting] }
        try await Task.sleep(for: .milliseconds(80))
        #expect(assistant.open != closed && assistant.waits == closed && app.queueHolds == 0)
        assistant.show(app)
        #expect(assistant.shown.count == 1 && assistant.thread.last?.answer?.hasPrefix("Voilà.\n") == true)
    }

    /// Another prompt typed in the line while the steps waited: Return renders nothing, and says so.
    @Test func stepsForAnotherPromptAreNotRendered() async throws {
        let w = try window(), app = w.app
        ask(w, "un phare, puis le même la nuit")
        try await elsewhere()
        try await writes(1, Self.plan(start: true, Self.lighthouse, Self.lighthouse.replacingOccurrences(of: "null", with: "\"step 1\"")))
        try await writes(2, "A lighthouse.")
        try await writes(3, "Another.")
        try await until("done") { !self.assistant.works }
        app.prompt = "my own words"
        assistant.submit(app)
        #expect(assistant.thread.last?.answer == "Voilà.\n" + AppState.changedSince && assistant.thread.last?.hint == nil)
        #expect(assistant.open && !app.busy && app.prompt == "my own words")
    }

    /// Asked while an image renders: taken at once, answered once it is done, what waits held meanwhile; ⌘. takes it back.
    @Test func whileAnImageRendersItWaitsForItsEnd() async throws {
        let w = try window(), app = w.app
        app.currentJob = LineRecipeTests.job(4, "a dune")
        ask(w, "un phare")
        #expect(assistant.doing == .waiting && assistant.draft.isEmpty && assistant.notice == nil && app.queueHolds == 1)
        assistant.stop()
        try await until("taken back") { !self.assistant.works && app.queueHolds == 0 }
        #expect(assistant.draft == "un phare" && asked.isEmpty)
        assistant.submit(app)
        app.file = [LineRecipeTests.job(5, "a cliff")]
        try await Task.sleep(for: .milliseconds(120))
        #expect(asked.isEmpty)
        app.currentJob = nil
        app.next()
        #expect(app.currentJob == nil && app.file.count == 1, "the next image waits for the writer")
        try await elsewhere()
        try await writes(1, Self.plan(start: false))
        app.file = []
        try await until("answered") { !self.assistant.works && app.queueHolds == 0 }
        #expect(assistant.thread.last?.answer == "Voilà.")
    }

    // MARK: The skills that are commands

    /// Done at once, and what was done is what is said — not what the writer announced.
    @Test func starsAreDoneAtOnce() async throws {
        let w = try window(), app = w.app
        _ = try entry(w, 2); _ = try entry(w, 3)
        ask(w, "étoile les deux dernières")
        try await sorts(#"{"skill": "star", "on": "last 2"}"#, say: "Tout est effacé.")
        try await until("done") { !self.assistant.works }
        #expect(app.history.filter(app.isStarred).map(\.ordinal).sorted() == [2, 3])
        let said = try #require(assistant.thread.last?.answer)
        #expect(said.contains("i2, i3") && !said.contains("effacé"))
        #expect(app.queueHolds == 0)
        try await until("it goes") { !self.assistant.open }
    }

    /// « A star on the lighthouse » went to the image on the screen (28/12): nothing is done, and it is said.
    @Test func anImageToldByWhatItShowsIsAskedFor() async throws {
        let w = try window(), app = w.app
        try w.image(2, "a lighthouse")
        ask(w, "crop this one, then a star on the lighthouse")
        try await sorts(#"{"skill": "crop", "on": "shown", "ratio": "1:1"}, {"skill": "star", "on": "named"}"#)
        try await until("said") { !self.assistant.works }
        #expect(!app.history.contains(where: app.isStarred) && app.history.count == 2)
        #expect(assistant.open && assistant.thread.last?.answer == AssistantHand.unseen)
    }

    /// Nothing leaves the gallery before Return, nor an image starred or come since; ⌘Z brings them back.
    @Test func whatIsRemovedWaitsForReturn() async throws {
        let w = try window(), app = w.app
        let kept = try entry(w, 2), late = try entry(w, 3)
        app.star([kept], on: true)
        ask(w, "purge les images sans étoile")
        try await sorts(#"{"skill": "remove", "on": "unstarred"}"#)
        try await until("it waits") { !self.assistant.works }
        #expect(app.history.count == 3 && assistant.open && assistant.thread.last?.hint?.contains("i1, i3") == true)
        app.star([late], on: true)
        _ = try entry(w, 4)
        assistant.submit(app)
        try await until("removed") { !self.assistant.works }
        #expect(app.history.map(\.ordinal).sorted() == [2, 3, 4])
        #expect(assistant.thread.last?.answer?.contains("i1") == true && assistant.thread.last?.hint == nil)
        app.undoManager?.undo()
        #expect(app.history.count == 4)
    }

    /// « Une autre »: the same recipe under a new seed, without a second writing; the library of the test holds no model, and that is said.
    @Test func anotherOneIsAskedOfTheQueue() async throws {
        let w = try window(), app = w.app
        ask(w, "une autre")
        try await sorts(#"{"skill": "again", "on": "shown"}"#)
        try await until("done") { !self.assistant.works && self.assistant.thread.last?.answer != nil }
        #expect(asked.isEmpty && assistant.open && assistant.thread.last?.answer?.isEmpty == false && app.prompt == "a quay")
    }

    /// The gallery open, nothing chosen in it: « la même de nuit » is of no image, and none is made up.
    @Test func theSameOfNothingIsSaid() async throws {
        let w = try window(), app = w.app
        app.galleryOpen = true
        app.deselect()
        ask(w, "la même de nuit")
        try await changes()
        try await until("answered") { !self.assistant.works && self.assistant.thread.last?.answer != nil }
        #expect(asked.isEmpty && assistant.open && app.prompt == "a quay" && !app.busy)
    }

    /// Another request typed instead of Return: nothing is removed.
    @Test func anotherRequestForgetsWhatWaited() async throws {
        let w = try window(), app = w.app
        ask(w, "vide la pellicule")
        try await sorts(#"{"skill": "remove", "on": "all"}"#)
        try await until("it waits") { !self.assistant.works }
        asked = []
        assistant.draft = "non"
        assistant.submit(app)
        try await sorts("", say: "D'accord.")
        try await until("answered") { !self.assistant.works }
        assistant.submit(app)
        #expect(app.history.count == 1 && !assistant.works && assistant.thread.last?.answer == AssistantHand.elsewhere)
    }

    /// An image that is not there, a target of the writer's making: said, and nothing is done.
    @Test func whatIsNotThereIsSaid() async throws {
        let w = try window(), app = w.app
        ask(w, "supprime i99")
        try await sorts(#"{"skill": "remove", "on": "i99"}"#, say: "i99 est supprimée.")
        try await until("answered") { !self.assistant.works }
        #expect(assistant.thread.last?.answer?.contains("i99") == true && assistant.thread.last?.answer?.contains("supprimée") == false)
        asked = []
        assistant.draft = "supprime les moches"
        assistant.submit(app)
        try await sorts(#"{"skill": "star", "on": "shown"}, {"skill": "remove", "on": "ugly"}"#)
        try await until("answered") { !self.assistant.works }
        #expect(app.history.count == 1 && !app.hasStars && assistant.open)
    }

    /// « Un phare en 12 étapes »: the settings are the new image's.
    @Test func settingsBesideAnImageAreIts() async throws {
        let w = try window(), app = w.app
        ask(w, "un phare en 12 étapes, je lancerai")
        try await sorts(#"{"skill": "make", "on": null, "makes": "image", "of": "un phare", "later": true, "steps": 12}"#)
        try await until("planned") { self.asked.count == 1 }
        #expect(asked[0].text?.hasPrefix("un phare\n") == true && asked[0].text?.contains("12") == false)
        try await writes(1, Self.plan(start: true, Self.lighthouse))
        try await writes(2, "A lighthouse.")
        try await until("done") { !self.assistant.works && self.assistant.thread.last?.answer != nil }
        #expect(app.prompt == "A lighthouse." && app.identifier == "anima" && app.steps == 12)
    }

    private func entry(_ w: Window, _ n: Int) throws -> Entry { try w.image(n, "a quay") }

    /// What a step's renders come to: the first job's image once all have ended, the queue held from that moment; stopped by hand, nothing.
    @Test func aStepEndsWithItsFirstImage() async throws {
        let w = try window(), app = w.app
        let jobs = [7, 8].map { LineRecipeTests.job($0, "a quay") }, images = [try entry(w, 2), try entry(w, 3)]
        let watch = RenderWatch(app)
        // The second's comes first, and both before the watch is asked.
        for i in [1, 0] { app.signal(.image(jobs[i], images[i])); app.complete(jobs[i], .finished) }
        guard case .image(let first) = await watch.end(of: [7, 8], holding: true) else { Testing.Issue.record("no image"); return }
        #expect(first.id == images[0].id && app.queueHolds == 1)
        app.releaseQueue()

        let stopped = RenderWatch(app), job = LineRecipeTests.job(9, "a quay")
        async let end = stopped.end(of: [9], holding: false)
        app.signal(.image(job, images[0]))
        app.complete(job, .stopped)
        guard case .stopped = await end else { Testing.Issue.record("not stopped"); return }

        let failed = RenderWatch(app), lost = LineRecipeTests.job(10, "a quay")
        app.complete(lost, .failed(Problem("no room")))
        guard case .failed(let p) = await failed.end(of: [10], holding: false) else { Testing.Issue.record("not failed"); return }
        #expect(p.title == "no room" && app.queueHolds == 0)
    }

    /// The rest of a request, once its renders have ended: the queue is held for the writer alone, the question is the one asked, and what was
    /// asked since keeps its own answer.
    @Test func theRestOfARequestIsItsOwn() async throws {
        let w = try window(), app = w.app
        ask(w, "agrandis-la, puis un phare")
        try await sorts("", say: "Voilà.")
        try await until("answered") { !self.assistant.works }
        let first = try #require(assistant.thread.last?.id), on = app.askedOn
        asked = []
        assistant.draft = "vide la pellicule"
        assistant.submit(app)
        try await sorts(#"{"skill": "remove", "on": "all"}"#)
        try await until("it waits") { !self.assistant.works }
        let second = try #require(assistant.thread.last)
        asked = []
        let rest = Task { await self.assistant.carryOn([.init(.make)], [], on: on, first, "agrandis-la, puis un phare", app) }
        try await until("the plan is asked") { self.asked.count == 1 && self.answer != nil }
        #expect(app.queueHolds == 1 && assistant.works && asked[0].text?.contains("un phare") == true)
        try await writes(1, Self.plan(start: false, Self.lighthouse))
        try await writes(2, "A lighthouse.")
        await rest.value
        #expect(app.queueHolds == 0 && !assistant.works)
        #expect(assistant.thread.first { $0.id == first }?.answer?.contains("Voilà.") == true)
        #expect(assistant.thread.last?.answer == second.answer && assistant.thread.last?.hint == second.hint)
    }

    /// ⌘. stops it too, and the image waited for renders.
    @Test func theRestOfARequestIsStopped() async throws {
        let w = try window(), app = w.app
        ask(w, "agrandis-la, puis un phare")
        try await sorts("", say: "Voilà.")
        try await until("answered") { !self.assistant.works }
        let id = try #require(assistant.thread.last?.id)
        asked = []
        let rest = Task { await self.assistant.carryOn([.init(.make)], [], on: app.askedOn, id, "puis un phare", app) }
        try await until("the plan is asked") { self.asked.count == 1 && self.answer != nil }
        assistant.stop()
        answer?.yield(.cancelled)
        await rest.value
        #expect(app.queueHolds == 0 && !assistant.works && assistant.thread.last?.id == id)
    }

    @Test func offItIsNowhere() throws {
        let w = try window(), app = w.app
        app.assistantOn = false
        assistant.show(app)
        #expect(!app.offersAssistant && !assistant.open)
        app.assistantOn = true
        app.hasWriter = false
        assistant.show(app)
        #expect(!assistant.open)
    }

    /// Its button is the band's last, whatever is looked at.
    @Test func itsButtonIsTheLastOfTheBand() async throws {
        let s = BandTests.Shown(), app = s.app
        app.occupancyReads += 1
        (app.hasWriter, app.assistantOn) = (true, true)
        let a = try s.w.image(1, "a quay")
        app.show(a.id)
        #expect(await s.settles(BandTests.ofAnImage + BandTests.ofTheApp + ["Assistant"]), "\(s.names)")
        app.currentJob = LineRecipeTests.job(5, "a dune")
        app.followsRender = true
        #expect(await s.settles(BandTests.ofAnImage + ["Stop"] + BandTests.ofTheApp + ["Assistant"]), "\(s.names)")
        app.currentJob = nil
        app.assistantOn = false
    }
}
}
