import AppKit
import Foundation
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// **What comes on its own, or late, takes nothing from the line** (`AppState+Recipe`, `+Library`, `+Assistant`, `+History`), on a library
/// with no model: nothing renders here.
@MainActor struct StateGuardTests {
    typealias Window = LineRecipeTests.Window

    private func until(_ what: String, _ holds: () -> Bool) async throws {
        for _ in 0..<1000 where !holds() { try await Task.sleep(for: .milliseconds(10)) }
        #expect(holds(), "\(what)")
    }

    // MARK: Renders and the queue

    /// Stopped under the gallery, its recipe is a new image in its tile, still there once the gallery closes on another image.
    @Test func aRenderStoppedUnderTheGalleryGivesItsRecipeBack() throws {
        let w = Window(), app = w.app
        let a = try w.image(1, "a quay")
        try w.image(2, "a cliff")
        let job = LineRecipeTests.job(4, "a dune")
        app.currentJob = job
        app.galleryOpen = true
        w.act {
            app.currentJob = nil
            app.complete(job, .stopped)
        }
        #expect(app.begunHasTile && app.begunPrompt == "a dune")
        app.show(a.id)
        app.galleryOpen = false
        #expect(app.prompt == "a quay" && app.lineState.waits)
        app.resumeImage()
        #expect(app.prompt == "a dune" && app.lineState.saysNew)
        w.undo.undo()
        #expect(app.prompt == "a cliff" && !app.hasBegun)
    }

    /// Launched from a blank page while the queue is held: the line is what was launched, and comes back if it is removed.
    @Test func launchedFromABlankPageTheLineIsWhatWasLaunched() throws {
        let w = Window(), app = w.app
        try w.image(1, "a quay")
        app.newImage()
        w.act { app.prompt = "a dune" }
        app.left(app.launching, job: 4)
        #expect(app.lineState == LineState(place: .render(4)) && app.prompt == "a dune")
        w.act { app.complete(LineRecipeTests.job(4, "a dune"), .removed) }
        #expect(app.prompt == "a dune" && app.lineState.saysNew)
    }

    /// The waiting render it changed is gone: what was changed is a new image like another.
    @Test func aRenderRemovedLeavesItsChangeATile() {
        for clears in [false, true] {
            let w = AmendTests.queue(), app = w.app
            w.act { app.amend(app.file[1]) }
            w.act { app.prompt = "a dune at night" }
            #expect(!app.begunHasTile)
            if clears { app.clearQueue() } else { app.remove(app.file[1]) }
            #expect(app.amending == nil && app.amended == nil && app.begunHasTile && app.prompt == "a dune at night")
        }
    }

    @Test func aJobEndedKeepsNoPicture() throws {
        let app = Window().app, cg = try MirrorStateTests.image()
        let picture = ReferenceImage(source: .image(cg), vignette: NSImage(cgImage: cg, size: .zero), name: "p", width: 8, height: 8)
        var job = LineRecipeTests.job(4, "a dune")
        (job.references, job.start, job.end, job.owner) = ([picture], picture, picture, MirrorStateTests.client)
        app.complete(job, .finished, images: [1])
        let kept = try #require(app.completed[4])
        #expect(kept.job.references.isEmpty && kept.job.start == nil && kept.job.end == nil)
        #expect(kept.job.ordinal == 4 && kept.job.settings.prompt == "a dune" && kept.job.owner == MirrorStateTests.client && kept.images == [1])
    }

    // MARK: ⌘Z

    @Test func threeImagesBegunAreUndoneOneByOne() throws {
        let w = Window(), app = w.app
        // All there first: an image that comes by itself leaves the line to what is being written.
        let images = try [(1, "a quay"), (2, "a dune"), (3, "a cliff")].map { (try w.image($0.0, $0.1).id, $0.1) }
        for (id, prompt) in images {
            app.show(id)
            w.act { app.prompt = prompt + " at night" }
        }
        w.undo.undo()
        #expect(app.prompt == "a cliff" && app.begunPrompt == "a dune at night")
        w.undo.undo()
        #expect(app.lineState.waits && app.begunPrompt == "a quay at night")
        w.undo.redo()
        #expect(app.begunPrompt == "a dune at night")
        w.undo.redo()
        #expect(app.prompt == "a cliff at night" && app.lineState.saysNew)
        w.undo.undo()
        w.undo.undo()
        w.undo.undo()
        #expect(!app.hasBegun)
    }

    /// The removals held for ⌘Z are bounded in bytes, the oldest let go first; the last is undone whatever it weighs.
    @Test func removalsAreUndoneWithinABound() throws {
        let undo = UndoManager()
        func entry(_ n: Int, _ bytes: Int) throws -> Entry {
            Entry(ordinal: n, job: n, png: Data(count: bytes), vignette: try MirrorStateTests.image(), width: 8, height: 8, seed: 1,
                  timings: Engine.Timings(), footprints: Engine.Footprints(), evaluations: 1, settings: LineRecipeTests.settings("a quay"), metadata: [:])
        }
        let part = AppState.mostRemovedBytes / 5 * 2
        let app = MirrorStateTests.lender([try entry(4, AppState.mostRemovedBytes * 2), try entry(3, part), try entry(2, part), try entry(1, part)], undo)
        func remove(_ n: Int) {
            undo.beginUndoGrouping()
            app.delete(app.history.first { $0.ordinal == n }!)
            undo.endUndoGrouping()
        }
        for n in 1...3 { remove(n) }
        #expect(app.removals.map { $0.entries[0].ordinal } == [2, 3])
        remove(4)
        #expect(app.history.isEmpty && app.removals.count == 1)
        undo.undo()
        #expect(app.history.map(\.ordinal) == [4] && app.removals.isEmpty)
        undo.redo()
        #expect(app.history.isEmpty && app.removals.count == 1)
    }

    // MARK: The gallery

    @Test func anImageThatComesLeavesTheMarksAlone() throws {
        let w = Window(), app = w.app
        let a = try w.image(1, "a quay"), b = try w.image(2, "a dune")
        app.galleryOpen = true
        app.marked = [a.id, b.id]
        app.selection = a.id
        try w.image(3, "a cliff")
        #expect(app.marked == [a.id, b.id] && app.selection == a.id && app.history.count == 3)
        app.marked = []
        let d = try w.image(4, "a boat")
        #expect(app.selection == d.id)
    }

    // MARK: What was asked of another line

    private func prepared(_ app: AppState, changes: Bool) -> Prepared {
        Prepared(say: "", starts: false, steps: [], picture: nil, asked: app.askedOn,
                 changed: changes ? .init(change: .init(about: .same), prompt: "at night", entry: nil) : nil)
    }

    @Test func whatIsPreparedIsForTheImageItWasAskedOn() throws {
        let w = Window(), app = w.app
        let a = try w.image(1, "a quay"), b = try w.image(2, "a quay")
        app.show(a.id)
        let changed = prepared(app, changes: true), plan = prepared(app, changes: false)
        #expect(app.outdated(changed) == nil && app.outdated(plan) == nil)
        app.galleryOpen = true
        #expect(app.outdated(changed) == nil, "the gallery opened over it changes nothing")
        app.show(b.id)
        app.galleryOpen = false
        #expect(app.outdated(changed) != nil && app.outdated(plan) == nil, "a plan is a new image, whatever is looked at")
        w.act { app.prompt = "a quay in snow" }
        #expect(app.outdated(plan) != nil, "it would take the place of what was begun since")
        app.show(a.id)
        #expect(app.outdated(changed) != nil)
    }

    /// Asked on a render: once it is done, on its image; the user gone elsewhere, on what was asked.
    @Test func askedOnARenderIsAskedOnItsImage() throws {
        let w = Window(), app = w.app
        let a = try w.image(1, "a quay")
        app.currentJob = LineRecipeTests.job(4, "a dune")
        let asked = app.askedOn
        #expect(asked.place == .render(4) && asked.entry == nil)
        let made = try w.image(2, "a dune", seed: 9, job: 4)
        app.currentJob = nil
        #expect(app.onceRendered(asked).place == .image(made.id))
        app.show(a.id)
        #expect(app.onceRendered(asked).place == .render(4))
    }

    /// « Remove this one », the user gone to another image while it is read: this one is what was looked at.
    @Test func thisOneIsWhatWasLookedAtAsItWasAsked() throws {
        let w = Window(), app = w.app
        let a = try w.image(1, "a quay"), b = try w.image(2, "a dune")
        app.show(a.id)
        let asked = app.askedOn
        app.show(b.id)
        #expect(try AssistantHand(app).images(.shown, asked: asked, result: []).map(\.id) == [a.id])
        app.currentJob = LineRecipeTests.job(4, "a boat")
        app.followsRender = true
        #expect(app.askedOn.targets.isEmpty, "under a render, the image chosen before it is not what is seen")
    }

    /// Another image opened, the same prompt in the line: what is being written is not for it.
    @Test func aWritingStopsAtAnotherImageOfTheSamePrompt() throws {
        let w = Window(), app = w.app
        let a = try w.image(1, "a quay")
        try w.image(2, "a quay")
        let task = Task<WriterGesture.Written, Error> { try await Task.sleep(for: .seconds(60)); throw CancellationError() }
        app.rewriting = Rewriting(mine: app.prompt, model: app.identifier, task: task)
        app.show(a.id)
        #expect(app.rewriting == nil && task.isCancelled)
    }

    /// A picture read while another image is opened goes to the line it was pasted in.
    @Test func aPictureGoesToTheLineItWasPastedIn() throws {
        let w = Window(), app = w.app, cg = try MirrorStateTests.image()
        let picture = ReferenceImage(source: .image(cg), vignette: NSImage(cgImage: cg, size: .zero), name: "p", width: 8, height: 8)
        let a = try w.image(1, "a quay"), b = try w.image(2, "a dune")
        app.show(a.id)
        let untouched = app.lineSpot
        app.show(b.id)
        func paste(_ spot: AppState.LineSpot) -> Bool {
            var done = false
            w.act { done = app.change(lineOf: spot) { app.addInput(picture) } }
            return done
        }
        let first = paste(untouched)
        #expect(first)
        #expect(app.prompt == "a dune" && app.inputs.isEmpty && app.lineState.waits && app.begunPrompt == "a quay")
        app.resumeImage()
        #expect(app.selection == a.id && app.inputs.count == 1)
        // The new image it was pasted in waits: it goes there too.
        let begun = app.lineSpot
        app.show(b.id)
        let second = paste(begun)
        #expect(second && app.inputs.isEmpty && app.desk.begun?.recipe.inputs.count == 2)
        // Another is being written: nothing is taken from it.
        w.act { app.prompt = "a dune in snow" }
        let third = paste(begun)
        #expect(!third && app.prompt == "a dune in snow" && app.inputs.isEmpty)
    }

    // MARK: The time left, a refusal, a group of one

    /// Before the first step the pace learned counts down, and says nothing once outlived, nor while another program renders.
    @Test func noTimeLeftIsSaidThatRunsOut() {
        let app = Window().app
        let job = Job(ordinal: 1, settings: LineRecipeTests.settings("a dune"), seeds: [1], references: [], previews: false, defaultSteps: 8,
                      plan: DenoisingPlan(startStep: 0, startSigma: 1, evaluations: 8))
        app.speeds[job.speedKey] = Speed(full: 1, text: 1, image: 0, decoding: 1)
        app.currentJob = job
        app.measurements.beginJob(job)
        let now = Date()
        #expect((9...10).contains(app.remaining(at: now) ?? 0))
        #expect(app.remaining(at: now.addingTimeInterval(11)) == nil)
        #expect(!app.queueStarts(at: now.addingTimeInterval(11)).end.isComplete)
        app.machineHeld = true
        #expect(app.remaining(at: now) == nil)
        app.machineHeld = false
        app.currentJob = nil
    }

    /// What the queue's door refuses comes back to who asked (`silicontrol lab generate`): no model in this library.
    @Test func aRefusedLaunchGivesItsRefusal() async throws {
        let app = Window().app
        app.readySet = ["z-image"]
        app.missing = nil
        app.occupancyReads += 1
        app.identifier = "z-image"
        app.prompt = "a dune"
        let asked = try #require(app.render())
        let refusal = await asked.value
        #expect(refusal != nil && refusal?.code == app.problem?.code)
    }

    /// `{}` and `{red}` vary nothing: one render, whatever else varies.
    @Test func aGroupOfOneIsNoSeries() throws {
        let app = Window().app
        for prompt in ["a dune {}", "a {red} dune"] {
            app.prompt = prompt
            #expect(app.seriesPresent.isEmpty)
            #expect(try app.seriesGrid(seed: 1).get() == nil)
        }
        app.prompt = "a {red} dune at {dawn|dusk}"
        #expect(try app.seriesGrid(seed: 1).get()?.cells.map(\.prompt) == ["a red dune at dawn", "a red dune at dusk"])
        #expect(app.seriesReading.blocker == nil && app.seriesRenders == 2)
    }

    /// `silicontrol set`: a figure out of its range is refused with the range, as `add` does; the rest with the usage.
    @Test func aFigureOutOfRangeIsSaidWithItsRange() throws {
        for (words, bound) in [(["steps", "101"], "\(Request.maximumSteps)"), (["images", "99"], "\(AddOrder.batches.upperBound)"),
                               (["guidance", "0.5"], "10"), (["seed", "-4"], "\(UInt64.max)")] {
            let refusal = try #require(RemoteControl.outOfRange(words))
            #expect(refusal.code == "usage" && refusal.message.contains(bound) && refusal.message.contains(words[1]))
            #expect(refusal.help == "silicontrol " + SetOrder.usage(of: words[0]))
        }
        #expect(RemoteControl.outOfRange(["solver", "heun"]) == nil && RemoteControl.outOfRange(["steps", "4", "5"]) == nil)
    }

    // MARK: Imports

    /// Z-Image's least LoRA: one of its modules, zeros.
    private static func lora() throws -> Data {
        let (module, shape) = try #require(LoRAStack.modules(of: .zImage).min { $0.key < $1.key })
        let a = shape.inn * 4, b = shape.out * 4
        let header: [String: Any] = ["diffusion_model.\(module).lora_A.weight": ["dtype": "F32", "shape": [1, shape.inn], "data_offsets": [0, a]],
                                     "diffusion_model.\(module).lora_B.weight": ["dtype": "F32", "shape": [shape.out, 1], "data_offsets": [a, a + b]]]
        let json = try JSONSerialization.data(withJSONObject: header, options: .sortedKeys)
        return withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json + Data(count: a + b)
    }

    /// One refused leaves the others imported, all said at once; the recipe looked at is left alone, « Use » beside the message.
    @Test func aFileRefusedStopsNoOther() async throws {
        let w = Window(), app = w.app, folder = FileManager.default.temporaryDirectory.appendingPathComponent("import-\(UUID())")
        defer { for url in [folder, app.library.root] { try? FileManager.default.removeItem(at: url) } }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let files = ["bad.safetensors", "good.safetensors", "worse.safetensors"].map(folder.appendingPathComponent)
        for (file, data) in zip(files, [Data("no".utf8), try Self.lora(), Data("nor this".utf8)]) { try data.write(to: file) }
        try w.image(1, "a quay")
        app.importFiles(files, chosen: .zImage)
        try await until("imported") { app.libraryJob == nil }
        #expect(app.library.loras().count == 1)
        let said = try #require(app.problem?.title)
        #expect(said.contains("bad.safetensors") && said.contains("worse.safetensors"))
        #expect(app.toast?.contains("good") == true && app.lineState.untouched && app.loras.isEmpty)
        let offer = try #require(app.toastOffer)
        w.act { offer.act() }
        #expect(app.loras.count == 1 && app.lineState.saysNew)

        // Alone, a file is said as any other failure.
        app.importFiles([files[0]], chosen: .zImage)
        try await until("refused") { app.libraryJob == nil }
        #expect(app.problem?.code == "import_refused")
    }

    /// The same LoRA imported again is the one already in the stack.
    @Test func aLoRAImportedAgainIsNotStackedTwice() async throws {
        let app = Window().app, folder = FileManager.default.temporaryDirectory.appendingPathComponent("import-\(UUID())")
        defer { for url in [folder, app.library.root] { try? FileManager.default.removeItem(at: url) } }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let file = folder.appendingPathComponent("ink.safetensors")
        try Self.lora().write(to: file)
        app.identifier = "z-image"
        for _ in 1...2 {
            app.importFiles([file], chosen: .zImage)
            try await until("imported") { app.libraryJob == nil }
            #expect(app.loras.count == 1 && app.library.loras().count == 1)
        }
    }

    @Test func anArrivalGoesInAFreeLineOnly() throws {
        let w = Window(), app = w.app
        #expect(app.lineTakesArrivals, "an empty window")
        try w.image(1, "a quay")
        #expect(!app.lineTakesArrivals, "an image looked at")
        w.act { app.prompt = "a quay at night" }
        #expect(app.lineTakesArrivals, "a new image in the line")
        app.newImage()
        #expect(!app.lineTakesArrivals, "the one that waits would be replaced")
    }
}
