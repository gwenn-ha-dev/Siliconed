import AppKit
import Foundation
import SwiftUI
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

typealias LineRecipeTests = OneAtATime.LineRecipeTests

extension OneAtATime {
/// **The line follows what the canvas shows** (`AppState+Recipe`), on a library with no model: nothing renders here.
@MainActor struct LineRecipeTests {
    @MainActor final class Window {
        let app: AppState
        let undo = UndoManager()

        init() {
            app = AppState(library: MirrorStateTests.library())
            app.undoManager = undo
            undo.groupsByEvent = false
        }

        @discardableResult
        func image(_ ordinal: Int, _ prompt: String, seed: UInt64 = 7, keepsSeed: Bool = false, job: Int = 0, shows: Bool = true) throws -> Entry {
            let e = Entry(ordinal: ordinal, job: job, png: try MirrorStateTests.png(), vignette: try MirrorStateTests.image(), width: 512, height: 512,
                          seed: seed, timings: Engine.Timings(), footprints: Engine.Footprints(), evaluations: 1,
                          settings: LineRecipeTests.settings(prompt, keepsSeed: keepsSeed), metadata: [:])
            app.admit(e, image: try MirrorStateTests.image(), shows: shows)
            return e
        }

        func act(_ change: () -> Void) {
            undo.beginUndoGrouping()
            change()
            undo.endUndoGrouping()
        }
    }

    static func settings(_ prompt: String, keepsSeed: Bool = false) -> RenderSettings {
        var s = RenderSettings(identifier: "z-image", modelName: "Z-Image", prompt: prompt, format: RecommendedFormat(512, 512), steps: 8, loras: [])
        s.keepsSeed = keepsSeed
        return s
    }

    static func job(_ ordinal: Int, _ prompt: String) -> Job {
        Job(ordinal: ordinal, settings: settings(prompt), seeds: [9], references: [], previews: false, defaultSteps: 8, plan: nil)
    }

    /// The row of a LoRA read once more after a recipe without it took the line: the app went down on it (26/12).
    @Test func aLoRAGoneFromTheStackIsStillReadByItsRow() throws {
        let app = Window().app
        app.loras = [LoRASlot(path: "a.safetensors"), LoRASlot(path: "b.safetensors")]
        let row = app.loraBinding(app.loras[1])
        row.wrappedValue.strength = 0.5
        #expect(app.loras[1].strength == 0.5 && row.wrappedValue.strength == 0.5)
        app.loras.removeFirst()
        row.wrappedValue.on = false
        #expect(app.loras.count == 1 && !app.loras[0].on)
        app.loras = []
        #expect(row.wrappedValue.path == "b.safetensors")
        row.wrappedValue.strength = 1
        #expect(app.loras.isEmpty)
    }

    /// What the writer made of a short prompt is shown while the render that reads it is, and no longer once the line says something else.
    @Test func whatTheWriterMadeIsShownWhileItRenders() {
        let app = Window().app, job = LineRecipeTests.job(4, "a {boat}")
        app.currentJob = job
        app.measurements.beginJob(job)
        app.prompt = PromptAlternatives.escaping("a {boat}")
        #expect(app.renderShown != nil && app.writtenNow == nil)
        app.measurements.receive(.written("A boat at dawn, seen from the shore."))
        #expect(app.writtenNow == "A boat at dawn, seen from the shore.")
        app.prompt = "a dune"
        #expect(app.writtenNow == nil)
        app.currentJob = nil
    }

    @Test func openingAnImageCompilesAndKeepsNothing() throws {
        let w = Window(), app = w.app
        let a = try w.image(1, "a quay"), b = try w.image(2, "a dune")
        app.keepWrite?.cancel(); app.keepWrite = nil
        let kept = app.kept
        app.show(a.id)
        #expect(app.prompt == "a quay" && app.seed == 7 && app.identifier == "z-image")
        app.show(b.id)
        #expect(app.prompt == "a dune")
        #expect(app.lineState == LineState(place: .image(b.id)) && app.lineState.untouched)
        #expect(app.preparationKey == nil)
        #expect(app.kept == kept && app.keepWrite == nil && app.borrowedWeights.isEmpty)
        #expect(!w.undo.canUndo)
    }

    @Test func aChangeBeginsAnImageAndTheWayBackIsOneGesture() throws {
        let w = Window(), app = w.app
        let a = try w.image(1, "a quay")
        w.act { app.prompt = "a quay at night" }
        #expect(app.lineState.saysNew && app.lineState.begunFrom == .image(a.id))
        w.act { app.backToRecipe() }
        #expect(app.prompt == "a quay" && app.lineState.untouched && !app.lineState.waits)
        w.undo.undo()
        #expect(app.prompt == "a quay at night" && app.lineState.saysNew)
    }

    @Test func undoGivesBackTheRecipeAndTheImageReplaced() throws {
        let w = Window(), app = w.app
        let a = try w.image(1, "a quay"), b = try w.image(2, "a dune")
        app.show(a.id)
        w.act { app.prompt = "a quay at night" }
        app.show(b.id)
        #expect(app.prompt == "a dune" && app.lineState.waits)
        w.act { app.prompt = "a dune in snow" }
        #expect(!app.lineState.waits)
        w.undo.undo()
        #expect(app.prompt == "a dune" && app.lineState.waits)
        app.resumeImage()
        #expect(app.selection == a.id && app.prompt == "a quay at night" && app.lineState.saysNew)
    }

    @Test func aRenderFollowedIsTheRecipeAndItsImageAfterIt() throws {
        let w = Window(), app = w.app
        try w.image(1, "a quay")
        app.currentJob = Self.job(4, "a dune")
        #expect(app.lineState.place == .render(4) && app.prompt == "a dune")
        let made = try w.image(2, "a dune", seed: 9, job: 4)
        app.currentJob = nil
        #expect(app.lineState.place == .image(made.id) && app.prompt == "a dune" && app.lineState.untouched)
    }

    @Test func whatIsWrittenDuringARenderStaysWhenItEnds() throws {
        let w = Window(), app = w.app
        try w.image(1, "a quay")
        app.currentJob = Self.job(4, "a dune")
        w.act { app.prompt = "a dune in snow" }
        let made = try w.image(2, "a dune", seed: 9, job: 4)
        app.currentJob = nil
        #expect(app.prompt == "a dune in snow" && app.lineState == LineState(place: .image(made.id), begunFrom: .image(made.id)))
    }

    @Test func aRenderStoppedGivesItsRecipeBack() throws {
        let w = Window(), app = w.app
        try w.image(1, "a quay")
        let job = Self.job(4, "a dune")
        app.currentJob = job
        w.act {
            app.currentJob = nil
            app.complete(job, .stopped)
        }
        #expect(app.prompt == "a dune" && app.lineState.saysNew)
        w.undo.undo()
        #expect(app.prompt == "a quay")
    }

    @Test func launchedTheLineIsTheRenders() throws {
        let w = Window(), app = w.app
        try w.image(1, "a quay")
        w.act { app.prompt = "a quay at night" }
        app.left(app.launching, job: 4)
        #expect(app.lineState == LineState(place: .render(4)) && app.prompt == "a quay at night")
        #expect(!w.undo.canUndo, "what is launched is not undone")
        app.currentJob = Self.job(4, "a quay at night")
        #expect(app.lineState.untouched && app.seed == 9 && app.hasRendered)
    }

    @Test func aSeedKeptOnPurposeStaysAndADrawnOneDoesNot() throws {
        let w = Window(), app = w.app
        let drawn = try w.image(1, "a quay"), kept = try w.image(2, "a dune", keepsSeed: true)
        #expect(app.seedChoice == .same && app.seed == 7)
        app.show(drawn.id)
        #expect(app.seedChoice == .random && app.seedShown && app.seed == 7)
        // Kept from now on: another image than the next one drawn.
        w.act { app.seedChoice = .same }
        #expect(app.lineState.saysNew && app.seed == 7)
        app.show(kept.id)
        #expect(app.seedChoice == .same)
    }

    @Test func aModelOrALoRAMissingIsNamed() throws {
        let w = Window(), app = w.app
        var s = Self.settings("a quay")
        s.identifier = "someones-own"; s.modelName = "Someone’s Own"
        app.admit(Entry(ordinal: 1, job: 0, png: try MirrorStateTests.png(), vignette: try MirrorStateTests.image(), width: 512, height: 512, seed: 7,
                        timings: Engine.Timings(), footprints: Engine.Footprints(), evaluations: 1, settings: s, metadata: [:]),
                  image: try MirrorStateTests.image(), shows: true)
        #expect(app.identifier == "someones-own" && app.blocker?.contains("Someone’s Own") == true)
        #expect(LineView.title(app, renders: 1) == String(localized: "Model Missing") && !app.installs)
        try w.image(2, "a dune")
        #expect(app.installs, "a published model can be installed from the line")
    }

    @Test func aNewImageFromNothingHasNoPrompt() throws {
        let w = Window(), app = w.app
        try w.image(1, "a quay")
        app.newImage()
        #expect(app.lineState.place == .nothing && app.prompt.isEmpty && app.inputs.isEmpty && app.chosenEntry == nil)
        w.act { app.prompt = "a dune" }
        #expect(app.lineState.begunFrom == .nothing && !app.lineState.saysNew)
        app.show(try #require(app.history.first).id)
        #expect(app.prompt == "a quay" && app.lineState.waits)
        app.resumeImage()
        #expect(app.prompt == "a dune" && app.lineState.place == .nothing)
    }

    /// Whatever is begun, « New Image » is blank, and what was begun is not lost.
    @Test func aNewImageIsBlankEvenWithOneBegun() throws {
        let w = Window(), app = w.app
        let a = try w.image(1, "a quay")
        app.show(a.id)
        w.act { app.prompt = "a quay at night" }
        app.newImage()
        #expect(app.blank && app.prompt.isEmpty && app.inputs.isEmpty && app.lineState.waits && app.begunPrompt == "a quay at night")
        app.resumeImage()
        #expect(app.selection == a.id && !app.blank && app.prompt == "a quay at night")
        // Begun from nothing too: a second one is blank.
        app.newImage()
        w.act { app.prompt = "a dune" }
        app.newImage()
        #expect(app.blank && app.prompt.isEmpty && app.begunPrompt == "a dune")
    }

    @Test func theGalleryChangesNothingUntilAnImageIsOpened() throws {
        let w = Window(), app = w.app
        let a = try w.image(1, "a quay")
        try w.image(2, "a dune")
        app.galleryOpen = true
        app.show(a.id)
        #expect(app.prompt == "a dune")
        app.galleryOpen = false
        #expect(app.prompt == "a quay")
    }

    @Test func anotherMacsWindowDoesTheSame() async throws {
        let b = MirrorStateTests.Borrower()
        b.join(launch: 1, holding: RemoteSync(entries: [], jobs: []))
        try await b.receive([1, 2])
        #expect(b.app.prompt == "a quay" && b.app.lineState.untouched && b.app.seed == 2)
        b.act { b.app.prompt = "a quay at night" }
        try await b.receive([3])
        #expect(b.app.prompt == "a quay at night" && b.app.lineState.saysNew)
        b.undo.undo()
        #expect(b.app.prompt == "a quay" && b.app.seed == 3)
        #expect(!b.sent.contains { if case .libraryAsk = $0 { true } else { false } })
    }

    /// The line as the window draws it: its field, on the app's prompt.
    private struct Field: View {
        @Bindable var app: AppState
        var body: some View {
            PromptField(text: $app.prompt, subjects: app.subjects, focused: .constant(false), before: app.promptBefore, turn: app.lineTurns)
        }
    }

    /// « Edit by an Instruction… » (`AppState.placeReference`): the prompt that described the image is not the instruction.
    @Test func editingByAnInstructionLeavesTheLineToIt() async throws {
        let b = MirrorStateTests.Borrower(), app = b.app
        b.join(launch: 1, holding: RemoteSync(entries: [], jobs: []))
        app.receive(.catalog(MirrorCatalog(ready: ["z-image"], traits: ["z-image": RemoteTraits(
            readsReferences: true, readsImages: true, startsFromImage: false, steps: [8],
            weights: WeightChoices())], loras: [:], ceiling: 1 << 34)))
        try await b.receive([1])
        let image = try #require(app.chosenEntry)
        #expect(app.prompt == "a quay" && app.lineState.untouched && app.editingPossible)

        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 400, height: 200), styleMask: [.titled], backing: .buffered, defer: true)
        window.isReleasedWhenClosed = false
        let host = NSHostingView(rootView: Field(app: app))
        window.contentView = host
        func field() throws -> PromptTextView {
            host.layoutSubtreeIfNeeded()
            func find(_ v: NSView) -> PromptTextView? { v as? PromptTextView ?? v.subviews.lazy.compactMap(find).first }
            return try #require(find(host))
        }
        /// SwiftUI draws the change at a later turn of the run loop.
        func shows(_ text: String) async throws -> Bool {
            for _ in 0..<200 {
                if try field().string == text { return true }
                try await Task.sleep(for: .milliseconds(10))
            }
            return false
        }
        #expect(try await shows("a quay"))

        func edit() async {
            b.undo.beginUndoGrouping()
            await app.placeReference(image)?.value
            b.undo.endUndoGrouping()
        }
        await edit()
        #expect(app.prompt.isEmpty && app.edits && app.inputs.map(\.shown.ordinal) == [1])
        #expect(app.lineState.saysNew && app.promptBefore == nil)
        #expect(try await shows(""))

        // ⌘Z in the text: what was typed, then the prompt, the image still there to edit.
        let view = try field()
        view.insertText("make it night", replacementRange: NSRange(location: NSNotFound, length: 0))
        #expect(app.prompt == "make it night")
        // The run loop closes the step.
        try await Task.sleep(for: .milliseconds(50))
        view.undoManager?.undo()
        #expect(app.prompt.isEmpty)
        try field().undoManager?.undo()
        #expect(app.prompt == "a quay" && app.edits)
        try field().undoManager?.redo()
        #expect(app.prompt.isEmpty)

        // « Back to Its Recipe », then ⌘Z on it.
        b.act { app.backToRecipe() }
        #expect(app.prompt == "a quay" && app.inputs.isEmpty && app.lineState.untouched)
        b.undo.undo()
        #expect(app.prompt.isEmpty && app.edits && app.lineState.saysNew)

        // ⌘Z out of the text: the whole recipe.
        b.act { app.backToRecipe() }
        await edit()
        b.undo.undo()
        #expect(app.prompt == "a quay" && app.inputs.isEmpty && app.lineState.untouched)
    }

    @Test func anInstallationAsksForItsRenderOnlyOnceAccepted() throws {
        let w = Window(), app = w.app
        try w.image(1, "a quay")
        app.installThenRender()
        #expect(app.managementOpen && app.awaitedInstall?.model == "z-image")
        app.managementOpen = false
        #expect(app.awaitedInstall == nil, "closed without a word, nothing is awaited")
        app.installThenRender()
        app.awaitedInstall?.accepted = true
        app.managementOpen = false
        #expect(app.awaitedInstall != nil)
        w.act { app.prompt = "" }
        app.installThenRender()
        #expect(app.awaitedInstall == nil, "without a text there is nothing to render")
    }

    @Test func theLineLeavesTheMiddleAtTheFirstRender() throws {
        let w = Window(), app = w.app
        w.act { app.identifier = "krea2" }
        #expect(app.missing != nil)
        #expect(!app.hasRendered)
        app.currentJob = Self.job(1, "a quay")
        app.currentJob = nil
        #expect(app.hasRendered)
    }

    @Test func aKeptSeedCrossesToTheOtherMac() {
        let kept = Self.settings("a quay", keepsSeed: true)
        let there = MirrorProjection.remote(kept, ordinal: 1, seeds: [7], previews: false, defaultSteps: 8)
        #expect(MirrorProjection.settings(there).keepsSeed)
        #expect(!MirrorProjection.settings(MirrorStateTests.job(1)).keepsSeed)
    }

    @Test func inAnEmptyWindowTheWayBackEmptiesTheLine() {
        let w = Window(), app = w.app, model = app.identifier
        w.act { app.prompt = "a quay" }
        w.act { app.identifier = "krea2" }
        w.act { app.backToRecipe() }
        #expect(app.prompt.isEmpty && app.identifier == model && app.lineState == LineState())
        w.undo.undo()
        #expect(app.prompt == "a quay" && app.identifier == "krea2")
        #expect(w.undo.redoActionName == String(localized: "Back to Its Recipe"))
        w.undo.redo()
        #expect(app.prompt.isEmpty && w.undo.undoActionName == String(localized: "Back to Its Recipe"))
    }
}
}
