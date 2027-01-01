import AppKit
import SwiftUI
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// **The suites that use what the app has one of**, one at a time: the writer, a test's put in the engine's place (`WriterGesture.shared`),
/// and the field of the prompt (`PromptTextView.current`), which one suite shows and which `undo` of another reached.
@Suite(.serialized) enum OneAtATime {}

extension OneAtATime {
/// **« Rewrite » in the line** (`AppState+Rewrite`).
@MainActor @Suite(.serialized) final class RewriteTests {
    typealias Window = LineRecipeTests.Window

    /// What the writer was asked, and its answer, given piece by piece.
    private var asked: [(order: WriterGesture.Order, instruction: String, pictures: Int)] = []
    private var answer: WriterGesture.Events.Continuation?
    private let engine = WriterGesture.shared.write

    init() {
        WriterGesture.shared.write = { [weak self] order, pictures, instruction in
            let (stream, continuation) = WriterGesture.Events.makeStream()
            self?.asked.append((order, instruction, pictures.count))
            self?.answer = continuation
            return stream
        }
    }

    isolated deinit { WriterGesture.shared.write = engine }

    private func window(_ prompt: String = "a quay") throws -> Window {
        let w = Window()
        w.app.readySet = ["z-image", "anima"]
        w.app.missing = nil
        // The library's own reading, under way, is dropped: it holds none.
        w.app.occupancyReads += 1
        w.app.hasWriter = true
        w.undo.groupsByEvent = true
        try w.image(1, prompt)
        return w
    }

    private func until(_ what: String, _ holds: () -> Bool) async throws {
        for _ in 0..<400 where !holds() { try await Task.sleep(for: .milliseconds(5)) }
        #expect(holds(), "\(what)")
    }

    /// Asked, and in the writer's hands.
    @discardableResult
    private func rewrite(_ app: AppState) async throws -> Task<WriterGesture.Written, Error> {
        let task = try app.rewritePrompt()
        try await until("the writer is asked") { self.answer != nil }
        return task
    }

    /// The button and a render's short prompt send the user's instruction where there is one.
    @Test func theUsersInstructionIsSent() async throws {
        let w = try window(), app = w.app, writer = WriterGesture.shared
        defer { writer.edits = .init() }
        writer.edits.set("Mine.", for: .zImage, .rewrite)
        let task = try await rewrite(app)
        #expect(asked[0].instruction == "Mine.")
        #expect(app.shortPromptInstruction("z-image") == "Mine.")
        answer?.yield(.finished(text: "Theirs.", tokens: 1))
        _ = try await task.value
    }

    @Test func theTextIsSeenThenReplacesThePrompt() async throws {
        let w = try window(), app = w.app
        let task = try await rewrite(app)
        #expect(asked[0].order.text == "a quay" && asked[0].order.family == .zImage)
        #expect(asked[0].instruction == PromptWriterInstructions.instruction(for: .zImage, .rewrite), "the terminal's own instruction")
        #expect(app.prompt == "a quay" && app.rewriting != nil && app.rewriting?.text == nil && app.lineState.untouched)
        #expect(app.blocker == AppState.promptBeingWritten)
        #expect(app.rewriteRefusal?.code == "writer_busy")
        answer?.yield(.text("A stone"))
        try await until("it is seen") { app.rewriting?.text == "A stone" }
        #expect(app.prompt == "a quay")
        answer?.yield(.finished(text: "A stone quay at dawn.\n", tokens: 6))
        #expect(try await task.value.tokens == 6)
        #expect(app.prompt == "A stone quay at dawn." && app.rewriting == nil && app.promptRewritten && app.lineState.saysNew)

        app.backToMine()
        #expect(app.prompt == "a quay" && app.lineState.untouched && !app.promptRewritten)
    }

    /// The window's stack, the text without the keyboard: the image's recipe is back, its prompt with it.
    @Test func undoGivesThePromptBack() async throws {
        let w = try window(), app = w.app
        let task = try await rewrite(app)
        answer?.yield(.finished(text: "A stone quay.", tokens: 4))
        _ = try await task.value
        w.undo.undo()
        #expect(app.prompt == "a quay" && !app.promptRewritten)
        w.undo.redo()
        #expect(app.prompt == "A stone quay." && app.promptRewritten)
    }

    /// Mine is what was typed, not the image's.
    @Test func backToMineIsWhatWasTyped() async throws {
        let w = try window(), app = w.app
        app.prompt = "a quay at night"
        let task = try await rewrite(app)
        answer?.yield(.finished(text: "A stone quay at night.", tokens: 5))
        _ = try await task.value
        app.backToMine()
        #expect(app.prompt == "a quay at night" && app.lineState.saysNew && !app.promptRewritten)
    }

    @Test func editedOrLaunchedItIsNoLongerTheWriters() async throws {
        let w = try window(), app = w.app
        let task = try await rewrite(app)
        answer?.yield(.finished(text: "A stone quay.", tokens: 4))
        _ = try await task.value
        app.prompt = "A stone quay, seen from the sea."
        #expect(!app.promptRewritten)
        app.prompt = "A stone quay."
        #expect(app.promptRewritten)
        app.left(app.launching, job: 4)
        #expect(!app.promptRewritten && app.rewritten == nil)
    }

    @Test func stoppedNothingChanges() async throws {
        let w = try window(), app = w.app
        let task = try await rewrite(app)
        answer?.yield(.text("A stone"))
        try await until("it is seen") { app.rewriting?.text != nil }
        app.stopRewriting()
        #expect(app.rewriting == nil && app.prompt == "a quay")
        await #expect(throws: WriterRefusal.self) { try await task.value }
        #expect(app.prompt == "a quay" && app.lineState.untouched && app.problem == nil && !WriterGesture.shared.running)
    }

    /// Another program's render is waited for, and said; « Stop » ends the wait.
    @Test func anotherProgramsRenderIsWaitedFor() async throws {
        let writer = WriterGesture.shared, path = FileManager.default.temporaryDirectory.path + "/lock-\(UUID())"
        defer { writer.lock = RenderLock.machine; try? FileManager.default.removeItem(atPath: path) }
        writer.lock = path
        var other = try RenderLock.acquire(path) { _ in }
        let w = try window(), app = w.app
        let task = try await rewrite(app)
        answer?.finish(throwing: EngineError.renderAlreadyRunning)
        try await until("the wait is said") { app.rewriting?.waits == true }
        #expect(asked.count == 1 && app.problem == nil && writer.running && other != nil)
        other = nil
        try await until("asked again") { self.asked.count == 2 }
        answer?.yield(.loading(0))
        try await until("no longer said") { app.rewriting?.waits == false }
        answer?.yield(.finished(text: "A stone quay.", tokens: 4))
        _ = try await task.value
        #expect(app.prompt == "A stone quay." && app.problem == nil)

        other = try RenderLock.acquire(path) { _ in }
        let stopped = try await rewrite(app)
        try await until("asked") { self.asked.count == 3 }
        answer?.finish(throwing: EngineError.renderAlreadyRunning)
        try await until("the wait is said") { app.rewriting?.waits == true }
        app.stopRewriting()
        await #expect(throws: WriterRefusal.self) { try await stopped.value }
        #expect(asked.count == 3 && !writer.running && app.problem == nil && other != nil)
    }

    /// Another prompt, or another model, in the line: it was written for neither.
    @Test func anotherRecipeStopsIt() async throws {
        let w = try window(), app = w.app
        let quay = try #require(app.selection)
        try w.image(2, "a dune")
        for change in [{ app.show(quay) }, { app.identifier = "anima" }] {
            answer = nil
            let task = try await rewrite(app)
            change()
            #expect(app.rewriting == nil)
            _ = try? await task.value
            #expect(!app.promptRewritten && !WriterGesture.shared.running)
        }
    }

    @Test func aFailureIsSaidAndLeavesThePrompt() async throws {
        let w = try window(), app = w.app
        let task = try await rewrite(app)
        answer?.finish(throwing: PromptWriter.Failure.promptTooLong(tokens: 9000, limit: 4096))
        await #expect(throws: WriterRefusal.self) { try await task.value }
        #expect(app.prompt == "a quay" && app.rewriting == nil && app.problem != nil)
    }

    @Test func whatRefusesIt() throws {
        let w = try window(), app = w.app
        #expect(app.rewriteRefusal == nil)
        app.currentJob = LineRecipeTests.job(4, "a dune")
        #expect(app.rewriteRefusal?.code == "busy")
        app.currentJob = nil
        app.prompt = " "
        #expect(app.rewriteRefusal?.problem.title == AppState.writeAPrompt)
        app.hasWriter = false
        #expect(app.rewriteRefusal?.code == "writer_absent")
    }

    /// **The writer of the Mac the window follows**: this Mac's instruction crosses with the text, that Mac's writer writes, and the text is
    /// finished here — each message through the wire's own coding.
    @Test func theOtherMacsWriterWrites() async throws {
        let lent = MirrorStateTests.lender([], UndoManager()), server = MirrorStateTests.server(lent), writer = WriterGesture.shared
        defer { writer.edits = .init() }
        lent.occupancyReads += 1
        lent.hasWriter = true
        let b = MirrorStateTests.Borrower(), app = b.app
        b.undo.groupsByEvent = true
        b.join(launch: 1, holding: RemoteSync(entries: [], jobs: []))
        app.receive(.catalog(MirrorCatalog(ready: ["z-image"], traits: [:], loras: [:], ceiling: 10 << 30)))
        app.identifier = "z-image"
        app.prompt = "a quay"
        #expect(app.rewriteRefusal?.code == "writer_absent")
        app.receive(.catalog(MirrorCatalog(ready: ["z-image"], traits: [:], loras: [:], ceiling: 10 << 30, writes: true)))
        writer.edits.set("Mine.", for: .zImage, .rewrite)

        func order() async throws -> RemoteWrite {
            var found: RemoteWrite?
            try await until("it is asked of the other Mac") {
                found = b.sent.lazy.compactMap { if case .write(let w) = $0 { w } else { nil } }.last
                return found != nil
            }
            let m = try WireJSON.decode(SessionMessage.self, from: WireJSON.encode(SessionMessage.write(try #require(found))))
            guard case .write(let w) = m else { throw WriterRefusal.nothing }
            return w
        }
        let task = try app.rewritePrompt()
        let asks = try await order()
        #expect(asks.input == .rewrite("a quay") && asks.instruction == "Mine." && asked.isEmpty, "nothing is written here")
        func hear(_ w: RemoteWriting) throws {
            app.receive(try WireJSON.decode(SessionMessage.self, from: WireJSON.encode(SessionMessage.writing(asks.id, w))))
        }
        try hear(.event(.text("A stone")))
        try await until("it is seen") { app.rewriting?.text == "A stone" }
        try hear(.event(.finished(text: "A stone quay.\n", tokens: 4)))
        #expect(try await task.value.tokens == 4)
        #expect(app.prompt == "A stone quay." && app.promptRewritten)
        #expect(!b.sent.contains { if case .stopWriting = $0 { true } else { false } }, "ended there: nothing to stop")

        // The other half: what was asked, in the hands of the Mac that lends.
        let writing = Task { await server.written(asks, images: [:], for: MirrorStateTests.client) }
        try await until("its writer is asked") { self.answer != nil }
        #expect(asked[0].order.text == "a quay" && asked[0].instruction == "Mine.")
        answer?.yield(.finished(text: "A stone quay.\n", tokens: 4))
        #expect(await writing.value == .event(.finished(text: "A stone quay.\n", tokens: 4)), "as it came: finished where it was asked")
    }

    /// Stopped here, it is stopped there; the link cut, it ends with the link's own sentence.
    @Test func aStopAndACutEndIt() async throws {
        let b = MirrorStateTests.Borrower(), app = b.app
        b.undo.groupsByEvent = true
        b.join(launch: 1, holding: RemoteSync(entries: [], jobs: []))
        app.receive(.catalog(MirrorCatalog(ready: ["z-image"], traits: [:], loras: [:], ceiling: 10 << 30, writes: true)))
        app.identifier = "z-image"
        app.prompt = "a quay"
        func writes() -> [Int] { b.sent.compactMap { if case .write(let w) = $0 { w.id } else { nil } } }
        let stopped = try app.rewritePrompt()
        try await until("it is asked") { writes().count == 1 }
        app.stopRewriting()
        try await until("it is stopped there") { b.sent.contains(.stopWriting(writes()[0])) }
        await #expect(throws: WriterRefusal.self) { try await stopped.value }

        let cut = try app.rewritePrompt()
        try await until("it is asked again") { writes().count == 2 }
        app.linkChanged(.waiting, name: "Studio")
        let said = await #expect(throws: WriterRefusal.self) { try await cut.value }
        #expect(said?.code == "link" && app.prompt == "a quay" && app.rewriteRefusal?.code == "link" && !WriterGesture.shared.running)
    }

    /// What the lending Mac refuses, by its own state and not by what it had told.
    @Test func theLendingMacJudgesAgain() async throws {
        let app = MirrorStateTests.lender([], UndoManager()), server = MirrorStateTests.server(app)
        app.occupancyReads += 1
        app.hasWriter = false
        func end(_ input: RemoteWrite.Input) async -> RemoteWriting {
            await server.written(RemoteWrite(id: 1, family: .zImage, input: input, instruction: "I"), images: [:], for: MirrorStateTests.client)
        }
        #expect(await end(.rewrite("a quay")) == .failed(.absent))
        app.hasWriter = true
        #expect(await end(.describe(RemoteReference(origin: .history(9), name: "i9", width: 8, height: 8))) == .failed(.refused(.imageGone(9))))
        app.currentJob = LineRecipeTests.job(4, "a dune")
        #expect(await end(.rewrite("a quay")) == .failed(.busy))
        #expect(asked.isEmpty)
    }

    /// The line's starting image is in the writer's view, and H3's prompt opens by its publisher's first line: once, rewritten again too.
    @Test func aStartingImageIsSeenAndOpensThePrompt() async throws {
        let w = try window(), app = w.app
        let line = try #require(Family.h3.traits.manifest.writer.opening)
        for f in [Family.h3, .zImage] {
            let m = f.traits.manifest, id = ModelCard.of(f).id
            app.modelsRead[id] = Model(card: .of(f), chain: try Chain(text: f.drawnText, denoising: f.drawnDenoiser,
                                                                      decoding: GraphDecodingModule(m, path: ""), encoding: GraphEncodingModule(m, path: "")))
            app.identifier = id
            app.readModelCatalog()
            app.prompt = "she walks away"
            let photo = try picture(app, .start)
            for turn in 1...2 {
                answer = nil
                let task = try await rewrite(app)
                let last = try #require(asked.last)
                #expect(last.order.family == f && last.pictures == 1 && last.instruction == PromptWriterInstructions.starting(PromptWriterInstructions.instruction(for: f, .rewrite)))
                #expect(last.order.text?.contains(line) == false, "the writer is not given the line")
                answer?.yield(.finished(text: "A woman walks away, \(turn).", tokens: 5))
                let written = try await task.value.text
                #expect(written.hasPrefix(line) == (f == .h3) && written.components(separatedBy: line).count == (f == .h3 ? 2 : 1))
                #expect(app.prompt == written)
            }
            // Without its role, it is no longer what the render starts from.
            app.setRole(.neutral, of: photo.id)
            answer = nil
            let task = try await rewrite(app)
            #expect(asked.last?.pictures == 0 && asked.last?.instruction == PromptWriterInstructions.instruction(for: f, .rewrite))
            app.stopRewriting()
            _ = try? await task.value
            app.removeInput(photo.id)
        }
    }

    // MARK: « Describe »

    private func picture(_ app: AppState, _ role: LabInputs.Role) throws -> InputImage {
        let cg = try MirrorStateTests.image()
        let id = app.addInput(ReferenceImage(source: .image(cg), vignette: NSImage(cgImage: cg, size: .zero), name: "photo", width: 512, height: 512), role: role)
        return try #require(app.input(id))
    }

    /// A picture of the line: its description is the prompt, and the render no longer reads it; the prompt back, its role is too.
    @Test func aPictureDescribedLosesItsRoleWhileItsDescriptionStands() async throws {
        let w = try window(), app = w.app
        app.prompt = ""
        let photo = try picture(app, .start)
        #expect(app.rewriteRefusal != nil && app.describeRefusal == nil, "no prompt is needed")
        let task = try app.describe(photo)
        try await until("the writer is asked") { self.answer != nil }
        #expect(asked[0].order.gesture == .describe && asked[0].order.image?.isEmpty == false && asked[0].order.text == nil)
        #expect(asked[0].instruction == PromptWriterInstructions.instruction(for: .zImage, .describe))
        #expect(app.input(photo.id)?.role == .start, "nothing changes before it is written")
        answer?.yield(.finished(text: "A woman on a quay.", tokens: 6))
        _ = try await task.value
        #expect(app.prompt == "A woman on a quay." && app.promptRewritten && app.rewritten?.describes == true)
        #expect(app.input(photo.id)?.role == .neutral)
        app.backToMine()
        #expect(app.prompt == "" && app.input(photo.id)?.role == .start)
        app.prompt = "A woman on a quay."
        #expect(app.input(photo.id)?.role == .neutral, "redone")
    }

    @Test func aDescriptionStoppedLeavesTheRole() async throws {
        let w = try window(), app = w.app
        let photo = try picture(app, .start)
        let task = try app.describe(photo)
        try await until("the writer is asked") { self.answer != nil }
        app.stopRewriting()
        _ = try? await task.value
        #expect(app.prompt == "a quay" && app.input(photo.id)?.role == .start && app.problem == nil)
    }

    /// An image of the gallery is opened, and described from its own bytes; refused, nothing moves.
    @Test func anImageOfTheGalleryIsOpenedThenDescribed() async throws {
        let w = try window(), app = w.app
        let quay = try #require(app.selectedEntry)
        try w.image(2, "a dune")
        app.galleryOpen = true
        app.hasWriter = false
        #expect(throws: WriterRefusal.self) { try app.describe(quay) }
        #expect(app.galleryOpen)
        app.hasWriter = true
        let task = try app.describe(quay)
        #expect(!app.galleryOpen && app.selection == quay.id && app.prompt == "a quay")
        try await until("the writer is asked") { self.answer != nil }
        #expect(asked[0].order.image == quay.png)
        answer?.yield(.finished(text: "A stone quay.", tokens: 4))
        _ = try await task.value
        #expect(app.prompt == "A stone quay." && app.lineState.saysNew && app.inputs.isEmpty)
        app.backToMine()
        #expect(app.lineState.untouched)
    }

    // MARK: The field

    @Observable final class Shown {
        var text = "a quay"
        var arriving: String?
        var written = false
        var turn = 0
    }
    struct Field: View {
        @Bindable var shown: Shown
        let subjects: SubjectLibrary
        var body: some View {
            PromptField(text: $shown.text, subjects: subjects, focused: .constant(false), editable: shown.arriving == nil,
                        arriving: shown.arriving, written: shown.written, turn: shown.turn).frame(width: 400)
        }
    }

    /// The writer's text comes without a step of undo, then replaces the prompt in one: ⌘Z in the field gives it back.
    @Test func theFieldShowsItComeAndUndoesItAtOnce() async throws {
        let shown = Shown()
        let host = NSHostingView(rootView: Field(shown: shown, subjects: SubjectLibrary(library: MirrorStateTests.library())))
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 400, height: 200), styleMask: [.titled], backing: .buffered, defer: true)
        window.isReleasedWhenClosed = false
        window.contentView = host
        host.layoutSubtreeIfNeeded()
        let view = try #require(PromptTextView.current)
        func settled(_ what: String, _ holds: () -> Bool) async throws {
            try await until(what) { host.layoutSubtreeIfNeeded(); return holds() }
        }
        for text in ["A stone", "A stone quay", String(repeating: "A stone quay at dawn. ", count: 12)] {
            shown.arriving = text
            try await settled("it comes") { view.string == text }
        }
        #expect(shown.text == "a quay" && !view.isEditable && view.undoManager?.canUndo != true)
        #expect(view.textStorage?.attribute(.foregroundColor, at: 0, effectiveRange: nil) as? NSColor == Palette.liveInk)
        #expect(host.fittingSize.height > 60, "it grows with the text: \(host.fittingSize)")
        (shown.arriving, shown.written, shown.text) = (nil, true, "A stone quay at dawn.")
        try await settled("it is there") { view.string == "A stone quay at dawn." && view.isEditable }
        view.undo(nil)
        #expect(view.string == "a quay" && shown.text == "a quay" && view.undoManager?.canUndo == false)
        view.redo(nil)
        #expect(shown.text == "A stone quay at dawn.")
        // Stopped: the typed text is back, with nothing to undo.
        view.undo(nil)
        shown.written = false
        shown.arriving = "A"
        try await settled("another comes") { view.string == "A" }
        shown.arriving = nil
        try await settled("stopped") { view.string == "a quay" }
        #expect(view.textStorage?.attribute(.foregroundColor, at: 0, effectiveRange: nil) as? NSColor == .textColor)
        // The window's ⌘Z took a setting back while it wrote, and the line was put again: the prompt is still given back.
        shown.arriving = "A"
        try await settled("a third comes") { view.string == "A" }
        shown.turn += 1
        (shown.arriving, shown.written, shown.text) = (nil, true, "A quay at night.")
        try await settled("it is there") { view.string == "A quay at night." && view.isEditable }
        view.undo(nil)
        #expect(view.string == "a quay" && shown.text == "a quay")
    }
}
}
