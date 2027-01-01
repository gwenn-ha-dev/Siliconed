import AppKit
import Foundation
import Testing
@testable import SiliconedApp
@testable import SiliconedKit
@testable import SilicontrolHelp

extension OneAtATime {
/// **`silicontrol`'s commands on a state of the test's own**: this Mac's, or a mirror of another whose words the test says.
/// Serialized: a preference is read and put back.
@MainActor @Suite(.serialized) struct RemoteControlTests {
    static func remote(_ local: AppState, _ mirror: AppState? = nil) -> RemoteControl {
        let carrier = Carrier()
        carrier.mirror = mirror
        return RemoteControl(app: local, carrier: carrier)
    }

    /// A window that follows « Studio », which has `z-image` ready, and this Mac's own state behind it.
    @MainActor struct Followed {
        let b = MirrorStateTests.Borrower()
        let local = AppState(library: MirrorStateTests.library())
        let remote: RemoteControl

        init(edits: Bool = false, holds: Bool = false) {
            remote = RemoteControlTests.remote(local, b.app)
            b.join(launch: 1, holding: RemoteSync(entries: [], jobs: []))
            b.app.receive(.catalog(MirrorCatalog(ready: ["z-image"], traits: ["z-image": RemoteTraits(
                readsReferences: edits, readsImages: edits, startsFromImage: true, holdsStartImage: holds, steps: Array(1...50),
                weights: WeightChoices())], loras: [:], ceiling: 10 << 30)))
        }

        func clean() { for a in [local, b.app] { try? FileManager.default.removeItem(at: a.library.root) } }

        /// Runs `argv`, and hands the requests it sent to `answer` once there are `count`.
        func run(_ argv: [String], requests count: Int, _ answer: () -> Void) async throws -> [String: Any] {
            let before = b.sent.count
            let task = Task { @MainActor in Told(await remote.run(argv)) }
            for _ in 0..<500 where b.sent.count - before < count { try await Task.sleep(for: .milliseconds(10)) }
            answer()
            return await task.value.last
        }
    }

    struct Told: @unchecked Sendable {
        let last: [String: Any]
        init(_ last: [String: Any]) { self.last = last }
    }

    func error(_ o: [String: Any]) -> String? { o["error"] as? String }

    // MARK: - cancel, clear

    @Test func aCommandThatTakesNothingRefusesAnArgument() async {
        let app = AppState(library: MirrorStateTests.library()), remote = Self.remote(app)
        defer { try? FileManager.default.removeItem(at: app.library.root) }
        app.file = [QueueDoorTests.job(3), QueueDoorTests.job(4)]
        let a = await remote.run(["clear", "t3"])
        #expect(error(a) == "usage" && (a["hint"] as? String)?.contains("cancel t3") == true)
        #expect(app.file.map(\.ordinal) == [3, 4])
        #expect(error(await remote.run(["status", "now"])) == "usage")
        #expect(error(await remote.run(["models", "krea2"])) == "usage")
    }

    @Test func cancelTouchesNothingWhenANumberIsUnknown() async {
        let app = AppState(library: MirrorStateTests.library()), remote = Self.remote(app)
        defer { try? FileManager.default.removeItem(at: app.library.root) }
        app.file = [QueueDoorTests.job(3), QueueDoorTests.job(4)]
        #expect(error(await remote.run(["cancel", "t3", "t99"])) == "unknown_job")
        #expect(app.file.map(\.ordinal) == [3, 4])
        #expect(await remote.run(["cancel", "t3"])["removed"] as? [String] == ["t3"])
        #expect(app.file.map(\.ordinal) == [4])
    }

    // MARK: - The link down

    @Test func aGestureOfTheOtherMacsIsRefusedWhileTheLinkIsDown() async throws {
        let f = Followed(), b = f.b, app = f.b.app
        defer { f.clean() }
        try await b.receive([1, 2])
        app.file = [QueueDoorTests.job(3)]
        // A removal asked while the link stood, that ⌘Z would undo there.
        b.act { app.delete(app.history[0]) }
        app.receive(.removed([2]))
        app.linkChanged(.waiting, name: "Studio")
        #expect(app.linkBlocker != nil)
        let sent = b.sent.count
        for argv in [["cancel", "t3"], ["cancel"], ["clear"], ["remove", "i1"], ["undo"]] {
            #expect(error(await f.remote.run(argv)) == "link", "\(argv)")
        }
        #expect(b.sent.count == sent && b.undo.canUndo && app.history.map(\.ordinal) == [1])
    }

    /// **⌘Z of a removal the other Mac holds, the link down**: the step stays for when the link is back; one of this Mac's, asked
    /// after such a removal, is undone meanwhile.
    @Test func aStepOfTheOtherMacsWaitsForTheLink() async throws {
        let f = Followed(), b = f.b, app = f.b.app
        defer { f.clean() }
        try await b.receive([1, 2])
        b.act { app.delete(app.history[0]) }
        app.receive(.removed([2]))
        let own = NSObject()
        var undone = 0
        b.act { b.undo.registerUndo(withTarget: own) { _ in undone += 1 } }
        app.linkChanged(.waiting, name: "Studio")
        #expect(await f.remote.run(["undo"])["ok"] as? Bool == true)
        #expect(undone == 1)
        let sent = b.sent.count
        b.undo.undo()
        for _ in 0..<500 where !b.undo.canUndo { try await Task.sleep(for: .milliseconds(2)) }
        #expect(b.undo.canUndo && b.sent.count == sent && app.problem != nil)
        b.join(launch: 1, holding: RemoteSync(entries: [1], jobs: []))
        #expect(await f.remote.run(["undo"])["ok"] as? Bool == true)
        #expect(b.sent.last == .restoreImages([2]))
    }

    /// `enlarge --detailed` answers its one job as on this Mac, and `models` says whose license is accepted there.
    @Test func anEnlargementThereAnswersAsHere() async throws {
        let f = Followed(), b = f.b, r = Restorer.all[0]
        let url = FileManager.default.temporaryDirectory.appending(path: "there-\(UUID().uuidString).png")
        try MirrorStateTests.png().write(to: url)
        defer { f.clean(); try? FileManager.default.removeItem(at: url) }
        func accepted() async -> Bool? {
            (await f.remote.run(["models"])["models"] as? [[String: Any]])?.first { $0["id"] as? String == "z-image" }?["license_accepted"] as? Bool
        }
        #expect(await accepted() == nil)
        b.app.receive(.libraryNews(.library(RemoteLibrary(
            parts: [.init(model: "z-image", installed: [], isReady: true, stack: nil, bytes: 1, accepted: true, plans: [])],
            tools: [.init(tool: .restorer(r.id), stack: r.preselectedStack, bytes: 1, accepted: true, plans: [])], downloads: 0, free: nil))))
        #expect(await accepted() == true)
        let request = b.link.nextRequest
        let a = try await f.run(["enlarge", url.path, "--detailed"], requests: 1) {
            b.app.receive(.answer(request: request, .queued(ordinal: 7, estimate: nil, width: 16, height: 16)))
        }
        #expect((a["job"] as? [String: Any])?["job"] as? String == "t7", "\(a)")
        #expect(a["jobs"] == nil && a["computing_on"] as? String == "Studio")
    }

    /// A crop would wait a minute for an image that cannot come.
    @Test func aCropIsRefusedAtOnceWhileTheLinkIsDown() async throws {
        let f = Followed(), app = f.b.app
        defer { f.clean() }
        app.history = [Entry(ordinal: 1, job: 1, png: try MirrorStateTests.png(), vignette: try MirrorStateTests.image(), width: 1024, height: 1024,
                             seed: 1, timings: Engine.Timings(), footprints: Engine.Footprints(), evaluations: 1,
                             settings: MirrorProjection.settings(MirrorStateTests.job(1)), metadata: [:])]
        app.linkChanged(.waiting, name: "Studio")
        let start = ContinuousClock.now
        #expect(error(await f.remote.run(["crop", "i1", "--box", "0,0,512,512"])) == "link")
        #expect(ContinuousClock.now - start < .seconds(20))
    }

    /// What touches this window alone goes on.
    @Test func anImageOnlyHereIsRemovedWhileTheLinkIsDown() async throws {
        let f = Followed(), b = f.b, app = f.b.app
        defer { f.clean() }
        try await b.receive([1])
        b.join(launch: 2, holding: RemoteSync(entries: [], jobs: []))
        let kept = try #require(app.history.first)
        #expect(kept.isHereAlone)
        app.linkChanged(.waiting, name: "Studio")
        b.undo.groupsByEvent = true
        #expect(await f.remote.run(["remove", kept.name])["ok"] as? Bool == true)
        #expect(app.history.isEmpty)
        #expect(await f.remote.run(["undo"])["ok"] as? Bool == true)
        #expect(app.history.map(\.id) == [kept.id])
    }

    // MARK: - This Mac's own, behind a mirror

    @Test func theLibraryOpenedIsThisMacs() async throws {
        let f = Followed(), other = MirrorStateTests.library().root
        defer { f.clean(); try? FileManager.default.removeItem(at: other) }
        let store = other.appendingPathComponent("store/other.safetensors")
        try FileManager.default.createDirectory(at: store.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("x".utf8).write(to: store)
        let own = f.local.library.root.path
        func path(_ o: [String: Any]) -> String? { (o["library"] as? [String: Any])?["path"] as? String }
        let opened = await f.remote.run(["library", "open", other.path])
        #expect(f.local.library.root.path == other.path)
        #expect(path(opened) == other.path)
        #expect(path(await f.remote.run(["library"])) == other.path)
        let back = await f.remote.run(["library", "local"])
        #expect(f.local.library.root.path == own && path(back) == own)
    }

    @Test func shortPromptsAreThisMacsSetting() async {
        let f = Followed(), was = UserDefaults.standard.object(forKey: "writesShortPrompts")
        defer { UserDefaults.standard.set(was, forKey: "writesShortPrompts"); f.clean() }
        (f.local.writesShortPrompts, f.b.app.writesShortPrompts) = (true, true)
        _ = await f.remote.run(["set", "short-prompts", "off"])
        #expect(!f.local.writesShortPrompts && !f.b.app.writesShortPrompts)
    }

    // MARK: - Renders on the Mac followed

    @Test func modelsSaysWhichEndOnAnImage() async throws {
        for holds in [true, false] {
            let f = Followed(holds: holds)
            defer { f.clean() }
            let models = try #require(await f.remote.run(["models"])["models"] as? [[String: Any]])
            #expect(models.first { $0["id"] as? String == "z-image" }?["last_image"] as? Bool == holds)
        }
    }

    /// Two alternatives, the second refused there: the first, taken, is taken back.
    @Test func aRequestTakenInPartIsTakenBack() async throws {
        let f = Followed(), b = f.b
        defer { f.clean() }
        let first = b.link.nextRequest
        let last = try await f.run(["add", "--model", "z-image", "a {quay|bridge}"], requests: 2) {
            b.app.receive(.answer(request: first, .queued(ordinal: 7, estimate: nil, width: 1024, height: 1024)))
            b.app.receive(.answer(request: first + 1, .refused(.text("no"))))
        }
        #expect(error(last) == "refused")
        #expect(b.sent.contains(.removeJob(7)))
    }

    @Test func aRequestTheQueueHasNoRoomForIsNotSent() async {
        let f = Followed(), b = f.b
        defer { f.clean() }
        b.app.file = (1..<AppState.maxQueueLength).map(QueueDoorTests.job)
        let sent = b.sent.count
        // Never answered if it were sent: the test does not wait for it.
        let task = Task { @MainActor in Told(await f.remote.run(["add", "--model", "z-image", "a {quay|bridge}"])) }
        for _ in 0..<50 { try? await Task.sleep(for: .milliseconds(10)) }
        #expect(b.sent.count == sent)
        guard b.sent.count == sent else { return }
        #expect(error(await task.value.last) == "queue_full")
    }

    /// `grid --ref` with no format leaves it to the other Mac, as `add --ref`; a format typed is sent.
    @Test func aGridsEditTakesItsFormatFromImageOne() async throws {
        let f = Followed(edits: true), b = f.b
        defer { f.clean() }
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID()).png")
        try PNG.data(MirrorStateTests.image(600)).write(to: file)
        defer { try? FileManager.default.removeItem(at: file) }
        func side(_ extra: [String]) async throws -> Int? {
            let request = b.link.nextRequest
            _ = try await f.run(["grid", "--model", "z-image", "--ref", file.path, "--x", "seed=1,2", "make it night"] + extra, requests: 1) {
                b.app.receive(.answer(request: request, .refused(.text("no"))))
            }
            return b.sent.reversed().lazy.compactMap { if case .grid(let g) = $0 { g.job.width } else { nil } }.first
        }
        #expect(try await side([]) == 0)
        #expect(try await side(["1024x1024"]) == 1024)
    }

    @Test func theLenderDerivesAnEditsFormatAndBoundsIt() throws {
        let denoising = Family.qwenImage21.drawnDenoiser
        let wide = ReferenceImage(source: .image(try MirrorStateTests.image()), vignette: NSImage(), name: "wide", width: 1600, height: 800)
        var r = MirrorStateTests.job(1)
        (r.width, r.height) = (0, 0)
        MirrorServer.deriveFormat(of: &r, from: wide, by: denoising)
        #expect(r.width > r.height && r.height >= 512 && r.width * r.height <= denoising.editingSurface)
        try MirrorServer.checkSurface(of: r, by: denoising)
        (r.width, r.height) = (2048, 2048)
        MirrorServer.deriveFormat(of: &r, from: wide, by: denoising)
        #expect(r.width == 2048, "a format typed stays")
        #expect(throws: (any Error).self) { try MirrorServer.checkSurface(of: r, by: denoising) }
    }

    /// The render another Mac's was to replace began while the door judged: said so, for one render as for a series, whose
    /// `.cancelled` stays when the queue was emptied.
    @Test func aRenderStartedAtTheDoorIsSaidToTheOtherMac() async {
        for series in [false, true] {
            for began in [true, false] {
                let app = MirrorStateTests.lender([], UndoManager()), server = MirrorStateTests.server(app)
                app.file = [QueueDoorTests.job(3)]
                var said: (any Error)?
                do {
                    try await server.entering(replacing: 3) {
                        let job = app.file.removeFirst()
                        if began { app.currentJob = job } else { app.complete(job, .removed) }
                        if series { throw EngineError.cancelled }
                    }
                } catch { said = error }
                if began {
                    #expect((said as? MirrorServer.Refused)?.refusal == .renderStarted, "series: \(series)")
                } else { #expect(said as? EngineError == (series ? .cancelled : nil)) }
            }
        }
    }

    /// A series of the window's is known by the series published, no answer having named its cells.
    @Test func waitTakesASeriesOfTheWindow() async throws {
        let f = Followed(), app = f.b.app
        defer { f.clean() }
        let grid = try RenderGrid(RenderGrid.Base(prompt: "a quay", seed: 1, steps: 8), x: .consecutiveSeeds(count: 2))
        app.series[2] = GridRun(ordinal: 2, grid: grid, settings: MirrorProjection.settings(MirrorStateTests.job(1)), jobs: [], references: 0)
        #expect(error(await f.remote.run(["wait", "g3"])) == "unknown_job")
        #expect(error(await f.remote.run(["wait", "g2"])) != "unknown_job")
    }

    // MARK: - Uploads

    @Test func aFileGoesToTheLibraryOpenedSince() throws {
        let app = MirrorStateTests.lender([], UndoManager()), first = app.library, second = MirrorStateTests.library()
        defer { for l in [first, second] { try? FileManager.default.removeItem(at: l.root) } }
        let hub = UploadHub(app: app, send: { _, _ in }, importing: { _ in })
        app.library = second
        hub.offer(UploadOffer(id: 1, name: "a.safetensors", size: 8), from: MirrorStateTests.client)
        func there(_ l: Library) -> Bool { FileManager.default.fileExists(atPath: UploadStore.directory(in: l).path) }
        #expect(there(second) && !there(first))
    }

    @Test func anUploadStoppedByTheLenderIsNoLongerSent() throws {
        _ = NSApplication.shared
        var stopped: [UInt32] = []
        let link = MirrorLink(macName: "Studio", send: { _ in }, sendBlob: { _, _ in },
                              uploadPort: UploadPort(linked: { true }, send: { _, _ in }, cancel: { stopped.append($0) }))
        let library = MirrorStateTests.library()
        let app = AppState(mirroring: link, library: library, subjects: SubjectLibrary(library: library))
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID()).safetensors")
        try Data(count: 1 << 20).write(to: file)
        defer { for u in [file, library.root] { try? FileManager.default.removeItem(at: u) } }
        let source = UploadSource(url: file, size: 1 << 20, progress: { _ in }, finished: { _ in })
        link.uploads.current = .init(id: 4, url: file, name: "a.safetensors", size: 1 << 20, source: source, cancellation: Cancellation())
        app.receive(upload: .uploadResult(id: 4, .failed(.cancelled)))
        #expect(stopped == [4])
        #expect(link.uploads.current == nil)
    }

    /// An installation over before its first word went out: who asked hears that it began and ended.
    @Test func aShortInstallationIsToldToWhoAskedIt() async throws {
        let app = MirrorStateTests.lender([], UndoManager()), client = MirrorStateTests.client
        defer { try? FileManager.default.removeItem(at: app.library.root) }
        var heard: [(SessionMessage, Data?)] = []
        let host = MirrorLibraryHost(app: app, send: { heard.append(($0, $1)) }, names: { _ in nil })
        func jobs() -> [Bool] {
            heard.compactMap { m, to in if to == client, case .libraryNews(.job(let j)) = m { j != nil } else { nil } }
        }
        host.asked(by: client)
        app.libraryJob = "Installing"
        await Task.yield()
        app.libraryJob = nil
        for _ in 0..<300 where jobs().count < 2 { try await Task.sleep(for: .milliseconds(10)) }
        #expect(jobs() == [true, false])
        // Told once: the next job of this Mac's own is nobody's.
        heard = []
        app.libraryJob = "Importing"
        try await Task.sleep(for: .milliseconds(700))
        app.libraryJob = nil
        try await Task.sleep(for: .milliseconds(700))
        #expect(jobs().isEmpty)
    }

    // MARK: - The client, and the codes

    @Test func aLastLineWithoutAVerdictIsNoSuccess() {
        #expect(ControlSocket.exitCode(["ok": true]) == 0)
        #expect(ControlSocket.exitCode(["ok": false, "error": "busy"]) == 1)
        #expect(ControlSocket.exitCode(["ok": false, "error": "usage"]) == 2)
        #expect(ControlSocket.exitCode(["type": "added", "job": "t3"]) == 3)
        #expect(ControlSocket.exitCode(nil) == 3)
    }

    /// **Every code a command may answer is in `help errors`**, in both languages: read in the sources, where each is written out.
    /// The engine's own (`EngineError.code`) are named there as a whole.
    @Test func everyErrorCodeIsInTheTable() throws {
        let sources = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources")
        let called = #/(?:Refusal|failure|fail)\("([a-z_]+)"|Failure\(code: "([a-z_]+)"|\["error"\] as\? String \?\? "([a-z_]+)"|[cC]ode \?\? "([a-z_]+)"/#
        let made = #/\.init\("([a-z_]+)"/#
        let chosen = #/\? "(link|queue_full)" : "(refused|queue_full)"/#
        var codes = Set<String>()
        for folder in ["SiliconedApp/RemoteControl", "SiliconedApp/State/WriterGesture.swift", "Silicontrol", "SilicontrolHelp", "Measurement"] {
            let root = sources.appendingPathComponent(folder)
            let files = root.pathExtension == "swift" ? [root]
                : (FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil)?.compactMap { $0 as? URL } ?? []).filter { $0.pathExtension == "swift" }
            try #require(!files.isEmpty, "\(folder)")
            for file in files {
                let text = try String(contentsOf: file, encoding: .utf8)
                for m in text.matches(of: called) { for c in [m.1, m.2, m.3, m.4] { if let c { codes.insert(String(c)) } } }
                for m in text.matches(of: chosen) { codes.formUnion([String(m.1), String(m.2)]) }
                if file.lastPathComponent == "WriterGesture.swift" { for m in text.matches(of: made) { codes.insert(String(m.1)) } }
            }
        }
        #expect(codes.count > 50)
        for pages in [RemoteControlHelp.english, RemoteControlHelp.french] {
            let page = try #require(pages.pages["errors"])
            var table = Set<String>()
            for m in page.matches(of: #/(?m)^ {2}([a-z_]+(?:, [a-z_]+)*) /#) { table.formUnion(m.1.split(separator: ", ").map(String.init)) }
            #expect(codes.subtracting(table).sorted() == [])
        }
    }
}
}
