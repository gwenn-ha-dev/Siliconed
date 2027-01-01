import AppKit
import Foundation
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// **The app's state as a borrower and as a lender**, without a network: what the other Mac says is handed to it, what it
/// would send is read back.
@MainActor struct MirrorStateTests {
    /// A mirror, and what it sent.
    @MainActor final class Borrower {
        let link: MirrorLink
        let app: AppState
        let undo = UndoManager()
        private(set) var sent: [SessionMessage] = []
        private var blobs: UInt32 = 0

        init() {
            var tell: (SessionMessage) -> Void = { _ in }
            link = MirrorLink(macName: "Studio", send: { tell($0) }, sendBlob: { _, _ in })
            let library = MirrorStateTests.library()
            app = AppState(mirroring: link, library: library, subjects: SubjectLibrary(library: library))
            app.undoManager = undo
            undo.groupsByEvent = false
            tell = { [weak self] in self?.sent.append($0) }
        }

        func join(launch: UInt64, holding sync: RemoteSync) {
            app.linkChanged(.connected(Hello(name: "Studio", machine: Mac.current(), launch: launch)), name: "Studio")
            app.receive(.synced(sync))
        }

        /// The other Mac's images `ordinals`, of its job 1, sent and read.
        func receive(_ ordinals: [Int]) async throws {
            for o in ordinals {
                blobs += 1
                app.receive(.entry(RemoteEntry(ordinal: o, job: MirrorStateTests.job(1), width: 8, height: 8, seed: UInt64(o),
                                               timings: Engine.Timings(), footprints: Engine.Footprints(), evaluations: 1,
                                               metadata: [:], png: blobs)))
                app.receive(blob: blobs, try MirrorStateTests.png())
            }
            await link.receiving?.value
        }

        func act(_ change: () -> Void) {
            undo.beginUndoGrouping()
            change()
            undo.endUndoGrouping()
        }
    }

    /// Every state here is made on one: with it an application, whose window a toast is read out through.
    /// Nothing is on disk until a test writes there: the one that does removes `root`.
    static func library() -> Library {
        _ = NSApplication.shared
        return Library(root: FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-tests-\(UUID().uuidString)"))
    }

    static func job(_ ordinal: Int) -> RemoteJob {
        RemoteJob(ordinal: ordinal, model: "z-image", modelName: "Z-Image", prompt: "a quay", width: 512, height: 512, steps: 8,
                  defaultSteps: 8, loras: [], seeds: [1], solver: .euler, previews: false)
    }

    static func image(_ side: Int = 8) throws -> CGImage {
        let c = try #require(CGContext(data: nil, width: side, height: side, bitsPerComponent: 8, bytesPerRow: 0,
                                       space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        return try #require(c.makeImage())
    }

    static func png() throws -> Data { try PNG.data(image()) }

    /// The turbo LoRA asked of the lender is waited for while the job it asked can bring it: through that job's end, its catalog
    /// comes after; no longer once the lender refused it, nor once another job begins.
    @Test func aTurboLoRARefusedOrFailedIsNoLongerAwaited() throws {
        let b = Borrower(), model = ModelCard.of(.h3)
        b.join(launch: 1, holding: RemoteSync(entries: [], jobs: []))
        let job = SessionMessage.libraryNews(.job(RemoteLibraryJob(task: .downloadingTurbo(model.id), progress: nil)))
        let refusal = SessionMessage.refused(.app(.licenseMismatch(model: model.id)))
        b.app.turboAwaited = .init(model: model)
        b.app.receive(refusal)
        #expect(b.app.turboAwaited == nil)
        b.app.turboAwaited = .init(model: model)
        b.app.receive(job)
        b.app.receive(refusal)
        b.app.receive(.libraryNews(.job(nil)))
        #expect(b.app.turboAwaited?.model == model)
        b.app.receive(job)
        #expect(b.app.turboAwaited == nil)
    }

    /// Started again, the other Mac lists nothing and numbers from 1: the images it had made stay, before none of the new
    /// ones, and a removal of theirs is never asked of it — its number is another image's there.
    @Test func aLenderStartedAgainLosesNoImage() async throws {
        let b = Borrower()
        b.join(launch: 1, holding: RemoteSync(entries: [], jobs: []))
        try await b.receive([1, 2, 3])
        let made = b.app.history.map(\.id)
        #expect(made.count == 3)

        b.join(launch: 2, holding: RemoteSync(entries: [], jobs: []))
        #expect(b.app.history.map(\.id) == made)
        #expect(b.link.held.sorted == [], "nothing of the former launch is said held")
        #expect(b.app.problem != nil, "the window says it")

        try await b.receive([1, 2])
        #expect(b.app.history.map(\.ordinal) == [2, 1, 0, -1, -2])
        #expect(b.app.history.suffix(3).map(\.id) == made)

        let kept = try #require(b.app.history.last)
        b.act { b.app.delete(kept) }
        #expect(b.app.history.map(\.ordinal) == [2, 1, 0, -1])
        #expect(!b.sent.contains { if case .deleteImages = $0 { true } else { false } })

        // The same launch joined again: what it no longer lists was removed there.
        b.join(launch: 2, holding: RemoteSync(entries: [2], jobs: []))
        #expect(b.app.history.map(\.ordinal) == [2, 0, -1])
    }

    static func entry(_ ordinal: Int, owner: Data? = nil) throws -> Entry {
        Entry(ordinal: ordinal, job: 1, png: try png(), vignette: try image(), width: 8, height: 8, seed: 1, timings: Engine.Timings(),
              footprints: Engine.Footprints(), evaluations: 1, settings: MirrorProjection.settings(job(1)), metadata: [:], owner: owner)
    }

    /// This Mac's own state on an empty library, its history holding `entries`.
    static func lender(_ entries: [Entry], _ undo: UndoManager) -> AppState {
        let app = AppState(library: library())
        undo.groupsByEvent = false
        app.undoManager = undo
        app.history = entries
        app.lastImage = entries.map(\.ordinal).max() ?? 0
        return app
    }

    /// Another program renders: the job waits and runs once the lock is free, and « Stop » ends the wait. The lock is the test's own.
    @Test func aRenderWaitsForAnotherPrograms() async throws {
        let app = Self.lender([], UndoManager())
        let path = FileManager.default.temporaryDirectory.appendingPathComponent("held-\(UUID()).lock").path
        defer { try? FileManager.default.removeItem(atPath: path) }
        var other = try RenderLock.acquire(path) { _ in }
        #expect(other != nil)
        var runs = 0
        let run: (Job) async -> SiliconedApp.Issue = { job in
            runs += 1
            do { _ = try RenderLock.acquire(path) { _ in }; return .finished } catch {
                let p = Problem(error)
                app.fail(job, p)
                return .failed(p)
            }
        }
        let first = MirrorProjection.job(Self.job(1), ordinal: 1), second = MirrorProjection.job(Self.job(2), ordinal: 2)
        let waiting = Task { await app.executeWhenFree(first, lock: path, run: run) }
        while !app.machineHeld { await Task.yield() }
        #expect(app.problem == nil)
        other = nil
        let freed = Date()
        guard case .finished = await waiting.value else { Testing.Issue.record("the job did not run once the lock was free"); return }
        #expect(runs == 2 && !app.machineHeld && app.heldJobs == [1])
        #expect(app.measurements.begin.map { $0 >= freed } == true, "its time runs from the end of the wait")

        other = try RenderLock.acquire(path) { _ in }
        let stopped = Task { await app.executeWhenFree(second, lock: path, run: run) }
        while !app.machineHeld { await Task.yield() }
        stopped.cancel()
        guard case .stopped = await stopped.value else { Testing.Issue.record("Stop did not end the wait"); return }
        #expect(!app.machineHeld && other != nil)
    }

    /// A render that ends between a removal and its « Undo » moves every place: the images come back by their number.
    @Test func undoPutsAnImageBackByItsOrdinal() throws {
        let undo = UndoManager()
        let app = Self.lender(try [5, 4, 3, 2, 1].map { try Self.entry($0) }, undo)
        undo.beginUndoGrouping()
        app.delete([app.history[1], app.history[3]])
        undo.endUndoGrouping()
        #expect(app.history.map(\.ordinal) == [5, 3, 1])
        app.admit(try Self.entry(6), image: try Self.image(), shows: false)
        app.admit(try Self.entry(7), image: try Self.image(), shows: false)
        undo.undo()
        #expect(app.history.map(\.ordinal) == [7, 6, 5, 4, 3, 2, 1])
        undo.redo()
        #expect(app.history.map(\.ordinal) == [7, 6, 5, 3, 1])
        undo.undo()
        #expect(app.history.map(\.ordinal) == [7, 6, 5, 4, 3, 2, 1])
    }

    static let client = Data("client".utf8)

    /// `app` lent: a host that never listens.
    static func server(_ app: AppState) -> MirrorServer {
        MirrorServer(app: app, host: RemoteHost(hello: Hello(name: "Studio", machine: Mac.current()), service: nil)) { _ in nil }
    }

    /// **A lender rich in LoRAs is still heard**: the catalog is one message, and the borrower ends the session on one
    /// past `Frame.maximumPayload` — 200 LoRAs of a family, 20 imported models of it ready.
    @Test func aLargeCatalogFitsOneMessage() throws {
        let app = Self.lender([], UndoManager())
        defer { try? FileManager.default.removeItem(at: app.library.root) }
        let folder = app.library.loraFolder(.zImage)
        try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
        let lora = try Self.loraFile()
        for i in 0..<200 {
            try lora.write(to: URL(fileURLWithPath: "\(folder)/a_descriptive_style_lora_as_downloaded_from_its_publisher_version_2_rank_32_bf16_step_\(i).safetensors"))
        }
        let models = (0..<20).map { "z-image/an-imported-checkpoint-\($0)" }
        app.readySet = Set(models)
        var catalog = Self.server(app).catalogSnapshot()
        // Their files are not here to read their traits: said as a lender would, so that they weigh in the message.
        for id in models {
            catalog.traits[id] = RemoteTraits(readsReferences: false, readsImages: false, startsFromImage: true,
                                              steps: Array(1...50), weights: WeightChoices())
        }
        let message = try WireJSON.encode(SessionMessage.catalog(catalog))
        #expect(message.count <= Frame.maximumPayload)
        // Whole on the other side: every model of the family has all of them.
        guard case .catalog(let read) = try WireJSON.decode(SessionMessage.self, from: message) else {
            Issue.record("not a catalog"); return
        }
        #expect(models.allSatisfy { read.loras(for: $0).count == 200 })
        #expect(read.loras(for: "anima").isEmpty)
    }

    /// **A queue and a series of long prompts are one message each**: a prompt is written once, however many renders say it;
    /// what would not fit is refused before it enters the queue.
    @Test func longPromptsFitOneMessage() throws {
        let app = Self.lender([], UndoManager()), server = Self.server(app)
        func jobs(_ prompts: [String]) -> [RemoteJob] {
            prompts.enumerated().map { i, text in
                var job = Self.job(i + 1)
                (job.prompt, job.modelPrompt) = (text, "written " + text)
                return job
            }
        }
        let long = String(repeating: "a quay at dawn, ", count: 2500), same = jobs(Array(repeating: long, count: 64))
        app.file = same.map { j in
            var job = MirrorProjection.job(j, ordinal: j.ordinal)
            job.owner = Self.client
            return job
        }
        let queue = SessionMessage.queue(server.queueSnapshot(for: Self.client, MirrorServer.Tick(app)))
        let grid = try RenderGrid(RenderGrid.Base(prompt: long, seed: 1, steps: 8), x: .consecutiveSeeds(count: 64))
        let series = SessionMessage.series(RemoteSeries(ordinal: 1, spec: RemoteGridSpec(grid), job: same[0], cells: same, issues: [3: .finished]))
        for m in [queue, series] {
            let message = try WireJSON.encode(m)
            #expect(message.count < 4 * long.utf8.count, "\(message.count) bytes")
            #expect(try WireJSON.decode(SessionMessage.self, from: message) == m)
        }
        #expect(server.published(jobs([long]), to: Self.client))
        #expect(!server.published(jobs((0..<64).map { "\($0) " + long }), to: Self.client))
        #expect(!server.published(jobs([String(repeating: "x", count: Frame.maximumPayload)]), to: Self.client))
        // A rank no text has: refused, not trusted.
        #expect(throws: (any Error).self) { try WireJSON.decode(SharedText.self, from: Data("3".utf8)) }
        #expect(throws: (any Error).self) { try WireJSON.decode(SharedText.self, from: Data("-1".utf8)) }
    }

    /// A safetensors of one adapted module, zeros: the least a LoRA file is.
    static func loraFile() throws -> Data {
        let header: [String: Any] = ["m.lora_A.weight": ["dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]],
                                     "m.lora_B.weight": ["dtype": "F32", "shape": [1, 1], "data_offsets": [4, 8]]]
        let json = try JSONSerialization.data(withJSONObject: header, options: .sortedKeys)
        return withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json + Data(count: 8)
    }

    /// The turbo LoRA the library holds is known from the launch: it is not offered for download again.
    @Test func aTurboLoRAAlreadyThereIsNotOfferedAtLaunch() throws {
        let library = Self.library(), model = ModelCard.of(.mossImage), turbo = try #require(model.turbo)
        #expect(AppState(library: library).turboToOffer(model) != nil)
        let file = library.root.appendingPathComponent("store/" + turbo.file.place)
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Self.loraFile().write(to: file)
        #expect(AppState(library: library).turboToOffer(model) == nil)
    }

    /// A history cleared at once is one removal: « Undo » gives it back whole, however many images it had.
    @Test func clearingAMirrorIsUndoneWhole() throws {
        let app = Self.lender(try (1...200).reversed().map { try Self.entry($0, owner: $0 == 7 ? nil : Self.client) }, UndoManager())
        let before = app.history.map(\.id)
        let server = Self.server(app)
        let mine = (1...200).filter { $0 != 7 }
        server.handle(.deleteImages(Array(1...200)), from: Self.client)
        #expect(app.history.map(\.ordinal) == [7], "this Mac's own image is not the client's to remove")
        server.handle(.restoreImages(mine), from: Self.client)
        #expect(app.history.map(\.id) == before)
    }

    /// A client's crop and its removals are its own gestures: this Mac's ⌘Z, its choice and its marks stay what they were.
    @Test func aClientsCropIsNotTheLendersToUndo() async throws {
        let undo = UndoManager()
        let app = Self.lender(try [4, 3, 2, 1].map { try Self.entry($0, owner: $0 == 3 ? Self.client : nil) }, undo)
        let chosen = app.history[2].id, marks = Set(app.history.filter { $0.owner == nil }.map(\.id))
        app.selection = chosen
        app.marked = marks

        await app.crop(app.history[1], box: Crop.Box(x: 0, y: 0, width: 4, height: 4), forAnotherMac: true)
        #expect(app.history.map(\.ordinal) == [5, 4, 3, 2, 1])
        #expect(app.history[0].owner == Self.client)
        #expect(!undo.canUndo)
        #expect(app.selection == chosen && app.marked == marks)

        Self.server(app).handle(.deleteImages([3, 5]), from: Self.client)
        #expect(app.history.map(\.ordinal) == [4, 2, 1])
        #expect(!undo.canUndo)
        #expect(app.selection == chosen && app.marked == marks)

        undo.beginUndoGrouping()
        await app.crop(app.history[1], box: Crop.Box(x: 0, y: 0, width: 4, height: 4))
        undo.endUndoGrouping()
        #expect(undo.canUndo, "this Mac's own crop is")
        #expect(app.selection == app.history[0].id)

        // A client's image cropped by the user of this Mac: their gesture, shown to them and theirs to undo.
        let ofClient = try Self.entry(9, owner: Self.client)
        app.history.insert(ofClient, at: 0)
        undo.removeAllActions()
        undo.beginUndoGrouping()
        await app.crop(ofClient, box: Crop.Box(x: 0, y: 0, width: 4, height: 4))
        undo.endUndoGrouping()
        #expect(undo.canUndo && app.selection == app.history[0].id && app.history[0].owner == Self.client)
    }

    /// A crop that fails on the lender is said to the Mac that asked for it, and not there; this Mac's own is said here.
    @Test func aFailedCropIsSaidToItsAsker() async throws {
        let app = Self.lender([], UndoManager()), box = Crop.Box(x: 0, y: 0, width: 4, height: 4)
        let unread = Entry(ordinal: 1, job: 1, png: Data("no picture".utf8), vignette: try Self.image(), width: 8, height: 8, seed: 1,
                           timings: Engine.Timings(), footprints: Engine.Footprints(), evaluations: 1,
                           settings: MirrorProjection.settings(Self.job(1)), metadata: [:], owner: Self.client)
        app.history = [unread]
        #expect(await !app.crop(unread, box: box, forAnotherMac: true))
        #expect(app.toast == nil && app.history.count == 1)
        #expect(await !app.crop(unread, box: box))
        #expect(app.toast == AppRefusal.cropFailed.sentence)

        let b = Borrower()
        b.join(launch: 1, holding: RemoteSync(entries: [], jobs: []))
        try await b.receive([1])
        await b.app.commitCrop(b.app.history[0], box: box)
        #expect(b.link.cropsAsked == 1)
        b.app.receive(.cropRefused(1, .app(.cropFailed)))
        #expect(b.app.toast == AppRefusal.cropFailed.sentence)
        #expect(b.link.cropsAsked == 0 && b.link.cropRefused?.ordinal == 1)
    }

    /// **The images another Mac no longer has are this Mac's once the window leaves it**: the newest of its history, in their
    /// order, numbered here, none shown in place of the one that was.
    @Test func imagesHeldAloneJoinThisMacsHistory() throws {
        let app = Self.lender(try [2, 1].map { try Self.entry($0) }, UndoManager())
        app.selection = app.history[1].id
        let shown = app.selection, kept = try [-1, -2].map { try Self.entry($0) }
        app.adopt(kept, saved: [kept[0].id])
        #expect(app.saved.contains(kept[0].id) && app.unsaved.contains { $0.id == kept[1].id })
        #expect(!app.unsaved.contains { $0.id == kept[0].id }, "exported from the other Mac's window: not asked for again")
        #expect(app.history.map(\.id).prefix(2) == kept.map(\.id)[...])
        #expect(app.history.map(\.ordinal) == [4, 3, 2, 1])
        #expect(app.selection == shown)
    }

    /// **The link over for good answers everything that waits for it**: a request not numbered, a render under way, one
    /// waiting, an enlargement — as failed, the queue empty by then — and the mirror left is freed.
    @Test(arguments: [true, false]) func aRefusedLinkAnswersEveryWait(refused: Bool) async throws {
        weak var state: AppState?, linkHeld: MirrorLink?
        do {
            let b = Borrower(), app = b.app, link = b.link
            state = app; linkHeld = link
            b.join(launch: 1, holding: RemoteSync(entries: [], jobs: []))
            try await b.receive([1])
            b.act { app.delete(app.history[0]) }
            #expect(b.undo.canUndo)
            var answers: [RemoteAnswer] = [], ends: [Int: Bool] = [:], left: [Int] = [], enlargements = 0
            for o in [1, 2, 3] {
                try link.render(MirrorProjection.job(Self.job(0), ordinal: 0)) { answers.append($0) }
                if o < 3 { app.receive(.answer(request: o, .queued(ordinal: o, estimate: nil, width: 512, height: 512))) }
            }
            var queue = RemoteQueue()
            queue.current = Self.job(1)
            queue.waiting = [Self.job(2)]
            app.receive(.queue(queue))
            link.enlargeWaiters[1] = [{ if case .refused = $0 { enlargements += 1 } }]
            // As `silicontrol wait` listens: it holds the state it follows.
            _ = app.subscribe { s in
                guard case .finished(let job, let issue) = s else { return }
                if case .failed = issue { ends[job.ordinal] = true } else { ends[job.ordinal] = false }
                left.append(app.file.count + (app.currentJob == nil ? 0 : 1))
            }
            #expect(answers.count == 2)

            if refused { app.linkChanged(.refused(.forgotten), name: "Studio") } else { app.leaveMirror() }
            #expect(answers.count == 3)
            #expect({ if case .refused? = answers.last { true } else { false } }())
            #expect(ends == [1: true, 2: true])
            #expect(left == [0, 0])
            #expect(enlargements == 1)
            #expect(app.linkBlocker != nil)

            // Asked after it: refused at once.
            try link.render(MirrorProjection.job(Self.job(0), ordinal: 0)) { answers.append($0) }
            #expect(answers.count == 4)
            if refused { app.leaveMirror() }
            #expect(ends.count == 2, "told once")
            #expect(!b.undo.canUndo)
        }
        for _ in 0..<50 where state != nil { try await Task.sleep(for: .milliseconds(20)) }
        #expect(state == nil && linkHeld == nil)
    }

    /// The queue goes on while the quit's export is open: an image finished then is asked for before leaving; nothing left,
    /// nothing is asked again.
    @Test func quittingDecidesAgainAfterItsExport() async throws {
        let first = try Self.entry(1), late = try Self.entry(2)
        var history = [first], saved: Set<Entry.ID> = [], exports: [[Int]] = [], questions = 0
        func leaves(_ answer: (([Entry]) -> MainWindow.QuitDecision)?) async -> Bool {
            await MainWindow.leaves([first], export: { entries in
                exports.append(entries.map(\.ordinal))
                if exports.count == 1, answer != nil { history.insert(late, at: 0) }
                saved.formUnion(entries.map(\.id))
                return true
            }, unsaved: { history.filter { !saved.contains($0.id) } }, decide: {
                questions += 1
                return answer!(history.filter { !saved.contains($0.id) })
            })
        }
        #expect(await leaves { .afterExport($0) })
        #expect(exports == [[1], [2]] && questions == 1)

        (history, saved, exports, questions) = ([first], [], [], 0)
        #expect(await !leaves { _ in .cancel })
        #expect(exports == [[1]] && questions == 1)

        (history, saved, exports, questions) = ([first], [], [], 0)
        #expect(await leaves(nil))
        #expect(exports == [[1]] && questions == 0)

        #expect(await !MainWindow.leaves([first], export: { _ in false }, unsaved: { [first] }, decide: { .now }))
    }

    /// The quit's alert counts, and exports, what the window shows of another Mac as well as this Mac's own.
    @Test func quittingCountsTheOtherMacsImages() throws {
        let theirs = try Self.entry(1), ours = try Self.entry(2)
        #expect(MainWindow.unsaved(shown: [theirs], here: [ours]).map(\.id) == [theirs.id, ours.id])
        #expect(MainWindow.unsaved(shown: [theirs], here: []).map(\.id) == [theirs.id])
        #expect(MainWindow.unsaved(shown: nil, here: [ours]).map(\.id) == [ours.id])
    }

    /// **A detailed enlargement is asked of the Mac followed as a job**: the image named where that Mac has it, its bytes sent where it
    /// was brought in; what comes back lies over the image this Mac still holds.
    @Test func aDetailedEnlargementIsAskedOfTheOtherMac() async throws {
        let b = Borrower(), app = b.app, r = Restorer.all[0]
        b.join(launch: 1, holding: RemoteSync(entries: [], jobs: []))
        app.receive(.catalog(MirrorCatalog(ready: ["z-image"], traits: [:], loras: [:], ceiling: 10 << 30)))
        try await b.receive([1])
        #expect(!app.enlarges(with: r), "not published: not installed there")
        app.receive(.libraryNews(.library(RemoteLibrary(parts: [], tools: [.init(tool: .restorer(r.id), stack: r.preselectedStack, bytes: 1, accepted: true, plans: [])],
                                                        downloads: 0, free: nil))))
        #expect(app.enlarges(with: r))
        let entry = try #require(app.history.first), source = DetailedEnlargement.Source.entry(entry)
        #expect(app.detailedRefusal(source) == nil)
        func asked() throws -> RemoteJob { try #require(b.sent.compactMap { if case .render(let j) = $0 { j } else { nil } }.last) }
        app.enqueue(source, by: r, factor: 2, strength: 3)
        var job = try asked()
        #expect(job.enlargement == .init(restorer: r.id, image: RemoteReference(origin: .history(1), name: "i1", width: 8, height: 8), factor: 2, strength: 3))
        #expect(job.images.compactMap(\.blob).isEmpty && app.file.isEmpty)

        let picture = ReferenceImage(source: .bytes(try Self.png()), vignette: NSImage(), name: "photo.png", width: 8, height: 8)
        app.enqueue(.brought(picture), by: r, factor: 4, strength: 0)
        job = try asked()
        #expect(job.images.compactMap(\.blob).count == 1, "the lender waits for its bytes")
        app.receive(.answer(request: job.ordinal, .queued(ordinal: 5, estimate: nil, width: 32, height: 32)))
        job.ordinal = 5
        let entryBack = RemoteEntry(ordinal: 2, job: { var j = job; j.enlargement = nil; return j }(), width: 32, height: 32, seed: 0, timings: Engine.Timings(),
                                    footprints: Engine.Footprints(), evaluations: 0, metadata: ["enlarged": "4x \(r.name), creativity 0, from 8x8"], png: 90,
                                    enlarged: 4, brought: RemoteReference(origin: .broughtTo(2), name: "photo.png", width: 8, height: 8))
        app.receive(try WireJSON.decode(SessionMessage.self, from: WireJSON.encode(SessionMessage.entry(entryBack))))
        app.receive(blob: 90, try Self.png())
        await b.link.receiving?.value
        let made = try #require(app.history.first { $0.ordinal == 2 })
        #expect(made.brought?.name == "photo.png" && made.enlargedFrom != nil)
    }

    /// The lender judges it: what it does not hold, an image it does not have.
    @Test func theLenderRefusesAnEnlargementItCannotMake() throws {
        let r = Restorer.all[0], app = Self.lender([], UndoManager()), server = Self.server(app)
        let asks = RemoteJob.Enlargement(restorer: r.id, image: RemoteReference(origin: .history(3), name: "i3", width: 8, height: 8), factor: 2, strength: 3)
        #expect(throws: EngineError.modelNotInstalled(model: r.id)) { try server.admit(asks, images: [:], from: Self.client) }
        for file in r.files(r.preselectedStack) {
            let path = app.library.map(file.place)
            try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
            FileManager.default.createFile(atPath: path, contents: nil)
            #expect(truncate(path, off_t(file.bytes)) == 0)
        }
        defer { try? FileManager.default.removeItem(at: app.library.root) }
        try app.library.acceptLicense(r)
        let gone = #expect(throws: MirrorServer.Refused.self) { try server.admit(asks, images: [:], from: Self.client) }
        #expect(gone?.refusal == .imageGone(3))
        var own = try Self.entry(3)
        own.owner = Self.client
        app.history = [own]
        let job = try server.admit(asks, images: [:], from: Self.client)
        #expect(job.owner == Self.client && job.enlargement?.source.entry?.ordinal == 3 && job.settings.prompt == own.settings.prompt)
        var wild = asks
        wild.factor = 3
        #expect(throws: MirrorServer.Refused.self) { try server.admit(wild, images: [:], from: Self.client) }
    }

    /// **« Next » and « Update » of a Mac that follows move its own renders alone**: the others keep their turns, and the lender's own
    /// line keeps the render it changes.
    @Test func aBorrowersPlaceIsAmongItsOwn() throws {
        let app = Self.lender([], UndoManager()), other = Data("other".utf8)
        app.holdQueue()
        func job(_ n: Int, _ owner: Data?) -> Job {
            var j = MirrorProjection.job(Self.job(n), ordinal: n)
            j.owner = owner
            return j
        }
        func enter(_ j: Job, _ launch: GestureOrder.Launch, replacing: Int? = nil) {
            app.judging.append(j)
            app.enter([j], launch, replacing: replacing)
        }
        app.file = [job(1, nil), job(2, Self.client), job(3, other), job(4, Self.client), job(5, nil)]
        enter(job(6, Self.client), .next)
        #expect(app.file.map(\.ordinal) == [1, 6, 3, 2, 5, 4])
        enter(job(7, Self.client), .last, replacing: 2)
        #expect(app.file.map(\.ordinal) == [1, 6, 3, 7, 5, 4])
        // A place asked for goes in the request; none is said for the end of the queue.
        #expect(RemoteJob.Place(.last, replacing: nil) == nil)
        var asked = Self.job(8)
        asked.place = .init(.now, replacing: 4)
        #expect(try WireJSON.decode(SessionMessage.self, from: WireJSON.encode(SessionMessage.render(asked))) == .render(asked))
    }

    /// **A preset of this Mac sets the line that follows another**, and is kept in this Mac's file.
    @Test func aPresetServesOnTheMacFollowed() throws {
        let b = Borrower(), app = b.app
        defer { try? FileManager.default.removeItem(at: app.library.root) }
        b.undo.groupsByEvent = true
        b.join(launch: 1, holding: RemoteSync(entries: [], jobs: []))
        app.receive(.catalog(MirrorCatalog(ready: ["z-image"], traits: ["z-image": RemoteTraits(
            readsReferences: false, readsImages: false, startsFromImage: true, steps: Array(1...50),
            weights: WeightChoices())], loras: [:], ceiling: 10 << 30)))
        app.identifier = "z-image"
        #expect(app.presetRefusal == nil)
        app.steps = 12
        app.format = RecommendedFormat(832, 1216)
        let kept = try #require(app.savePreset("Night"))
        #expect(app.library.presets()?.named("Night") == kept)
        app.steps = 8
        app.format = RecommendedFormat(1024, 1024)
        #expect(app.use(kept))
        #expect(app.steps == 12 && app.format.width == 832 && app.preset == kept && !app.presetRetouched)
    }

    /// **`trace`, `ceilings` and `witness` are the followed Mac's**: its bytes pass whole, however many pieces; a refusal and a cut are said.
    @Test func theTimingsAreTheOtherMacs() async throws {
        let b = Borrower()
        defer { try? FileManager.default.removeItem(at: b.app.library.root) }
        let line = Data((0..<RemoteMeasured.pieceBytes + 7).map { UInt8($0 % 251) })
        let pieces = RemoteMeasured.pieces(line)
        #expect(pieces.count == 2)
        #expect(try pieces.allSatisfy { try Frame.carries(WireJSON.encode(SessionMessage.measured(1, $0))) })
        var heard = Data(), ended = false, lost: String?
        let id = b.link.measure(.trace) { said, why in
            if case .piece(let p) = said { heard += p } else if said == .ended { ended = true } else { lost = why }
        }
        #expect(b.sent.contains(.measure(id, .trace)))
        for p in pieces { b.app.receive(.measured(id, p)) }
        b.app.receive(.measured(id, .ended))
        #expect(heard == line && ended && lost == nil)
        // Ended: nothing to stop there. Another, cut, is told why.
        b.link.stopMeasuring(id)
        #expect(!b.sent.contains(.stopMeasuring(id)))
        _ = b.link.measure(.ceilings) { _, why in lost = why }
        b.link.failMeasures("cut")
        #expect(lost == "cut")
    }

    /// The lender times its own render of that Mac's alone: none, it says so.
    @Test func aRenderOfAnotherIsNotTimed() async throws {
        let app = Self.lender([], UndoManager())
        defer { try? FileManager.default.removeItem(at: app.library.root) }
        await #expect(throws: RemoteMeasured.Failure.nothingRendered) { _ = try await RenderTimings.ceilings(Measures(), app) { _ in } }
        await #expect(throws: RemoteMeasured.Failure.nothingRendered) { _ = try await RenderTimings.witness(Measures(), app) }
        #expect(!RenderTimings.running)
        #expect(Self.server(app).measures(of: Self.client).job == nil)
    }

    /// **A short prompt is judged by the followed Mac**: the last asked alone waits, a cut answers no.
    @Test func aShortPromptIsJudgedThere() async throws {
        let b = Borrower()
        defer { try? FileManager.default.removeItem(at: b.app.library.root) }
        b.join(launch: 1, holding: RemoteSync(entries: [], jobs: []))
        func asked() -> [RemoteShortPrompt] { b.sent.compactMap { if case .shortPrompt(let s) = $0 { s } else { nil } } }
        func ask(_ text: String) async throws -> Task<Bool, Never> {
            let n = asked().count, link = b.link
            let t = Task { await link.writesOut(text, model: "z-image", editing: false) }
            for _ in 0..<500 where asked().count == n { try await Task.sleep(for: .milliseconds(2)) }
            try #require(asked().count == n + 1)
            return t
        }
        let first = try await ask("a"), second = try await ask("a cat")
        #expect(await first.value == false)
        b.app.receive(.writesOut(asked()[1].id, true))
        #expect(await second.value)
        let third = try await ask("a dog")
        b.link.failMeasures("cut")
        #expect(await third.value == false)
    }

    /// **The Dock follows the Mac that computes**: the other one's render while the window shows it, this one's queue when
    /// that Mac has nothing to do or is lost.
    @Test func theDockFollowsTheOtherMacsRender() {
        let b = Borrower(), local = AppState(library: Self.library())
        func dock() -> DockProgress { .of(shown: b.app, local: local) }
        b.join(launch: 1, holding: RemoteSync(entries: [], jobs: []))
        #expect(dock() == DockProgress())
        var queue = RemoteQueue()
        queue.current = Self.job(1); queue.waiting = [Self.job(2)]; queue.fraction = 0.4
        b.app.receive(.queue(queue))
        #expect(dock() == DockProgress(fraction: 0.4, waiting: 1))
        b.app.linkChanged(.waiting, name: "Studio")
        #expect(dock() == DockProgress())
        b.join(launch: 1, holding: RemoteSync(entries: [], jobs: []))
        b.app.receive(.queue(RemoteQueue()))
        local.currentJob = MirrorProjection.job(Self.job(3), ordinal: 3); local.fraction = 0.7
        #expect(dock() == DockProgress(fraction: 0.7, waiting: 0))
    }
}
