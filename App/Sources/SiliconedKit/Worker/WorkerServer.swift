import Foundation
import Metal
import SiliCore
import Synchronization

/// **The engine's process, `silicore-worker`**: the app's renders and writer run here, never in the app (`EngineWorker`).
/// It reads its calls on its standard input and answers on its standard output (`WorkerWire.swift`), one piece of work
/// at a time, in their order; its standard error is the engine's, which the app passes on.
///
/// - **B bounds this process alone** (`MemoryBudget`): its fuse is armed before the first call, and stops it the moment
///   it holds more than B. The app lives on, and says why (`EngineWorker`).
/// - **Its life is the app's**: the end of its standard input (the app quit, or died) ends it. What it keeps between two
///   renders — the render cache's conditionings, what Core AI loaded — goes with it.
/// - **Its name is stable**: Core AI files its compilations by process name.
/// - **Its first work is Core AI's first call** (`CoreAI.witness`): every stage's floor holds it.
/// - **A preparation compiles between the calls** (`WorkerCall.prepare`): its pieces by fronts in the work's order
///   while no call is in hand — a call that comes waits for the functions under way on the GPU, stops those of the ANE (each
///   in a process of its own, this executable again: `Functions.specializeApart`), the others after it —, each function
///   specialized, and a stage of bands whose kin this Mac never read read once (`Preparation`).
/// - **A render computes nothing before its key is prepared** (`PreparationQueue`): a key whose every piece ran in this
///   process since the last erasure renders at once; any other is prepared first, its pieces run in the render's call,
///   told as a preparation, outside the render's seconds. The background preparation is a head start, not what the first render rests on:
///   two full passes measured first renders that compiled, a model's version brought while the app was quit never prepared.
package enum WorkerServer {
    package static func run() -> Never {
        // This executable launched by itself, on one function of the ANE (`Functions.specializeApart`): no worker.
        if let asset = Functions.askedApart(CommandLine.arguments) {
            Task { exit(await Functions.answerApart(asset)) }
            dispatchMain()
        }
        Functions.executable = Bundle.main.executableURL
        _ = MemoryBudget.machineCeiling()
        let server = Server(out: WorkerPipe(fd: STDOUT_FILENO))
        // Its version before anything else (`WorkerHello`): an app of another build refuses it on that alone.
        server.out.send(WorkerHello())
        server.enqueue {
            CoreAI.place(.processWide)
            await CoreAI.witness()
        }
        Thread.detachNewThread { server.read(STDIN_FILENO) }
        dispatchMain()
    }
}

private final class Server: @unchecked Sendable {
    let out: WorkerPipe
    /// **The calls, run one after the other by one task**, in the order they came: a render waits for the writer's run
    /// before it. The first is Core AI's first call (`CoreAI.witness`): every call's stages after it.
    private let work = SerialJobs()
    private let lock = NSLock()
    private var calls: [UInt32: Call] = [:]
    /// Under `lock`: the calls that time operations, which a render or a writer's call stops.
    private var measures: Set<UInt32> = []
    private var blob: UInt32 = 0
    /// Under `lock`: the preparations to run (`WorkerCall.prepare`), a piece a specialization or a stage of bands read,
    /// the ANE's first in each, and the keys they left ready; whether a front is on the work's queue.
    private var preparations = PreparationQueue<Preparation>(ordered: Preparation.ordered, together: Preparation.front), queued = false
    /// How far the preparations between the calls are, a call's pause included.
    private let progress = Mutex(PreparationProgress())
    /// How often a compilation under way is told again, its time passing.
    private static let beat = Duration.milliseconds(500)

    /// A call in hand: its token, and what stops it once it runs (the writer's own cancel).
    final class Call: @unchecked Sendable {
        let token = Cancellation()
        private let lock = NSLock()
        private var stop: (() -> Void)?
        private var refusal: EngineError?
        /// Why one of its replies could not be sent, if one could not: the call fails with it, never short of a reply.
        var refused: EngineError? { lock.withLock { refusal } }
        func refuse(_ error: EngineError) {
            lock.withLock { refusal = refusal ?? error }
            cancel()
        }
        func cancel() {
            token.cancel()
            lock.withLock { stop }?()
        }
        func onCancel(_ action: @escaping () -> Void) {
            lock.withLock { stop = action }
            if token.isCancelled { action() }
        }
    }

    init(out: WorkerPipe) { self.out = out }

    func enqueue(_ call: @escaping @Sendable () async -> Void) { work.add(call) }

    func read(_ fd: Int32) {
        var inbox = WorkerInbox()
        var buffer = [UInt8](repeating: 0, count: 1 << 20)
        var greeted = false
        while true {
            let n = Darwin.read(fd, &buffer, buffer.count)
            if n < 0, errno == EINTR { continue }
            // The app is gone: so is its engine.
            guard n > 0 else { exit(0) }
            do {
                for message in try inbox.receive(Data(buffer[0..<n])) {
                    guard greeted else {
                        let theirs = WorkerHello.version(of: message)
                        guard theirs == WorkerHello.version else {
                            let said = theirs.map { "protocol \($0)" } ?? "no protocol"
                            FileHandle.standardError.write(Data("silicore-worker: protocol \(WorkerHello.version), the app speaks \(said): refused\n".utf8))
                            exit(66)
                        }
                        greeted = true
                        continue
                    }
                    handle(try WireJSON.decode(WorkerCall.self, from: message), &inbox)
                }
            } catch {
                FileHandle.standardError.write(Data("silicore-worker: the app sent what no build of ours sends (\(error))\n".utf8))
                exit(65)
            }
        }
    }

    private func handle(_ call: WorkerCall, _ inbox: inout WorkerInbox) {
        switch call {
        case let .render(id, order):
            let blobs = inbox.take(order.blobs), c = Call()
            giveWay()
            lock.withLock { calls[id] = c }
            enqueue { await self.render(id, order, blobs, c) }
        case let .write(id, order):
            let blobs = inbox.take(order.blobs), c = Call()
            giveWay()
            lock.withLock { calls[id] = c }
            enqueue { await self.write(id, order, blobs, c) }
        case let .enlarge(id, order):
            let blobs = inbox.take([order.image.blob]), c = Call()
            giveWay()
            lock.withLock { calls[id] = c }
            enqueue { await self.busy { await self.enlarging(id, order, blobs, c) } }
        case let .prepare(id, orders, background):
            let blobs = inbox.take(orders.flatMap(\.blobs))
            lock.withLock { calls[id] = Call() }
            enqueue { await self.prepare(id, orders, blobs, background: background) }
        case .erase(let id):
            lock.withLock { calls[id] = Call() }
            enqueue {
                // What was prepared is gone with the compilations: every key is to prepare again.
                self.lock.withLock { self.preparations.erase() }
                self.out.send(WorkerReply.erased(id: id, bytes: CoreAI.erase()))
                self.ended(id, nil)
            }
        case let .ceilings(id, operations, again, library):
            let c = Call()
            lock.withLock { calls[id] = c; _ = measures.insert(id) }
            enqueue { await self.busy { await self.ceilings(id, operations, again: again, library.library, c) } }
        case .cancel(let id):
            lock.withLock { calls[id] }?.cancel()
        }
    }

    /// The measures in hand or waiting, stopped: what they timed is kept, and a render waits for the one under way at most.
    private func giveWay() {
        for call in lock.withLock({ measures.compactMap { calls[$0] } }) { call.cancel() }
    }

    /// **`operations` timed alone** (`Ceiling.measure`), under B as every work of this process: those this Mac has not timed
    /// under this system and this power source; `again`, all of them, nothing kept. Stopped, it ends as done, short of some.
    private func ceilings(_ id: UInt32, _ operations: [Ceiling.Operation], again: Bool, _ library: Library, _ call: Call) async {
        defer { lock.withLock { _ = measures.remove(id) } }
        CoreAI.place(library)
        ThisMac.flush()
        let known = ThisMac.current.operations, missing = again ? operations : Ceiling.missing(operations)
        reply(.timed(id: id, .known(Dictionary(operations.compactMap { o in known[o.key].map { (o.key, $0) } }, uniquingKeysWith: { a, _ in a }),
                                    missing: missing.count)), of: call)
        do {
            guard let device = MTLCreateSystemDefaultDevice() else { throw ProgramError("no Metal device") }
            try await Ceiling.measure(missing, on: device, budget: MemoryBudget.budget, keeping: !again, stopped: { call.token.isCancelled }) { _, o, outcome in
                reply(.timed(id: id, .timed(o, outcome)), of: call)
            }
            ended(id, nil)
        } catch {
            ended(id, WorkerFailure(error))
        }
    }

    private func reply(_ reply: WorkerReply, blobs: [(UInt32, Data)] = [], of call: Call) {
        if case .refused(let error) = out.send(reply, blobs: blobs) { call.refuse(error) }
    }

    private func ended(_ id: UInt32, _ failure: WorkerFailure?) {
        let failure = lock.withLock { calls.removeValue(forKey: id) }?.refused.map(WorkerFailure.engine) ?? failure
        out.send(failure.map { WorkerReply.failed(id: id, $0) } ?? .finished(id: id))
        specializeNext()
    }

    /// **What renders of `orders` would specialize** (`Engine.prepare`), order after order: the form's in place of what
    /// its last left, the others after theirs. An order refused leaves the others planned; the first refusal fails the
    /// call. The call ends there, the specializations come after it.
    private func prepare(_ id: UInt32, _ orders: [RenderOrder], _ blobs: [UInt32: Data], background later: Bool) async {
        var keys: [PreparationQueue<Preparation>.Planned] = [], failure: WorkerFailure?
        for order in orders {
            CoreAI.neuralEngine = order.neuralEngine
            CoreAI.place(order.library.library)
            do {
                let request = try order.request(blobs)
                let model = try Model.named(order.model, in: order.library.library, weights: order.weights)
                try model.admitFormats()
                let planned = try await Engine().prepare(request, model: model)
                keys.append(.init(pieces: planned, key: order.preparationKey(model.formats), model: order.model, version: model.formats.version,
                                  width: order.width, height: order.height))
            } catch {
                failure = failure ?? WorkerFailure(error)
            }
        }
        lock.withLock { preparations.plan(keys, background: later) }
        progress.withLock { $0.add() }
        ended(id, failure)
    }

    /// **The next specialization put in the work's order**, where no call is in hand and none is queued.
    private func specializeNext() {
        let go = lock.withLock { () -> Bool in
            guard calls.isEmpty, !preparations.isEmpty, !queued else { return false }
            queued = true
            return true
        }
        if go { enqueue { await self.specialize() } }
    }

    /// **One front of a preparation** (`PreparationQueue.Front`: functions specialized side by side, or one piece by
    /// itself), unless a call came since it was queued; a call that comes meanwhile runs after the pieces in hand, the
    /// others back in the queue. Its compilations told to the app — what they are for, and the models queued after it
    /// (`WorkerReply.preparing`) —, from the first that begins to the
    /// last that ends, a format measured among them (seconds of a block's cycles timed, nothing compiled: untold, the
    /// app's light went out and its count started again); a failure on the standard error: the render that needs it
    /// compiles it, or opens its stage of bands at its soberest, and says why. A function already in Core AI's cache
    /// compiles nothing, a stage read since it was queued reads nothing, and tells nothing. A model's last piece in the
    /// background done, every piece of it run, said (`WorkerReply.prepared`). Its key's last piece ended, every piece of it run, the key is
    /// ready (`PreparationQueue`).
    private func specialize() async {
        let taken = lock.withLock { () -> (PreparationQueue<Preparation>.Front, left: [Preparation])? in
            queued = false
            return calls.isEmpty ? preparations.take().map { ($0, preparations.waiting) } : nil
        }
        guard let (front, left) = taken else { return }
        let first = front.queued[0]
        progress.withLock { $0.waits((front.pieces + left).map(\.kind)) }
        let told = Mutex(WorkerPreparation(model: first.model, width: first.width, height: first.height, at: first.at, of: first.of, next: front.after))
        let telling = telling {
            var p = told.withLock { $0 }
            p.fraction = self.progress.withLock { $0.fraction(at: Self.now) }
            return p
        }
        let gave = await Preparation.run(front: front.pieces, while: { self.lock.withLock { self.calls.isEmpty } }, began: { piece in
            self.progress.withLock { $0.began(piece.kind, at: Self.now) }
        }, ended: { piece, seconds, more in
            self.progress.withLock { $0.ended(piece.kind, in: seconds, giving: more.map(\.kind)) }
            if seconds != nil { told.withLock { $0.at = min($0.at + 1, $0.of) } }
        })
        telling.cancel()
        var ran: [Int: PreparationQueue<Preparation>.Outcome] = [:]
        for (i, result) in gave {
            switch result {
            case .success(let more): ran[i] = .gave(more)
            case .failure(let error):
                unprepared(front.pieces[i], error)
                ran[i] = .failed
            }
        }
        let (whole, through) = lock.withLock { (preparations.ended(front, ran), preparations.isEmpty) }
        if through { progress.withLock { $0.over() } }
        if whole { out.send(WorkerReply.prepared(model: first.model, version: first.version)) }
        specializeNext()
    }

    private func unprepared(_ piece: Preparation, _ error: any Error) {
        FileHandle.standardError.write(Data("silicore-worker: \(piece.name) not prepared: \(error)\n".utf8))
    }

    /// **A preparation's compilations told to the app** (`WorkerReply.preparing`): what they are for (`told`, read as
    /// each begins), from the first that begins to the last that ends, a format measured among them. Sent under the
    /// count's lock: compilations end and begin side by side, and an end sent after the beginning it came before would
    /// put the app's light out. Told again at every `beat` while one compiles: the ANE's take seconds each.
    private func telling(_ told: @escaping @Sendable () -> WorkerPreparation) -> Telling {
        let out = out, under = Shared(0)
        let beats = Task {
            while (try? await Task.sleep(for: Self.beat)) != nil {
                under.value.withLock { if $0 > 0 { out.send(WorkerReply.preparing(told())) } }
            }
        }
        let observation = Stages.observe { event in
            let by: Int
            switch event {
            case .compiling, .measuring: by = 1
            case .compiled, .measured: by = -1
            default: return
            }
            under.value.withLock {
                $0 = max(0, $0 + by)
                if by > 0 { out.send(WorkerReply.preparing(told())) } else if $0 == 0 { out.send(WorkerReply.preparing(nil)) }
            }
        }
        return Telling(observation: observation, beats: beats)
    }

    /// A preparation's compilations told, until cancelled.
    private struct Telling {
        let observation: Stages.Observation, beats: Task<Void, Never>
        func cancel() {
            beats.cancel()
            observation.cancel()
        }
    }

    /// A count two closures hold.
    private final class Shared: Sendable {
        let value: Mutex<Int>
        init(_ value: Int) { self.value = Mutex(value) }
    }

    private static var now: Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

    private func nextBlob() -> UInt32 { lock.withLock { blob &+= 1; return blob } }

    /// The app's activity (`AppState.next`) is the app's process's: the engine's asks the system the same — user
    /// initiated, latency critical — for the time of each call.
    private func busy<T>(_ work: () async -> T) async -> T {
        let activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .latencyCritical], reason: "Image render")
        defer { ProcessInfo.processInfo.endActivity(activity) }
        return await work()
    }

    private func render(_ id: UInt32, _ order: RenderOrder, _ blobs: [UInt32: Data], _ call: Call) async {
        await busy { await rendering(id, order, blobs, call) }
    }

    private func write(_ id: UInt32, _ order: WriteOrder, _ blobs: [UInt32: Data], _ call: Call) async {
        await busy { await writing(id, order, blobs, call) }
    }

    private func rendering(_ id: UInt32, _ order: RenderOrder, _ blobs: [UInt32: Data], _ call: Call) async {
        CoreAI.neuralEngine = order.neuralEngine
        CoreAI.place(order.library.library)
        RenderLoop.keeping = order.keeping.map { URL(fileURLWithPath: $0) }
        // The render's stages record their trace under the app's switch, and only theirs.
        Stages.tracing = order.trace
        defer { RenderLoop.keeping = nil; Stages.tracing = false }
        do {
            let request = try order.request(blobs)
            let model = try Model.named(order.model, in: order.library.library, weights: order.weights)
            try model.admitFormats()
            try await prepared(order, request, model, call)
            try await Engine().renderBatch(request, cells: order.cells, model: model, cancellation: call.token) { event in
                let (e, data) = WorkerEvent.of(event, blob: self.nextBlob())
                self.reply(.event(id: id, e), blobs: data.map { [(e.blob!, $0)] } ?? [], of: call)
            }
            ended(id, nil)
        } catch {
            ended(id, WorkerFailure(error))
        }
    }

    /// **The render's key prepared before it computes** (`PreparationQueue`): nothing to do for a key ready; else the
    /// render's own preparation (`Engine.prepare`), every piece run front after front — a function already in Core AI's cache a
    /// lookup, a format measured giving its block's pieces —, told as a preparation (`WorkerReply.preparing`), the
    /// cancellation checked before each piece. A piece that fails is said, and left to the render, as a background one.
    private func prepared(_ order: RenderOrder, _ request: Request, _ model: Model, _ call: Call) async throws {
        let key = order.preparationKey(model.formats)
        guard !lock.withLock({ preparations.isReady(key) }) else { return }
        let pieces = try await Engine().prepare(request, model: model)
        let told = Mutex((WorkerPreparation(model: order.model, width: order.width, height: order.height, at: 1, of: pieces.count, next: []),
                          PreparationProgress()))
        told.withLock { $0.1.waits(pieces.map(\.kind)) }
        let telling = telling {
            told.withLock {
                $0.0.fraction = $0.1.fraction(at: Self.now)
                return $0.0
            }
        }
        defer { telling.cancel() }
        let clean = await Preparation.run(pieces, while: { !call.token.isCancelled }, began: { piece, of in
            told.withLock {
                $0.0.of = of
                $0.1.began(piece.kind, at: Self.now)
            }
        }, ended: { piece, seconds, more in
            told.withLock {
                $0.1.ended(piece.kind, in: seconds, giving: more.map(\.kind))
                if seconds != nil { $0.0.at = min($0.0.at + 1, $0.0.of) }
            }
        }, failed: unprepared)
        try call.token.check()
        if clean { lock.withLock { preparations.readied(key) } }
    }

    private func enlarging(_ id: UInt32, _ order: EnlargeOrder, _ blobs: [UInt32: Data], _ call: Call) async {
        CoreAI.neuralEngine = order.neuralEngine
        CoreAI.place(order.library.library)
        do {
            try call.token.check()
            guard let restorer = Restorer.all.first(where: { $0.id == order.restorer }) else { throw ProgramError("no restorer \(order.restorer)") }
            guard let data = blobs[order.image.blob] else { throw EngineError.imageUnreadable(file: "image") }
            // One computation under B on the machine, as a render's (`RenderLock`).
            let machine = try RenderLock.acquire(RenderLock.machine) { _ in }
            defer { withExtendedLifetime(machine) {} }
            let image = try order.image.image(data), restoration = try restorer.restoration(dit: order.dit, vae: order.vae)
            // Two functions may compile at once: told at the first begun and at the last done.
            let compiling = Mutex(0)
            let observation = Stages.observe { event in
                let by: Int
                switch event {
                case .compiling, .measuring: by = 1
                case .compiled, .measured: by = -1
                default: return
                }
                compiling.withLock { n in
                    let was = n > 0
                    n = max(0, n + by)
                    if was != (n > 0) { self.reply(.enlarged(id: id, .compiling(n > 0)), of: call) }
                }
            }
            defer { withExtendedLifetime(observation) {} }
            let picture = try await CoreAI.under {
                try await restoration.enlarged(image, factor: order.factor, strength: order.strength, cancellation: call.token) { phase, i, n in
                    self.reply(.enlarged(id: id, .tile(phase, i, of: n)), of: call)
                }
            }
            let blob = nextBlob()
            reply(.enlarged(id: id, .picture(width: picture.width, height: picture.height, blob: blob)), blobs: [(blob, Data(picture.rgba8()))], of: call)
            ended(id, nil)
        } catch {
            ended(id, WorkerFailure(error))
        }
    }

    private func writing(_ id: UInt32, _ order: WriteOrder, _ blobs: [UInt32: Data], _ call: Call) async {
        CoreAI.neuralEngine = order.neuralEngine
        do {
            try call.token.check()
            CoreAI.place(order.library.library)
            guard let writer = PromptWriter(library: order.library.library) else { throw PromptWriter.Failure.notInstalled }
            let request: PromptWriter.Request
            switch order.input {
            case .rewrite(let text): request = .rewrite(text: text, instruction: order.instruction)
            case .plan(let text, let form): request = .plan(text: text, instruction: order.instruction, form: form)
            case .describe(let b):
                guard let data = blobs[b] else { throw EngineError.imageUnreadable(file: "image") }
                request = .describe(image: try PromptWriterImage.rgb8(from: data), instruction: order.instruction)
            case .edit(let text, let references, let citation):
                let pictures = try references.map { r in
                    guard let data = blobs[r.blob] else { throw EngineError.imageUnreadable(file: "image") }
                    return try r.image(data)
                }
                request = .edit(text: text, references: pictures, instruction: order.instruction, citation: citation)
            }
            call.onCancel { writer.cancel() }
            for try await event in writer.write(request) { reply(.written(id: id, event), of: call) }
            ended(id, nil)
        } catch {
            ended(id, WorkerFailure(error))
        }
    }
}

private extension Preparation {
    var kind: PreparationProgress.Kind {
        switch self {
        case .specialization: unit == .neuralEngine ? .neuralEngine : .gpu
        case .format, .bands: .format
        case .reading: .reading
        }
    }
}
