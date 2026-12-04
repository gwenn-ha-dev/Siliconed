import Foundation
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
/// - **A preparation compiles between the calls** (`WorkerCall.prepare`): its pieces one at a time in the work's order
///   while no call is in hand — a call that comes waits for the one under way, the others after it —, each function
///   specialized, and a stage of bands whose kin this Mac never read read once (`Preparation`).
/// - **A render computes nothing before its key is prepared** (`ready`): a key whose preparation ended in this process
///   renders at once; any other is prepared first, its pieces run in the render's call, told as a preparation, outside
///   the render's seconds. The background preparation is a head start, not what the first render rests on (04/12/2026:
///   two full passes measured first renders that compiled, a model's version brought while the app was quit never prepared).
package enum WorkerServer {
    package static func run() -> Never {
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
    private var blob: UInt32 = 0
    /// Under `lock`: what the form's last preparation left to specialize, then the others' (`WorkerCall.prepare`), the
    /// ANE's first in each; whether one is on the queue.
    private var pending: [Queued] = [], background: [Queued] = [], queued = false
    /// Under `lock`: the keys (`RenderOrder.preparationKey`) whose every piece ran in this process, and those of which a piece failed.
    private var ready: Set<String> = [], failed: Set<String> = []

    /// **A piece of a preparation queued** (`Preparation`: a specialization, or a stage of bands read), **and what it is
    /// for**: its key's model and size, its place among the key's (from 1).
    private struct Queued {
        let piece: Preparation
        let model: String
        let width, height, at, of: Int
        let key: String
    }


    /// A call in hand: its token, and what stops it once it runs (the writer's own cancel).
    final class Call: @unchecked Sendable {
        let token = Cancellation()
        private let lock = NSLock()
        private var stop: (() -> Void)?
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
            lock.withLock { calls[id] = c }
            enqueue { await self.render(id, order, blobs, c) }
        case let .write(id, order):
            let blobs = inbox.take(order.blobs), c = Call()
            lock.withLock { calls[id] = c }
            enqueue { await self.write(id, order, blobs, c) }
        case let .prepare(id, order, background):
            let blobs = inbox.take(order.blobs)
            lock.withLock { calls[id] = Call() }
            enqueue { await self.prepare(id, order, blobs, background: background) }
        case .erase(let id):
            lock.withLock { calls[id] = Call() }
            enqueue {
                // What was prepared is gone with the compilations: every key is to prepare again.
                self.lock.withLock { self.ready.removeAll(); self.failed.removeAll() }
                self.out.send(WorkerReply.erased(id: id, bytes: CoreAI.erase()))
                self.ended(id, nil)
            }
        case .cancel(let id):
            lock.withLock { calls[id] }?.cancel()
        }
    }

    private func ended(_ id: UInt32, _ failure: WorkerFailure?) {
        lock.withLock { calls[id] = nil }
        out.send(failure.map { WorkerReply.failed(id: id, $0) } ?? .finished(id: id))
        specializeNext()
    }

    /// **What a render of `order` would specialize** (`Engine.prepare`): the form's in place of what its last left, the
    /// others after theirs. The call ends there, the specializations come after it.
    private func prepare(_ id: UInt32, _ order: RenderOrder, _ blobs: [UInt32: Data], background later: Bool) async {
        CoreAI.neuralEngine = order.neuralEngine
        CoreAI.place(order.library.library)
        do {
            let request = try order.request(blobs)
            let model = try Model.named(order.model, in: order.library.library)
            let planned = try await Engine().prepare(request, model: model), key = order.preparationKey(model.formats)
            let all = planned.enumerated().map {
                Queued(piece: $1, model: order.model, width: order.width, height: order.height, at: $0 + 1, of: planned.count, key: key)
            }
            lock.withLock {
                failed.remove(key)
                if later { background += all } else { pending = all }
            }
            ended(id, nil)
        } catch {
            ended(id, WorkerFailure(error))
        }
    }

    /// **The next specialization put in the work's order**, where no call is in hand and none is queued.
    private func specializeNext() {
        let go = lock.withLock { () -> Bool in
            guard calls.isEmpty, !(pending.isEmpty && background.isEmpty), !queued else { return false }
            queued = true
            return true
        }
        if go { enqueue { await self.specialize() } }
    }

    /// **One piece of a preparation** (`Preparation`), unless a call came since it was queued; a compilation told to the
    /// app — what it is for, and the models queued after it (`WorkerReply.preparing`) —, from the first that begins to the
    /// last that ends, a format measured among them (seconds of a block's cycles timed, nothing compiled: untold, the
    /// app's light went out and its count started again); a failure on the standard error: the render that needs it
    /// compiles it, or opens its stage of bands at its soberest, and says why. A function already in Core AI's cache
    /// compiles nothing, a stage read since it was queued reads nothing, and tells nothing. A model's last piece in the
    /// background done, said (`WorkerReply.prepared`).
    private func specialize() async {
        let taken = lock.withLock { () -> (Queued, [String], Bool)? in
            queued = false
            let form = !pending.isEmpty
            guard calls.isEmpty, let next = form ? pending.removeFirst() : background.isEmpty ? nil : background.removeFirst()
            else { return nil }
            var after: [String] = []
            for q in pending + background where q.model != next.model || q.at == 1 { if after.last != q.model { after.append(q.model) } }
            return (next, after, form)
        }
        guard let (next, after, form) = taken else { return }
        let out = out, told = WorkerPreparation(model: next.model, width: next.width, height: next.height, at: next.at, of: next.of, next: after)
        let under = Mutex(0)
        let observation = Stages.observe { event in
            let by: Int
            switch event {
            case .compiling, .measuring: by = 1
            case .compiled, .measured: by = -1
            default: return
            }
            let now = under.withLock { $0 = max(0, $0 + by); return $0 }
            if by > 0, now == 1 { out.send(WorkerReply.preparing(told)) } else if by < 0, now == 0 { out.send(WorkerReply.preparing(nil)) }
        }
        do {
            let more = try await next.piece.run()
            if !more.isEmpty { lock.withLock { form ? (pending = Self.following(next, more, pending)) : (background = Self.following(next, more, background)) } }
        } catch {
            FileHandle.standardError.write(Data("silicore-worker: \(next.piece.name) not prepared: \(error)\n".utf8))
            _ = lock.withLock { failed.insert(next.key) }
        }
        observation.cancel()
        lock.withLock {
            if !(pending + background).contains(where: { $0.key == next.key }), !failed.contains(next.key) { ready.insert(next.key) }
        }
        if !form, lock.withLock({ !background.contains { $0.model == next.model } }) { out.send(WorkerReply.prepared(model: next.model)) }
        specializeNext()
    }

    /// **What a piece gave to run after it** (a format measured: its block's preparation in that format), put among
    /// what is left of its key at the front of `queue`, in the order a preparation runs (`Preparation.ordered`); the
    /// key's places counted again.
    private static func following(_ done: Queued, _ more: [Preparation], _ queue: [Queued]) -> [Queued] {
        let same = queue.prefix { $0.key == done.key && $0.of == done.of }
        let pieces = Preparation.ordered(more + same.map(\.piece)), of = done.of + more.count
        return pieces.enumerated().map {
            Queued(piece: $1, model: done.model, width: done.width, height: done.height, at: done.at + 1 + $0, of: of, key: done.key)
        } + queue.dropFirst(same.count)
    }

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
            let model = try Model.named(order.model, in: order.library.library)
            try await prepared(order, request, model, call)
            _ = try await Engine().renderBatch(request, cells: order.cells, model: model, cancellation: call.token) { event in
                let (e, data) = WorkerEvent.of(event, blob: self.nextBlob())
                self.out.send(WorkerReply.event(id: id, e), blobs: data.map { [(e.blob!, $0)] } ?? [])
            }
            ended(id, nil)
        } catch {
            ended(id, WorkerFailure(error))
        }
    }

    /// **The render's key prepared before it computes** (`ready`): nothing to do for a key whose preparation ended in this
    /// process; else the render's own preparation (`Engine.prepare`), every piece run in order — a function already in Core
    /// AI's cache a lookup, a format measured giving its block's pieces —, told as a preparation (`WorkerReply.preparing`),
    /// the cancellation checked between the pieces. A piece that fails is said, and left to the render, as a background one.
    private func prepared(_ order: RenderOrder, _ request: Request, _ model: Model, _ call: Call) async throws {
        let key = order.preparationKey(model.formats)
        guard !lock.withLock({ ready.contains(key) }) else { return }
        var queue = try await Engine().prepare(request, model: model)
        var at = 0, of = queue.count, clean = true
        let out = out, under = Mutex(0), told = Mutex(WorkerPreparation(model: order.model, width: order.width, height: order.height, at: 0, of: of, next: []))
        let observation = Stages.observe { event in
            let by: Int
            switch event {
            case .compiling, .measuring: by = 1
            case .compiled, .measured: by = -1
            default: return
            }
            let now = under.withLock { $0 = max(0, $0 + by); return $0 }
            if by > 0, now == 1 { out.send(WorkerReply.preparing(told.withLock { $0 })) } else if by < 0, now == 0 { out.send(WorkerReply.preparing(nil)) }
        }
        defer { observation.cancel() }
        while !queue.isEmpty {
            try call.token.check()
            let piece = queue.removeFirst()
            at += 1
            told.withLock { $0 = WorkerPreparation(model: order.model, width: order.width, height: order.height, at: at, of: of, next: []) }
            do {
                let more = try await piece.run()
                of += more.count
                queue = Preparation.ordered(more + queue)
            } catch {
                FileHandle.standardError.write(Data("silicore-worker: \(piece.name) not prepared: \(error)\n".utf8))
                clean = false
            }
        }
        if clean { _ = lock.withLock { ready.insert(key) } }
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
            case .describe(let b):
                guard let data = blobs[b] else { throw EngineError.imageUnreadable(file: "image") }
                request = .describe(image: try PromptWriterImage.rgb8(from: data), instruction: order.instruction)
            }
            call.onCancel { writer.cancel() }
            for try await event in writer.write(request) { out.send(WorkerReply.written(id: id, event)) }
            ended(id, nil)
        } catch {
            ended(id, WorkerFailure(error))
        }
    }
}
