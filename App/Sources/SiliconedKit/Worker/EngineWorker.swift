import Darwin
import Synchronization
import CoreGraphics
import Foundation
import Measurement
import SiliCore

/// **The app's engine, in a process of its own** (`silicore-worker`, `WorkerServer`): the app asks for a render or a
/// writer's gesture and reads its events; the engine's memory, its weights and Core AI live there, never in the app.
///
/// - **B bounds the worker alone.** Whatever the worker runs, its fuse (`MemoryBudget`, armed at its start) stops it the
///   moment its footprint passes B: one reading a millisecond, from inside, the same in `silicheck`. The app is never
///   the one that stops.
/// - **A worker keeps the B it was launched with** (`MemoryBudget.budget`, handed in its environment): a call made
///   under another, with no other in hand, ends it and starts one under the new; with others in hand, it waits for
///   them (`waiting`): sent to the worker that runs, it would compute under a B the user has lowered.
/// - **A worker that stops**, by its fuse or a crash: every call in hand fails with `EngineError.engineStopped`, and the
///   next call starts a new worker. Nothing is run again: P is written before the start and the plan refuses what passes
///   B, so a stop past B is a fault, not a cut to retry. What follows is the user's to decide — **but for a decoding**:
///   a render the fuse stopped once its DiT was done (its latents kept, `RenderLoop.keeping`) is handed once to a new
///   worker, which decodes them alone in a form that holds (the fuse marked the one it stopped under). The DiT's minutes
///   are not lost to the decoder's fault. Before the DiT, what a stop loses is the
///   text's seconds, and the call fails.
/// - **A compilation Core AI refuses to load** (`EngineError.refusesCompilation`) — seen once the app was
///   replaced while it ran — is specialized again by the engine as it loads (`Functions.loaded`); where a render still
///   fails so, every render would until the next launch: the worker is ended,
///   the next one erases the compilations and takes the render again, once, and only where it handed no image.
/// - **One piece of work at a time**: the worker runs its calls in their order. A cancelled call is still the worker's
///   until it says it is over.
/// - **One build**: each end says its protocol first (`WorkerHello`); a worker of another fails every call in hand with
///   `EngineError.engineMismatch`, and is killed.
/// - **A worker that goes silent** with a call in hand — no reply, no event, no byte for `silence` seconds — is killed:
///   its calls fail with `EngineError.engineSilent`, and the next call starts another.
package final class EngineWorker: @unchecked Sendable {
    package static let shared = EngineWorker(executable: EngineWorker.executable)

    /// **How long a worker may say nothing with a call in hand**: ten minutes. Silence, not a render's whole time: a
    /// render of minutes speaks at each stage and each step. The longest gap a call that works leaves is one step of
    /// the largest render on the smallest Mac: Z-Image in int8 at 1024² takes 17.1 s a step on the M1 Pro's GPU alone;
    /// 2048² has four times the tokens and a quadratic attention, and an M1's GPU half the M1 Pro's cores —
    /// about five minutes. Twice that. Core AI's compilations are seconds to tens of seconds a function (the ANE's: 10
    /// to 14 s a shape), before a stage's first event.
    package static let silence: TimeInterval = 600

    let program: URL?, arguments: [String]
    let silence: TimeInterval
    /// Where each render call's latents are kept between its DiT and its decoder (`RenderLoop.keeping`), `<id>.latents`.
    private let latents: URL
    let lock = NSLock()
    var live: Live?
    var calls: [UInt32: Pending] = [:]
    /// The calls not sent yet, in their order: those made under another B while the worker had others in hand.
    var waiting: [(id: UInt32, call: WorkerCall, blobs: [(UInt32, Data)])] = []
    private var lastID: UInt32 = 0, lastBlob: UInt32 = 0
    /// The calls go out in order, off the caller's thread: an edit's images are megabytes.
    let sending = DispatchQueue(label: "siliconed.worker.send", qos: .userInitiated)

    /// `executable` run with `arguments`; `silence`: what a worker may stay silent, a call in hand; `latents`: the folder
    /// of the latents its renders keep, this process's own.
    package init(executable: URL?, arguments: [String] = [], silence: TimeInterval = EngineWorker.silence,
                 latents: URL = Scratch.folder.appendingPathComponent("latents-\(UUID().uuidString)")) {
        program = executable; self.arguments = arguments; self.silence = silence; self.latents = latents
        // A worker gone, its pipe written to: the write fails (`EPIPE`) instead of killing the app.
        signal(SIGPIPE, SIG_IGN)
    }

    /// The worker's process, while one runs.
    package var pid: pid_t? { lock.withLock { live?.pid } }

    // MARK: - The calls

    /// **A render, as the engine's stream of events** (`Engine.Event`, as `Engine.renderBatch` emits them in the worker):
    /// the images in it, an error ends it by throwing (always an `EngineError`), and stopping the iteration cancels the
    /// render — the stream then ends without throwing (`AsyncThrowingStream`).
    package func render(_ request: Request, cells: [Request.Cell], model: String, library: Library) -> AsyncThrowingStream<Engine.Event, Error> {
        let (stream, continuation) = AsyncThrowingStream<Engine.Event, Error>.makeStream()
        let neuralEngine = CoreAI.neuralEngine, trace = CoreAI.debugLive
        let id = register { reply, blobs in
            switch reply {
            case .event(_, let e):
                do { continuation.yield(try e.event(blobs)) } catch { continuation.finish(throwing: EngineError(error)) }
            case .finished: continuation.finish()
            case .failed(_, let f): continuation.finish(throwing: f.error)
            default: break
            }
        } stopped: { continuation.finish(throwing: $0) }
        continuation.onTermination = { [weak self] _ in self?.cancel(id) }
        sending.async { [self] in
            let first = lock.withLock { () -> UInt32 in
                let f = lastBlob &+ 1
                lastBlob &+= RenderOrder.blobCount(request)
                return f
            }
            try? FileManager.default.createDirectory(at: latents, withIntermediateDirectories: true)
            let kept = latents.appendingPathComponent("\(id).latents")
            let (order, blobs) = RenderOrder.of(request, cells: cells, model: model, library: library,
                                                neuralEngine: neuralEngine, trace: trace, keeping: kept, firstBlob: first)
            lock.withLock {
                calls[id]?.kept = kept
                calls[id]?.again = { [weak self] written in
                    var order = order
                    order.written = written
                    self?.send(id, .render(id: id, order), blobs: blobs)
                }
            }
            send(id, .render(id: id, order), blobs: blobs)
        }
        return stream
    }

    /// **A writer's gesture** (`PromptWriter`), its events as the writer gives them. `image`: Describe's file, as dropped;
    /// `edit`: the pictures a Rewrite's text edits, in their order, named as `citation` does (none: a plain Rewrite).
    /// `plan`: the assistant's request, its answer held to `form`.
    package func write(rewrite text: String? = nil, plan: String? = nil, form: AnswerForm? = nil, describe image: Data? = nil, edit: [ImageRGB] = [],
                       citation: ImageCitation = .tag, instruction: String,
                       library: Library) -> AsyncThrowingStream<PromptWriter.Event, Error> {
        let (stream, continuation) = AsyncThrowingStream<PromptWriter.Event, Error>.makeStream()
        let id = register { reply, _ in
            switch reply {
            case .written(_, let e): continuation.yield(e)
            case .finished: continuation.finish()
            case .failed(_, let f): continuation.finish(throwing: f.error)
            default: break
            }
        } stopped: { continuation.finish(throwing: $0) }
        continuation.onTermination = { [weak self] _ in self?.cancel(id) }
        let neuralEngine = CoreAI.neuralEngine
        sending.async { [self] in
            var blobs: [(UInt32, Data)] = []
            let input: WriteOrder.Input
            if let plan {
                input = .plan(text: plan, form: form)
            } else if let image {
                let b = lock.withLock { lastBlob &+= 1; return lastBlob }
                blobs.append((b, image))
                input = .describe(imageBlob: b)
            } else if !edit.isEmpty {
                let references = edit.map { picture in
                    let b = lock.withLock { lastBlob &+= 1; return lastBlob }
                    blobs.append((b, WorkerImage.bytes(picture)))
                    return WorkerImage.of(picture, blob: b)
                }
                input = .edit(text: text ?? "", references: references, citation: citation)
            } else {
                input = .rewrite(text: text ?? "")
            }
            send(id, .write(id: id, WriteOrder(input: input, instruction: instruction, library: WorkerLibrary(library),
                                               neuralEngine: neuralEngine)), blobs: blobs)
        }
        return stream
    }

    /// **`image` enlarged by `restorer`** (`WorkerCall.enlarge`), its tiles told as they begin, then its picture. The stream
    /// dropped cancels it, at its next tile.
    package func enlarge(_ image: ImageRGB, by restorer: Restorer, dit: String, vae: String, factor: Int, strength: Int,
                         library: Library) -> AsyncThrowingStream<Enlarging, Error> {
        let (stream, continuation) = AsyncThrowingStream<Enlarging, Error>.makeStream()
        let id = register { reply, blobs in
            switch reply {
            case .enlarged(_, .tile(let phase, let i, let n)): continuation.yield(.tile(phase, i, of: n))
            case .enlarged(_, .compiling(let now)): continuation.yield(.compiling(now))
            case .enlarged(_, .picture(let width, let height, let b)):
                guard let data = blobs[b], data.count == 4 * width * height else {
                    continuation.finish(throwing: EngineError.internalFailure(component: "worker", detail: "a picture of \(width)×\(height) without its bytes"))
                    return
                }
                continuation.yield(.picture(PNG.cgImage(rgba: [UInt8](data), height: height, width: width)))
            case .finished: continuation.finish()
            case .failed(_, let f): continuation.finish(throwing: f.error)
            default: break
            }
        } stopped: { continuation.finish(throwing: $0) }
        continuation.onTermination = { [weak self] _ in self?.cancel(id) }
        let neuralEngine = CoreAI.neuralEngine
        sending.async { [self] in
            let b = lock.withLock { lastBlob &+= 1; return lastBlob }
            send(id, .enlarge(id: id, EnlargeOrder(restorer: restorer.id, dit: dit, vae: vae, factor: factor, strength: strength,
                                                   image: .of(image, blob: b), library: WorkerLibrary(library), neuralEngine: neuralEngine)),
                 blobs: [(b, WorkerImage.bytes(image))])
        }
        return stream
    }

    /// What an enlargement gives its consumer (`EnlargeEvent`), the picture in sRGB.
    package enum Enlarging: @unchecked Sendable {
        case tile(Restoration.Phase, Int, of: Int)
        case compiling(Bool)
        case picture(CGImage)
    }

    /// **Each of `operations` timed alone** (`WorkerCall.ceilings`), what this Mac already knew first. The stream dropped, or a
    /// render asked, stops it at its next operation: what was timed is kept. `again`: every one timed, nothing kept.
    package func ceilings(_ operations: [Ceiling.Operation], again: Bool = false, library: Library) -> AsyncThrowingStream<CeilingEvent, Error> {
        let (stream, continuation) = AsyncThrowingStream<CeilingEvent, Error>.makeStream()
        let id = register { reply, _ in
            switch reply {
            case .timed(_, let e): continuation.yield(e)
            case .finished: continuation.finish()
            case .failed(_, let f): continuation.finish(throwing: f.error)
            default: break
            }
        } stopped: { continuation.finish(throwing: $0) }
        continuation.onTermination = { [weak self] _ in self?.cancel(id) }
        sending.async { [self] in send(id, .ceilings(id: id, operations, again: again, library: WorkerLibrary(library)), blobs: []) }
        return stream
    }

    /// **`operation` timed again, against the seconds this Mac keeps of it** (`Engine.Witness`), which stay. `nil`: stopped
    /// before it began, a render or the writer asked meanwhile.
    package func witness(_ operation: Ceiling.Operation, library: Library) async throws -> Engine.Witness? {
        var kept: Double?, now: Double?
        for try await event in ceilings([operation], again: true, library: library) {
            switch event {
            case .known(let known, _): kept = known[operation.key]
            case .timed(_, .seconds(let s)): now = s
            case .timed(_, .refused(let why)): throw EngineError.internalFailure(component: "witness", detail: why)
            }
        }
        guard let now else { return nil }
        // The power source changed since it was chosen: nothing is kept of it under this one.
        guard let kept, kept > 0 else { throw EngineError.internalFailure(component: "witness", detail: "\(operation.key): not timed under this power source") }
        return .init(operation: operation, kept: kept, seconds: now)
    }

    /// **What renders of `requests` would compile, compiled ahead** (`WorkerCall.prepare`): the worker queues their
    /// specializations in their order — the form's in place of what its last left, first; `background` ones after — and
    /// runs them while no call is in hand: a render asked meanwhile waits for the one under way at most. Nothing to wait
    /// for here: a refusal is said on the standard error, and the render prepares its key before it computes.
    package func prepare(_ requests: [Request], model: String, library: Library, background: Bool = false) {
        let id = register { reply, _ in
            if case .failed(_, let f) = reply {
                FileHandle.standardError.write(Data("siliconed: \(model) not prepared: \(f.error)\n".utf8))
            }
        } stopped: { _ in }
        let neuralEngine = CoreAI.neuralEngine
        sending.async { [self] in
            var orders: [RenderOrder] = [], blobs: [(UInt32, Data)] = []
            for request in requests {
                let first = lock.withLock { () -> UInt32 in
                    let f = lastBlob &+ 1
                    lastBlob &+= RenderOrder.blobCount(request)
                    return f
                }
                let (order, b) = RenderOrder.of(request, cells: [], model: model, library: library, neuralEngine: neuralEngine, firstBlob: first)
                orders.append(order)
                blobs += b
            }
            send(id, .prepare(id: id, orders, background: background), blobs: blobs)
        }
    }

    /// **What a preparation compiles now** (`WorkerReply.preparing`), `nil` once it is done, told on the worker's reading
    /// thread: it must return at once. A worker that stops ends it.
    package var preparing: (@Sendable (WorkerPreparation?) -> Void)? {
        get { lock.withLock { _preparing } }
        set { lock.withLock { _preparing = newValue } }
    }
    private var _preparing: (@Sendable (WorkerPreparation?) -> Void)?

    /// **A model's preparation in the background done** (`WorkerReply.prepared`), told on the worker's reading thread: it
    /// must return at once.
    package var prepared: (@Sendable (_ model: String, _ version: String) -> Void)? {
        get { lock.withLock { _prepared } }
        set { lock.withLock { _prepared = newValue } }
    }
    private var _prepared: (@Sendable (_ model: String, _ version: String) -> Void)?

    /// **The compilations erased by the worker** (`CoreAI.erase`), between two pieces of work: sent now, in the order of
    /// the calls — after what was asked before, before what is asked after, which compiles again what it needs. `done`
    /// is handed what it freed, in bytes, or why it failed.
    package func erase(_ done: @escaping @Sendable (Result<Int, any Error>) -> Void) {
        let freed = Mutex(0)
        let id = register { reply, _ in
            switch reply {
            case .erased(_, let bytes): freed.withLock { $0 = bytes }
            case .finished: done(.success(freed.withLock { $0 }))
            case .failed(_, let f): done(.failure(f.error))
            default: break
            }
        } stopped: { done(.failure($0)) }
        sending.async { [self] in send(id, .erase(id: id), blobs: []) }
    }

    /// The compilations erased before a render is taken again (`refused`), on `sending`: ahead of it, in the same worker.
    func eraseNow() {
        let id = register { _, _ in } stopped: { _ in }
        send(id, .erase(id: id), blobs: [])
    }

    /// Ends the worker: its standard input closed, it exits. The app's last gesture.
    package func stop() {
        let unsent = lock.withLock { () -> [Pending] in
            live?.close()
            live = nil
            defer { waiting = [] }
            return waiting.compactMap { calls.removeValue(forKey: $0.id) }
        }
        for p in unsent where !p.abandoned { p.stopped(.engineStopped(budget: nil, detail: "silicore-worker ended before the call went out")) }
    }

    struct Pending {
        let reply: @Sendable (WorkerReply, [UInt32: Data]) -> Void
        /// The worker stopped, and why.
        let stopped: @Sendable (EngineError) -> Void
        /// Its consumer stopped listening: nothing more is handed, but the worker still computes it.
        var abandoned = false
        /// The worker it goes to, and whether it went whole: that one's end fails it then, another's does not.
        var worker: ObjectIdentifier?
        var sent = false
        /// A worker fell before the call was its own: it went to the next one, once.
        var resent = false
        /// A render's latents between its DiT and its decoder (`RenderLoop.keeping`), removed when the call ends.
        var kept: URL?
        /// The call sent again, to the next worker: a render the fuse stopped while it decoded, once (`taken`).
        /// Given the prompt the stopped one wrote (`written`), held here in memory: no prompt goes to the disk with the latents.
        var again: (@Sendable (_ written: String?) -> Void)?
        var written: String?
        var taken = false
        /// An image of it was handed: it is never computed again from its start.
        var delivered = false
        /// Core AI refused to load what it had compiled for it: the call goes to the next worker, over compilations
        /// erased (`refused`), and whether it did already.
        var recompiling = false, recompiled = false

        /// Whether a worker that stopped with `error` hands it on: the fuse, past a DiT whose latents are kept, once; or
        /// the compilations it could not load.
        func handedOn(after error: EngineError) -> Bool {
            if recompiling { return !abandoned }
            guard case .engineStopped(_?, _) = error, !taken, !abandoned, again != nil, let kept else { return false }
            return KeptLatents.read(kept).map { !$0.images.isEmpty } ?? false
        }

        func ended() { if let kept { try? FileManager.default.removeItem(at: kept) } }
    }

    private func register(_ reply: @escaping @Sendable (WorkerReply, [UInt32: Data]) -> Void,
                          stopped: @escaping @Sendable (EngineError) -> Void) -> UInt32 {
        lock.withLock {
            lastID &+= 1
            calls[lastID] = Pending(reply: reply, stopped: stopped)
            return lastID
        }
    }

    /// The consumer is gone (the stream ended or was cancelled): a call still running is cancelled in the worker — after
    /// its own sending, on the same queue, so a call cancelled before it went out is cancelled all the same.
    private func cancel(_ id: UInt32) {
        let first = lock.withLock { () -> Bool in
            guard calls[id] != nil, calls[id]?.abandoned == false else { return false }
            calls[id]?.abandoned = true
            return true
        }
        guard first else { return }
        sending.async { [self] in
            // One still waiting never reaches a worker.
            let unsent = lock.withLock { () -> Pending? in
                guard let k = waiting.firstIndex(where: { $0.id == id }) else { return nil }
                waiting.remove(at: k)
                return calls.removeValue(forKey: id)
            }
            if let unsent { unsent.ended(); return }
            guard let pipe = lock.withLock({ calls[id] != nil ? live?.pipe : nil }) else { return }
            pipe.send(WorkerCall.cancel(id: id))
        }
    }

    /// On `sending`, as every sending.
    private func send(_ id: UInt32, _ call: WorkerCall, blobs: [(UInt32, Data)]) {
        lock.withLock { waiting.append((id, call, blobs)) }
        sendWaiting()
    }

    /// **The calls waiting, sent in their order**, until one has to wait for the worker's own to end: at each sending, and at
    /// the end of each call (`drain`).
    private func sendWaiting() {
        while let next = lock.withLock({ () -> (id: UInt32, call: WorkerCall, blobs: [(UInt32, Data)])? in
            if let live, live.budget != MemoryBudget.budget, calls.values.contains(where: { $0.worker == ObjectIdentifier(live) }) { return nil }
            return waiting.isEmpty ? nil : waiting.removeFirst()
        }) { sendNow(next.id, next.call, blobs: next.blobs) }
    }

    /// A call ended: those that waited for it go.
    func drain() {
        guard lock.withLock({ !waiting.isEmpty }) else { return }
        sending.async { [self] in sendWaiting() }
    }

    private func sendNow(_ id: UInt32, _ call: WorkerCall, blobs: [(UInt32, Data)]) {
        let worker: Live
        do {
            worker = try lock.withLock {
                guard calls[id] != nil else { throw CancellationError() }
                let w = try launched()
                calls[id]?.worker = ObjectIdentifier(w)
                return w
            }
        } catch is CancellationError {
            return
        } catch {
            finish(id) { $0.stopped(EngineError(error)) }
            return
        }
        let went = worker.pipe.send(call, blobs: blobs)
        if case .refused(let error) = went {
            finish(id) { $0.stopped(error) }
            drain()
            return
        }
        // A worker that falls once the call is its own fails it itself (`died`). Fallen before, it computed nothing of it:
        // the next one's, once — a worker that falls as it starts would be started forever.
        let failed = lock.withLock { () -> Bool in
            guard let p = calls[id] else { return false }
            if (went == .gone || worker.over), !p.resent {
                (calls[id]!.resent, calls[id]!.worker) = (true, nil)
                if live === worker { live = nil }
                waiting.insert((id, call, blobs), at: 0)
                return false
            }
            calls[id]!.sent = true
            return worker.over
        }
        if failed { finish(id) { $0.stopped(worker.why()) } }
    }

    private func finish(_ id: UInt32, _ body: (Pending) -> Void) {
        guard let p = lock.withLock({ calls.removeValue(forKey: id) }) else { return }
        body(p)
    }
}
