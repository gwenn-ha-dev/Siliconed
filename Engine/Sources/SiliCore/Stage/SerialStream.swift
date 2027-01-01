import CoreAI
import Dispatch
import Foundation
import Metal
import Synchronization

/// **Core AI's stream, touched by one thread at a time**: every call put on it (`Run.encode`) and every wait for it
/// (`done`) go through here, and nothing else holds a `ComputeStream`.
///
/// `ComputeStream` is not `Sendable`, and its sync point counter, read by each `encode`, is read then written back
/// without a lock by each `currentWorkCompleted` and each task Core AI puts in its order (`appendTask`): a wait that
/// read it, then wrote it back after another wait's write, lowers it, and the next wait finds it below its own point, a
/// fatal error (`ComputeStream.swift:421`, read in CoreAIRuntime 3605.6.4). The 0.32's worker died so twice in a night
/// on the M1 Pro, each time in the second run of a client's blocks, and once on the M5 Pro. One
/// call and four waits at once, 20 000 times (`aStreamsWaitsSideBySide`), died within 10 000 in 4 runs of 4 with the
/// waits on the cooperative pool, and lived 4 of 4, in the same time, as here (on the M1 Pro).
///
/// So everything that touches the stream runs under one lock: the waits on an executor of their own over a serial queue
/// (`Waits`), each job under the lock; a call on its caller's thread under the lock when no job is queued, or else as a
/// job of the queue, its caller suspended meanwhile. Only Core AI's code runs under the lock, a few microseconds, so no
/// thread is held waiting for a task. A call always a job cost two thread hops (the caller suspended, the job, the caller
/// resumed on the pool): a block of codes beside the ANE, 168 short GPU calls a cycle (0.6 to 1.2 ms), the GPU idle
/// ≈ 90 µs more a call, its cycle +1.2 % (on the M5 Pro).
///
/// **A wait's point is the calls before it**: `currentWorkCompleted` waits for « all previous work encoded to this
/// stream » when its task runs, not when `done` is asked. Two calls put on back to back, the first's wait was often the
/// second's: a transformer's attention, put on right after its heads, read at 10.45 TFLOP/s on a GPU of 4.6 at most, its
/// time counted in the heads' (on the M1 Pro). The queue's order keeps it: a call is encoded on its thread only
/// when no job is queued, or else as a job after every job put on the queue before it, the waits' first steps among them.
public final class SerialStream: @unchecked Sendable {
    private let stream: ComputeStream
    private let queue: MTLCommandQueue
    private let event: MTLSharedEvent
    /// The barriers put on the queue so far: touched under the lock alone.
    private var barriers: UInt64 = 0
    private let executor = Waits()
    /// What the gates wait for (`gate`), apart from the barriers': each counts alone.
    private let gates: MTLSharedEvent
    private var gated: UInt64 = 0
    /// The queue's word of each command buffer it makes: a call's times (`BufferTimes`), a fault (`GPUFault`).
    private let heard: BufferTimes.Listener
    /// The process's faults before this stream.
    private let faults = GPUFault.count

    public init(commandQueue: MTLCommandQueue) {
        heard = BufferTimes.listen(commandQueue)
        queue = commandQueue
        stream = ComputeStream(commandQueue: commandQueue)
        event = commandQueue.device.makeSharedEvent()!
        gates = commandQueue.device.makeSharedEvent()!
    }

    /// **What the calls put on the stream after it wait for, outside the stream**: another unit's work, done once `opened`
    /// is. `at`: when it was (0 before), the time from which those calls run.
    final class Gate: Sendable {
        let at = Atomic<UInt64>(0)
        fileprivate let task: Mutex<Task<Void, Never>?> = Mutex(nil)
        func opened() async { await task.withLock { $0 }?.value }
    }

    /// **The next call put on the stream runs once `work` is done**, the caller not held: the call is encoded meanwhile, so
    /// that the GPU starts as `work` ends. Opened by a task of its own, whatever becomes of the caller, and in the order of
    /// the gates: a caller that waits for the call behind it, or that fails, leaves no call held on the queue.
    func gate(after work: @escaping @Sendable () async -> Void) async -> Gate {
        let gate = Gate()
        let value: UInt64? = try? await encode { [self] _ in
            gated += 1
            guard let b = queue.makeCommandBufferWithUnretainedReferences() else { preconditionFailure("no command buffer") }
            b.encodeWaitForEvent(gates, value: gated)
            b.commit()
            return gated
        }
        let before = lastGate
        let task = Task { [gates] in
            await work()
            await before?.opened()
            gate.at.store(DispatchTime.now().uptimeNanoseconds, ordering: .releasing)
            gates.signaledValue = value!
        }
        gate.task.withLock { $0 = task }
        lastGate = gate
        return gate
    }
    /// The last gate put on the queue: touched by the loop that puts them alone.
    private var lastGate: Gate?

    /// **The next call put on the stream runs once every call before it is done**, the caller not held: an event those
    /// before signal and those after wait for, on Core AI's own queue. For two calls Metal does not order itself.
    public func barrier() async {
        _ = try? await encode { [self] _ in
            barriers += 1
            for signal in [true, false] {
                guard let b = queue.makeCommandBufferWithUnretainedReferences() else { preconditionFailure("no command buffer") }
                if signal { b.encodeSignalEvent(event, value: barriers) } else { b.encodeWaitForEvent(event, value: barriers) }
                b.commit()
            }
        }
    }

    /// **`body` given the stream, alone on it**, every wait asked for before it at its point: at once on this thread when
    /// no job is queued, or else a job of the queue, the caller suspended until it has run. `mark`: the call's
    /// in a trace of Instruments, begun as its encoding does or as the call before ends, the later, ended by its wait
    /// (`done`): under the template with the GPU's counters, Core AI's encoding returned only once the GPU had run the call
    /// (the M5 Pro), and a mark begun after it was empty. `times`: when the GPU computes it. Throws where a buffer
    /// failed since the stream was made (`GPUFault`).
    func encode<T>(mark: Mark? = nil, times: BufferTimes? = nil, _ call: @escaping (ComputeStream) throws -> T) async throws -> T {
        try GPUFault.thrown(since: faults)
        nonisolated(unsafe) let work = ({ [self] (s: ComputeStream) throws -> T in
            func body(_ s: ComputeStream) throws -> T {
                guard let times else { return try call(s) }
                return try heard.during(times) { try call(s) }
            }
            guard let mark else { return try body(s) }
            marks.append(mark)
            if marks.count == 1 { mark.begin() }
            do { return try body(s) } catch { left(mark); throw error }
        }, stream)
        if let done = executor.now({ Done(Result { try work.0(work.1) }) }) { return try done.result.get() }
        let done: Done<T> = await withCheckedContinuation { c in
            executor.run { c.resume(returning: Done(Result { try work.0(work.1) })) }
        }
        return try done.result.get()
    }

    /// What a job hands back to the task that put it on: Core AI's values are not `Sendable`, and nothing but that task
    /// reads them.
    private struct Done<T>: @unchecked Sendable { let result: Result<T, any Error>; init(_ r: Result<T, any Error>) { result = r } }

    /// **A task done once every call put on the stream so far is**, its value when (`uptimeNanoseconds`). Asked right after a call is put on:
    /// `flops`, what that call executes, told at its end over its span (`Stages.Throughput`) — from now or the end of
    /// the wait before, the later: the waits end in the order of their calls, one at a time. `mark`: that call's, ended
    /// then (`encode`).
    /// `gate`: what held that call back, its span begun once opened.
    func done(flops: Int, mark: Mark? = nil, gate: Gate? = nil) -> Task<UInt64, Never> {
        // Every step of this task a job of the queue under the lock: the stream is its alone while it runs, and `lastEnd`
        // with it. Its first job is queued before this returns: a call put on after it is encoded after it.
        nonisolated(unsafe) let stream = stream
        let encoded = DispatchTime.now().uptimeNanoseconds
        return Task(executorPreference: executor) {
            await stream.currentWorkCompleted()
            let t = DispatchTime.now().uptimeNanoseconds
            Stages.executed(flops, neural: false, from: max(encoded, self.lastEnd, gate?.at.load(ordering: .acquiring) ?? 0), to: t)
            self.lastEnd = max(self.lastEnd, t)
            if let mark { self.left(mark) }
            return t
        }
    }

    /// The last wait's end: touched by the waits alone, under the lock.
    private var lastEnd: UInt64 = 0
    /// The marks of the calls in flight, the running one's first: touched under the lock alone.
    private var marks: [Mark] = []
    /// A call done, or never put on: its mark ended, the next one's begun.
    private func left(_ mark: Mark) {
        mark.end()
        marks.removeAll { $0 === mark }
        marks.first?.begin()
    }

    /// **A task done once every call put on the stream so far is**, its value when (`uptimeNanoseconds`).
    public func done() -> Task<UInt64, Never> { done(flops: 0) }

    /// The stream's queue and its lock, and the waits' executor over them. `queued` counts the jobs put on and not yet
    /// begun, outside the lock: a job may be put on from under it (a wait resumed from a job).
    private final class Waits: TaskExecutor, @unchecked Sendable {
        private let queue = DispatchQueue(label: "silicore.stream", qos: .userInitiated)
        private let lock = NSLock()
        private let queued = Atomic<Int>(0)
        func enqueue(_ job: consuming ExecutorJob) {
            let job = UnownedJob(job)
            run { job.runSynchronously(on: self.asUnownedTaskExecutor()) }
        }
        /// `work` a job of the queue under the lock, after every job put on it so far.
        func run(_ work: @escaping @Sendable () -> Void) {
            queued.add(1, ordering: .sequentiallyConsistent)
            queue.async {
                self.lock.withLock {
                    self.queued.subtract(1, ordering: .sequentiallyConsistent)
                    work()
                }
            }
        }
        /// `work` at once on this thread under the lock when no job is queued (every job put on so far has run), nil
        /// otherwise.
        func now<T>(_ work: () -> T) -> T? {
            lock.withLock { queued.load(ordering: .sequentiallyConsistent) == 0 ? work() : nil }
        }
    }
}
