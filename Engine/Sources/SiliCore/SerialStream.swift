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
/// on the M1 Pro (25/11/2026), each time in the second run of a client's blocks, and once on the M5 Pro (22/11). One
/// call and four waits at once, 20 000 times (`aStreamsWaitsSideBySide`), died within 10 000 in 4 runs of 4 with the
/// waits on the cooperative pool, and lived 4 of 4, in the same time, as here (25/11 on the M1 Pro).
///
/// So everything that touches the stream runs on one serial queue: the calls put on as jobs of their own, the waits on
/// an executor of their own over that queue (`Waits`). Only Core AI's code runs there, so a job never waits for another,
/// and whoever puts a call on is suspended meanwhile, no thread held.
///
/// **A wait's point is the calls before it**: `currentWorkCompleted` waits for « all previous work encoded to this
/// stream » when its task runs, not when `done` is asked. Two calls put on back to back, the first's wait was often the
/// second's: a transformer's attention, put on right after its heads, read at 10.45 TFLOP/s on a GPU of 4.6 at most, its
/// time counted in the heads' (26/11 on the M1 Pro). The queue's order keeps it: a call's job runs after every job put on
/// the queue before it, the waits' first steps among them.
public final class SerialStream: @unchecked Sendable {
    private let stream: ComputeStream
    private let executor = Waits()

    public init(commandQueue: MTLCommandQueue) {
        stream = ComputeStream(commandQueue: commandQueue)
    }

    /// **`body` given the stream, alone on it**, every wait asked for before it at its point: a job of the queue, the
    /// caller suspended until it has run.
    func encode<T>(_ body: @escaping (ComputeStream) throws -> T) async throws -> T {
        nonisolated(unsafe) let work = (body, stream)
        let done: Done<T> = await withCheckedContinuation { c in
            executor.run { c.resume(returning: Done(Result { try work.0(work.1) })) }
        }
        return try done.result.get()
    }

    /// What a job hands back to the task that put it on: Core AI's values are not `Sendable`, and nothing but that task
    /// reads them.
    private struct Done<T>: @unchecked Sendable { let result: Result<T, any Error>; init(_ r: Result<T, any Error>) { result = r } }

    /// **A task done once every call put on the stream so far is**, its value when (`uptimeNanoseconds`); written also
    /// into `end` where a trace reads it without waiting (`Stages.tracing`). Asked right after a call is put on:
    /// `flops`, what that call executes, told at its end over its span (`Stages.Throughput`) — from now or the end of
    /// the wait before, the later: the waits end in the order of their calls, one at a time.
    func done(_ end: Stages.End?, flops: Int = 0) -> Task<UInt64, Never> {
        // Every step of this task a job of the queue: the stream is its alone while it runs, and `lastEnd` with it.
        nonisolated(unsafe) let stream = stream
        let encoded = DispatchTime.now().uptimeNanoseconds
        return Task(executorPreference: executor) {
            await stream.currentWorkCompleted()
            let t = DispatchTime.now().uptimeNanoseconds
            end?.value.store(t, ordering: .releasing)
            Stages.executed(flops, neural: false, from: max(encoded, self.lastEnd), to: t)
            self.lastEnd = max(self.lastEnd, t)
            return t
        }
    }

    /// The last wait's end: touched by the waits alone, on the queue.
    private var lastEnd: UInt64 = 0

    /// **A task done once every call put on the stream so far is**, its value when (`uptimeNanoseconds`).
    public func done() -> Task<UInt64, Never> { done(nil) }

    /// The stream's queue, and the waits' executor over it.
    private final class Waits: TaskExecutor, @unchecked Sendable {
        private let queue = DispatchQueue(label: "silicore.stream", qos: .userInitiated)
        func enqueue(_ job: consuming ExecutorJob) {
            let job = UnownedJob(job)
            queue.async { job.runSynchronously(on: self.asUnownedTaskExecutor()) }
        }
        /// `work` a job of the queue, after every job put on it so far.
        func run(_ work: @escaping @Sendable () -> Void) { queue.async(execute: work) }
    }
}
