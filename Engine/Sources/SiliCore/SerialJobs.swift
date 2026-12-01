import Foundation

/// **Jobs run one after the other by one task, in the order given**: a serial queue whose jobs may suspend — a job that
/// waits (for the ring's next use, a request) suspends its task, and holds no thread meanwhile.
public final class SerialJobs: Sendable {
    private let jobs: AsyncStream<@Sendable () async -> Void>.Continuation

    public init(priority: TaskPriority = .userInitiated) {
        let (stream, jobs) = AsyncStream<@Sendable () async -> Void>.makeStream()
        self.jobs = jobs
        Task(priority: priority) { for await job in stream { await job() } }
    }

    deinit { jobs.finish() }

    /// `job`, after every job given before it.
    public func add(_ job: @escaping @Sendable () async -> Void) { jobs.yield(job) }

    /// A task done once every job given so far is.
    public func marker() -> Task<Void, Never> {
        let (done, mark) = AsyncStream<Void>.makeStream()
        add { mark.finish() }
        return Task { for await _ in done {} }
    }
}
