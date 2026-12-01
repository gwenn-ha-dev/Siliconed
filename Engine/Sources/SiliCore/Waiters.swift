import Foundation

/// **Tasks waiting on a state other threads change, suspended**: a task's wait holds no thread of Swift's pool, whose
/// threads are one a core with none to spare — a wait that blocks one takes it from every task of the process. Each
/// waiter's `attempt` reads the state under its owner's lock; the owner calls `wake` under that lock at every change,
/// which resumes the waiters whose attempt now gives a value or throws.
public final class Waiters: @unchecked Sendable {
    private let lock: NSLocking
    /// Each waiter's attempt: true once it has resumed its task.
    private var waiting: [() -> Bool] = []

    public init(_ lock: NSLocking) { self.lock = lock }

    /// **`attempt`'s value, once it gives one** (or its error): read under the lock now, then at every `wake`.
    public func until<T>(_ attempt: @escaping () throws -> T?) async throws -> T {
        try await withCheckedThrowingContinuation { (c: CheckedContinuation<T, any Error>) in
            let resumed = { () -> Bool in
                do {
                    guard let value = try attempt() else { return false }
                    c.resume(returning: value)
                } catch { c.resume(throwing: error) }
                return true
            }
            lock.lock(); defer { lock.unlock() }
            if !resumed() { waiting.append(resumed) }
        }
    }

    /// **`attempt`'s value, once it gives one**: read under the lock now, then at every `wake`.
    public func until<T>(_ attempt: @escaping () -> T?) async -> T {
        await withCheckedContinuation { (c: CheckedContinuation<T, Never>) in
            let resumed = { () -> Bool in
                guard let value = attempt() else { return false }
                c.resume(returning: value)
                return true
            }
            lock.lock(); defer { lock.unlock() }
            if !resumed() { waiting.append(resumed) }
        }
    }

    /// **Until `ready`**: read under the lock now, then at every `wake`.
    public func until(_ ready: @escaping () -> Bool) async {
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            let resumed = { () -> Bool in
                guard ready() else { return false }
                c.resume()
                return true
            }
            lock.lock(); defer { lock.unlock() }
            if !resumed() { waiting.append(resumed) }
        }
    }

    /// The state changed: the waiters it now satisfies resumed. Called under the lock.
    public func wake() { waiting.removeAll { $0() } }
}
