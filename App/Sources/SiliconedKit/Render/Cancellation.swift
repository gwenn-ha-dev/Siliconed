import Foundation
import Synchronization

/// **A render's cancellation token: an atomic boolean, raised from wherever you like.**
///
/// It is consulted between two runs of the engine, never inside one — a program is Core AI's whole (`CoreAI.swift`):
///
///     between stages        each family's render: text, image, denoising, decoding, and between two images of a batch
///     between steps         each family's sampler loop, before every evaluation of its DiT
///     at once               what waits without reading it (`whenCancelled`): the DiT opening beside the text
///
/// **What cannot be cancelled midway**: a run under way — an encoder's, a step's, a decoding's. Cancellation waits for
/// its end; the sessions are let go as the render's scope unwinds.
///
/// The error thrown is `EngineError.cancelled` — the one error that leaves the engine; a cancelled `Task` that throws
/// Swift's `CancellationError` folds into the same case at the door (`EngineError(_:)`).
package final class Cancellation: Sendable {
    private let flag = Atomic<Bool>(false)
    /// What waits to hear the flag raised (`whenCancelled`), run once by `cancel()`.
    private let waiting = Mutex<[@Sendable () -> Void]>([])

    package init() {}

    /// Raises the flag, then runs what waited for it (`whenCancelled`). Idempotent, callable from any thread.
    package func cancel() {
        flag.store(true, ordering: .relaxed)
        for action in waiting.withLock({ w in defer { w = [] }; return w }) { action() }
    }

    /// **`action` once the flag is raised**, by `cancel()` — at once if it already is: for what waits
    /// without reading the flag (a task to stop). Kept as long as the token.
    package func whenCancelled(_ action: @escaping @Sendable () -> Void) {
        let now = waiting.withLock { w -> Bool in
            if flag.load(ordering: .relaxed) { return true }
            w.append(action)
            return false
        }
        if now { action() }
    }

    package var isCancelled: Bool { flag.load(ordering: .relaxed) }

    /// Throws `EngineError.cancelled` if the flag is raised.
    package func check() throws(EngineError) {
        if isCancelled { throw .cancelled }
    }
}

extension Optional where Wrapped == Cancellation {
    /// `try cancellation.check()` on an optional token: nothing without a token.
    func check() throws(EngineError) { try self?.check() }
}
