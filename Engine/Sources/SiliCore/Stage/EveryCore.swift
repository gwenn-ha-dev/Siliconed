import Foundation
import Synchronization

/// **`body(k)` for every k of `0..<iterations`, on every core, the caller suspended until all are done**: one task a
/// core of a group, each taking the next k as it is free (a shared counter, as `concurrentPerform` shares them). The
/// caller holds no thread meanwhile, and the work never takes more threads than Swift's pool has: one a core.
public func everyCore(_ iterations: Int, _ body: @escaping @Sendable (Int) -> Void) async {
    guard iterations > 1 else {
        if iterations == 1 { body(0) }
        return
    }
    final class Next: Sendable { let k = Atomic<Int>(0) }
    let next = Next()
    await withTaskGroup(of: Void.self) { group in
        for _ in 0..<min(iterations, ProcessInfo.processInfo.activeProcessorCount) {
            group.addTask {
                while true {
                    let k = next.k.wrappingAdd(1, ordering: .relaxed).oldValue
                    guard k < iterations else { return }
                    body(k)
                }
            }
        }
    }
}
