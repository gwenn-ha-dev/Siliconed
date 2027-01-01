import Synchronization

/// **What a run works out and the next one of the same work reads again**: the values made under the last `most` keys
/// asked, in this process's memory. A key says everything its value depends on; what moves between two runs (the
/// footprint, what this Mac measured) is judged again on the value kept, never part of it. A value holds no file open:
/// one kept past its run would keep a deleted file's bytes on the disk.
///
/// A client in a loop asked for the same block again at every run: its functions written twice over in both formats to
/// name what this Mac had already measured, 0.9 s before the first call of a run of 7.3 s (the M5 Pro).
public final class Kept<Value: Sendable>: Sendable {
    private let most: Int
    /// The last asked last.
    private let entries = Mutex<[(key: [String], value: Value)]>([])

    public init(most: Int) {
        precondition(most > 0, "a memory of \(most) values")
        self.most = most
    }

    /// The value under `key`, where one is kept that `holds`; else `make`'s, kept in its place. A nil key is never kept.
    /// Made outside the lock: two threads asking at once each make it, and one is kept.
    public func value(_ key: [String]?, holds: (Value) throws -> Bool = { _ in true }, _ make: () throws -> Value) rethrows -> Value {
        guard let key else { return try make() }
        if let found = entries.withLock({ all in all.first { $0.key == key }?.value }), try holds(found) {
            put(key, found)
            return found
        }
        let made = try make()
        put(key, made)
        return made
    }

    private func put(_ key: [String], _ value: Value) {
        entries.withLock { all in
            all.removeAll { $0.key == key }
            all.append((key, value))
            if all.count > most { all.removeFirst(all.count - most) }
        }
    }
}
