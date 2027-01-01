import Foundation
import os

/// **What a file said, kept while it stays the same file**: its size, its modification date and its inode, those of every
/// shard behind an index (`MapWeights.files`). A fine-tune's header is hundreds of kilobytes of JSON, and the library asks
/// for its format, its families or its LoRA's card at every look. One value a path: a file put in its place replaces it.
final class ReadOnce<Value: Sendable>: Sendable {
    private let known = OSAllocatedUnfairLock<[String: (stamp: String, value: Value)]>(initialState: [:])

    /// The value of `path`, `read` only when the file is not the one last read. A `read` that throws keeps nothing.
    func value(_ path: String, _ read: () throws -> Value) rethrows -> Value {
        // Stamped before it is read: a file changed meanwhile is read again.
        let stamp = MapWeights.files(path).map(Self.stamp).joined(separator: "|")
        if let k = known.withLock({ $0[path] }), k.stamp == stamp { return k.value }
        let value = try read()
        known.withLock { $0[path] = (stamp, value) }
        return value
    }

    static func stamp(_ path: String) -> String {
        var info = stat()
        return stat(path, &info) == 0 ? "\(info.st_size) \(info.st_mtimespec.tv_sec).\(info.st_mtimespec.tv_nsec) \(info.st_ino)" : "-"
    }
}
