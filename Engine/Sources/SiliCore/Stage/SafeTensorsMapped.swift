import Darwin
import Foundation

/// **A tensor seen where it lies in its file**, through a mapping made at the first one asked: what compares a tensor
/// without loading it (a file of several gigabytes, read once). A weight goes through `read`, into the arena.
extension SafeTensors {
    /// The mappings of a reader's files, by shard.
    final class Mappings: @unchecked Sendable {
        private let lock = NSLock()
        private var held: [Int: UnsafeRawBufferPointer] = [:]
        func of(_ shard: Int, _ map: () throws -> UnsafeRawBufferPointer) rethrows -> UnsafeRawBufferPointer {
            try lock.withLock {
                if let m = held[shard] { return m }
                let m = try map()
                held[shard] = m
                return m
            }
        }
        deinit { for m in held.values { munmap(UnsafeMutableRawPointer(mutating: m.baseAddress!), m.count) } }
    }

    /// The bytes of `key` as its file stores them, valid while this reader lives; nil when there is no such tensor, or
    /// when it is stored narrower than it is listed (`Tensor.Stored`: nothing is converted here).
    public func mapped(_ key: String) throws -> UnsafeRawBufferPointer? {
        guard let t = tensors[key], t.stored == .asListed else { return nil }
        let path = paths[t.file], fd = fds[t.file]
        let whole = try mappings.of(t.file) {
            var info = stat()
            guard fstat(fd, &info) == 0 else { throw Unreadable.system(path, call: "fstat", code: errno) }
            let size = Int(info.st_size)
            guard let m = mmap(nil, size, PROT_READ, MAP_PRIVATE | MAP_FILE, fd, 0), m != MAP_FAILED else {
                throw Unreadable.system(path, call: "mmap", code: errno)
            }
            return UnsafeRawBufferPointer(start: m, count: size)
        }
        return UnsafeRawBufferPointer(rebasing: whole[(bases[t.file] + t.start)..<(bases[t.file] + t.end)])
    }
}
