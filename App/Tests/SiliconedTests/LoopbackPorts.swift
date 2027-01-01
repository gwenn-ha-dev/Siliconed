import Darwin
import Foundation
import Network

/// **The ports the tests listen on**, below the range the kernel draws a client's port from (49152 and up), each given once.
///
/// Both ends of a test's connection are on 127.0.0.1. With listeners on `.any`, one test closed 51813 ↔ 51814, the next
/// listened on 51814 and its client was given 51813: the same connection the other way round, still in TIME_WAIT for 30 s,
/// and `connect` failed with « Address already in use » at every try. Two Macs have two addresses and never meet it.
enum LoopbackPorts {
    private static let lock = NSLock()
    private static let range: Range<UInt16> = 20_000..<49_000
    /// From a random place, so that two test processes side by side do not follow each other.
    nonisolated(unsafe) private static var last = UInt16.random(in: range)

    @Sendable static func next() -> NWEndpoint.Port {
        lock.withLock {
            for _ in range {
                last = last + 1 < range.upperBound ? last + 1 : range.lowerBound
                if isFree(last) { return NWEndpoint.Port(rawValue: last)! }
            }
            return .any
        }
    }

    /// Bound without `SO_REUSEADDR`: a port still in TIME_WAIT counts as taken.
    private static func isFree(_ port: UInt16) -> Bool {
        let s = socket(AF_INET, SOCK_STREAM, 0)
        guard s >= 0 else { return false }
        defer { close(s) }
        var a = sockaddr_in()
        a.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        a.sin_family = sa_family_t(AF_INET)
        a.sin_port = port.bigEndian
        a.sin_addr.s_addr = inet_addr("127.0.0.1")
        return withUnsafePointer(to: &a) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(s, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) == 0 }
        }
    }
}
