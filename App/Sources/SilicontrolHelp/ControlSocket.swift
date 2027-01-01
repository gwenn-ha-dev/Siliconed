// **The remote control's socket address**, for both ends: the app that listens and `silicontrol` that connects.

import Foundation

package enum ControlSocket {
    /// The address of the socket file at `path`; `nil` when the path does not fit `sun_path`.
    package static func address(_ path: String) -> sockaddr_un? {
        var a = sockaddr_un()
        a.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(path.utf8)
        guard bytes.count < MemoryLayout.size(ofValue: a.sun_path) else { return nil }
        withUnsafeMutableBytes(of: &a.sun_path) { buffer in
            buffer.copyBytes(from: bytes)
            buffer[bytes.count] = 0
        }
        a.sun_len = UInt8(MemoryLayout<sockaddr_un>.size)
        return a
    }

    /// A descriptor connected to the socket at `path`; `nil`: nobody answers there.
    package static func connect(_ path: String) -> Int32? {
        guard var a = address(path) else { return nil }
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { return nil }
        let r = withUnsafePointer(to: &a) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) }
        }
        guard r == 0 else { close(fd); return nil }
        return fd
    }

    /// **The exit code of a command whose last line is `last`**: 0 done, 2 a usage mistake, 1 any other refusal. 3, the app
    /// cannot be reached: no verdict came — it was quit, or fell, between two lines of a `wait`.
    package static func exitCode(_ last: [String: Any]?) -> Int32 {
        guard let ok = last?["ok"] as? Bool else { return 3 }
        return ok ? 0 : last?["error"] as? String == "usage" ? 2 : 1
    }

    /// What the app writes as it takes a connection, before it reads a word of it: an empty line, which says nothing in the protocol.
    package static let taken: [UInt8] = [0x0A]

    /// **Whether the app took the connection `fd`**, within `seconds`: the system connects to a socket nobody accepts from, and a command waited
    /// there without end (an app open for an hour, 28/12). Only this is timed: what a command then takes is its own.
    package static func isTaken(_ fd: Int32, within seconds: Double = 10) -> Bool {
        var one = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
        let end = Date(timeIntervalSinceNow: seconds)
        while true {
            let n = poll(&one, 1, Int32(max(0, end.timeIntervalSinceNow) * 1000))
            if n < 0, errno == EINTR { continue }
            return n > 0
        }
    }
}
