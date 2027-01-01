import Darwin
import Foundation
import Synchronization

/// **What a process writes in passing**: a film AVFoundation only reads from a file, a render's latents between its DiT and
/// its decoder, a measure's images. All of it goes in one folder of this process's own, under the user's temporary folder,
/// removed when the process exits, whatever its way out (`atexit`: `exit(0)` unwinds no `defer` and dismantles no view).
///
/// **A process killed removes nothing**: the next one does (`sweep`). A living process holds a lock on its folder, which the
/// system lets go with it: a number would not tell, the system gives the same one again.
package enum Scratch {
    static let prefix = "siliconed-scratch-"

    /// This process's folder, made at its first use, what dead processes left removed then.
    package static var folder: URL { own.withLock { $0.folder() } }

    /// A name in this process's folder that no other call gets: its film, `ending` its extension.
    package static func file(_ ending: String) -> URL { folder.appendingPathComponent("\(UUID().uuidString).\(ending)") }

    /// Removes what the processes that died left under `root`.
    package static func sweep(_ root: URL = FileManager.default.temporaryDirectory) {
        let fm = FileManager.default
        for name in (try? fm.contentsOfDirectory(atPath: root.path)) ?? [] {
            let url = root.appendingPathComponent(name)
            if name.hasPrefix(prefix) {
                guard let held = lock(url) else { continue }
                try? fm.removeItem(at: url)
                close(held)
            } else if isOfAnEarlierVersion(name), let date = try? url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate,
                      date < Date(timeIntervalSinceNow: -86400) {
                try? fm.removeItem(at: url)
            }
        }
    }

    /// The names versions up to 0.35 wrote there, without a lock: a day old, no process still reads them.
    static func isOfAnEarlierVersion(_ name: String) -> Bool {
        if name.hasPrefix("silicore-latents-") || name.hasPrefix("siliconed-measure-") { return true }
        return name.hasPrefix("siliconed-") && (name.hasSuffix(".mp4") || name.hasSuffix(".mov"))
    }

    /// A folder under `root`, locked by its descriptor for as long as the process lives.
    static func make(in root: URL) -> (url: URL, held: Int32?) {
        while true {
            let url = root.appendingPathComponent(prefix + UUID().uuidString)
            try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            let held = lock(url)
            // Another process's `sweep` between the two took it for a dead one's: another.
            if held == nil, FileManager.default.isWritableFile(atPath: root.path), !FileManager.default.fileExists(atPath: url.path) { continue }
            return (url, held)
        }
    }

    /// The folder's descriptor, its lock taken; `nil` when a living process holds it. Closed in a process launched from here:
    /// a child would hold it on.
    static func lock(_ url: URL) -> Int32? {
        let fd = open(url.path, O_RDONLY | O_DIRECTORY | O_CLOEXEC)
        guard fd >= 0 else { return nil }
        guard flock(fd, LOCK_EX | LOCK_NB) == 0 else { close(fd); return nil }
        return fd
    }

    private struct Own {
        var made: (url: URL, held: Int32?)?

        mutating func folder() -> URL {
            if let made, FileManager.default.fileExists(atPath: made.url.path) { return made.url }
            if let held = made?.held { close(held) }
            let first = made == nil, new = Scratch.make(in: FileManager.default.temporaryDirectory)
            made = new
            if first {
                atexit { Scratch.leave() }
                Scratch.sweep()
            }
            return new.url
        }
    }
    private static let own = Mutex(Own())

    private static func leave() {
        own.withLock { own in
            if let url = own.made?.url { try? FileManager.default.removeItem(at: url) }
        }
    }
}
