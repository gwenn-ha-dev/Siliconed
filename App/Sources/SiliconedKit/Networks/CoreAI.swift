import Foundation
import Measurement
import Metal
import SiliCore

/// **Core AI, as Siliconed hands it every function**: whether a piece of work may take the Neural Engine, and where Core
/// AI's assets are written.
package enum CoreAI {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var chosen: (neuralEngine: Bool, rows: Int?) = (false, nil)
    /// The switch of the work in hand (`under`), which the process's does not reach until it ends.
    nonisolated(unsafe) private static var held: Bool?

    /// **Whether every render may take the Neural Engine**, the process's switch: the app sets the user's (Settings), a
    /// command its `--neural-engine`. Off until someone says otherwise: a control is judged on the GPU alone, the model's
    /// own arithmetic.
    package static var neuralEngine: Bool {
        get { lock.withLock { chosen.neuralEngine } }
        set { lock.withLock { chosen.neuralEngine = newValue } }
    }

    /// **A control's word on the format** of a DiT written in Flow (`Arithmetic.planned`), in place of the one this Mac's
    /// numbers give, and of a VAE's planes (`GraphPlanes.emission`) (`--format`); `nil` leaves it to the engine.
    package static var format: Block.Format? {
        get { lock.withLock { chosenFormat } }
        set { lock.withLock { chosenFormat = newValue } }
    }
    nonisolated(unsafe) private static var chosenFormat: Block.Format?

    /// **A control's word**: the rows of every function the Neural Engine is told to take, in place of the share the
    /// engine finds by itself (`--neural-engine`); `nil` leaves it to the engine.
    package static var neuralEngineRows: Int? {
        get { lock.withLock { chosen.rows } }
        set { lock.withLock { chosen.rows = newValue } }
    }

    /// **One switch from end to end of a piece of work**: a render computes its text, its denoising and its decoder at
    /// different times, and a preference changed in between would make one image of two arithmetics. The engine's turn
    /// runs one such work at a time, under the process's switch as it is when the work begins (or the work's around it).
    package static func under<T>(_ work: () async throws -> T) async rethrows -> T {
        let before = lock.withLock { () -> Bool? in
            let before = held
            held = held ?? chosen.neuralEngine
            return before
        }
        defer { lock.withLock { held = before } }
        return try await work()
    }

    /// **The debug live switch** (`silicontrol set debug-live`): whether the renders asked from now
    /// on record their trace (`SiliCore.Stages.tracing`, read by each engine stage as it opens), this Mac's for what it
    /// computes. Off at every launch, and never kept: nothing is recorded unless it is asked.
    package static var debugLive: Bool {
        get { lock.withLock { tracing } }
        set { lock.withLock { tracing = newValue } }
    }
    nonisolated(unsafe) private static var tracing = false

    /// Whether the work computed now may take the Neural Engine: the work's in hand, else the process's switch.
    package static var neuralEngineInForce: Bool { lock.withLock { held ?? chosen.neuralEngine } }

    /// **Where the functions' assets are written** (`Functions.folder`): the user's caches, where everything is written
    /// again when missing — no weight in an asset, its bytes its name. What this Mac measured stays in the engine folder
    /// of `library`'s app space (`<local>/engine`, `ThisMac`, `this-mac.sqlite`), which macOS never purges and which stays on
    /// this Mac when the library moves: in the caches, a purge sent every block back to its unit's trial. Set before a
    /// piece of work computes.
    package static func place(_ library: Library, functions: URL = functions) {
        Functions.folder = functions
        ThisMac.file = library.engineFolder.appendingPathComponent("this-mac.sqlite")
        // The JSON file an earlier version kept is never read: what it held is measured again into the rows. With it go its
        // lock and what its atomic writes left when a process died between writing and renaming (`this-mac.json.sb-…`,
        // two of 70 KB on the M5 Pro).
        let folder = library.engineFolder
        for old in (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
        where old == "this-mac.json" || old.hasPrefix("this-mac.json.") {
            try? FileManager.default.removeItem(at: folder.appendingPathComponent(old))
        }
    }

    /// **The operations this Mac timed alone** (`Ceiling`), seconds by key, under the power source it is on: the rows the
    /// engine's process posted, read again.
    package static func ceilings(_ library: Library) -> [String: Double] {
        place(library)
        ThisMac.flush()
        return ThisMac.current.operations
    }

    /// **This app, as the compilations' mark names it** (`markCompiled`): its version and its build, inside the app's own
    /// bundle, and its engine's binary (`silicore-worker`'s UUID); `silicheck` for the checks. The binary because
    /// a worker does not read the specializations another binary of its name wrote — `nilError` at its first call,
    /// `_GenericObjCError` at its first stage, every render (the M1 Pro: two builds of one number, nothing erased,
    /// a family that rendered no longer did); a build number does not change between two builds of one commit.
    package static let thisApp: String = {
        guard Bundle.main.bundleIdentifier == siliconedBundleIdentifier, let info = Bundle.main.infoDictionary else { return checks }
        let version = "\(info["CFBundleShortVersionString"] as? String ?? "?") (\(info["CFBundleVersion"] as? String ?? "?"))"
        return EngineWorker.executable.flatMap(binaryUUID).map { "\(version) \($0)" } ?? version
    }()

    /// **The UUID a Mach-O binary carries** (`LC_UUID`), its first slice's in a universal one; nil when it has none.
    static func binaryUUID(_ url: URL) -> String? {
        guard let h = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? h.close() }
        func read(_ offset: UInt64, _ count: Int) -> Data? {
            guard (try? h.seek(toOffset: offset)) != nil, let d = try? h.read(upToCount: count), d.count == count else { return nil }
            return d
        }
        func u32(_ d: Data, _ at: Int, big: Bool = false) -> UInt32 {
            let v = d.subdata(in: at..<at + 4).withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }
            return big ? UInt32(bigEndian: v) : UInt32(littleEndian: v)
        }
        guard let magic = read(0, 8) else { return nil }
        var base: UInt64 = 0
        if u32(magic, 0, big: true) == 0xCAFE_BABE {  // universal: the first slice
            guard let arch = read(8, 20) else { return nil }
            base = UInt64(u32(arch, 8, big: true))
        }
        guard let header = read(base, 32), u32(header, 0) == 0xFEED_FACF else { return nil }
        let count = Int(u32(header, 16)), size = Int(u32(header, 20))
        guard let commands = read(base + 32, size) else { return nil }
        var at = 0
        for _ in 0..<count {
            guard at + 8 <= commands.count else { return nil }
            let (command, length) = (u32(commands, at), Int(u32(commands, at + 4)))
            if command == 0x1B, at + 24 <= commands.count {  // LC_UUID
                return commands.subdata(in: at + 8..<at + 24).map { String(format: "%02X", $0) }.joined()
            }
            guard length > 0 else { return nil }
            at += length
        }
        return nil
    }

    /// **The process's first call of Core AI, paid at its start** (`Functions.witness`): before any stage reads its
    /// floor, so that every floor holds it and no P counts it. A failure said on the standard error, the work after it
    /// left to fail where it would.
    package static func witness() async {
        do {
            guard let device = MTLCreateSystemDefaultDevice() else { throw ProgramError("no Metal device") }
            try await Functions.witness(device)
        } catch {
            FileHandle.standardError.write(Data("siliconed: Core AI's first call failed: \(error)\n".utf8))
        }
    }

    package static var functions: URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("Siliconed/functions", isDirectory: true)
    }

    /// **The processes that specialize this app's functions**, as Core AI files them (`Functions.specializations`): the
    /// engine's (`silicore-worker`) and the checks' (`silicheck`, the same assets). The names are the package's products' (`CompilationsTests`).
    package static let worker = "silicore-worker"
    package static let checks = "silicheck"
    package static let specializing = [worker, checks]
    /// The command `silicheck` replaced: no process of that name writes there any more, and what it left on a Mac goes at
    /// that Mac's next erasure, the update's.
    static let retired = ["siliconed"]

    /// **What this Mac's compilations weigh**: the functions' assets and what Core AI specialized of them for each
    /// process of the app, in bytes.
    package static func compiled(_ folder: URL = functions, under root: URL = Functions.caches) -> Int {
        Functions.weight(folder, specializationsOf: specializing, under: root)
    }

    /// **The compilations erased, in the engine's process, between two pieces of work** (`WorkerCall.erase`), nothing
    /// loaded: every asset (`Functions.erase`) and what Core AI specialized of them for each of the app's processes, by
    /// their folders — the app's alone, never another's. Every model's next render writes and specializes again what it
    /// needs, and the preparations' mark goes with them (`markPrepared`): every model is prepared again in the background
    /// from the next launch, the update's erasure and the user's alike. What it freed, in bytes.
    package static func erase(_ folder: URL = functions, under root: URL = Functions.caches) -> Int {
        let freed = Functions.erase(folder) + Functions.eraseSpecializations(of: specializing + retired, under: root)
        try? FileManager.default.removeItem(at: mark(folder, "prepared-for"))
        return freed
    }

    /// **Whether the compilations are another installation's**: `installed` (the app's version and build) is not the one
    /// they were last erased for (`markCompiled`). An asset is named by its bytes, so what no plan of this version names
    /// is known only by building every plan at every shape: the version's change stands for it.
    package static func due(installed: String, folder: URL = functions) -> Bool {
        (try? String(contentsOf: mark(folder), encoding: .utf8)) != installed
    }

    /// The compilations are now `installed`'s: written once the engine erased the others'.
    package static func markCompiled(for installed: String, folder: URL = functions) {
        try? FileManager.default.createDirectory(at: folder.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? installed.write(to: mark(folder), atomically: true, encoding: .utf8)
    }

    /// **This app on this macOS**, as the preparations' mark names it (`unprepared`): Core AI files what it specialized
    /// under macOS's build (`coreai-cache/<build>`), so an update of either compiles every function again.
    package static var preparedFor: String { "\(thisApp) · \(ProcessInfo.processInfo.operatingSystemVersionString)" }

    /// **Which of `models` are to be prepared** (`AppState.prepareAtLaunch`), each with the version installed
    /// (`WeightFormats.version`): every one when this app or this macOS is not the one the mark names, else those whose
    /// preparation in the background never ended under it in that version (`markPrepared`): an app quit during a
    /// preparation takes it up at its next launch, where it marked at the sending left the other models to their renders
    /// until the next update (the mini's full pass: three families' first renders 7 to 30 % over their bar);
    /// a model marked by its name alone was never prepared again in another version (the same pass: one
    /// family of six prepared in the version rendered).
    package static func unprepared(_ models: [(id: String, version: String)], folder: URL = functions) -> [String] {
        let done = Set(prepared(folder))
        return models.filter { !done.contains(entry($0.id, $0.version)) }.map(\.id)
    }

    /// **`model`'s preparation in the background ended for `preparedFor`** in `version` (`WorkerReply.prepared`): the
    /// mark names this app on this macOS on its first line, then the models done, one a line with its version — a model
    /// once, in the version it was last prepared in.
    package static func markPrepared(_ model: String, version: String, folder: URL = functions) {
        let done = prepared(folder), line = entry(model, version)
        guard !done.contains(line) else { return }
        try? FileManager.default.createDirectory(at: folder.deletingLastPathComponent(), withIntermediateDirectories: true)
        let kept = done.filter { !$0.hasPrefix(model + " ") }
        try? ([preparedFor] + kept + [line]).joined(separator: "\n").write(to: mark(folder, "prepared-for"), atomically: true, encoding: .utf8)
    }

    private static func entry(_ model: String, _ version: String) -> String { "\(model) \(version)" }

    /// The models the mark says done, none when it names another app or macOS.
    private static func prepared(_ folder: URL) -> [String] {
        let lines = (try? String(contentsOf: mark(folder, "prepared-for"), encoding: .utf8))?.components(separatedBy: "\n") ?? []
        guard lines.first == preparedFor else { return [] }
        return lines.dropFirst().filter { !$0.isEmpty }
    }

    /// Beside the functions' folder, not in it: erased with them, it would say nothing.
    private static func mark(_ folder: URL, _ name: String = "compiled-for") -> URL {
        folder.deletingLastPathComponent().appendingPathComponent(name)
    }
}

/// A value carried across an isolation boundary its type does not declare it may cross (a closure over the caller's
/// state): the caller waits for the other side, so the value is never used from two places at once.
package struct UncheckedSendable<T>: @unchecked Sendable {
    package let value: T
    package init(_ value: T) { self.value = value }
}
