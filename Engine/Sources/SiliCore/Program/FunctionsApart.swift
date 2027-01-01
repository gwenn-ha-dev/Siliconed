import CoreAI
import Foundation
import Synchronization

/// **A function specialized for the ANE by a process of its own**: this executable launched again on one asset, which
/// Core AI files under the executable's name, where this process finds it.
///
/// The system's compiler of large ANE programs leaves after each compilation, and macOS launches it again no sooner than
/// some 10 s later: asked one at a time, each waits that long, whatever its work. Only asks that overlap share a launch, and a
/// process has one queue to the ANE's client, where its GPU specializations wait too. Measured on the M5 Pro:
/// three functions 22.2 s in one process, side by side or not, 1.8 s from three processes at once; twelve launches 10.1 to
/// 11 s apart for 0.4 to 3.7 s of work each.
extension Functions {
    /// The executable to launch again, set at its start by a client whose entry answers `askedApart`; nil, the ANE's
    /// functions are specialized here.
    nonisolated(unsafe) public static var executable: URL?

    static let apartWord = "--specialize-for-the-ane"

    /// The asset this process was launched to specialize (`specializeApart`), nil for any other launch.
    public static func askedApart(_ arguments: [String]) -> URL? {
        guard let i = arguments.firstIndex(of: apartWord), i + 1 < arguments.count else { return nil }
        return URL(fileURLWithPath: arguments[i + 1])
    }

    /// The launched process's whole work; its exit status.
    public static func answerApart(_ asset: URL) async -> Int32 {
        do {
            _ = try await AIModel.specialize(contentsOf: asset, options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine))
            return 0
        } catch {
            FileHandle.standardError.write(Data("SiliCore: \(asset.lastPathComponent) not specialized apart: \(error)\n".utf8))
            return 1
        }
    }

    /// What one such process is counted for: 20 to 29 MB at its most on nine functions of three transformers.
    static let apartBytes = 64 << 20

    /// **How many ANE functions are asked for at once**, `room` bytes left under B: as many as fit, 8 at most, one at
    /// least; one without an executable to launch.
    static func apartWidth(room: Int, executable: URL? = executable) -> Int {
        executable == nil ? 1 : max(1, min(8, room / apartBytes))
    }

    /// **`s` specialized by a process of its own**, told as `specialize` tells one. False when `going` said no: the
    /// process is stopped, the function left to a later preparation. A process that fails, or whose work this one cannot
    /// load (`ready`: launched from a binary replaced since this one started, it signs its programs otherwise), leaves the
    /// function to be specialized here.
    static func specializeApart(_ s: Specialization, _ executable: URL, while going: @escaping @Sendable () -> Bool) async throws -> Bool {
        if try ready(s) { return true }
        let t = DispatchTime.now().uptimeNanoseconds
        Stages.tell(.compiling(stage: nil))
        let status = await launched(executable, [apartWord, s.asset.path], while: going)
        Stages.tell(.compiled(stage: nil, seconds: seconds(since: t)))
        if status == 0, try ready(s) { return true }
        guard going() else { return false }
        try await specialize(s)
        return true
    }

    /// The exit status of `executable` run on `arguments`, terminated once `going` says no; nil, not launched. Its output
    /// goes nowhere: a client's own may be a pipe it speaks on.
    static func launched(_ executable: URL, _ arguments: [String], while going: @escaping @Sendable () -> Bool) async -> Int32? {
        let process = Process()
        (process.executableURL, process.arguments) = (executable, arguments)
        (process.standardInput, process.standardOutput) = (FileHandle.nullDevice, FileHandle.nullDevice)
        let over = Mutex(false)
        let ended = AsyncStream<Void> { c in
            process.terminationHandler = { _ in
                over.withLock { $0 = true }
                c.finish()
            }
        }
        do { try process.run() } catch {
            FileHandle.standardError.write(Data("SiliCore: \(executable.lastPathComponent) not launched: \(error)\n".utf8))
            return nil
        }
        let watch = Task {
            while !over.withLock({ $0 }), !Task.isCancelled {
                if !going() { return process.terminate() }
                try? await Task.sleep(for: .milliseconds(100))
            }
        }
        for await _ in ended {}
        watch.cancel()
        return process.terminationStatus
    }
}
