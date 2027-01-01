import CoreAI
import Foundation
import SiliCore
import Synchronization
import Testing

/// **A preparation specializes again what the ANE's daemon refuses** (`Functions.ready`): a program compiled by another
/// binary of this process's name fills this process's entry of Core AI's cache, and its load here fails (`nilError`).
/// Prepared in this process, then by a process apart that is that other binary — an app replaced while its engine
/// runs —, the function loads without compiling. The other binary is written and built here: a name and a signature are all it needs.
extension Runs {
    @Test(.enabled(if: metalEnabled))
    func aPreparationSpecializesAgainWhatTheANERefuses() async throws {
        _ = try await Bench()
        let other = try Self.otherBinary()
        let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        let before = Functions.executable
        defer { Functions.executable = before }
        for apart in [false, true] {
            let c = Double(UInt32.random(in: 1...1_000_000)) / 1_000_000
            var m = Aicode.Module(arguments: [("x", Aicode.tensor([64, 64], .f16))])
            let b = m.body
            m.outputs = [("y", b.binary(.add, b.binary(.mul, m.argument("x"), b.scalar(c, .f16)), b.scalar(c, .f16)))]
            let url = try Functions.asset(m, try Functions.named(m, prefix: "run-refused"))
            try Self.launch(other, ["--specialize-for-the-ane", url.path])
            // The case itself: said present, refused at its load.
            #expect(throws: (any Error).self) {
                guard let held = try AIModelCache.default.model(for: url, options: options) else { return }
                _ = try held.loadFunction(named: "main")
            }
            let compilations = Mutex(0)
            let observation = Stages.observe { if case .compiling = $0 { compilations.withLock { $0 += 1 } } }
            defer { observation.cancel() }
            let piece = Preparation.specialization(Functions.Specialization(url, unit: .neuralEngine, budget: 1 << 40))
            Functions.executable = apart ? other : nil
            for (_, gave) in await Preparation.run(front: [piece], while: { true }) { _ = try gave.get() }
            // Apart, the other binary's compilation is told, then this process's own.
            #expect(compilations.withLock { $0 } == (apart ? 2 : 1), "apart \(apart): \(compilations.withLock { $0 }) compilations told")
            let compiled = try await Functions.loaded(url, unit: .neuralEngine).compiled
            #expect(!compiled, "apart \(apart): left to the load")
            for (_, gave) in await Preparation.run(front: [piece], while: { true }) { _ = try gave.get() }
            #expect(compilations.withLock { $0 } == (apart ? 2 : 1), "apart \(apart): prepared twice, compiled again")
        }
    }

    /// A program of this process's name, so of its folder of Core AI's cache, under a signature of its own.
    private static func otherBinary() throws -> URL {
        let folder = Functions.folder.appendingPathComponent("other", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let source = folder.appendingPathComponent("main.swift"), binary = folder.appendingPathComponent(ProcessInfo.processInfo.processName)
        try """
        import CoreAI
        import Foundation
        _ = try await AIModel.specialize(contentsOf: URL(fileURLWithPath: CommandLine.arguments[2]), options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine))
        """.write(to: source, atomically: true, encoding: .utf8)
        try launch(URL(fileURLWithPath: "/usr/bin/xcrun"), ["swiftc", "-target", "arm64-apple-macosx27.0", source.path, "-o", binary.path])
        return binary
    }

    private static func launch(_ executable: URL, _ arguments: [String]) throws {
        let p = try Process.run(executable, arguments: arguments)
        p.waitUntilExit()
        guard p.terminationStatus == 0 else { throw Failure("\(executable.lastPathComponent): status \(p.terminationStatus)") }
    }
}
