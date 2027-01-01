import Foundation
import SiliCore
import Synchronization
import Testing

extension Runs {
    /// **Every kind of operation runs alone on its unit and is kept**: the first asked timed, a second measure finds
    /// nothing missing; stopped, it keeps what it had.
    @Test(.enabled(if: metalEnabled))
    func anOperationIsTimedAloneAndKept() async throws {
        let bench = try await Bench(), before = ThisMac.file
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("ceiling-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        ThisMac.file = folder.appendingPathComponent("this-mac.sqlite")
        defer { ThisMac.file = before; try? FileManager.default.removeItem(at: folder) }
        var m = Aicode.Module(arguments: [("x", Aicode.tensor([1, 512, 1024], .si8)), ("w", Aicode.tensor([1, 1024, 1024], .si8)),
                                          ("q", Aicode.tensor([1, 4, 256, 64], .f16)), ("i", Aicode.tensor([1, 32, 66, 130], .f16)),
                                          ("c", Aicode.tensor([32, 32, 3, 3], .f16)), ("a", Aicode.tensor([1, 512, 1024], .f16))])
        var constants = Aicode.ScalingConstants()
        let b = m.body, codes = [m.argument("x"), m.argument("w")].map { b.dequantize($0, scale: b.scalar(1.0 / 64, .f16), axis: 0, constants: &constants) }
        let q = m.argument("q")
        m.outputs = [("p", b.linear(codes[0], codes[1])), ("n", b.linear(m.argument("a"), codes[1])), ("s", b.attention([q, q, q], scale: 0.125, symbol: "sdpa_run")),
                     ("y", b.convolution(m.argument("i"), m.argument("c"), stride: [1, 1], padding: [0, 0], dilation: [1, 1], groups: 1,
                                         result: Aicode.tensor([1, 32, 64, 128], .f16)))]
        let operations = m.work.map { Ceiling.Operation($0, neural: false) } + m.work.dropFirst().prefix(2).map { Ceiling.Operation($0, neural: true) }
        #expect(Ceiling.missing(operations + operations) == operations)
        let told = Mutex<[Ceiling.Outcome]>([])
        try await Ceiling.measure(operations, on: bench.device, budget: 1 << 40, stopped: { told.withLock { $0.count } == 4 }) { _, _, o in told.withLock { $0.append(o) } }
        #expect(Ceiling.missing(operations) == Array(operations[4...]), "stopped after the fourth")
        try await Ceiling.measure(Ceiling.missing(operations), on: bench.device, budget: 1 << 40, stopped: { false }) { _, _, o in told.withLock { $0.append(o) } }
        for (o, r) in zip(operations, told.withLock { $0 }) {
            guard case .seconds(let s) = r else { Issue.record("\(o.key): \(r)"); continue }
            #expect(s >= 0 && s < 1, "\(o.key): \(s) s")
        }
        #expect(told.withLock { $0.count } == operations.count && Ceiling.missing(operations).isEmpty)
        // Timed again, told, and what is kept stays.
        let kept = ThisMac.current.operations
        try await Ceiling.measure([operations[0]], on: bench.device, budget: 1 << 40, keeping: false, stopped: { false }) { _, _, o in told.withLock { $0.append(o) } }
        #expect(told.withLock { $0.count } == operations.count + 1 && ThisMac.current.operations == kept)
    }

    /// **A traced block tells its work at every share, and this Mac times it**: the block of two Flow steps, 1024 rows, the
    /// ANE told 256; its operations timed, each of a shared phase beside the other unit's, every share has its least and one
    /// is the best. Untraced, the block tells none.
    @Test(.enabled(if: metalEnabled))
    func aBlocksSharesAreTimedOnBothUnits() async throws {
        let bench = try await Bench(), before = ThisMac.file
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("ceiling-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        ThisMac.file = folder.appendingPathComponent("this-mac.sqlite")
        defer { ThisMac.file = before; Stages.tracing = false; try? FileManager.default.removeItem(at: folder) }
        let (rows, d) = (1024, 256)
        let file = try SafeTensors(try weightsFile("split-block.safetensors", [("L.w", "BF16", [d, d], [UInt8](repeating: 0, count: d * d * 2))]))
        func run(traced: Bool) async throws -> Stages.Work? {
            Stages.tracing = traced
            let told = Mutex<Stages.Work?>(nil)
            let hearing = Stages.observe { if case .work(let w) = $0 { told.withLock { $0 = w } } }
            defer { hearing.cancel() }
            let block = try await Block.open(bench.device, Self.flowDeclaration(rows: rows, d: d, guarded: true), files: [file], budget: 1 << 40, share: .told(256))
            for _ in 0..<3 { try await block.run("L", "p") }
            await block.close()
            return told.withLock { $0 }
        }
        let plain = try #require(try await run(traced: false)), traced = try #require(try await run(traced: true))
        #expect(plain.split == nil)
        let split = try #require(traced.split), operations = split.operations
        #expect(split.unit == 256 && split.rows == 256)
        #expect(operations.contains { $0.beside != nil && $0.neural } && operations.contains { $0.beside != nil && !$0.neural })
        #expect(split.best(alone: [:]) == nil)
        let clock = ContinuousClock.now
        try await Ceiling.measure(operations, on: bench.device, budget: 1 << 40, stopped: { false }) { _, o, r in
            if case .seconds(let s) = r { print("\(o.key): \(s * 1e6) us") } else { Issue.record("\(o.key): \(r)") }
        }
        let alone = ThisMac.current.operations, best = try #require(split.best(alone: alone))
        print("\(operations.count) operations in \(ContinuousClock.now - clock); best \(best)")
        for n in 0..<4 { print("\(n * 256) rows: \((split.seconds(units: n, alone: alone) ?? -1) * 1e6) us") }
        #expect((0..<4).allSatisfy { n in split.seconds(units: n, alone: alone).map { $0 >= best.seconds && $0 > 0 } == true })
    }

    /// **An operation's seconds are its unit's, not its encoding's**: a rotation of one row, 2 MFLOP, 50 µs to encode, is
    /// timed under 20.
    @Test(.enabled(if: metalEnabled))
    func aShortOperationIsNotTimedWithItsEncoding() async throws {
        let bench = try await Bench(), before = ThisMac.file
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("ceiling-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        ThisMac.file = folder.appendingPathComponent("this-mac.sqlite")
        defer { ThisMac.file = before; try? FileManager.default.removeItem(at: folder) }
        let m = Aicode.Module(arguments: [("x", Aicode.tensor([1, 16, 256], .bf16)), ("w", Aicode.tensor([1, 256, 256], .bf16))])
        _ = m.body.matmul(m.argument("x"), m.argument("w"), result: Aicode.tensor([1, 16, 256], .bf16))
        let o = Ceiling.Operation(try #require(m.work.first), neural: false), told = Mutex<Ceiling.Outcome?>(nil)
        try await Ceiling.measure([o], on: bench.device, budget: 1 << 40, stopped: { false }) { _, _, x in told.withLock { $0 = x } }
        guard case .seconds(let s) = told.withLock({ $0 }) else { Issue.record("not timed"); return }
        print("a rotation of a row: \(s * 1e6) us")
        #expect(s < 20e-6)
    }
}
