import CryptoKit
import Foundation
import Siliconed

// **The DiT's pace, alone** — `siliconed check <model> pace [--size 1024] [--renders 3] [--evaluations 8]`.
//
// A render's denoising without its text or its decoder: the DiT as the render opens it, opened again for each render
// and evaluated as many times as the sampler would, on seeded inputs of the render's shapes. Each render says its
// evaluations and the digest of every velocity it computed: two renders of one plan give the same digest. No
// reference: the values are the `dit` stage's to judge. `--against gpu`: every velocity against the same evaluation on
// the GPU alone, in the same format, opened after the renders — the ANE's share judged at sizes no reference is written
// for, over a render's evaluations as its share moves.

enum Pace {
    /// `renders` DiTs opened by `session`, each evaluated `evaluations` times through `evaluate` (its index, the
    /// sampler's time for it, the velocity it returns); then the memory judged as `memory` judges a render: each engine
    /// stage opened against its P, the process against B, no swap.
    static func run<Session>(_ invocation: Invocation, title: String, session: () async throws -> Session,
                             evaluate: (Session, Int, Float) async throws -> [Float]) async throws -> Report {
        let renders = try invocation.integer("--renders", 3)
        let evaluations = try invocation.integer("--evaluations", 8)
        guard renders >= 1, evaluations >= 1 else { throw UsageError("--renders and --evaluations: 1 or more") }
        let against = invocation.extras["--against"]
        guard against == nil || against == "gpu" else { throw UsageError("--against \(against!): gpu") }
        let report = Report(title: title), watch = StageWatch()
        defer { watch.stop() }
        var kept: [[[Float]]] = []
        for r in 0..<renders {
            let planning = Date()
            let s = try await session()
            let planned = Date().timeIntervalSince(planning)
            var seconds: [Double] = [], digest = Insecure.MD5(), velocities: [[Float]] = []
            for e in 0..<evaluations {
                let start = Date()
                let velocity = try await evaluate(s, e, 1 - Float(e) / Float(evaluations))
                seconds.append(Date().timeIntervalSince(start))
                velocity.withUnsafeBytes { digest.update(bufferPointer: $0) }
                if against != nil { velocities.append(velocity) }
            }
            kept.append(velocities)
            let rest = seconds.dropFirst().sorted()
            let md5 = digest.finalize().map { String(format: "%02x", $0) }.joined()
            print(String(format: "render %d: opened in %.2f s; evaluations %@ s; first %.2f, median of the others %.3f, all %.2f; md5 %@",
                         r + 1, planned, seconds.map { String(format: "%.2f", $0) }.joined(separator: " "), seconds[0],
                         rest.isEmpty ? 0 : rest[rest.count / 2], seconds.reduce(0, +), String(md5.prefix(12))))
        }
        if against != nil { try await judgeAgainstGPU(kept, report, session: session, evaluate: evaluate) }
        watch.stop()
        MemoryStages.flight(watch.heard)
        MemoryStages.judge(watch.heard, report)
        return report
    }

    /// **The renders' velocities against the GPU alone's** (`--against gpu`): one DiT opened with the switch off, in the
    /// format the renders computed in, evaluated on the same inputs; each evaluation's velocity whole against it,
    /// ‖v − g‖ / ‖g‖, the worst of a render's evaluations against a bar set before it ran: 10⁻¹. Read 02/12 on the M1 Pro
    /// at 1024², Anima's Compact beside the file's format: right, 1 to 4 · 10⁻² on every band of 512 tokens; a band whose
    /// rows a call read before the call before wrote them, 0.9 to 1.5, some 0.6 of the whole. A channel apart
    /// (`channelError`) is no judge on seeded inputs: a right velocity's worst lay at 1.5 · 10⁻¹.
    private static func judgeAgainstGPU<Session>(_ kept: [[[Float]]], _ report: Report, session: () async throws -> Session,
                                                 evaluate: (Session, Int, Float) async throws -> [Float]) async throws {
        let before = (CoreAI.neuralEngine, CoreAI.neuralEngineRows)
        (CoreAI.neuralEngine, CoreAI.neuralEngineRows) = (false, nil)
        defer { (CoreAI.neuralEngine, CoreAI.neuralEngineRows) = before }
        let s = try await session(), evaluations = kept.first?.count ?? 0
        var gpu: [[Float]] = []
        for e in 0..<evaluations { gpu.append(try await evaluate(s, e, 1 - Float(e) / Float(evaluations))) }
        func relative(_ v: [Float], _ g: [Float]) -> Double {
            let (d, n) = zip(v, g).reduce((0.0, 0.0)) { s, p in (s.0 + Double(p.0 - p.1) * Double(p.0 - p.1), s.1 + Double(p.1) * Double(p.1)) }
            return (d / max(n, .leastNormalMagnitude)).squareRoot()
        }
        for (r, velocities) in kept.enumerated() {
            let errors = zip(velocities, gpu).map(relative)
            print("render \(r + 1) against the GPU alone: " + errors.map { String(format: "%.2e", $0) }.joined(separator: " "))
            guard let worst = errors.max(), let at = errors.firstIndex(of: worst) else { continue }
            report.add(Judge.bound("render \(r + 1) velocity", worst, 1e-1, note: "against the GPU alone, its worst evaluation (\(at + 1) of \(errors.count))"))
        }
    }

    /// Seeded values in [-1, 1): the inputs of an evaluation whose values nothing judges.
    static func noise(_ count: Int, seed: UInt64) -> [Float] {
        var state = seed
        return (0..<count).map { _ in
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Float(Int64(bitPattern: state) >> 11) / Float(1 << 52)
        }
    }

    static let proves = "the DiT as a render opens it, alone: each render's evaluations on seeded inputs (--renders, 3; --evaluations, 8), the digest of its velocities, each engine stage's footprint against its P, the process against B, no swap"
    static let rule = "each stage's footprint stays under B less 64 MiB; the process's under B (¾ · RAM − 2 GiB); no swap-out"
}
