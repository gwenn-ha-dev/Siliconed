import CoreAI
import Foundation
import Metal
import SiliCore
import Testing

/// **What the element of a low-rank path costs on the GPU**: `y + (x · down) · up`, everything stored in bf16, computed in
/// f32 or in bf16. The two forms alternate in one process, the first pair dropped.
///
///     SILICORE_METAL=1 SILICORE_BENCH=1 swift test -c release --filter aLowRankPathInF32AgainstBf16
extension Runs {
    @Test(.enabled(if: benchEnabled), arguments: [3072, 16384])
    func aLowRankPathInF32AgainstBf16(out: Int) async throws {
        let bench = try await Bench()
        let (rows, inn, r) = (4224, 3072, 128)
        let sizes = [rows * out, rows * inn, inn * r, r * out, rows * out].map { $0 * 2 }
        let arena = try Arena(bench.device, bytes: sizes.map(Arena.aligned).reduce(0, +))
        let keys = sizes.map { arena.take($0) }
        var rng = Seeded(state: 5)
        for (key, bytes) in zip(keys.dropLast(), sizes) {
            let p = arena.pointer(key).assumingMemoryBound(to: UInt16.self), v = rng.uniform(4096)
            for i in 0..<bytes / 2 { p[i] = BFloat16Bits.rounded(v[(i &* 31 &+ i / 4096) & 4095] * 0.05) }
        }
        let shapes = [[rows, out], [rows, inn], [inn, r], [r, out], [rows, out]]
        func view(_ i: Int) -> View { View(buffer: arena.buffer(keys[i]), type: .bfloat16, shape: shapes[i]) }
        func function(_ inner: Aicode.Element) async throws -> InferenceFunction {
            var m = Aicode.Module(arguments: zip(["y", "x", "down", "up"], shapes).map { ($0, Aicode.tensor($1, .bf16)) })
            let x = m.body.castUnlessSame(m.argument("x"), to: inner), d = m.body.castUnlessSame(m.argument("down"), to: inner)
            let t = m.body.matmul(x, d, result: Aicode.tensor([rows, r], inner))
            let c = m.body.matmul(t, m.body.castUnlessSame(m.argument("up"), to: inner), result: Aicode.tensor([rows, out], inner))
            m.outputs = [("z", m.body.binary(.add, m.argument("y"), m.body.castUnlessSame(c, to: .bf16)))]
            return try await Functions.load(try Functions.asset(m, "bench-low-rank-\(inner)-\(out)"))
        }
        let forms = [("f32", try await function(.f32)), ("bf16", try await function(.bf16))]
        var times: [String: [Double]] = [:]
        for turn in 0..<21 {
            for (name, f) in turn % 2 == 0 ? forms : forms.reversed() {
                let start = ContinuousClock.now
                for _ in 0..<8 {
                    try await Run.call(f, bench.stream, inputs: ["y": view(0), "x": view(1), "down": view(2), "up": view(3)], outputs: [("z", view(4))])
                }
                if turn > 0 { times[name, default: []].append((ContinuousClock.now - start) / .milliseconds(8)) }
            }
        }
        for (name, _) in forms {
            let t = times[name]!.sorted()
            print("low-rank \(inn) -> \(out), rank \(r), \(rows) rows, \(name): median \(t[t.count / 2]) ms, \(t[2]) - \(t[t.count - 3])")
        }
    }
}
