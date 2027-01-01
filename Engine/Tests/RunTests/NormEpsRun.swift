import CoreAI
import Foundation
import Metal
import SiliCore
import Testing

// **The eps a guarded norm applies, on each unit**: the stream's rows held as (x̂, X), from rms 2⁻⁶, where eps = 1e-5 takes
// 2 % of a row's energy, to 2⁻³. Read back from the norm's result, σ² (1 / rms² − 1): the ANE once read 4 096 times it.
extension Runs {
    @Test(.enabled(if: metalEnabled))
    func aGuardedNormAppliesItsEpsOnBothUnits() async throws {
        let bench = try await Bench()
        let rows = 32, k = 2048, eps = 1e-5
        var state: UInt64 = 7
        var held = [Float](repeating: 0, count: rows * k), factor = [Float](repeating: 0, count: rows)
        func random() -> Float {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float(state >> 40) / 0x1p23 - 1
        }
        for r in 0..<rows {
            let size = exp2(Float(r / 8) - 6), row = (0..<k).map { $0 == 0 ? 6 * size : random() * size }
            factor[r] = exp2(Float(max(-13, Int(ceil(log2(6 * size))) - 14)))
            for j in 0..<k { held[r * k + j] = Float(Float16(row[j] / factor[r])) }
        }
        for centred in [true, false] {
            for neural in [false, true] {
                var m = Aicode.Module(arguments: [("x", Aicode.tensor([1, rows, k], .f16)), ("f", Aicode.tensor([1, rows, 1], .f16))])
                let (x, f) = (m.argument("x"), m.argument("f"))
                m.outputs = [("y", centred ? m.body.layerNorm16(x, f, eps: eps) : m.body.norm(x, eps: eps, factors: [f]))]
                let name = "norm-eps-\(centred ? "layer" : "rms")-\(neural ? "ane" : "gpu")"
                let function = try await Functions.load(try Functions.asset(m, name), unit: neural ? .neuralEngine : .gpu)
                let arena = try Arena(bench.device, bytes: 2 * Arena.aligned(rows * k * 2) + Arena.aligned(rows * 2))
                let (a, b, c) = (arena.take(rows * k * 2), arena.take(rows * 2), arena.take(rows * k * 2))
                arena.write(held, at: a)
                arena.write(factor, at: b)
                func view(_ key: Int, _ shape: [Int]) -> View { View(buffer: arena.buffer(key), type: .float16, shape: shape) }
                try await Run.call(function, bench.stream, inputs: ["x": view(a, [1, rows, k]), "f": view(b, [1, rows, 1])],
                                   outputs: [("y", view(c, [1, rows, k]))])
                let got = arena.halves(c, rows * k).map { Double(Float($0)) }
                for r in 0..<rows {
                    let t = held[(r * k)..<((r + 1) * k)].map { Double($0) * Double(factor[r]) }, mean = centred ? t.reduce(0, +) / Double(k) : 0
                    let variance = t.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(k)
                    let square = got[(r * k)..<((r + 1) * k)].reduce(0) { $0 + $1 * $1 } / Double(k)
                    let read = variance * (1 / square - 1)
                    // f16's own error on the statistics, 2⁻¹⁰ of the variance, beside the eps.
                    #expect(abs(read - eps) <= 0.1 * eps + variance * 0x1p-9, "\(name) row \(r), rms \(variance.squareRoot()): eps read \(read)")
                }
            }
        }
    }
}
