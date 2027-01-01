import CoreAI
import Foundation
import Metal
import SiliCore
import Testing

// **How far a product's partial sums go in f16** (`garde-par-la-preuve`): x · 1, each row's terms rising to a peak P and
// coming back, by three orders, or staying there. A row that comes back to 0 whatever P never left the accumulator; the
// first P that does not is its ceiling. The last row tells the unit: the Neural Engine rounds a term to 2⁻¹⁶.
//
//     SILICORE_METAL=1 SILICORE_BENCH=1 swift test -c release --filter probeThePartialSums
extension Runs {
    @Test(.enabled(if: benchEnabled))
    func probeThePartialSums() async throws {
        let bench = try await Bench()
        let peaks: [Float] = [16384, 32704, 32768, 40960, 49152, 65472, 65504, 65536, 81920, 131072, 262144]
        let orders = ["up then down", "down then up", "in turn", "stays"]
        let rows = 64, n = 64
        for k in [1024, 3072] {
            let half = 512
            var x = [Float](repeating: 0, count: rows * k)
            for (p, peak) in peaks.enumerated() {
                for o in orders.indices {
                    let r = p * orders.count + o, t = peak / Float(half)
                    for j in 0..<2 * half {
                        x[r * k + j * (k / (2 * half))] = switch o {
                        case 0: j < half ? t : -t
                        case 1: j < half ? -t : t
                        case 2: j % 2 == 0 ? t : -t
                        default: j < half ? t : 0
                        }
                    }
                }
            }
            let small: Float = 0x1p-14 + 0x1p-17, last = (rows - 1) * k
            (x[last], x[last + 1], x[last + 2]) = (8192, -8192, small)
            for neural in [false, true] {
                var m = Aicode.Module(arguments: [("x", Aicode.tensor([1, rows, k], .f16)), ("w", Aicode.tensor([1, k, n], .f16))])
                let y = m.body.product16(m.argument("x"), weight: m.argument("w"))
                m.outputs = [("y", y)]
                let f = try await Functions.load(try Functions.asset(m, "probe-partial-\(k)-\(neural ? "ane" : "gpu")"), unit: neural ? .neuralEngine : .gpu)
                let arena = try Arena(bench.device, bytes: Arena.aligned(rows * k * 2) + Arena.aligned(k * n * 2) + Arena.aligned(rows * n * 2))
                let (a, b, c) = (arena.take(rows * k * 2), arena.take(k * n * 2), arena.take(rows * n * 2))
                arena.write(x, at: a)
                arena.write([Float](repeating: 1, count: k * n), at: b)
                func view(_ key: Int, _ shape: [Int]) -> View { View(buffer: arena.buffer(key), type: .float16, shape: shape) }
                try await Run.call(f, bench.stream, inputs: ["x": view(a, [1, rows, k]), "w": view(b, [1, k, n])], outputs: [("y", view(c, [1, rows, n]))])
                let got = arena.halves(c, rows * n)
                print("PROBE k \(k) \(neural ? "ane" : "gpu"): last row \(got[(rows - 1) * n]) of \(small)")
                for (p, peak) in peaks.enumerated() {
                    print("PROBE k \(k) \(neural ? "ane" : "gpu") peak \(Int(peak)):", orders.indices.map { o in
                        "\(orders[o]) \(Set(got[((p * orders.count + o) * n)..<((p * orders.count + o + 1) * n)].map { "\($0)" }).sorted().joined(separator: "/"))"
                    }.joined(separator: ", "))
                }
            }
        }
    }
}
