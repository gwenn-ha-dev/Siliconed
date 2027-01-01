import CoreAI
import Foundation
@testable import SiliCore
import Testing

extension Runs {
    /// **A constant beside bf16 values is not cut to bf16** (`Aicode.Block.scale`): √96 and 1/25, which bf16 does not
    /// hold, times bf16 values on the GPU are the exact products rounded once (within one unit of bf16's last place), their
    /// mean ratio c to 10⁻⁴ — cut to bf16, 5 · 10⁻³ short.
    @Test(.enabled(if: metalEnabled))
    func aConstantBesideBF16IsNotCutToIt() async throws {
        let bench = try await Bench()
        var rng = Seeded(state: 11)
        let (rows, n) = (64, 256)
        let x = rng.uniform(rows * n, 0.5...4).map { BFloat16Bits.widened(BFloat16Bits.rounded($0)) }
        let constants: [Double] = [Double(96).squareRoot(), 1.0 / 25.0, 0.5]
        for c in constants {
            let e = Aicode.Flow.Emission.plain(.bf16)
            let got = try await flowRun(bench, e, rows: rows, context: Self.context(e, rows: rows, n: n, weights: [], tensors: []),
                                        inputs: ["x": x], name: "run-scalar-\(c)") { f in f.write("y", f.scaled(f.rows("x"), by: c)) }["y"]!
            let ratios: [Double] = zip(got, x).map { y, x in Double(y) / Double(x) }
            #expect(ratios.allSatisfy { abs($0 / c - 1) <= 0x1p-8 }, "\(c)")
            let mean: Double = ratios.reduce(0, +) / Double(ratios.count)
            #expect(abs(mean / c - 1) < 1e-4, "\(c): \(mean)")
        }
    }
}
