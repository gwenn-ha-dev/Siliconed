import CoreAI
import Foundation
import Metal
import SiliCore
import Testing

extension Runs {
    /// A guarded product on f16 weights that are all zero, then all 1e-4, k = 256, its first row's peak 16: the target of
    /// such weights (k · max|w| < 1) once passed the 2¹⁵ f16 holds, the row's factor stopped at 2⁻¹³ and the row brought
    /// under it left f16 — ∞, and ∞ times a zero weight NaN. The bars: every value finite; for 1e-4, the guard's f16
    /// against the CPU, 4 · 10⁻³.
    @Test(.enabled(if: metalEnabled), arguments: [false, true])
    func aProductOfTinyWeightsIsFinite(neural: Bool) async throws {
        let bench = try await Bench()
        let (rows, k, n) = (64, 256, 256)
        var rng = Seeded(state: 21)
        var x = rng.uniform(rows * k)
        x[3] = 16
        for value: Float in [0, 1e-4] {
            let w = [Float](repeating: value, count: k * n)
            let e = Aicode.Flow.Emission.guarded(neural: neural)
            let got = try await flowRun(bench, e, rows: rows,
                                        context: ["x": .tensor(bytes: rows * k * 2), "y": .tensor(bytes: rows * n * 2),
                                                  "w": .weight(shape: [k, n], element: .f16)],
                                        inputs: ["x": x, "w": w], name: "run-tiny-weights-\(neural)") { f in
                f.write("y", f.product(f.tensor("x", [1, rows, k]), "w"))
            }
            let y = got["y"]!
            #expect(y.allSatisfy { $0.isFinite }, "weights \(value), neural \(neural): \(y.count { !$0.isFinite }) values not finite of \(y.count)")
            guard value != 0 else { continue }
            let held = Double(Float(Float16(value)))
            let want = product(x.map { Float(Float16($0)) }, rows: rows, k: k, n: n) { _, _ in held }
            let err = relative(y, want)
            #expect(err < 4e-3, "weights \(value), neural \(neural): relative error \(err)")
        }
    }

    /// A guarded product whose terms all add up, x and W constant: its sum reaches the bound its target is written for.
    /// The Neural Engine's accumulator leaves f16 from 32 768 on, not 65 504. The bars: every value finite, and the
    /// guard's f16 against the CPU, 4 · 10⁻³.
    @Test(.enabled(if: metalEnabled), arguments: [false, true])
    func aProductAtItsBoundIsFinite(neural: Bool) async throws {
        let bench = try await Bench()
        let (rows, n) = (64, 256)
        for k in [256, 1024, 3072] {
            for value: Float in [1, 0.75, 1e-3] {
                let context: [String: Aicode.Flow.Argument] = ["x": .tensor(bytes: rows * k * 2), "y": .tensor(bytes: rows * n * 2),
                                                               "w": .weight(shape: [k, n], element: .f16)]
                let got = try await flowRun(bench, .guarded(neural: neural), rows: rows, context: context,
                                            inputs: ["x": [Float](repeating: 1, count: rows * k), "w": [Float](repeating: value, count: k * n)],
                                            name: "run-bound-\(k)-\(neural)") { f in
                    f.write("y", f.product(f.tensor("x", [1, rows, k]), "w"))
                }
                let y = got["y"]!, want = Double(Float(Float16(value))) * Double(k)
                let worst = y.map { abs(Double($0) - want) / want }.max()!
                #expect(y.allSatisfy { $0.isFinite } && worst < 4e-3, "k \(k), weights \(value), neural \(neural): \(y[0]) for \(want)")
            }
        }
    }

    /// The same on codes: x all ones, which the rotation leaves ones (each of its rows sums to 1), every code
    /// alike — the sums reach the bound the codes' own magnitudes give. The bar: every value finite, within 10⁻² of the CPU.
    @Test(.enabled(if: metalEnabled), arguments: [false, true])
    func aProductOfCodesAtItsBoundIsFinite(neural: Bool) async throws {
        let bench = try await Bench()
        let (rows, n) = (64, 256)
        for k in [1024, 3072] {
            let (count, piece) = try Weights.pieces(k)
            for code: Float in [127, 32] {
                let x = [Float](repeating: 1, count: rows * k)
                let got = try await flowRun(bench, .guarded(neural: neural), rows: rows,
                                            context: ["x": .tensor(bytes: rows * k * 2), "y": .tensor(bytes: rows * n * 2),
                                                      "w": .weight(shape: [count, n, piece], element: .si8)],
                                            inputs: ["x": x, "w": [Float](repeating: code, count: k * n), "w_scale": [Float](repeating: 0x1p-10, count: n)],
                                            name: "run-bound-codes-\(k)-\(neural)") { f in
                    f.write("y", f.product(f.tensor("x", [1, rows, k]), "w"))
                }
                let y = got["y"]!, want = Double(code) * 0x1p-10 * Double(k)
                let worst = y.map { abs(Double($0) - want) / want }.max()!
                #expect(y.allSatisfy { $0.isFinite } && worst < 1e-2, "k \(k), codes \(code), neural \(neural): \(y[0]) for \(want)")
            }
        }
    }
}
