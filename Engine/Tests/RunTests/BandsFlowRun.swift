import CoreAI
import Foundation
import SiliCore
import Testing

extension Runs {
    /// **A band's step written once in the flow's words, emitted in the stage's arithmetic** (`FlowPlanes.swift`): two
    /// 3×3 convolutions over planes, each reading a window (its row before and after, its mask past the plane's ends), the
    /// first writing a plane of the stage, the second an exit in f32 the CPU reads; plain in bf16 and in f32, and in f16
    /// under the guard (the kernel's target an argument the engine computes, the plane under its rows' factors). Values
    /// whose sums pass f16's range (a window to 3 000, a kernel to 1: 144 inputs a sum), on a plane whose rows are no
    /// multiple of its bands. The bar, set before the run: the largest error over the largest value of the CPU's (in f64
    /// from the inputs and the kernels as the emission rounds them, the first plane rounded to its element) under 10⁻⁵ in
    /// f32, 3 · 10⁻³ under the guard, 2 · 10⁻² in bf16.
    @Test(.enabled(if: metalEnabled))
    func aBandStepIsEmittedInTheStagesArithmetic() async throws {
        _ = try await Bench()
        let (c, rows, width) = (16, 37, 32)
        var rng = Seeded(state: 53)
        let x = rng.uniform(c * rows * width, -3000...3000)
        let k1 = rng.uniform(c * c * 9, -1...1), k2 = rng.uniform(c * c * 9, -1...1)
        let b1 = rng.uniform(c, -50...50), b2 = rng.uniform(c, -50...50)
        func bytes(_ v: [Float]) -> [UInt8] { v.flatMap { withUnsafeBytes(of: $0.bitPattern.littleEndian, Array.init) } }
        let file = try SafeTensors(try weightsFile("bands-flow.safetensors", [
            ("k1", "F32", [c, c, 3, 3], bytes(k1)), ("k2", "F32", [c, c, 3, 3], bytes(k2)), ("b1", "F32", [c], bytes(b1)), ("b2", "F32", [c], bytes(b2)),
        ]))

        func run(_ emission: Aicode.Flow.Emission) async throws -> [Float] {
            var ends: (Bands.Plane, Bands.Plane)!
            var residents: [Weights.Entry] = []
            let plan = Bands.surveyed(positions: 256, emission: emission) { p in
                let input = p.plane(c, rows: rows, width: width)
                let kernel = p.kernel([c, c, 3, 3])
                let bias = Aicode.Flow.Argument.weight(shape: [c], element: .f32)
                let step = Bands.Function.flow("conv", weights: ["kernel": kernel.argument, "bias": bias]) { f in
                    f.write("y", f.convolution(f.mul(f.window("x"), f.mask("x")), "kernel", bias: "bias", padding: [0, 1]))
                }
                residents = []
                var last = input
                for (i, out) in [p.plane(c, rows: rows, width: width), p.plane(c, rows: rows, width: width, element: .float32, factors: false, apart: true)].enumerated() {
                    let (k, b) = ("k\(i + 1)", "b\(i + 1)")
                    var weights = ["kernel": k, "bias": b]
                    residents += [(k, k, kernel.recipe), (b, b, .float)]
                    if emission.isGuarded {
                        weights[Aicode.Flow.target(["kernel"])] = "\(k).target"
                        residents.append(("\(k).target", "", .target([k])))
                    }
                    p.layer(step, reads: [Bands.Read("x", last, before: true, after: true)], writes: [Bands.Write("y", out)], weights: weights)
                    last = out
                }
                ends = (input, last)
            }
            let candidates = try BandStage.candidates("bands-flow", prefix: "bands-flow", candidates: [256], files: [file], residents: residents,
                                                      budget: 1 << 40) { _ in plan }
            let stage = try await BandStage.open(candidates)
            stage.write(ends.0, x)
            try await stage.run()
            let values = stage.values(ends.1)
            _ = await stage.stage.close()
            return values
        }

        // The CPU's, in f64: a 3×3 over each row's window, zeros past the plane's edges.
        func conv(_ v: [Double], _ k: [Double], _ b: [Float]) -> [Double] {
            var y = [Double](repeating: 0, count: c * rows * width)
            for o in 0..<c {
                for r in 0..<rows {
                    for col in 0..<width {
                        var s = Double(b[o])
                        for i in 0..<c {
                            for dy in 0..<3 {
                                let rr = r + dy - 1
                                guard rr >= 0 && rr < rows else { continue }
                                for dx in 0..<3 {
                                    let cc = col + dx - 1
                                    guard cc >= 0 && cc < width else { continue }
                                    s += k[((o * c + i) * 3 + dy) * 3 + dx] * v[(i * rows + rr) * width + cc]
                                }
                            }
                        }
                        y[(o * rows + r) * width + col] = s
                    }
                }
            }
            return y
        }
        // f16's eleven bits whatever the value's size: a plane under its rows' factors.
        func half(_ v: Float) -> Float {
            guard v != 0 else { return 0 }
            let s = Float(pow(2.0, Double(Foundation.log2(abs(v))).rounded(.down) - 10))
            return (v / s).rounded() * s
        }
        func bf16(_ v: Float) -> Float { BFloat16Bits.widened(BFloat16Bits.rounded(v)) }
        for (emission, round, bar) in [(Aicode.Flow.Emission.plain(.f32), { (v: Float) in v }, 1e-5),
                                       (.guarded(neural: false), half, 3e-3), (.plain(.bf16), bf16, 2e-2)] {
            let got = try await run(emission)
            func rounded(_ v: [Float]) -> [Double] { v.map { Double(round($0)) } }
            let y = conv(rounded(x), rounded(k1), b1)
            // The first plane as the emission keeps it: its element (under the guard, f16 under its rows' factors: f16's
            // relative error).
            let want = conv(y.map { Double(round(Float($0))) }, rounded(k2), b2)
            let top = want.map(abs).max()!, err = zip(got, want).map { abs(Double($0) - $1) }.max()!
            print("bands flow \(emission): largest \(top), error \(err), relative \(err / top)")
            #expect(err / top < bar, "\(emission): relative error \(err / top)")
        }
    }
}
