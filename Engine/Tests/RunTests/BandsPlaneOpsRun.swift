import CoreAI
import Foundation
import SiliCore
import Testing

extension Runs {
    /// **The operations of a plane in the flow's words, each against the CPU** (`FlowPlanes.swift`), in a stage of five
    /// layers, every plane read back: a copy that writes its GroupNorm's statistics band by band (Chan's merge, a plane of
    /// 37 rows in bands of 8: its last band past the plane); a GroupNorm on those statistics, SiLU, the mask and a 3×3;
    /// the ×2 nearest of a window and a 3×3; a padding of a column and a row past the plane (the mask) and a 3×3 at stride
    /// 2; a GroupNorm of a plane whole. Each layer is judged against the CPU's (f64) on the plane the GPU gave it, so that
    /// an error is that layer's: plain in f32 and bf16, in f16 under the guard. The bar, set before the run: the largest
    /// error over the largest value of the CPU's under 10⁻⁵ in f32, 3 · 10⁻³ under the guard, 2 · 10⁻² in bf16 — the
    /// network of 3×3 judged so (`aBandStepIsEmittedInTheStagesArithmetic`).
    @Test(.enabled(if: metalEnabled))
    func theOperationsOfAPlaneAreTheCPUs() async throws {
        _ = try await Bench()
        let (c, groups, rows, width, eps) = (16, 4, 37, 16, 1e-6)
        var rng = Seeded(state: 61)
        // A plane off its centre (mean 40, spread 30): a GroupNorm's statistics merged across bands where E[x²] − E[x]²
        // would lose them.
        let x = rng.uniform(c * rows * width, 10...70)
        let kernels = (0..<3).map { _ in rng.uniform(c * c * 9, -0.3...0.3) }, biases = (0..<3).map { _ in rng.uniform(c, -2...2) }
        let gains = (0..<2).map { _ in rng.uniform(c, 0.5...1.5) }, shifts = (0..<2).map { _ in rng.uniform(c, -0.5...0.5) }
        func bytes(_ v: [Float]) -> [UInt8] { v.flatMap { withUnsafeBytes(of: $0.bitPattern.littleEndian, Array.init) } }
        var tensors: [(String, String, [Int], [UInt8])] = []
        for i in 0..<3 { tensors += [("k\(i)", "F32", [c, c, 3, 3], bytes(kernels[i])), ("b\(i)", "F32", [c], bytes(biases[i]))] }
        for i in 0..<2 { tensors += [("g\(i)", "F32", [c], bytes(gains[i])), ("s\(i)", "F32", [c], bytes(shifts[i]))] }
        let file = try SafeTensors(try weightsFile("bands-plane-ops.safetensors", tensors))
        let names = ["h", "a", "b", "c"]

        func run(_ emission: Aicode.Flow.Emission) async throws -> [String: [Float]] {
            var input: Bands.Plane!, planes: [String: Bands.Plane] = [:]
            var residents: [Weights.Entry] = []
            let plan = Bands.surveyed(positions: 128, emission: emission) { p in
                residents = []
                let kernel = p.kernel([c, c, 3, 3]), vector = Aicode.Flow.Argument.weight(shape: [c], element: .f32)
                let declared: [String: Aicode.Flow.Argument] = ["kernel": kernel.argument, "bias": vector, "gain": vector, "shift": vector]
                func weights(_ k: Int?, _ g: Int?) -> [String: String] {
                    var w: [String: String] = [:]
                    if let k {
                        w["kernel"] = "k\(k)"; w["bias"] = "b\(k)"
                        if !residents.contains(where: { $0.name == "k\(k)" }) { residents += [("k\(k)", "k\(k)", kernel.recipe), ("b\(k)", "b\(k)", .float)] }
                        if emission.isGuarded {
                            w[Aicode.Flow.target(["kernel"])] = "k\(k).target"
                            if !residents.contains(where: { $0.name == "k\(k).target" }) { residents.append(("k\(k).target", "", .target(["k\(k)"]))) }
                        }
                    }
                    if let g {
                        w["gain"] = "g\(g)"; w["shift"] = "s\(g)"
                        if !residents.contains(where: { $0.name == "g\(g)" }) { residents += [("g\(g)", "g\(g)", .float), ("s\(g)", "s\(g)", .float)] }
                    }
                    return w
                }
                input = p.plane(c, rows: rows, width: width, element: .float32, factors: false)
                let h = p.plane(c, rows: rows, width: width, carry: [3, groups])
                p.layer(.flow("copy", weights: declared) { f in f.write("y", f.window("x")) },
                        reads: [Bands.Read("x", input)], writes: [Bands.Write("y", h)])
                let a = p.plane(c, rows: rows, width: width)
                p.layer(.flow("norm", weights: declared) { f in
                    let n = f.silu(f.groupNorm(f.window("x"), statistics: "x", groups: groups, eps: eps, gain: "gain", bias: "shift"))
                    f.write("y", f.convolution(f.mul(n, f.mask("x")), "kernel", bias: "bias", padding: [0, 1]))
                }, reads: [Bands.Read("x", h, before: true, after: true, carry: "x_stats")], writes: [Bands.Write("y", a)], weights: weights(0, 0))
                let b = p.plane(c, rows: 2 * rows, width: 2 * width)
                p.layer(.flow("up", weights: declared) { f in
                    let y = f.convolution(f.nearest(f.mul(f.window("x"), f.mask("x")), 2), "kernel", bias: "bias", padding: [0, 1])
                    f.write("y", f.slice(y, axis: 2, start: 1, size: f.rows))
                }, reads: [Bands.Read("x", a, over: 2, before: true, after: true)], writes: [Bands.Write("y", b)], weights: weights(1, nil))
                let d = p.plane(c, rows: rows, width: width)
                p.layer(.flow("down", weights: declared) { f in
                    let x = f.padded(f.mul(f.window("x"), f.mask("x")), rows: [0, 0], columns: [0, 1])
                    f.write("y", f.convolution(x, "kernel", bias: "bias", padding: [0, 0], stride: 2))
                }, reads: [Bands.Read("x", b, per: 2, after: true)], writes: [Bands.Write("y", d)], weights: weights(2, nil))
                let out = p.plane(c, rows: rows, width: width, element: .float32, factors: false, apart: true)
                p.layer(.flow("whole", weights: declared) { f in
                    f.write("y", f.groupNorm(f.window("x"), groups: groups, eps: eps, gain: "gain", bias: "shift"))
                }, reads: [Bands.Read("x", d)], writes: [Bands.Write("y", out)], weights: weights(nil, 1), whole: true)
                // None let go: each keeps its slab, read once the run is done.
                planes = ["h": h, "a": a, "b": b, "c": d, "d": out]
            }
            let candidates = try BandStage.candidates("bands-plane-ops", prefix: "bands-plane-ops", candidates: [128], files: [file], residents: residents,
                                                      budget: 1 << 40) { _ in plan }
            let stage = try await BandStage.open(candidates)
            stage.write(input, x)
            try await stage.run()
            let kept = planes.mapValues { stage.values($0) }
            _ = await stage.stage.close()
            return kept
        }

        // The CPU's, in f64, on `[C, r, w]` planes.
        func groupNorm(_ v: [Double], _ r: Int, _ w: Int, _ g: [Float], _ s: [Float]) -> [Double] {
            var y = v
            let per = c / groups * r * w
            for k in 0..<groups {
                let part = v[(k * per)..<((k + 1) * per)], mean = part.reduce(0, +) / Double(per)
                let variance = part.map { ($0 - mean) * ($0 - mean) }.reduce(0, +) / Double(per), rstd = 1 / (variance + eps).squareRoot()
                for i in 0..<per {
                    let ch = (k * per + i) / (r * w)
                    y[k * per + i] = (v[k * per + i] - mean) * rstd * Double(g[ch]) + Double(s[ch])
                }
            }
            return y
        }
        func conv(_ v: [Double], _ r: Int, _ w: Int, _ k: [Float], _ b: [Float], stride: Int, pad: Int) -> [Double] {
            let (ro, wo) = ((r + 2 * pad - 3) / stride + 1, (w + 2 * pad - 3) / stride + 1)
            var y = [Double](repeating: 0, count: c * ro * wo)
            for o in 0..<c {
                for i in 0..<ro {
                    for j in 0..<wo {
                        var sum = Double(b[o])
                        for ch in 0..<c {
                            for dy in 0..<3 {
                                let rr = i * stride + dy - pad
                                guard rr >= 0 && rr < r else { continue }
                                for dx in 0..<3 {
                                    let cc = j * stride + dx - pad
                                    guard cc >= 0 && cc < w else { continue }
                                    sum += Double(k[((o * c + ch) * 3 + dy) * 3 + dx]) * v[(ch * r + rr) * w + cc]
                                }
                            }
                        }
                        y[(o * ro + i) * wo + j] = sum
                    }
                }
            }
            return y
        }
        func nearest(_ v: [Double], _ r: Int, _ w: Int) -> [Double] {
            var y = [Double](repeating: 0, count: c * 4 * r * w)
            for ch in 0..<c { for i in 0..<(2 * r) { for j in 0..<(2 * w) { y[(ch * 2 * r + i) * 2 * w + j] = v[(ch * r + i / 2) * w + j / 2] } } }
            return y
        }
        func silu(_ v: Double) -> Double { v / (1 + Foundation.exp(-v)) }
        func bf16(_ v: Float) -> Float { BFloat16Bits.widened(BFloat16Bits.rounded(v)) }

        for (emission, bar) in [(Aicode.Flow.Emission.plain(.f32), 1e-5), (.guarded(neural: false), 3e-3), (.plain(.bf16), 2e-2)] {
            let got = try await run(emission)
            // Kernels as the emission reads them: f16 under the guard, bf16 plain in bf16.
            let round: (Float) -> Float = switch emission { case .guarded: { Float(Float16($0)) }; case .plain(.bf16): bf16; default: { $0 } }
            let k = kernels.map { $0.map(round) }
            func d(_ v: [Float]) -> [Double] { v.map(Double.init) }
            let want: [String: [Double]] = [
                "h": d(x.map(round)),
                "a": conv(groupNorm(d(got["h"]!), rows, width, gains[0], shifts[0]).map(silu), rows, width, k[0], biases[0], stride: 1, pad: 1),
                "b": conv(nearest(d(got["a"]!), rows, width), 2 * rows, 2 * width, k[1], biases[1], stride: 1, pad: 1),
                // The padding of a row and a column after the plane, zeros: a 3×3 at stride 2 without padding on the rest.
                "c": {
                    var padded = [Double](repeating: 0, count: c * (2 * rows + 1) * (2 * width + 1))
                    let b = d(got["b"]!)
                    for ch in 0..<c { for i in 0..<(2 * rows) { for j in 0..<(2 * width) { padded[(ch * (2 * rows + 1) + i) * (2 * width + 1) + j] = b[(ch * 2 * rows + i) * 2 * width + j] } } }
                    return conv(padded, 2 * rows + 1, 2 * width + 1, k[2], biases[2], stride: 2, pad: 0)
                }(),
                "d": groupNorm(d(got["c"]!), rows, width, gains[1], shifts[1])]
            for name in names + ["d"] {
                let g = got[name]!, w = want[name]!
                #expect(g.count == w.count, "\(emission) \(name): \(g.count) values, \(w.count) wanted")
                let top = w.map(abs).max()!, err = zip(g, w).map { abs(Double($0) - $1) }.max()!
                print("plane ops \(emission) \(name): largest \(top), error \(err), relative \(err / top)")
                #expect(err / top < bar, "\(emission) \(name): relative error \(err / top)")
            }
        }
    }
}
