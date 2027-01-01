import CoreAI
import Foundation
import Metal
import SiliCore
import Testing

// **What the guard costs a product** (`cout-de-la-garde`): x · W alone, written three ways in one function each —
// guarded (the row's peak, its factor, x over it, the factor written beside the result: `ranged16` under the target),
// under a fixed scale (x times a factor read as an argument), bare — at the ANE and at the GPU, on f16 weights and on
// int8 codes (q64 at the ANE, w8a8 at the GPU). Weights drawn, shapes of no model; four products a function, each its
// own x and W, so that a call's own cost weighs a quarter. No rotation: it is the codes' arithmetic, the same in every
// variant. The variants' calls alternate draw after draw (their order rotated); each line gives a variant's median over
// the draws, its extremes, and against bare the median and the extremes of the draw-by-draw ratio.
//
//     SILICORE_METAL=1 SILICORE_BENCH=1 swift test -c release --filter benchTheGuardsCost
//
// `SILICORE_BENCH_DRAWS` (7): the draws; `SILICORE_BENCH_CALLS` (10): a draw's calls, its time their median.
extension Runs {
    enum Guarding: String, CaseIterable { case guarded, fixed, bare }

    static let guardProducts = 4

    static func guardModule(_ v: Guarding, rows: Int, k: Int, n: Int, codes: Bool, neural: Bool) throws -> Aicode.Module {
        let (pieces, piece) = try Weights.pieces(k)
        // The codes as each unit reads them: the ANE's copy `[1, k, n]`, the GPU's pieces `[p, n, k / p]`.
        let weight = !codes ? Aicode.tensor([1, k, n], .f16) : Aicode.tensor(neural ? [1, k, n] : [pieces, n, piece], .si8)
        var arguments: [(String, Aicode.Entry)] = []
        for i in 0..<guardProducts {
            arguments += [("x\(i)", Aicode.tensor([1, rows, k], .f16)), ("w\(i)", weight)]
            if codes { arguments.append(("s\(i)", Aicode.tensor([1, 1, n], .f16))) }
        }
        if v == .guarded { arguments.append(("target", Aicode.tensor([1, 1, 1], .f16))) }
        if v == .fixed { arguments.append(("scale", Aicode.tensor([1, 1, 1], .f16))) }
        var m = Aicode.Module(arguments: arguments)
        var constants = Aicode.ScalingConstants(), outputs: [(String, Int)] = []
        for i in 0..<guardProducts {
            var x = m.argument("x\(i)"), factor: Int? = nil
            switch v {
            case .guarded: let r = m.body.ranged16(x, target: m.argument("target")); (x, factor) = (r.unit, r.factor)
            case .fixed: x = m.body.binary(.mul, x, m.argument("scale"))
            case .bare: break
            }
            let w = m.argument("w\(i)")
            let y = codes ? m.body.codes(x, w, scale: m.argument("s\(i)"), neural: neural, constants: &constants) : m.body.product16(x, weight: w)
            outputs.append(("y\(i)", y))
            if let factor { outputs.append(("f\(i)", factor)) }
        }
        m.outputs = outputs.map { ($0.0, $0.1) }
        return m
    }

    @Test(.enabled(if: benchEnabled))
    func benchTheGuardsCost() async throws {
        let bench = try await Bench()
        try await Self.warm(bench)
        let environment = ProcessInfo.processInfo.environment
        let draws = environment["SILICORE_BENCH_DRAWS"].flatMap(Int.init) ?? 7
        let calls = environment["SILICORE_BENCH_CALLS"].flatMap(Int.init) ?? 10
        let count = Self.guardProducts, fixed: Float = 0.5
        let started = DispatchTime.now().uptimeNanoseconds
        for (rows, k, n) in [(1024, 1024, 1024), (1024, 2048, 8192), (4096, 3072, 3072)] {
            for codes in [false, true] {
                // One arena a shape and format, both units' functions on it.
                let weightBytes = codes ? k * n : k * n * 2
                let arena = try Arena(bench.device, bytes: count * (Arena.aligned(rows * k * 2) + Arena.aligned(weightBytes) + Arena.aligned(n * 2)
                                                                   + Arena.aligned(rows * n * 2) + Arena.aligned(rows * 2)) + 2 * Arena.aligned(2))
                var rng = Seeded(state: 31)
                var views: [String: View] = [:]
                var target = Double.infinity
                func view(_ key: Int, _ type: NDArray.ScalarType, _ shape: [Int]) -> View { View(buffer: arena.buffer(key), type: type, shape: shape) }
                let (pieces, piece) = try Weights.pieces(k)
                var keys: [String: Int] = [:]
                for i in 0..<count {
                    let (x, w) = (arena.take(rows * k * 2), arena.take(weightBytes))
                    (keys["x\(i)"], keys["w\(i)"]) = (x, w)
                    arena.write(rng.uniform(rows * k), at: x)
                    views["x\(i)"] = view(x, .float16, [1, rows, k])
                    if codes {
                        arena.write(codes: (0..<k * n).map { _ in Int8(Int(rng.next() * 255) - 127) }, at: w)
                        let s = arena.take(n * 2)
                        arena.write(rng.uniform(n, 0.001...0.01), at: s)
                        views["s\(i)"] = view(s, .float16, [1, 1, n])
                        target = min(target, await Weights.target16(codes: UnsafePointer(arena.pointer(w).assumingMemoryBound(to: Int8.self)), [pieces, n, piece],
                                                                    scales: UnsafePointer(arena.pointer(s).assumingMemoryBound(to: Float16.self))))
                    } else {
                        arena.write(rng.uniform(k * n, -0.02...0.02), at: w)
                        views["w\(i)"] = view(w, .float16, [1, k, n])
                        let p = UnsafePointer(arena.pointer(w).assumingMemoryBound(to: Float16.self))
                        target = min(target, await Weights.target16(weights: p, inputs: k, outputs: n))
                    }
                }
                var results: [String: View] = [:], resultKeys: [String: Int] = [:]
                for i in 0..<count {
                    let (y, f) = (arena.take(rows * n * 2), arena.take(rows * 2))
                    (resultKeys["y\(i)"], resultKeys["f\(i)"]) = (y, f)
                    results["y\(i)"] = view(y, .float16, [1, rows, n])
                    results["f\(i)"] = view(f, .float16, [1, rows, 1])
                }
                let (t, s) = (arena.take(2), arena.take(2))
                arena.write([Float(target)], at: t)
                arena.write([fixed], at: s)
                views["target"] = view(t, .float16, [1, 1, 1])
                views["scale"] = view(s, .float16, [1, 1, 1])

                for neural in [false, true] {
                    if codes {
                        for i in 0..<count { views["w\(i)"] = view(keys["w\(i)"]!, .int8, neural ? [1, k, n] : [pieces, n, piece]) }
                    }
                    var functions: [Guarding: (InferenceFunction, [String: View], [(String, View)])] = [:]
                    for v in Guarding.allCases {
                        let m = try Self.guardModule(v, rows: rows, k: k, n: n, codes: codes, neural: neural)
                        let name = "bench-guard-\(v.rawValue)-\(rows)x\(k)x\(n)-\(codes ? "codes" : "f16")-\(neural ? "ane" : "gpu")"
                        let f = try await Functions.load(try Functions.asset(m, name), unit: neural ? .neuralEngine : .gpu)
                        let inputs = Dictionary(uniqueKeysWithValues: m.argumentNames.map { ($0, views[$0]!) })
                        functions[v] = (f, inputs, m.outputs.map { ($0.name, results[$0.name]!) })
                    }
                    func call(_ v: Guarding) async throws {
                        let (f, inputs, outputs) = functions[v]!
                        try await Run.call(f, bench.stream, inputs: inputs, outputs: outputs)
                    }
                    // The three compute one product: their true values (the first), the guard's f16 bar against bare.
                    var values: [Guarding: [Float]] = [:]
                    for v in Guarding.allCases {
                        try await call(v)
                        var y = arena.halves(resultKeys["y0"]!, rows * n)
                        if v == .guarded {
                            let f = arena.halves(resultKeys["f0"]!, rows)
                            for j in y.indices { y[j] *= f[j / n] }
                        }
                        if v == .fixed { for j in y.indices { y[j] /= fixed } }
                        values[v] = y
                    }
                    for v in [Guarding.guarded, .fixed] {
                        let e = relative(values[v]!, values[.bare]!)
                        #expect(e < 4e-3, "\(v) against bare, \(rows) × \(k) × \(n), codes \(codes), neural \(neural): \(e)")
                    }
                    var times: [Guarding: [Double]] = [:]
                    let order = Guarding.allCases
                    for v in order { for _ in 0..<2 { try await call(v) } }
                    for draw in 0..<draws {
                        for i in order.indices {
                            let v = order[(draw + i) % order.count]
                            times[v, default: []].append(try await median(calls) { try await call(v) })
                        }
                    }
                    func middle(_ a: [Double]) -> Double { a.sorted()[a.count / 2] }
                    for v in order {
                        let ms = times[v]!.map { $0 * 1e3 }, over = (0..<draws).map { times[v]![$0] / times[.bare]![$0] - 1 }
                        Self.report(["bench": "guard-cost", "unit": neural ? "ane" : "gpu", "weights": codes ? "codes" : "f16",
                                     "rows": rows, "k": k, "n": n, "variant": v.rawValue, "draws": draws, "calls": calls,
                                     "median_ms": middle(ms), "min_ms": ms.min()!, "max_ms": ms.max()!,
                                     "over_bare": middle(over), "over_bare_min": over.min()!, "over_bare_max": over.max()!])
                    }
                }
            }
        }
        print("BENCH guard-cost done in \(Int(Functions.seconds(since: started))) s")
    }
}
