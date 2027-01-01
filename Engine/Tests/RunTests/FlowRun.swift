import CoreAI
import Foundation
import Metal
import SiliCore
import Testing

/// **A step written once, run in both emissions** (`Aicode.Flow`), against the CPU in f64: rows of 256 channels, one of
/// them massive (3 000 times the others: what a plain f16 product loses past its range, and the small channels beside
/// it under f16's normals). The plain emission in bf16 on bf16 weights; the guarded one in f16 under the guard on the
/// same weights rounded to f16, the stream (x̂, X) as `RowExponent` writes it. The bars, set before they ran: bf16's
/// rounding through a few ops, 2 · 10⁻²; the guard's f16, 4 · 10⁻³.
extension Runs {
    /// What a step's test reads: its rows, channels, and each argument's true values by name.
    struct FlowCase {
        let rows: Int, n: Int
        var values: [String: [Float]] = [:]
    }

    /// The CPU's rows with a massive channel: uniform in ±1, channel 7 at ±3 000.
    static func massive(rows: Int, n: Int, seed: UInt64) -> [Float] {
        var rng = Seeded(state: seed)
        var x = rng.uniform(rows * n)
        for r in 0..<rows { x[r * n + 7] = (r % 2 == 0 ? 3000 : -3000) * Float(1 + rng.next()) }
        return x
    }

    /// **`body` in `emission`**, its arguments written from `inputs` (true values; under the guard a per-row tensor with
    /// a factor written as (x̂, X), a target as the CPU computes it), run on the GPU: each output read back as true values.
    func flowRun(_ bench: Bench, _ emission: Aicode.Flow.Emission, rows: Int, context: [String: Aicode.Flow.Argument], inputs: [String: [Float]],
             name: String, _ body: (Aicode.Flow) -> Void) async throws -> [String: [Float]] {
        let m = Aicode.Flow.module(rows: rows, emission: emission, context: .table(context), body)
        var bytes = 0
        let shapes = zip(m.argumentNames, m.body.arguments).map { ($0, Aicode.shape($1)) }
        let results = m.outputs.map { ($0.name, Aicode.shape(m.body.types[$0.value])) }
        for (_, s) in shapes + results { bytes += Arena.aligned(s.element.bytes(s.shape.reduce(1, *))) }
        let arena = try Arena(bench.device, bytes: bytes)
        func store(_ values: [Float], _ e: Aicode.Element, at key: Int) {
            let p = arena.pointer(key)
            for i in values.indices {
                switch e {
                case .f32: p.assumingMemoryBound(to: Float.self)[i] = values[i]
                case .f16: p.assumingMemoryBound(to: Float16.self)[i] = Float16(values[i])
                case .si8: p.assumingMemoryBound(to: Int8.self)[i] = Int8(values[i])
                default: p.assumingMemoryBound(to: UInt16.self)[i] = BFloat16Bits.rounded(values[i])
                }
            }
        }
        func load(_ key: Int, _ e: Aicode.Element, _ count: Int) -> [Float] {
            let p = arena.pointer(key)
            return (0..<count).map { i in
                switch e {
                case .f32: p.assumingMemoryBound(to: Float.self)[i]
                case .f16: Float(p.assumingMemoryBound(to: Float16.self)[i])
                default: Float(bitPattern: UInt32(p.assumingMemoryBound(to: UInt16.self)[i]) << 16)
                }
            }
        }
        // The guarded stream's rows: x̂ and X by the rule of `ranged16`, written for a function that reads them.
        var given = inputs
        for (arg, a) in context {
            guard case .rows(let width, _, _, _, let factor?) = a, emission.isGuarded, let x = inputs[arg] else { continue }
            var unit = [Float](), factors = [Float]()
            for r in 0..<x.count / width {
                let (u, f) = RowExponent.split(x[(r * width)..<((r + 1) * width)], .ranged16)
                unit += u; factors += [Float](repeating: f, count: 32)
            }
            (given[arg], given[factor]) = (unit, factors)
        }
        var views: [String: View] = [:]
        for (arg, s) in shapes {
            let key = arena.take(s.element.bytes(s.shape.reduce(1, *)))
            if let products = Aicode.Flow.targeted(arg) {
                // The products' target as the stage computes it: from their f16 weights `[in, out]`, or from the scales
                // of their codes `[p, out, in / p]`.
                var e0 = Double.infinity
                for p in products {
                    guard case .weight(let shape, let element)? = context[p] else { preconditionFailure("\(name): no weight \(p)") }
                    if element == .si8 {
                        let s = inputs[p + "_scale"]!.map { Float16($0) }, given = inputs[p]!.map { Int8($0) }
                        // The ANE's copy is `[in, out]`: the target is read from the pieces, as the stage places them.
                        let (n, piece) = (shape[1], shape[2])
                        let q = !emission.neural ? given : given.indices.map { at in
                            let (row, i) = at.quotientAndRemainder(dividingBy: piece), (part, o) = row.quotientAndRemainder(dividingBy: n)
                            return given[(part * piece + i) * n + o]
                        }
                        let (sp, qp) = (UnsafeMutableBufferPointer<Float16>.allocate(capacity: s.count), UnsafeMutableBufferPointer<Int8>.allocate(capacity: q.count))
                        defer { sp.deallocate(); qp.deallocate() }
                        (_, _) = (sp.initialize(from: s), qp.initialize(from: q))
                        e0 = min(e0, await Weights.target16(codes: qp.baseAddress!, shape, scales: sp.baseAddress!))
                        continue
                    }
                    let w = UnsafeMutableBufferPointer<Float16>.allocate(capacity: inputs[p]!.count)
                    defer { w.deallocate() }
                    _ = w.initialize(from: inputs[p]!.map { Float16($0) })
                    e0 = min(e0, await Weights.target16(weights: w.baseAddress!, inputs: shape[0], outputs: shape[1]))
                }
                store([Float(e0)], .f16, at: key)
            } else {
                guard let v = given[arg] else { preconditionFailure("\(name): no input \(arg)") }
                store(v, s.element, at: key)
            }
            views[arg] = View(buffer: arena.buffer(key), type: Self.scalar(s.element), shape: s.shape)
        }
        var outputs: [(String, View)] = [], keys: [String: (Int, Aicode.Element, Int)] = [:]
        for (out, s) in results {
            let key = arena.take(s.element.bytes(s.shape.reduce(1, *)))
            outputs.append((out, View(buffer: arena.buffer(key), type: Self.scalar(s.element), shape: s.shape)))
            keys[out] = (key, s.element, s.shape.reduce(1, *))
        }
        let f = try await Functions.load(try Functions.asset(m, name), unit: emission.neural ? .neuralEngine : .gpu)
        try await Run.call(f, bench.stream, inputs: views, outputs: outputs)
        var read = keys.mapValues { load($0.0, $0.1, $0.2) }
        // True values: a per-row tensor's unit times its factor.
        for (out, a) in context {
            guard case .rows(let width, _, _, _, let factor?) = a, let u = read[out], let f = read[factor] else { continue }
            read[out] = u.indices.map { u[$0] * f[$0 / width * 32] }
        }
        return read
    }

    static func scalar(_ e: Aicode.Element) -> NDArray.ScalarType {
        switch e { case .f32: .float32; case .f16: .float16; case .si8: .int8; default: .bfloat16 }
    }

    /// The context of a block's step over `n` channels: the stream `x` and its next `y` (their factors guarded), weights
    /// `[n, n]` and gains, tensors `[1, 1, n]`.
    static func context(_ e: Aicode.Flow.Emission, rows: Int, n: Int, weights: [String], gains: [String] = [], tensors: [String]) -> [String: Aicode.Flow.Argument] {
        let el: Aicode.Element = e.isGuarded ? .f16 : .bf16, guarded = e.isGuarded
        var c: [String: Aicode.Flow.Argument] = [
            "x": .rows(width: n, element: el, count: rows, whole: false, factor: guarded ? "x_factor" : nil),
            "y": .rows(width: n, element: el, count: rows, whole: false, factor: guarded ? "y_factor" : nil),
        ]
        if guarded {
            c["x_factor"] = .rows(width: 32, element: .f16, count: rows, whole: false, factor: nil)
            c["y_factor"] = .rows(width: 32, element: .f16, count: rows, whole: false, factor: nil)
        }
        for w in weights { c[w] = .weight(shape: [n, n], element: el) }
        for g in gains { c[g] = .weight(shape: [n], element: el) }
        for t in tensors { c[t] = .tensor(bytes: n * 2) }
        return c
    }

    // MARK: - The CPU's

    static func layerNorm(_ x: [Float], n: Int, eps: Double) -> [Float] {
        stride(from: 0, to: x.count, by: n).flatMap { s -> [Float] in
            let row = x[s..<(s + n)].map(Double.init), mean = row.reduce(0, +) / Double(n)
            let variance = row.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(n)
            return row.map { Float(($0 - mean) / (variance + eps).squareRoot()) }
        }
    }

    static func rmsNorm(_ x: [Float], n: Int, eps: Double) -> [Float] {
        stride(from: 0, to: x.count, by: n).flatMap { s -> [Float] in
            let row = x[s..<(s + n)].map(Double.init), ms = row.reduce(0) { $0 + $1 * $1 } / Double(n)
            return row.map { Float($0 / (ms + eps).squareRoot()) }
        }
    }

    static func gelu(_ x: Double) -> Double { 0.5 * x * (1 + erf(x / 2.0.squareRoot())) }

    /// ConvRot's rotation of rows of `n` by groups of 256 (`Aicode.Block.rotation`): x_r[j] = Σ_i x[i] K[j][i], K the
    /// fourth Kronecker power of the regular 4 × 4 matrix of ±1, over 16 (symmetric: each factor is).
    static func rotated(_ x: [Float], n: Int) -> [Float] {
        let regular: [[Double]] = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], g = 256
        func k(_ j: Int, _ i: Int) -> Double {
            var (a, b, p) = (j, i, 1.0 / 16)
            for _ in 0..<4 { p *= regular[a % 4][b % 4]; a /= 4; b /= 4 }
            return p
        }
        var y = x
        for s in stride(from: 0, to: x.count, by: g) {
            for j in 0..<g { y[s + j] = Float((0..<g).reduce(0.0) { $0 + Double(x[s + $1]) * k(j, $1) }) }
        }
        return y
    }

    // MARK: - The tests

    /// **LN · (1 + s) + t, a product, the stream's update through an unbounded gate** (Anima's out): the plain emission
    /// within bf16's, the guarded within f16's, on rows with a massive channel.
    @Test(.enabled(if: metalEnabled))
    func aModulatedProductUpdatesTheStreamInBothEmissions() async throws {
        let bench = try await Bench()
        let (rows, n) = (64, 256)
        var rng = Seeded(state: 3)
        let x = Self.massive(rows: rows, n: n, seed: 5), w = rng.uniform(n * n, -0.05...0.05)
        let (scale, shift, gate) = (rng.uniform(n, 0.5...1.5), rng.uniform(n, -0.2...0.2), rng.uniform(n, -40...40))
        let ln = Self.layerNorm(x, n: n, eps: 1e-6)
        let m = ln.indices.map { ln[$0] * scale[$0 % n] + shift[$0 % n] }
        let p = product(m, rows: rows, k: n, n: n) { Double(w[$0 * n + $1]) }
        let want = x.indices.map { x[$0] + gate[$0 % n] * p[$0] }
        for (e, bar) in [(Aicode.Flow.Emission.plain(.bf16), 2e-2), (.guarded(neural: false), 4e-3)] {
            let got = try await flowRun(bench, e, rows: rows, context: Self.context(e, rows: rows, n: n, weights: ["w"], tensors: ["scale", "shift", "gate"]),
                                    inputs: ["x": x, "w": w, "scale": scale, "shift": shift, "gate": gate], name: "run-flow-update-\(e.isGuarded)") { f in
                let x = f.rows("x")
                let p = f.product(f.modulate(f.layerNorm(x, eps: 1e-6), scale: f.tensor("scale", [1, 1, n]), shift: f.tensor("shift", [1, 1, n])), "w")
                f.write("y", f.update(x, plus: p, gate: f.tensor("gate", [1, 1, n])))
            }
            let err = relative(got["y"]!, want)
            #expect(err < bar, "\(e): relative error \(err)")
        }
    }

    /// **Some rows of a stream past f16's range, normalized**: a head that reads a part of a group (`Flow.slice` along the
    /// rows): each row's factor cut with it, no true value written in f16 (a massive channel at 300 000: an inf there).
    @Test(.enabled(if: metalEnabled))
    func rowsCutFromTheStreamKeepTheirFactors() async throws {
        let bench = try await Bench()
        let (rows, n, start) = (64, 256, 20)
        let x = Self.massive(rows: rows, n: n, seed: 21).map { $0 * 100 }
        let want = Self.rmsNorm(Array(x[(start * n)...]), n: n, eps: 1e-5)
        for (e, bar) in [(Aicode.Flow.Emission.plain(.bf16), 2e-2), (.guarded(neural: false), 4e-3)] {
            let got = try await flowRun(bench, e, rows: rows, context: Self.context(e, rows: rows, n: n, weights: [], tensors: []), inputs: ["x": x], name: "run-flow-cut-\(e.isGuarded)") { f in
                f.write("y", f.rmsNorm(f.slice(f.rows("x"), axis: 1, start: start, size: rows - start), eps: 1e-5))
            }
            let err = relative(got["y"]!, want)
            #expect(err < bar, "\(e): relative error \(err)")
        }
    }

    /// **RMS · γ, a product, GELU, a product, the update through a bounded gate** (tanh): a feed-forward without a
    /// sandwich norm, its update kept under the products' factors.
    @Test(.enabled(if: metalEnabled))
    func aFeedForwardUpdatesTheStreamInBothEmissions() async throws {
        let bench = try await Bench()
        let (rows, n) = (64, 256)
        var rng = Seeded(state: 7)
        let x = Self.massive(rows: rows, n: n, seed: 9), w1 = rng.uniform(n * n, -0.1...0.1), w2 = rng.uniform(n * n, -0.1...0.1)
        let (gain, m) = (rng.uniform(n, 0.5...2), rng.uniform(n, -3...3))
        let r = Self.rmsNorm(x, n: n, eps: 1e-5).enumerated().map { $1 * gain[$0 % n] }
        let h = product(r, rows: rows, k: n, n: n) { Double(w1[$0 * n + $1]) }.map { Float(Self.gelu(Double($0))) }
        let p = product(h, rows: rows, k: n, n: n) { Double(w2[$0 * n + $1]) }
        let want = x.indices.map { x[$0] + Float(Foundation.tanh(Double(m[$0 % n]))) * p[$0] }
        for (e, bar) in [(Aicode.Flow.Emission.plain(.bf16), 2e-2), (.guarded(neural: false), 4e-3)] {
            let got = try await flowRun(bench, e, rows: rows, context: Self.context(e, rows: rows, n: n, weights: ["w1", "w2"], gains: ["gain"], tensors: ["m"]),
                                    inputs: ["x": x, "w1": w1, "w2": w2, "gain": gain, "m": m], name: "run-flow-ffn-\(e.isGuarded)") { f in
                let x = f.rows("x")
                let p = f.product(f.gelu(f.product(f.rmsNorm(x, eps: 1e-5, gain: .weight("gain")), "w1")), "w2")
                f.write("y", f.update(x, plus: p, gate: f.tanh(f.tensor("m", [1, 1, n]))))
            }
            let err = relative(got["y"]!, want)
            #expect(err < bar, "\(e): relative error \(err)")
        }
    }

    /// **SwiGLU between two products and one after**, the update ungated: the gate's and the up's units each under 2⁵,
    /// their product's factors carried into the last product's input.
    @Test(.enabled(if: metalEnabled))
    func aGatedFeedForwardUpdatesTheStreamInBothEmissions() async throws {
        let bench = try await Bench()
        let (rows, n) = (64, 256)
        var rng = Seeded(state: 13)
        let x = Self.massive(rows: rows, n: n, seed: 17)
        let (wg, wu, wd) = (rng.uniform(n * n, -0.1...0.1), rng.uniform(n * n, -0.1...0.1), rng.uniform(n * n, -0.1...0.1))
        let r = Self.rmsNorm(x, n: n, eps: 1e-5)
        let g = product(r, rows: rows, k: n, n: n) { Double(wg[$0 * n + $1]) }, u = product(r, rows: rows, k: n, n: n) { Double(wu[$0 * n + $1]) }
        let s = g.indices.map { Float(Double(g[$0]) / (1 + Foundation.exp(-Double(g[$0]))) * Double(u[$0])) }
        let p = product(s, rows: rows, k: n, n: n) { Double(wd[$0 * n + $1]) }
        let want = x.indices.map { x[$0] + p[$0] }
        for (e, bar) in [(Aicode.Flow.Emission.plain(.bf16), 2e-2), (.guarded(neural: false), 4e-3)] {
            let got = try await flowRun(bench, e, rows: rows, context: Self.context(e, rows: rows, n: n, weights: ["wg", "wu", "wd"], tensors: []),
                                    inputs: ["x": x, "wg": wg, "wu": wu, "wd": wd], name: "run-flow-swiglu-\(e.isGuarded)") { f in
                let x = f.rows("x")
                let gu = f.products(f.rmsNorm(x, eps: 1e-5), ["wg", "wu"])
                f.write("y", f.update(x, plus: f.product(f.swiGLU(gate: gu[0], up: gu[1]), "wd")))
            }
            let err = relative(got["y"]!, want)
            #expect(err < bar, "\(e): relative error \(err)")
        }
    }

    /// **A head's RMS norm · γ, then the rotary embedding by halves**, of a product's result under its factor: in f32,
    /// one rounding at the end.
    @Test(.enabled(if: metalEnabled))
    func aHeadNormAndItsRotationInBothEmissions() async throws {
        let bench = try await Bench()
        let (rows, n, heads) = (64, 256, 2), hd = n / heads
        var rng = Seeded(state: 19)
        let x = Self.massive(rows: rows, n: n, seed: 23), w = rng.uniform(n * n, -0.1...0.1), gain = rng.uniform(hd, 0.5...2)
        let angles = (0..<rows * hd / 2).map { Double($0 % (hd / 2) + 1) * Double($0 / (hd / 2)) * 0.01 }
        let (cos, sin) = (angles.map { Float(Foundation.cos($0)) }, angles.map { Float(Foundation.sin($0)) })
        let q = product(Self.layerNorm(x, n: n, eps: 1e-6), rows: rows, k: n, n: n) { Double(w[$0 * n + $1]) }
        let normed = Self.rmsNorm(q, n: hd, eps: 1e-5).enumerated().map { $1 * gain[$0 % hd] }
        var want = normed
        for r in 0..<rows {
            for h in 0..<heads {
                for i in 0..<hd / 2 {
                    let (a, b) = (normed[(r * heads + h) * hd + i], normed[(r * heads + h) * hd + hd / 2 + i])
                    let (c, s) = (cos[r * hd / 2 + i], sin[r * hd / 2 + i])
                    (want[(r * heads + h) * hd + i], want[(r * heads + h) * hd + hd / 2 + i]) = (a * c - b * s, b * c + a * s)
                }
            }
        }
        for (e, bar) in [(Aicode.Flow.Emission.plain(.bf16), 2e-2), (.guarded(neural: false), 4e-3)] {
            var c = Self.context(e, rows: rows, n: n, weights: ["w"], tensors: [])
            c["gain"] = .weight(shape: [hd], element: e.isGuarded ? .f16 : .bf16)
            c["cos"] = .rows(width: hd / 2, element: .f32, count: rows, whole: false, factor: nil)
            c["sin"] = .rows(width: hd / 2, element: .f32, count: rows, whole: false, factor: nil)
            c["q"] = .rows(width: n, element: e.isGuarded ? .f16 : .bf16, count: rows, whole: false, factor: nil)
            let got = try await flowRun(bench, e, rows: rows, context: c, inputs: ["x": x, "w": w, "gain": gain, "cos": cos, "sin": sin],
                                    name: "run-flow-heads-\(e.isGuarded)") { f in
                let q = f.product(f.layerNorm(f.rows("x"), eps: 1e-6), "w")
                let (cs, sn) = (f.rows("cos", shape: [rows, 1, hd / 2]), f.rows("sin", shape: [rows, 1, hd / 2]))
                f.write("q", f.reshape(f.rope(f.headNorm(q, heads: heads, eps: 1e-5, gain: .weight("gain")), cos: cs, sin: sn, .halves), [1, rows, n]))
            }
            let err = relative(got["q"]!, want)
            #expect(err < bar, "\(e): relative error \(err)")
        }
    }

    /// **A product on codes in the three emissions**: plain (bf16 rows, int8 × int8, no guard);
    /// guarded on the GPU (int8 × int8 under the products' target); guarded on the ANE (q64 on its copy of the codes
    /// `[1, in, out]`). LN of rows with a massive channel, rotated (ConvRot), times codes · scales. The bar, set before it
    /// ran: 10⁻² of the product of the rotated rows by the codes' true weights, every emission — the rows' quantization to
    /// int8 (≈ 4 · 10⁻³ for uniform rows, `ProductRun`) and their roundings. A function the ANE's compiler refuses runs on
    /// the GPU without a word: the ANE's emission is judged on its graph, wherever it ran.
    @Test(.enabled(if: metalEnabled))
    func aProductOnCodesInEveryEmission() async throws {
        let bench = try await Bench()
        let (rows, k, n) = (64, 256, 128)
        var rng = Seeded(state: 29)
        let x = Self.massive(rows: rows, n: k, seed: 31)
        let codes = (0..<n * k).map { _ in Int8(Int(rng.next() * 255) - 127) }
        let scales = rng.uniform(n, 0.001...0.01).map { Float(Float16($0)) }
        let (count, piece) = try Weights.pieces(k)
        var pieced = [Float](repeating: 0, count: n * k), copy = pieced
        for p in 0..<count { for o in 0..<n { for i in 0..<piece { pieced[(p * n + o) * piece + i] = Float(codes[o * k + p * piece + i]) } } }
        for i in 0..<k { for o in 0..<n { copy[i * n + o] = Float(codes[o * k + i]) } }
        let want = product(Self.rotated(Self.layerNorm(x, n: k, eps: 1e-6), n: k), rows: rows, k: k, n: n) { i, o in Double(codes[o * k + i]) * Double(scales[o]) }
        for e in [Aicode.Flow.Emission.plain(.bf16), .guarded(neural: false), .guarded(neural: true)] {
            let el: Aicode.Element = e.isGuarded ? .f16 : .bf16
            var c: [String: Aicode.Flow.Argument] = [
                "x": .rows(width: k, element: el, count: rows, whole: false, factor: e.isGuarded ? "x_factor" : nil),
                "y": .rows(width: n, element: el, count: rows, whole: false, factor: e.isGuarded ? "y_factor" : nil),
                "w": .weight(shape: [count, n, piece], element: .si8),
            ]
            if e.isGuarded {
                c["x_factor"] = .rows(width: 32, element: .f16, count: rows, whole: false, factor: nil)
                c["y_factor"] = .rows(width: 32, element: .f16, count: rows, whole: false, factor: nil)
            }
            let got = try await flowRun(bench, e, rows: rows, context: c, inputs: ["x": x, "w": e.neural ? copy : pieced, "w_scale": scales],
                                        name: "run-flow-codes-\(e.isGuarded)-\(e.neural)") { f in
                f.write("y", f.product(f.layerNorm(f.rows("x"), eps: 1e-6), "w"))
            }
            let err = relative(got["y"]!, want)
            print(String(format: "codes %@: relative error %.2e", "\(e)", err))
            #expect(err < 1e-2, "\(e): relative error \(err)")
        }
    }
}
