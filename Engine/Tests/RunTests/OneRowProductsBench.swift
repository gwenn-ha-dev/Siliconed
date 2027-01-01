import CoreAI
import Foundation
import Metal
import Testing
@testable import SiliCore

extension Runs {
    /// **The products of one token through a transformer on int8 codes**: 36 layers of 4096 (q, k, v, o, the feed-forward's three to
    /// 12 288), one row, on six layers' codes in turn (1.1 GB, past any cache), x in bf16. The engine's two
    /// ways (`OneRowProduct`), x rotated, and how far each is from f64's; then the one this Mac keeps.
    ///
    ///     SILICORE_METAL=1 SILICORE_BENCH=1 swift test -c release --filter benchOneRowProducts
    @Test(.enabled(if: benchEnabled))
    func benchOneRowProducts() async throws {
        let bench = try await Bench(), (layers, own) = (36, 6), (d, f) = (4096, 12288)
        let products: [(name: String, k: Int, n: Int)] = [("q", d, d), ("k", d, 1024), ("v", d, 1024), ("o", d, d), ("gate", d, f), ("up", d, f), ("down", f, d)]
        enum Form: String, CaseIterable { case today, summed }
        func shape(_ p: (name: String, k: Int, n: Int)) -> [Int] {
            Weights.codesShape(inn: p.k, out: p.n)
        }
        func module(_ form: Form) -> Aicode.Module {
            var m = Aicode.Module(arguments: [("x", Aicode.tensor([1, d], .bf16))]
                + products.map { ($0.name, Aicode.tensor(shape($0), .si8)) } + products.map { ("s_" + $0.name, Aicode.tensor([$0.n], .f16)) })
            let b = m.body
            var constants = Aicode.ScalingConstants(), made: [String: Int] = [:]
            for p in products {
                let x = p.name == "down" ? made["gate"]! : m.argument("x"), w = m.argument(p.name), s = m.argument("s_" + p.name)
                switch form {
                case .today: made[p.name] = b.reshape(b.w8a8(b.rotation(b.reshape(x, [1, 1, p.k])), codes: w, scale: s, constants: &constants), [1, p.n])
                case .summed: made[p.name] = b.reshape(b.summed(b.rotation(b.reshape(x, [1, 1, p.k])), codes: w, scale: s), [1, p.n])
                }
            }
            m.outputs = products.filter { $0.name != "gate" }.map { ("y_" + $0.name, made[$0.name]!) }
            return m
        }
        let bytes = products.reduce(0) { $0 + Arena.aligned($1.k * $1.n) }
        let small = 2 * products.reduce(0) { $0 + Arena.aligned($1.n * 2) } + Arena.aligned(d * 2)
        let arena = try Arena(bench.device, bytes: own * bytes + small)
        var state: UInt64 = 7
        func fill(_ p: UnsafeMutableRawPointer, _ n: Int) {
            let q = p.assumingMemoryBound(to: UInt64.self)
            for i in 0..<n / 8 { state = state &* 6364136223846793005 &+ 1442695040888963407; q[i] = state ^ (state >> 29) }
        }
        let codes = (0..<own).map { _ in products.map { p in let k = arena.take(p.k * p.n); fill(arena.pointer(k), p.k * p.n); return k } }
        var rng = Seeded(state: 3)
        let x = arena.take(d * 2), xp = arena.pointer(x).assumingMemoryBound(to: UInt16.self)
        for (i, v) in rng.uniform(d).enumerated() { xp[i] = BFloat16Bits.rounded(v) }
        let scales = products.map { p in let k = arena.take(p.n * 2); arena.write([Float](repeating: 1e-4, count: p.n), at: k); return k }
        let outs = products.map { arena.take($0.n * 2) }
        func view(_ key: Int, _ t: NDArray.ScalarType, _ s: [Int]) -> View { View(buffer: arena.buffer(key), type: t, shape: s) }
        for form in Form.allCases {
            let g = try await Functions.load(try Functions.asset(module(form), "one-row-\(form)"))
            var times: [Double] = []
            for turn in 0..<8 {
                let from = DispatchTime.now().uptimeNanoseconds
                for l in 0..<layers {
                    var ins = ["x": view(x, .bfloat16, [1, d])]
                    for (i, p) in products.enumerated() {
                        ins[p.name] = view(codes[l % own][i], .int8, shape(p))
                        ins["s_" + p.name] = view(scales[i], .float16, [p.n])
                    }
                    _ = try await Run.encode(g, bench.stream, inputs: ins, outputs: products.enumerated().filter { $0.element.name != "gate" }.map { ("y_" + $0.element.name, view(outs[$0.offset], .bfloat16, [1, $0.element.n])) })
                }
                await Run.finish(bench.stream)
                if turn > 1 { times.append(Double(DispatchTime.now().uptimeNanoseconds - from) / 1e6) }
            }
            let t = times.sorted()
            // The last layer's q, k, v, o in f64 on the CPU, the row rotated as the engine turns it.
            let turned = rotated((0..<d).map { BFloat16Bits.widened(xp[$0]) })
            var got: [Float] = [], want: [Float] = []
            for (i, p) in products.enumerated() where p.k == d && p.name != "gate" {
                let (c, piece) = Weights.written(p.k), w = arena.pointer(codes[(layers - 1) % own][i]).assumingMemoryBound(to: Int8.self)
                let y = arena.pointer(outs[i]).assumingMemoryBound(to: UInt16.self), s = Double(Float16(1e-4))
                got += (0..<p.n).map { BFloat16Bits.widened(y[$0]) }
                want += (0..<p.n).map { o in
                    Float(s * (0..<c).reduce(0.0) { sum, a in (0..<piece).reduce(sum) { $0 + turned[a * piece + $1] * Double(w[(a * p.n + o) * piece + $1]) } })
                }
            }
            print(String(format: "BENCH one row, %@: %.1f ms a token (%.1f to %.1f), %.2e from f64's", form.rawValue, t[t.count / 2], t[0], t.last!, relative(got, want)))
        }
        print("BENCH one row, this Mac's: \(try await OneRowProduct.measured().rawValue)")
    }

    /// `x` turned as `Block.rotation` turns it, in f64: by groups of 256, `x · Kᵀ`, K's entries ±1/16.
    private func rotated(_ x: [Float]) -> [Double] {
        let k = Aicode.convrotMatrix().entries, g = Aicode.rotationGroup
        return x.indices.map { c in (0..<g).reduce(0.0) { $0 + Double(x[c / g * g + $1]) * (k[(c % g) * g + $1] > 0 ? 1 : -1) / 16 } }
    }
}
