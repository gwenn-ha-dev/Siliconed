import CoreAI
import Foundation
import Metal
import Testing
@testable import SiliCore

extension Runs {
    /// **One token's attention over held keys and values of fewer heads, three ways** (32 query heads, 8 held, bf16): the token's own
    /// keys joined to the held ones and each head repeated for its four query heads; joined, the four query heads four rows of one
    /// head; the same, the held and the token's own keys read apart, their scores alone joined. 36 calls, each on keys of its own.
    ///
    ///     SILICORE_METAL=1 SILICORE_BENCH=1 swift test -c release --filter benchHeldKeys
    @Test(.enabled(if: benchEnabled))
    func benchHeldKeys() async throws {
        let bench = try await Bench(), layers = 36, (heads, kept, hd) = (32, 8, 128), g = heads / kept
        let scale = 1 / Double(hd).squareRoot(), T = { (s: [Int]) in Aicode.tensor(s, .bf16) }
        enum Form: String, CaseIterable { case repeated, grouped, apart }
        for held in [1024, 2560, 4096] {
            func module(_ form: Form) -> Aicode.Module {
                var m = Aicode.Module(arguments: [("q", T([1, heads, hd])), ("k", T([kept, held, hd])), ("v", T([kept, held, hd])),
                                                  ("k1", T([kept, hd])), ("v1", T([kept, hd])), ("mask", T([1, held + 1]))])
                let b = m.body, a = { m.argument($0) }
                let k = b.reshape(a("k"), [1, kept, held, hd]), v = b.reshape(a("v"), [1, kept, held, hd])
                let k1 = b.reshape(a("k1"), [1, kept, 1, hd]), v1 = b.reshape(a("v1"), [1, kept, 1, hd])
                let out: Int
                switch form {
                case .repeated:
                    func four(_ x: Int) -> Int {
                        b.reshape(b.concat(Array(repeating: b.reshape(x, [1, kept, 1, held + 1, hd]), count: g), axis: 2), [1, heads, held + 1, hd])
                    }
                    out = b.attention([b.reshape(a("q"), [1, heads, 1, hd]), four(b.concat([k, k1], axis: 2)), four(b.concat([v, v1], axis: 2)), a("mask")], scale: scale, symbol: "sdpa_1")
                case .grouped:
                    out = b.attention([b.reshape(a("q"), [1, kept, g, hd]), b.concat([k, k1], axis: 2), b.concat([v, v1], axis: 2), a("mask")], scale: scale, symbol: "sdpa_1")
                case .apart:
                    let q = b.scale("mul", b.reshape(a("q"), [1, kept, g, hd]), scale)
                    let far = b.matmul(q, b.transpose(k, [0, 1, 3, 2]), result: T([1, kept, g, held]))
                    let near = b.matmul(q, b.transpose(k1, [0, 1, 3, 2]), result: T([1, kept, g, 1]))
                    let scores = b.binary(.add, b.concat([far, near], axis: 3), a("mask"))
                    let axis = b.constant(Aicode.dense([Int32(3)]), Aicode.tensor([], .si32))
                    let w = b.attentionSoftmax(scores, axis: axis)
                    out = b.binary(.add, b.matmul(b.slice(w, axis: 3, start: 0, size: held), v, result: T([1, kept, g, hd])),
                                   b.matmul(b.slice(w, axis: 3, start: held, size: 1), v1, result: T([1, kept, g, hd])))
                }
                m.outputs = [("o", b.reshape(out, [1, heads, hd]))]
                return m
            }
            let all = kept * held * hd * 2, row = kept * hd * 2, qs = heads * hd * 2
            let arena = try Arena(bench.device, bytes: 2 * layers * Arena.aligned(all) + 2 * Arena.aligned(row) + Arena.aligned(qs) + Arena.aligned(2 * held + 2) + 3 * Arena.aligned(qs))
            var rng = Seeded(state: 7)
            func filled(_ n: Int, _ e: Double) -> Int {
                let key = arena.take(n * 2), p = arena.pointer(key).assumingMemoryBound(to: UInt16.self), some = rng.uniform(min(n, 65_521), -e...e)
                for i in 0..<n { p[i] = BFloat16Bits.rounded(some[i % some.count]) }
                return key
            }
            let ks = (0..<layers).map { _ in filled(all / 2, 1) }, vs = (0..<layers).map { _ in filled(all / 2, 1) }
            let q = filled(qs / 2, 4), k1 = filled(row / 2, 1), v1 = filled(row / 2, 1), mask = arena.take(2 * held + 2)
            // A fifth of the rows past the count, masked as the published graph does.
            let mp = arena.pointer(mask).assumingMemoryBound(to: UInt16.self)
            for i in 0...held { mp[i] = i >= held * 4 / 5 && i < held ? 0xff7f : 0 }
            func view(_ key: Int, _ s: [Int]) -> View { View(buffer: arena.buffer(key), type: .bfloat16, shape: s) }
            var outs: [Form: [Float]] = [:], times: [Form: [Double]] = [:]
            var functions: [Form: InferenceFunction] = [:], o: [Form: Int] = [:]
            for f in Form.allCases { functions[f] = try await Functions.load(try Functions.asset(module(f), "held-keys-\(f)-\(held)")); o[f] = arena.take(qs) }
            for turn in 0..<12 {
                for f in Form.allCases {
                    let from = DispatchTime.now().uptimeNanoseconds
                    for l in 0..<layers {
                        _ = try await Run.encode(functions[f]!, bench.stream, inputs: ["q": view(q, [1, heads, hd]), "k": view(ks[l], [kept, held, hd]), "v": view(vs[l], [kept, held, hd]),
                                                                                      "k1": view(k1, [kept, hd]), "v1": view(v1, [kept, hd]), "mask": view(mask, [1, held + 1])],
                                                 outputs: [("o", view(o[f]!, [1, heads, hd]))])
                    }
                    await Run.finish(bench.stream)
                    if turn > 1 { times[f, default: []].append(Double(DispatchTime.now().uptimeNanoseconds - from) / 1e6) }
                }
            }
            // The last layer's in f64, on the CPU: what each form is off.
            func value(_ key: Int, _ i: Int) -> Double { Double(Float(bitPattern: UInt32(arena.pointer(key).assumingMemoryBound(to: UInt16.self)[i]) << 16)) }
            var exact = [Float](repeating: 0, count: heads * hd)
            for h in 0..<heads {
                let c = h / g
                func key(_ a: Int, _ one: Int, _ i: Int, _ x: Int) -> Double { i < held ? value(a, (c * held + i) * hd + x) : value(one, c * hd + x) }
                let seen = (0...held).filter { mp[$0] == 0 }
                let scores = seen.map { i in (0..<hd).reduce(0.0) { $0 + value(q, h * hd + $1) * key(ks[layers - 1], k1, i, $1) } * scale }
                let top = scores.max()!, e = scores.map { exp($0 - top) }, sum = e.reduce(0, +)
                for x in 0..<hd { exact[h * hd + x] = Float(zip(seen, e).reduce(0.0) { $0 + $1.1 / sum * key(vs[layers - 1], v1, $1.0, x) }) }
            }
            for f in Form.allCases {
                let p = arena.pointer(o[f]!).assumingMemoryBound(to: UInt16.self)
                outs[f] = (0..<qs / 2).map { Float(bitPattern: UInt32(p[$0]) << 16) }
                let t = times[f]!.sorted()
                print(String(format: "BENCH held keys %d, %@: %.1f ms the 36 calls (%.1f to %.1f), %.2e from f64's", held, f.rawValue, t[t.count / 2], t[0], t.last!, relative(outs[f]!, exact)))
            }
        }
    }
}
