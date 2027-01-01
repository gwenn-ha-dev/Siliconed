import CoreAI
import Foundation
import Metal
import SiliCore
import Testing

/// The low-rank path beside a product (`Aicode.Block.lowRank`), called on the GPU and judged against the CPU in f64:
/// `y + (x · down) · up`, the factors written by `LowRank.write`. The bars were written before it ran: the f16 path's
/// rounding, ~1e-3 relative on the change; in f32 (bf16 factors widened) ~1e-5 on the change, the sum rounded once to
/// f16 — an error of order 1 would be a wrong layout or a wrong axis.
extension Runs {
    @Test(.enabled(if: metalEnabled), arguments: [NDArray.ScalarType.float16, .bfloat16, .float32])
    func aLowRankPathIsTheCPUs(_ element: NDArray.ScalarType) async throws {
        let bench = try await Bench()
        let (rows, inn, out, r, R) = (64, 256, 192, 12, 32)
        var rng = Seeded(state: 11)
        let down = rng.uniform(r * inn, -0.1...0.1), up = rng.uniform(out * r, -0.5...0.5)
        let b = LowRank.bytes(inn: inn, out: out, LowRank.Layout(rank: R), element: element)
        let arena = try Arena(bench.device, bytes: Arena.aligned(b.down) + Arena.aligned(b.up) + Arena.aligned(rows * inn * 2) + 2 * Arena.aligned(rows * out * 2))
        let d = arena.take(b.down), u = arena.take(b.up), x = arena.take(rows * inn * 2), y = arena.take(rows * out * 2), z = arena.take(rows * out * 2)
        try LowRank.write(down: down, up: up, rank: r, inn: inn, out: out, into: arena.pointer(d), arena.pointer(u), rank: R, element: element)
        let xs = arena.write(rng.uniform(rows * inn, -4...4), at: x), ys = arena.write(rng.uniform(rows * out), at: y)

        let e: Aicode.Element = element == .float16 ? .f16 : element == .bfloat16 ? .bf16 : .f32
        var m = Aicode.Module(arguments: [("y", Aicode.tensor([rows, out], .f16)), ("x", Aicode.tensor([rows, inn], .f16)),
                                          ("down", Aicode.tensor([inn, R], e)), ("up", Aicode.tensor([R, out], e))])
        m.outputs = [("z", m.body.lowRank(m.argument("y"), m.argument("x"), down: m.argument("down"), up: m.argument("up")))]
        let f = try await Functions.load(try Functions.asset(m, "run-low-rank-\(e)"))
        func view(_ key: Int, _ t: NDArray.ScalarType, _ shape: [Int]) -> View { View(buffer: arena.buffer(key), type: t, shape: shape) }
        try await Run.call(f, bench.stream, inputs: ["y": view(y, .float16, [rows, out]), "x": view(x, .float16, [rows, inn]),
                                                     "down": view(d, element, [inn, R]), "up": view(u, element, [R, out])],
                           outputs: [("z", view(z, .float16, [rows, out]))])

        // Against the factors as written (rounded to their element, balanced in f16): the path is judged, not the rounding.
        func read(_ key: Int, _ count: Int) -> [Double] {
            let p = arena.pointer(key)
            switch element {
            case .float16: return (0..<count).map { Double(p.load(fromByteOffset: 2 * $0, as: Float16.self)) }
            case .bfloat16: return (0..<count).map { Double(Float(bitPattern: UInt32(p.load(fromByteOffset: 2 * $0, as: UInt16.self)) << 16)) }
            default: return (0..<count).map { Double(p.load(fromByteOffset: 4 * $0, as: Float.self)) }
            }
        }
        let dw = read(d, inn * R), uw = read(u, R * out)
        let delta = product(xs, rows: rows, k: inn, n: out) { i, o in (0..<R).reduce(0.0) { $0 + dw[i * R + $1] * uw[$1 * out + o] } }
        let got = zip(arena.halves(z, rows * out), ys).map { $0 - $1 }
        let err = relative(got, delta)
        #expect(err < (element == .float16 ? 3e-3 : 2e-3), "\(element): the change's relative error \(err)")
    }

    /// **x, y and the factors in bf16**, as a GPU in the file's format has them: the path computed in bf16 too. y zero, so
    /// that the change alone is read; the bar, written before it ran: 1e-2, some of bf16's roundings (2⁻⁹ each).
    @Test(.enabled(if: metalEnabled))
    func aLowRankPathOnBf16RowsIsTheCPUs() async throws {
        let (rows, inn, out, R) = (64, 256, 192, 32)
        var rng = Seeded(state: 13)
        let x = rng.uniform(rows * inn, -4...4), down = rng.uniform(inn * R, -0.1...0.1), up = rng.uniform(R * out, -0.5...0.5)
        let got = try await flowRun(try await Bench(), .plain(.bf16), rows: rows,
                                    context: ["x": .tensor(bytes: rows * inn * 2), "d": .tensor(bytes: inn * R * 2),
                                              "u": .tensor(bytes: R * out * 2), "y": .tensor(bytes: rows * out * 2)],
                                    inputs: ["x": x, "d": down, "u": up], name: "run-low-rank-bf16-rows") { f in
            let change = f.block.lowRankChange(f.tensor("x", [rows, inn]).unit, down: f.tensor("d", [inn, R]).unit, up: f.tensor("u", [R, out]).unit)
            #expect(Aicode.shape(f.block.types[change]).element == .bf16)
            f.write("y", Aicode.Flow.Value(change))
        }
        func held(_ v: [Float]) -> [Double] { v.map { Double(BFloat16Bits.widened(BFloat16Bits.rounded($0))) } }
        let d = held(down), u = held(up)
        let want = product(held(x).map(Float.init), rows: rows, k: inn, n: out) { i, o in (0..<R).reduce(0.0) { $0 + d[i * R + $1] * u[$1 * out + o] } }
        let err = relative(got["y"]!, want)
        #expect(err < 1e-2, "the change's relative error \(err)")
    }

    /// **The same path in bands** (`LowRank.Layout`, three bands of a fused product's columns, a rank of 12 on each, up
    /// `[R, out / 3]`): each band's change on its own columns alone, against the CPU over the factors as written. The bar is
    /// the dense path's.
    @Test(.enabled(if: metalEnabled), arguments: [NDArray.ScalarType.float16, .bfloat16])
    func aLowRankPathInBandsIsTheCPUs(_ element: NDArray.ScalarType) async throws {
        let bench = try await Bench()
        let (rows, inn, bands, r, rb) = (64, 256, 3, 12, 32), n = 64, out = bands * n, R = bands * rb
        var rng = Seeded(state: 12)
        // down [R, in] and up [n, R]: band b's rank in its columns b · rb ..< b · rb + r, the rest zeros.
        var down = [Float](repeating: 0, count: R * inn), up = [Float](repeating: 0, count: n * R)
        for b in 0..<bands {
            let d = rng.uniform(r * inn, -0.1...0.1), u = rng.uniform(n * r, -0.5...0.5)
            for j in 0..<r { for k in 0..<inn { down[(b * rb + j) * inn + k] = d[j * inn + k] } }
            for o in 0..<n { for j in 0..<r { up[o * R + b * rb + j] = u[o * r + j] } }
        }
        let layout = LowRank.Layout(rank: R, bands: bands), b = LowRank.bytes(inn: inn, out: out, layout, element: element)
        let arena = try Arena(bench.device, bytes: Arena.aligned(b.down) + Arena.aligned(b.up) + Arena.aligned(rows * inn * 2) + 2 * Arena.aligned(rows * out * 2))
        let d = arena.take(b.down), u = arena.take(b.up), x = arena.take(rows * inn * 2), y = arena.take(rows * out * 2), z = arena.take(rows * out * 2)
        try LowRank.write(down: down, up: up, rank: R, inn: inn, out: n, into: arena.pointer(d), arena.pointer(u), rank: R, element: element)
        let xs = arena.write(rng.uniform(rows * inn, -4...4), at: x), ys = arena.write(rng.uniform(rows * out), at: y)

        let e: Aicode.Element = element == .float16 ? .f16 : .bf16
        var m = Aicode.Module(arguments: [("y", Aicode.tensor([rows, out], .f16)), ("x", Aicode.tensor([rows, inn], .f16)),
                                          ("down", Aicode.tensor([inn, R], e)), ("up", Aicode.tensor([R, n], e))])
        let change = m.body.lowRankChange(m.argument("x"), down: m.argument("down"), up: m.argument("up"), bands: bands)
        m.outputs = [("z", m.body.binary(.add, m.argument("y"), m.body.castUnlessSame(change, to: .f16)))]
        let f = try await Functions.load(try Functions.asset(m, "run-low-rank-bands-\(e)"))
        func view(_ key: Int, _ t: NDArray.ScalarType, _ shape: [Int]) -> View { View(buffer: arena.buffer(key), type: t, shape: shape) }
        try await Run.call(f, bench.stream, inputs: ["y": view(y, .float16, [rows, out]), "x": view(x, .float16, [rows, inn]),
                                                     "down": view(d, element, [inn, R]), "up": view(u, element, [R, n])],
                           outputs: [("z", view(z, .float16, [rows, out]))])

        func read(_ key: Int, _ count: Int) -> [Double] {
            let p = arena.pointer(key)
            return element == .float16 ? (0..<count).map { Double(p.load(fromByteOffset: 2 * $0, as: Float16.self)) }
                : (0..<count).map { Double(Float(bitPattern: UInt32(p.load(fromByteOffset: 2 * $0, as: UInt16.self)) << 16)) }
        }
        let dw = read(d, inn * R), uw = read(u, R * n)
        let delta = product(xs, rows: rows, k: inn, n: out) { i, o in
            let band = o / n
            return (band * rb ..< (band + 1) * rb).reduce(0.0) { $0 + dw[i * R + $1] * uw[$1 * n + o % n] }
        }
        let got = zip(arena.halves(z, rows * out), ys).map { $0 - $1 }
        let err = relative(got, delta)
        #expect(err < (element == .float16 ? 3e-3 : 2e-3), "\(element) in bands: the change's relative error \(err)")
    }
}
