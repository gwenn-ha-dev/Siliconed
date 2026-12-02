import CoreAI
import Foundation
import Metal
import SiliCore
import Testing

/// **A block's edges written in Flow** (`Block.Edge`), emitted by the engine in the block's format as its steps are, and
/// the CPU writing and reading the steps' values through the engine (`Block.write`, `values(tensor:count:)`, `copy`).
/// 256 rows of 256 channels on the GPU alone: `embed` takes patches `[rows, 16]` in f32 through the resident product
/// `in` onto the stream; the CPU sets 64 rows aside in `saved` (true values up to 300, a text's) and `copy` lays them on
/// the stream's last rows, factor included; the CPU writes `scale`, a tensor of the steps' values; the group's `before`
/// calls `modulate`, which writes the gate from the group's gain `g`; the step mixes, y = x + gate ⊙ (RMS(x) · scale) · W;
/// `final` writes `velocity` = RMS(y) · out in f32. Plain in bf16 and under the guard, against the CPU in f64 from the
/// inputs as each format rounds them. The bars, set before they ran, `FlowRun`'s on the stream and on `velocity`: bf16's
/// rounding through a few ops, 2 · 10⁻²; the guard's f16, 4 · 10⁻³. The gate read back is the file's gain exactly.
extension Runs {
    @Test(.enabled(if: metalEnabled))
    func aBlocksEdgesInFlowAreWhatTheirBodiesSay() async throws {
        let bench = try await Bench()
        let (rows, d, patch, aside) = (256, 256, 16, 64)
        var rng = Seeded(state: 53)
        let patches = rng.uniform(rows * patch, -1...1), wIn = rng.uniform(d * patch, -0.5...0.5), wOut = rng.uniform(patch * d, -0.1...0.1)
        let w = rng.uniform(d * d, -0.1...0.1), g = rng.uniform(d, -3...3), scale = rng.uniform(d, 0.5...1.5)
        let saved = rng.uniform(aside * d, -300...300)
        func bytes(_ v: [Float]) -> [UInt8] { v.flatMap { x -> [UInt8] in let b = BFloat16Bits.rounded(x); return [UInt8(b & 0xFF), UInt8(b >> 8)] } }
        // The file's products `[out, in]`, bf16.
        let file = try SafeTensors(try weightsFile("flow-edges.safetensors", [
            ("E.in.weight", "BF16", [d, patch], bytes(wIn)), ("E.out.weight", "BF16", [patch, d], bytes(wOut)),
            ("L.w", "BF16", [d, d], bytes(w)), ("L.g", "BF16", [d], bytes(g)),
        ]))

        func run(_ emission: Aicode.Flow.Emission) async throws -> (stream: [Float], velocity: [Float], gate: [Float]) {
            let block = try await Block.open(bench.device, Self.edgesDeclaration(rows: rows, d: d, patch: patch, emission), files: [file],
                                             budget: 1 << 40, share: .gpu)
            defer { await block.close() }
            let p = await block.pointer("patches")
            patches.withUnsafeBytes { p.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            try await block.call("embed")
            await block.write("saved", values: saved)
            await block.copy("saved", rows: 0..<aside, to: "x", at: rows - aside)
            await block.write(tensor: "scale", values: scale)
            try await block.run("L", "p", before: { try await block.call("modulate") })
            try await block.call("final")
            let v = await block.pointer("velocity")
            let velocity = (0..<rows * patch).map { v.assumingMemoryBound(to: Float.self)[$0] }
            return (await block.values("x", rows: 0..<rows), velocity, await block.values(tensor: "gate", count: d))
        }

        // The CPU's, in f64 from the inputs as each format rounds them: the files' bf16 in both, the values the CPU
        // writes in the format's element.
        func bf16(_ v: Float) -> Float { BFloat16Bits.widened(BFloat16Bits.rounded(v)) }
        func rms(_ row: [Double]) -> [Double] {
            let r = (row.reduce(0) { $0 + $1 * $1 } / Double(row.count) + 1e-6).squareRoot()
            return row.map { $0 / r }
        }
        func want(_ round: (Float) -> Float) -> (stream: [Float], velocity: [Float]) {
            let (wIn, wOut, w, g, s, saved) = (wIn.map(bf16), wOut.map(bf16), w.map(bf16), g.map(bf16), scale.map(round), saved.map(round))
            var y = [Float](repeating: 0, count: rows * d), velocity = [Float](repeating: 0, count: rows * patch)
            for r in 0..<rows {
                let x: [Double] = r >= rows - aside
                    ? (0..<d).map { Double(saved[(r - rows + aside) * d + $0]) }
                    : (0..<d).map { o in (0..<patch).reduce(0.0) { $0 + Double(patches[r * patch + $1]) * Double(wIn[o * patch + $1]) } }
                let n = rms(x).enumerated().map { $1 * Double(s[$0]) }
                let out = (0..<d).map { o in x[o] + Double(g[o]) * (0..<d).reduce(0.0) { $0 + n[$1] * Double(w[o * d + $1]) } }
                for o in 0..<d { y[r * d + o] = Float(out[o]) }
                let m = rms(out)
                for o in 0..<patch { velocity[r * patch + o] = Float((0..<d).reduce(0.0) { $0 + m[$1] * Double(wOut[o * d + $1]) }) }
            }
            return (y, velocity)
        }
        let plain = try await run(.plain(.bf16)), guarded = try await run(.guarded(neural: false))
        let (plainWant, guardedWant) = (want(bf16), want { Float(Float16($0)) })
        let e = [relative(plain.stream, plainWant.stream), relative(plain.velocity, plainWant.velocity),
                 relative(guarded.stream, guardedWant.stream), relative(guarded.velocity, guardedWant.velocity)]
        print("flow edges: plain stream \(e[0]), velocity \(e[1]); guarded stream \(e[2]), velocity \(e[3])")
        #expect(e[0] < 2e-2 && e[1] < 2e-2 && e[2] < 4e-3 && e[3] < 4e-3, "\(e)")
        #expect(plain.gate == g.map(bf16) && guarded.gate == g.map(bf16))
    }

    /// The stream x (its other buffer y), n and the text set aside the steps' values; `scale` and the gate tensors of
    /// them; `patches` and `velocity` the loop's, f32. One group `L` of form `mix`, its product `w` and its gain `g`; the
    /// residents `in` and `out`, the edges' products. Every recipe and element told by the steps and the edges.
    static func edgesDeclaration(rows: Int, d: Int, patch: Int, _ emission: Aicode.Flow.Emission) -> Block.Declaration {
        var b = Block.Declaration("run-flow-edges", rows: rows)
        b.emission = emission
        b.perRow = [.values("x", width: d, next: "y"), .values("n", width: d), .values("saved", width: d)]
        b.tensors = [.values("gate", count: d), .values("scale", count: d),
                     Stage.Tensor("patches", bytes: rows * patch * 4), Stage.Tensor("velocity", bytes: rows * patch * 4, .apart)]
        b.residents = [("in", "E.in.weight", .used), ("out", "E.out.weight", .used)]
        b.groups = [Block.Group("L", form: "mix", weights: [("w", "L.w", .used), ("g", "L.g", .used)])]
        b.cycle = ["L"]
        b.passes = [Block.Pass("p", rows: 0..<rows, shareable: 0..<rows)]
        b.forms = [Block.Form("mix", steps: [
            .init("norm") { f in f.write("n", f.modulate(f.rmsNorm(f.rows("x"), eps: 1e-6), scale: f.tensor("scale", [1, 1, d]), shift: nil)) },
            .init("mix") { f in f.write("y", f.update(f.rows("x"), plus: f.product(f.rows("n"), "w"), gate: f.tensor("gate", [1, 1, d]))) },
        ])]
        b.flowEdges = [
            Block.Edge("embed", rows: rows) { f in f.write("x", f.product(f.tensor("patches", [1, rows, patch], .f32), "in")) },
            Block.Edge("modulate", rows: 1, form: "mix") { f in f.write("gate", f.weight("g")) },
            Block.Edge("final", rows: rows) { f in f.write("velocity", f.product(f.rmsNorm(f.rows("x"), eps: 1e-6), "out"), as: .f32) },
        ]
        return b
    }
}
extension Runs {
    /// **A product's bias added to its sum, one rounding** (`Aicode.Flow.products`' `bias`), as `nn.Linear` in bf16 adds
    /// it: x a row of ones. `w`'s row o `[1, o · 2⁻¹⁶, 0…]` (exact in bf16), its bias −1 in bf16: the sum 1 + o · 2⁻¹⁶ is
    /// no bf16, minus 1 it is — plain, the product rounded first would give 0 on most columns, one rounding gives each
    /// column its own value, exactly; under the guard, the same values. `v`'s row o `[1, 0…]`, its bias −1 + o · 2⁻²⁰ in
    /// f32, no bf16: plain, its head and rest (`Recipe.bfloatBiased`) give o · 2⁻²⁰ exactly, where the bias rounded to
    /// bf16 would give 0.
    @Test(.enabled(if: metalEnabled))
    func aProductsBiasIsAddedToItsSum() async throws {
        let bench = try await Bench()
        let (rows, d) = (64, 64)
        func bytes(_ v: [Float]) -> [UInt8] { v.flatMap { x -> [UInt8] in let b = BFloat16Bits.rounded(x); return [UInt8(b & 0xFF), UInt8(b >> 8)] } }
        func floats(_ v: [Float]) -> [UInt8] { v.flatMap { x -> [UInt8] in withUnsafeBytes(of: x.bitPattern.littleEndian) { Array($0) } } }
        let small = (0..<d).map { Float($0) * 0x1p-16 }, tiny = (0..<d).map { Float($0) * 0x1p-20 }
        let w = (0..<d * d).map { i -> Float in i % d == 0 ? 1 : i % d == 1 ? small[i / d] : 0 }
        let v = (0..<d * d).map { i -> Float in i % d == 0 ? 1 : 0 }
        let file = try SafeTensors(try weightsFile("flow-bias.safetensors", [
            ("B.weight", "BF16", [d, d], bytes(w)), ("B.bias", "BF16", [d], bytes([Float](repeating: -1, count: d))),
            ("C.weight", "BF16", [d, d], bytes(v)), ("C.bias", "F32", [d], floats(tiny.map { -1 + $0 })),
        ]))
        func run(_ emission: Aicode.Flow.Emission) async throws -> (w: [Float], v: [Float]) {
            var b = Block.Declaration("run-flow-bias", rows: rows)
            b.emission = emission
            b.perRow = [.values("x", width: d, next: "y")]
            b.tensors = [Stage.Tensor("ones", bytes: rows * d * 4), Stage.Tensor("w-out", bytes: rows * d * 4, .apart),
                         Stage.Tensor("v-out", bytes: rows * d * 4, .apart)]
            b.residents = [("w", "B.weight", .used), ("b", "B.bias", .used), ("v", "C.weight", .used), ("c", "C.bias", .used)]
            b.groups = [Block.Group("L", form: "id", weights: [])]
            b.cycle = ["L"]
            b.passes = [Block.Pass("p", rows: 0..<rows)]
            b.forms = [Block.Form("id", steps: [.init("id") { f in f.write("y", f.rows("x")) }])]
            b.flowEdges = [Block.Edge("linear", rows: rows) { f in
                let ones = f.rounded(f.tensor("ones", [1, rows, d], .f32))
                f.write("w-out", f.product(ones, "w", bias: "b"), as: .f32)
                f.write("v-out", f.product(ones, "v", bias: "c"), as: .f32)
            }]
            let block = try await Block.open(bench.device, b, files: [file], budget: 1 << 40, share: .gpu)
            defer { await block.close() }
            let p = await block.pointer("ones")
            [Float](repeating: 1, count: rows * d).withUnsafeBytes { p.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            try await block.call("linear")
            func read(_ name: String) async -> [Float] {
                let y = await block.pointer(name).assumingMemoryBound(to: Float.self)
                return (0..<rows * d).map { y[$0] }
            }
            return (await read("w-out"), await read("v-out"))
        }
        let (plain, guarded) = (try await run(.plain(.bf16)), try await run(.guarded(neural: false)))
        print("flow bias: plain \(plain.w.prefix(4)) \(plain.v.prefix(4)), guarded \(guarded.w.prefix(4))")
        #expect(plain.w == (0..<rows * d).map { small[$0 % d] })
        #expect(plain.v == (0..<rows * d).map { tiny[$0 % d] })
        #expect(guarded.w == (0..<rows * d).map { small[$0 % d] })
    }
}
