import CoreAI
import Foundation
import Metal
@testable import SiliCore
import Testing

/// **A block whose form is written in Flow steps** (`Block.Form(_:steps:bind:)`): its steps' modules the engine's, their
/// arguments told by the block's own binding (`Block.flowing`), its steps fused by the engine (`Block.fusing`). Two
/// steps of either unit over 256 rows of 256 channels: n = RMS(x) · s, then y = x + g ⊙ n · W, the stream a per-row
/// tensor of two buffers (its factor's other buffer named by the engine under the guard), g and s tensors read whole
/// (the ANE's surfaces beside it), W a weight of the group's file laid by its recipe. On the GPU alone the two steps
/// are one function, n passed within it and no place of its own; beside the ANE, its functions a step each, n on its
/// rows, the GPU's rows one function. Plain in bf16 on the GPU; under the guard on the GPU alone and beside the ANE, told
/// 128 rows. Against the CPU in f64 from the same rounded inputs. The bars, set before they ran, `FlowRun`'s: bf16's
/// rounding through a few ops, 2 · 10⁻²; the guard's f16, 4 · 10⁻³, beside the ANE as on the GPU alone.
extension Runs {
    @Test(.enabled(if: metalEnabled))
    func aFlowFormIsWhatItsBodySays() async throws {
        let bench = try await Bench()
        let measured = FileManager.default.temporaryDirectory.appendingPathComponent("this-mac-flow-\(UUID().uuidString).sqlite")
        let before = ThisMac.file
        ThisMac.file = measured
        defer { ThisMac.file = before; removeDatabase(at: measured) }

        let (rows, d) = (256, 256)
        var rng = Seeded(state: 47)
        let x = rng.uniform(rows * d, -2...2), w = rng.uniform(d * d, -0.1...0.1)
        let gate = rng.uniform(d, -3...3), scale = rng.uniform(d, 0.5...1.5)
        // The file's W `[out, in]`, bf16.
        let wBytes = w.flatMap { v -> [UInt8] in let b = BFloat16Bits.rounded(v); return [UInt8(b & 0xFF), UInt8(b >> 8)] }
        let file = try SafeTensors(try weightsFile("flow-block.safetensors", [("L.w", "BF16", [d, d], wBytes)]))

        func run(guarded: Bool, share: Block.Share) async throws -> [Float] {
            let block = try await Block.open(bench.device, Self.flowDeclaration(rows: rows, d: d, guarded: guarded), files: [file], budget: 1 << 40, share: share)
            defer { await block.close() }
            for (name, values) in [("gate", gate), ("scale", scale)] {
                let t = await block.pointer(name)
                for c in 0..<d {
                    if guarded { t.assumingMemoryBound(to: Float16.self)[c] = Float16(values[c]) }
                    else { t.assumingMemoryBound(to: UInt16.self)[c] = BFloat16Bits.rounded(values[c]) }
                }
            }
            let p = await block.rows("x")
            if guarded {
                let f = await block.rows("x_factor")
                for r in 0..<rows {
                    let (unit, factor) = RowExponent.split(x[(r * d)..<((r + 1) * d)], .ranged16)
                    for c in 0..<d { p.assumingMemoryBound(to: Float16.self)[r * d + c] = Float16(unit[c]) }
                    for c in 0..<32 { f.assumingMemoryBound(to: Float16.self)[r * 32 + c] = Float16(factor) }
                }
            } else {
                for i in 0..<rows * d { p.assumingMemoryBound(to: UInt16.self)[i] = BFloat16Bits.rounded(x[i]) }
            }
            try await block.run("L", "p")
            return await block.values("x", rows: 0..<rows)
        }

        // The CPU's, in f64 from the inputs as each emission rounds them (W the file's bf16 in both).
        func bf16(_ v: Float) -> Float { BFloat16Bits.widened(BFloat16Bits.rounded(v)) }
        func want(_ round: (Float) -> Float) -> [Float] {
            let (x, w, g, s) = (x.map(round), w.map(bf16), gate.map(round), scale.map(round))
            var y = [Float](repeating: 0, count: rows * d)
            for r in 0..<rows {
                let row = (0..<d).map { Double(x[r * d + $0]) }
                let rms = (row.reduce(0) { $0 + $1 * $1 } / Double(d) + 1e-6).squareRoot()
                let n = (0..<d).map { row[$0] / rms * Double(s[$0]) }
                for o in 0..<d {
                    let p = (0..<d).reduce(0.0) { $0 + n[$1] * Double(w[o * d + $1]) }
                    y[r * d + o] = Float(row[o] + Double(g[o]) * p)
                }
            }
            return y
        }
        let plain = try await run(guarded: false, share: .gpu)
        let alone = try await run(guarded: true, share: .gpu), beside = try await run(guarded: true, share: .told(128))
        let (plainWant, guardedWant) = (want(bf16), want { Float(Float16($0)) })
        let (e0, e1, e2) = (relative(plain, plainWant), relative(alone, guardedWant), relative(beside, guardedWant))
        print("flow block: plain \(e0), guarded on the GPU alone \(e1), beside the ANE \(e2)")
        #expect(e0 < 2e-2 && e1 < 4e-3 && e2 < 4e-3, "plain \(e0), alone \(e1), beside \(e2)")
    }

    /// **A factor holds its rows under a moving share**: the block above under the guard, 1024 rows of nine magnitudes so that a
    /// row read under another's factor shows, the share moved between its turns (one unit of 128, two, none, four), its
    /// rows written before the moves and read after. Against the GPU alone, row by row; the bar, set before it ran, the
    /// guard's, 4 · 10⁻³ a turn over five turns.
    @Test(.enabled(if: metalEnabled))
    func aFactorHoldsUnderAMovingShare() async throws {
        let bench = try await Bench()
        let measured = FileManager.default.temporaryDirectory.appendingPathComponent("this-mac-led-\(UUID().uuidString).sqlite")
        let before = ThisMac.file
        ThisMac.file = measured
        defer { ThisMac.file = before; removeDatabase(at: measured) }

        let (rows, d) = (1024, 256)
        var rng = Seeded(state: 53)
        var x = rng.uniform(rows * d, -2...2)
        for i in x.indices { x[i] *= Float(1 << (i / d % 9)) }
        let bytes = rng.uniform(d * d, -0.1...0.1).flatMap { v -> [UInt8] in let b = BFloat16Bits.rounded(v); return [UInt8(b & 0xFF), UInt8(b >> 8)] }
        let file = try SafeTensors(try weightsFile("led-block.safetensors", [("L.w", "BF16", [d, d], bytes)]))
        let gate = rng.uniform(d, -3...3), scale = rng.uniform(d, 0.5...1.5), input = x
        func run(_ share: Block.Share, moves: [Int]) async throws -> [Float] {
            let block = try await Block.open(bench.device, Self.flowDeclaration(rows: rows, d: d, guarded: true), files: [file], budget: 1 << 40, share: share)
            defer { await block.close() }
            for (name, values) in [("gate", gate), ("scale", scale)] {
                let t = await block.pointer(name)
                for c in 0..<d { t.assumingMemoryBound(to: Float16.self)[c] = Float16(values[c]) }
            }
            await block.write("x", values: input)
            try await block.run("L", "p")
            for units in moves {
                if units >= 0 {
                    try await block.admit()
                    #expect(try await block.move(units: units) != nil, "\(units) units refused")
                }
                try await block.run("L", "p")
            }
            return await block.values("x", rows: 0..<rows)
        }
        let alone = try await run(.gpu, moves: [-1, -1, -1, -1]), moved = try await run(.told(128), moves: [2, 0, 4, 1])
        var worst = 0.0
        for r in 0..<rows { worst = max(worst, relative(Array(moved[r * d..<(r + 1) * d]), Array(alone[r * d..<(r + 1) * d]))) }
        print("a factor under a moving share: worst row \(worst) against the GPU alone")
        #expect(worst < 2e-2, "worst row \(worst)")
    }

    /// Two steps of either unit, `norm` and `mix`, the stream x (two buffers; under the guard with its factor's), n, the
    /// tensors g and s, W `[in, out]` as the group's recipe lays it (bf16 plain, f16 under the guard: its target the
    /// engine's, told by the step that reads it).
    static func flowDeclaration(rows: Int, d: Int, guarded: Bool) -> Block.Declaration {
        let e: NDArray.ScalarType = guarded ? .float16 : .bfloat16
        var b = Block.Declaration("run-flow-block", rows: rows)
        b.emission = guarded ? .guarded(neural: false) : .plain(.bf16)
        b.perRow = [.init("x", width: d, e, next: "y", factor: guarded ? "x_factor" : nil)]
        b.perRow.append(.init("n", width: d, e))
        if guarded { b.perRow.append(.init("x_factor", width: 32, .float16, next: "y_factor")) }
        b.tensors = [Stage.Tensor("gate", bytes: d * Layout.element(e)), Stage.Tensor("scale", bytes: d * Layout.element(e))]
        b.groups = [Block.Group("L", form: "mix", weights: [("w", "L.w", guarded ? .halfTransposed : .bfloatTransposed)])]
        b.cycle = ["L"]
        b.passes = [Block.Pass("p", rows: 0..<rows, shareable: 0..<rows)]
        b.forms = [Block.Form("mix", steps: [
            .init("norm") { f in f.write("n", f.modulate(f.rmsNorm(f.rows("x"), eps: 1e-6), scale: f.tensor("scale", [1, 1, d]), shift: nil)) },
            .init("mix") { f in f.write("y", f.update(f.rows("x"), plus: f.product(f.rows("n"), "w"), gate: f.tensor("gate", [1, 1, d]))) },
        ])]
        return b
    }
}
