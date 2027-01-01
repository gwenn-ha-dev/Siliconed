import CoreAI
import Foundation
import Metal
import SiliCore
import Testing

/// **What is spare comes, stays and goes without a stage reading it as its own** (`Spare`): 300 MiB kept while a stage is open,
/// left where the next one holds beside it, let go where B lacks their room. The bars were written before the run: kept,
/// the share read moves by less than `Stage.margin`, the close is back at its rest at once; let go, the footprint is less by as much.
extension Runs {
    @Test(.enabled(if: metalEnabled))
    func whatIsSpareIsLetGoWhereAStageLacksItsRoom() async throws {
        let bench = try await Bench()
        try await settledCoreAI()
        Spare.letGo()
        let (rows, k, bytes) = (256, 1024, 300 << 20)
        var rng = Seeded(state: 7)
        let w = rng.uniform(k * k, -0.05...0.05).map { BFloat16Bits.rounded($0) }
        let file = try SafeTensors(try weightsFile("spare.safetensors", [("w", "BF16", [k, k], w.withUnsafeBytes { Array($0) })]))
        var d = Stage.Declaration("run-spare")
        d.tensors = [Stage.Tensor("x", bytes: rows * k * 2), Stage.Tensor("y", bytes: rows * k * 2, .apart)]
        d.residents = [("w", "w", .bfloat16)]
        d.functions = ["product": Stage.Function("run-spare-\(rows)x\(k)") {
            var m = Aicode.Module(arguments: [("x", Aicode.tensor([rows, k], .bf16)), ("w", Aicode.tensor([k, k], .bf16))])
            m.outputs = [("y", m.body.matmul(m.argument("x"), m.argument("w"), result: Aicode.tensor([rows, k], .bf16)))]
            return m
        }]
        /// A stage opened, called twice, closed; `during`, once called.
        func stage(budget: Int, during: (Stage) -> Void = { _ in }) async throws -> Stage.Plan {
            let s = try await Stage.open(bench.device, d, files: [file], budget: budget)
            for _ in 0..<2 {
                try await Run.call(s.functions["product"]!, s.stream, inputs: ["x": s.view("x", [rows, k], .bfloat16), "w": s.view(s.residents["w"]!)],
                                   outputs: [("y", s.view("y", [rows, k], .bfloat16))])
            }
            during(s)
            await s.close()
            return s.plan
        }
        _ = try await stage(budget: 1 << 40)
        try await settledCoreAI()
        _ = try await stage(budget: 1 << 40) { s in
            let before = s.observe()
            Spare.keep("run", bytes: bytes, most: 2) { Data(repeating: 1, count: bytes) }
            #expect(abs(s.observe() - before) < Stage.margin, "read as Core AI's: \(Memory.mib(s.observe() - before))")
        }
        let settled = await Stage.settle()
        #expect(settled.within, "\(settled.line)")
        #expect(Spare.bytes == bytes && Memory.footprint() - Stage.restingFloor() >= bytes - Stage.margin)

        // Core AI's share of the stage before given back whole: within `settle`'s margin it lay in this plan's floor, and the B
        // drawn from it held the share it is meant to lack (44.5 MiB, the M5 Pro).
        try await settledCoreAI()
        let clear = try await stage(budget: 1 << 40)
        #expect(Spare.holds("run"), "let go under a B that holds both")
        try await settledCoreAI()
        // Under the same B, a stage it was kept for leaves it.
        _ = try await Spare.$serves.withValue(true) { try await stage(budget: clear.p + Stage.keepClear) }
        #expect(Spare.holds("run"), "let go by a stage it serves")
        try await settledCoreAI()
        // B holds the stage and what kept groups leave clear but not their share beside, by a little: the spare goes.
        let full = Memory.footprint()
        _ = try await stage(budget: clear.p + Stage.keepClear)
        try await settledCoreAI()
        print("spare: \(Memory.mib(full)) with it, \(Memory.mib(Memory.footprint())) let go")
        #expect(!Spare.holds("run") && Spare.bytes == 0)
        #expect(full - Memory.footprint() > bytes - Stage.margin)
    }
}
