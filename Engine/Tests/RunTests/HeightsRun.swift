import CoreAI
import Foundation
import SiliCore
import Testing

/// **A block's height between its turns** (`Block.climb`, `Declaration.calls`): a step over 2048 rows, nothing of its kin
/// read on this Mac. At the engine's choice it opens at the soberest height, calls of 1024 rows, and climbs at its second
/// turn to a call a pass: two turns of one block at two heights, which round apart where a function's form changes its
/// kernel (a check that compared a block's first turn against its next ones, 03/12/2026). Fixed, every turn at
/// its height.
extension Runs {
    @Test(.enabled(if: metalEnabled))
    func aBlockClimbsAtItsSecondTurnUnlessItsHeightIsFixed() async throws {
        let bench = try await Bench()
        let measured = FileManager.default.temporaryDirectory.appendingPathComponent("this-mac-heights-\(UUID().uuidString).json")
        let before = ThisMac.file
        ThisMac.file = measured
        defer { ThisMac.file = before; try? FileManager.default.removeItem(at: measured) }
        let file = try SafeTensors(try weightsFile("heights.safetensors", [("L.w", "BF16", [64, 64], [UInt8](repeating: 0, count: 64 * 64 * 2))]))
        func cuts(_ calls: Block.Declaration.Calls) async throws -> [Int?] {
            var d = Self.heightsDeclaration(rows: 2048, d: 64)
            d.calls = calls
            let block = try await Block.open(bench.device, d, files: [file], budget: 1 << 40, share: .gpu)
            defer { await block.close() }
            var seen: [Int?] = []
            for _ in 0..<3 {
                try await block.run("L", "p")
                seen.append(block.cut)
            }
            return seen
        }
        let chosen = try await cuts(.chosen), soberest = try await cuts(.fixed(1024)), whole = try await cuts(.fixed(nil))
        print("heights: chosen \(chosen), fixed at 1024 \(soberest), fixed at a call a pass \(whole)")
        #expect(chosen == [1024, nil, nil], "chosen: \(chosen)")
        #expect(soberest == [1024, 1024, 1024] && whole == [nil, nil, nil], "fixed: \(soberest), \(whole)")
    }

    /// One step of the GPU's, `y = x · 2`, over a pass of `rows` rows that may be cut.
    static func heightsDeclaration(rows: Int, d: Int) -> Block.Declaration {
        var b = Block.Declaration("run-heights", rows: rows)
        b.perRow = ["x", "y"].map { .init($0, width: d, .float16) }
        b.groups = [Block.Group("L", form: "s", weights: [("w", "L.w", .bfloat16(joined: []))])]
        b.cycle = ["L"]
        b.passes = [Block.Pass("p", rows: 0..<rows)]
        b.forms = [Block.Form("s", steps: [.init("double", on: .gpu)]) { _, build in
            var m = Aicode.Module(arguments: [("x", Aicode.tensor([1, build.rows, d], .f16))])
            m.outputs = [("y", m.body.binary(.mul, m.argument("x"), m.body.scalar(2, .f16)))]
            return m
        }]
        return b
    }
}
