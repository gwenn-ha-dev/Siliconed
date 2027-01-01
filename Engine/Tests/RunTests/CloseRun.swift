import CoreAI
import Foundation
import SiliCore
import Synchronization
import Testing

/// **A stage gives its arena back once the GPU is done with it** (`Stage.close`): a block's kept group run, whose calls
/// nothing waits for, then the block closed at once — every call put on its stream done before the close returns.
extension Runs {
    @Test(.enabled(if: metalEnabled))
    func aStageWaitsForItsCallsBeforeGivingBack() async throws {
        let bench = try await Bench()
        let measured = FileManager.default.temporaryDirectory.appendingPathComponent("this-mac-close-\(UUID().uuidString).sqlite")
        let before = ThisMac.file
        ThisMac.file = measured
        defer { ThisMac.file = before; removeDatabase(at: measured) }
        let file = try SafeTensors(try weightsFile("close-block.safetensors", [("L.w", "BF16", [64, 64], [UInt8](repeating: 0, count: 64 * 64 * 2))]))
        let block = try await Block.open(bench.device, Self.sharedDeclaration(rows: 4096, heads: 4, hd: 64), files: [file], budget: 1 << 40, share: .gpu)
        memset(await block.rows("input"), 0, 4096 * 256 * 2)
        try await block.call("enter")
        for _ in 0..<4 { try await block.run("L", "p") }
        let last = block.stage.stream.done()
        await block.close()
        let closed = DispatchTime.now().uptimeNanoseconds
        #expect(await last.value <= closed, "a call still on the GPU when its arena was let go")
    }
}
