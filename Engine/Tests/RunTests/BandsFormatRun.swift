import CoreAI
import Foundation
@testable import SiliCore
import Synchronization
import Testing

extension Runs {
    /// **A stage of bands' format is measured once** (`BandStage.Formats`): both formats run on the GPU, the ratio kept
    /// under a key both make, the next ask answered by it; as a preparation, what comes after it in the format it gives.
    @Test(.enabled(if: metalEnabled))
    func aStageOfBandsFormatIsMeasuredOnce() async throws {
        _ = try await Bench()
        let before = ThisMac.file, measured = FileManager.default.temporaryDirectory.appendingPathComponent("this-mac-bands-\(UUID().uuidString).sqlite")
        ThisMac.file = measured
        defer { ThisMac.file = before; removeDatabase(at: measured) }
        let (c, rows, width) = (64, 128, 128)
        var rng = Seeded(state: 5)
        let file = try SafeTensors(try weightsFile("bands-format.safetensors", [
            ("k", "BF16", [c, c, 3, 3], rng.uniform(c * c * 9, -0.1...0.1).flatMap { withUnsafeBytes(of: BFloat16Bits.rounded($0).littleEndian, Array.init) })]))
        func candidates(_ format: Block.Format) throws -> BandStage.Candidates {
            var residents: [Weights.Entry] = []
            let plan = Bands.surveyed(positions: 4096, emission: format.emission) { p in
                let kernel = p.kernel([c, c, 3, 3])
                residents = [("k", "k", kernel.recipe)] + (format == .f16 ? [("k.target", "", .target(["k"]))] : [])
                let step = Bands.Function.flow("conv", weights: ["kernel": kernel.argument]) { f in
                    f.write("y", f.convolution(f.mul(f.window("x"), f.mask("x")), "kernel", padding: [0, 1]))
                }
                p.layer(step, reads: [Bands.Read("x", p.plane(c, rows: rows, width: width), before: true, after: true)],
                        writes: [Bands.Write("y", p.plane(c, rows: rows, width: width, element: .float32, factors: false, apart: true))],
                        weights: format == .f16 ? ["kernel": "k", Aicode.Flow.target(["kernel"]): "k.target"] : ["kernel": "k"])
            }
            return try BandStage.candidates("bands-format", prefix: "bands-format", candidates: [4096], files: [file], residents: residents, budget: 1 << 40) { _ in plan }
        }
        // A reading stopped at its first call keeps none: short, it would be the stage's for good. Asked again, it is taken.
        let read = try candidates(.file)
        let stopped = Task { try await BandStage.read(read) }
        let seen = Stages.observe { if case .calling = $0 { stopped.cancel() } }
        await #expect(throws: CancellationError.self) { try await stopped.value }
        seen.cancel()
        #expect(BandStage.unread(read), "a reading stopped was kept")
        try await BandStage.read(read)
        #expect(!BandStage.unread(read))

        let formats = BandStage.Formats("bands-format", file: try candidates(.file), f16: try candidates(.f16))
        let measurings = Atomic(0)
        let observation = Stages.observe { if case .measuring = $0 { measurings.add(1, ordering: .relaxed) } }
        defer { observation.cancel() }
        #expect(ThisMac.current.ratio(formats.key) == nil)
        let given = Mutex<Block.Format?>(nil)
        #expect(try await Preparation.bands(formats) { f in given.withLock { $0 = f }; return [] }.run().isEmpty)
        let ratio = try #require(ThisMac.current.ratio(formats.key))
        print("bands format: the ratio f16 / bf16 \(ratio)")
        #expect(ratio > 0.2 && ratio < 5 && given.withLock { $0 } == .chosen(ratio: ratio))
        #expect(try await formats.measured() == .chosen(ratio: ratio))
        #expect(measurings.load(ordering: .relaxed) == 1)
    }
}
