import CoreAI
import Foundation
import SiliCore
import Synchronization
import Testing

/// **A block's format is measured once, and only its format is prepared** (`Block.Format.Measurement`): a block of two
/// layers of Flow steps (a norm, then the stream's update through a product), its weights named by their file's keys and
/// its values by their names, declared in the file's format and in f16 — the ANE in flight there —, its loop a group
/// used once before the cycle whose weights lay out otherwise: read into its own place from the start, ahead of the
/// cycle's in the ring's order. Its preparation measures the ratio, keeps it under the block's key,
/// and gives the specializations of the format the ratio says: the ANE's only in f16. A ratio kept is not measured again;
/// and it alone says which format is prepared.
extension Runs {
    @Test(.enabled(if: metalEnabled))
    func aFormatIsMeasuredOnceAndItAloneIsPrepared() async throws {
        let measured = FileManager.default.temporaryDirectory.appendingPathComponent("this-mac-format-\(UUID().uuidString).sqlite")
        let before = ThisMac.file
        ThisMac.file = measured
        defer { ThisMac.file = before; removeDatabase(at: measured) }

        let (rows, d) = (1024, 256)
        let file = try SafeTensors(try weightsFile("format-block.safetensors", [("C", "u"), ("L0", "w"), ("L1", "w")].map {
            ("\($0.0).\($0.1).weight", "BF16", [d, d], [UInt8](repeating: 0, count: d * d * 2))
        }))
        func declaration(_ format: Block.Format) -> Block.Declaration {
            var b = Block.Declaration("format-block", rows: rows)
            b.emission = format.emission
            b.perRow = [.values("x", width: d, next: "y"), .values("n", width: d)]
            b.tensors = [Stage.Tensor("gate", bytes: d * 2)]
            b.groups = [Block.Group("C", form: "once", weights: [("u", "C.u.weight", .used)])]
                + ["L0", "L1"].map { Block.Group($0, form: "mix", weights: [("w", "\($0).w.weight", .used)]) }
            (b.once, b.cycle) = (["C"], ["L0", "L1"])
            // Two passes serve both forms, as three serve a transformer's block: a loop runs a group over one a turn.
            b.passes = [Block.Pass("p", rows: 0..<rows, shareable: 0..<rows), Block.Pass("q", rows: 0..<rows / 2)]
            b.forms = [("once", "u"), ("mix", "w")].map { form, w in
                Block.Form(form, steps: [
                    .init("norm") { f in f.write("n", f.rmsNorm(f.rows("x"), eps: 1e-6)) },
                    .init("mix") { f in f.write("y", f.update(f.rows("x"), plus: f.product(f.rows("n"), w), gate: f.tensor("gate", [1, 1, d]))) },
                ])
            }
            return b
        }
        let m = Block.Format.Measurement(file: .init(declaration(.file), share: .gpu), f16: .init(declaration(.f16), share: .inFlight),
                                         files: [file], budget: 1 << 40)
        let key = try Block.Format.key(declaration(.file), files: [file])
        #expect(try Block.Format.key(declaration(.f16), files: [file]) == key, "one key whatever the format declared")

        func prepared() async throws -> (pieces: [Preparation], ane: Bool) {
            let pieces = try await Preparation.format(m).run()
            #expect(!pieces.isEmpty && pieces.allSatisfy { $0.unit != nil }, "specializations only")
            return (pieces, pieces.contains { $0.unit == .neuralEngine })
        }

        // Stopped once it began, by a call that came: nothing kept, the piece left to run again.
        let began = Mutex(false), over = Mutex(false)
        let observation = Stages.observe { if case .calling = $0 { began.withLock { $0 = true } } }
        let stopped = await Preparation.run(front: [.format(m)], while: { !began.withLock { $0 } }, ended: { _, s, _ in over.withLock { $0 = s == nil } })
        observation.cancel()
        #expect(began.withLock { $0 } && over.withLock { $0 } == stopped.isEmpty)
        #expect((ThisMac.current.ratio(key) == nil) == stopped.isEmpty, "a ratio kept by a measure stopped")
        print("the format's measure asked to stop: \(stopped.isEmpty ? "stopped" : "ended first")")

        let first = try await prepared()
        let ratio = try #require(ThisMac.current.ratio(key), "a ratio kept under the block's key")
        print(String(format: "the ratio f16 / the file's format: %.3f, %@ prepared (%d pieces)", ratio,
                     Block.Format.chosen(ratio: ratio).description, first.pieces.count))
        #expect(ratio > 0)
        #expect(try !Observations(at: measured).records(system: ThisMac.system).contains { ["reading", "reserve"].contains($0.kind) }, "what the timed part read is not the block's")
        #expect(first.ane == (Block.Format.chosen(ratio: ratio) == .f16), "the ANE's functions prepared in f16 alone")

        for kept in [7.0, 0.5] {
            try ThisMac.update { $0.keep(ratio: kept, under: key) }
            let again = try await prepared()
            #expect(ThisMac.current.ratio(key) == kept, "a ratio kept is not measured again")
            #expect(again.ane == (kept > 1), "\(kept): its format alone prepared")
        }
    }
}
