import CoreAI
import Foundation
import SiliCore
import Testing

/// **A block's format is measured once, and only its format is prepared** (`Block.Format.Measurement`): a block of two
/// layers of Flow steps (a norm, then the stream's update through a product), its weights named by their file's keys and
/// its values by their names, declared in the file's format and in f16 — the ANE in flight there. Its preparation measures
/// the ratio, keeps it under the block's key, and gives the specializations of the format the ratio says: the ANE's only
/// in f16. A ratio kept is not measured again; and it alone says which format is prepared.
extension Runs {
    @Test(.enabled(if: metalEnabled))
    func aFormatIsMeasuredOnceAndItAloneIsPrepared() async throws {
        let measured = FileManager.default.temporaryDirectory.appendingPathComponent("this-mac-format-\(UUID().uuidString).json")
        let before = ThisMac.file
        ThisMac.file = measured
        defer { ThisMac.file = before; try? FileManager.default.removeItem(at: measured) }

        let (rows, d) = (1024, 256)
        let file = try SafeTensors(try weightsFile("format-block.safetensors", ["L0", "L1"].map {
            ("\($0).w.weight", "BF16", [d, d], [UInt8](repeating: 0, count: d * d * 2))
        }))
        func declaration(_ format: Block.Format) -> Block.Declaration {
            var b = Block.Declaration("format-block", rows: rows)
            b.emission = format.emission
            b.perRow = [.values("x", width: d, next: "y"), .values("n", width: d)]
            b.tensors = [Stage.Tensor("gate", bytes: d * 2)]
            b.groups = ["L0", "L1"].map { Block.Group($0, form: "mix", weights: [("w", "\($0).w.weight", .used)]) }
            b.cycle = ["L0", "L1"]
            b.passes = [Block.Pass("p", rows: 0..<rows, shareable: 0..<rows)]
            b.forms = [Block.Form("mix", steps: [
                .init("norm") { f in f.write("n", f.rmsNorm(f.rows("x"), eps: 1e-6)) },
                .init("mix") { f in f.write("y", f.update(f.rows("x"), plus: f.product(f.rows("n"), "w"), gate: f.tensor("gate", [1, 1, d]))) },
            ])]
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

        let first = try await prepared()
        let ratio = try #require(ThisMac.current.formats?[key], "a ratio kept under the block's key")
        print(String(format: "the ratio f16 / the file's format: %.3f, %@ prepared (%d pieces)", ratio,
                     Block.Format.chosen(ratio: ratio).description, first.pieces.count))
        #expect(ratio > 0)
        #expect(first.ane == (Block.Format.chosen(ratio: ratio) == .f16), "the ANE's functions prepared in f16 alone")

        for kept in [7.0, 0.5] {
            try ThisMac.update { $0.formats = [key: kept] }
            let again = try await prepared()
            #expect(ThisMac.current.formats?[key] == kept, "a ratio kept is not measured again")
            #expect(again.ane == (kept > 1), "\(kept): its format alone prepared")
        }
    }
}
