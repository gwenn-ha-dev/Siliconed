import SiliCore
import XCTest
@testable import Siliconed

/// **Anima's DiT declared, without a byte of weights**: its block and its edges written in Flow, each weight read by its
/// use, the context's products held.
final class AnimaFamilyTests: XCTestCase {
    /// **The declaration is whole**: at 832 × 1216 (52 × 76 tokens, 3 952 rows padded to 4 096 keys; a context of 300 rows
    /// at its palier of 512), the edges written in Flow — the embedder over the keys, a modulation and a context a form —,
    /// every weight by its use, the context's three held, no factor declared; the LoRA's factors in the stream's element.
    func testTheDeclarationIsWritten() {
        let g = AnimaEvaluation.Geometry(height: 104, width: 152, context: 300)
        XCTAssertEqual([g.tokens, g.keys, g.context], [3952, 4096, 512])
        let all: Set<String> = ["q", "k", "v", "o", "cq", "ck", "cv", "co", "m1", "m2"]
        // The Compact's: blocks 0 and 27 in bf16, 1 to 3 all but the MLP, the others all.
        let compact = (0..<28).map { i -> Set<String> in i == 0 || i == 27 ? [] : i < 4 ? all.subtracting(["m1", "m2"]) : all }
        for (arithmetic, quantized) in [(Arithmetic.file(codes: false, .gpu), [Set<String>](repeating: [], count: 28)), (.file(codes: true, .inFlight), compact),
                                         (.shared(.codes, .gpu), compact), (.shared(.half, .told(512)), [Set<String>](repeating: [], count: 28))] {
            let d = AnimaEvaluation.declaration(g, arithmetic, quantized: quantized, taps: false, ranks: ["sa2": LowRank.Layout(rank: 16), "ck": LowRank.Layout(rank: 32), "m1": LowRank.Layout(rank: 32)])
            XCTAssertEqual(d.emission, arithmetic.format.emission)
            XCTAssertTrue(d.edges.isEmpty)
            let forms = Set(d.groups.map(\.form)).sorted()
            XCTAssertEqual(forms.count, quantized[1].isEmpty ? 1 : 3)
            XCTAssertEqual(d.flowEdges.map(\.name), ["time", "embed", "final"] + forms.flatMap { [AnimaBlock.modulation($0), AnimaBlock.context($0)] })
            XCTAssertEqual(d.flowEdges.prefix(3).map(\.rows), [1, 4096, 3952])
            for e in d.residents + d.groups.flatMap({ $0.weights + $0.held }) { XCTAssertEqual(e.recipe, .used, "\(arithmetic): \(e.name)") }
            XCTAssertTrue(d.groups.allSatisfy { $0.held.map(\.name) == ["ck", "cv", "ck_norm"] })
            XCTAssertTrue(d.perRow.allSatisfy { $0.factor == nil }, "\(arithmetic): a factor declared, not told")
            for (name, count) in [("blocks.0.sa2_down", 256 * 16), ("blocks.27.ck_down", 1024 * 32), ("blocks.13.m1_down", 2048 * 32)] {
                XCTAssertEqual(d.tensors.first { $0.name == name }?.bytes, count * 2, name)
            }
        }
    }
}
