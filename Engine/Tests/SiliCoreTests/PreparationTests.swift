import CoreAI
import Foundation
import Testing
@testable import SiliCore

/// **A preparation's pieces in the order they run** (`Preparation.ordered`): a format measured first, then the ANE's
/// specializations, the longest to compile, then the GPU's and the readings together; each kind in the order given.
@Suite struct PreparationOrder {
    @Test func aFormatThenTheANEThenTheRestInTheirOrder() {
        func specialization(_ name: String, _ unit: ComputeUnitKind?) -> Preparation {
            .specialization(Functions.Specialization(URL(fileURLWithPath: "/functions/\(name)"), unit: unit, budget: 0))
        }
        let declaration = Block.Declaration("a block", rows: 16)
        let format = Preparation.format(Block.Format.Measurement(
            file: .init(declaration, share: .gpu), f16: .init(declaration, share: .gpu), files: [], budget: 0))
        func reading(_ name: String) -> Preparation {
            .reading(BandStage.Candidates(name: name, files: [], plans: [], socles: [], named: [], modules: [:]))
        }
        let pieces = [specialization("g1", .gpu), reading("r1"), specialization("n1", .neuralEngine), format,
                      specialization("g2", nil), specialization("n2", .neuralEngine), reading("r2")]
        #expect(Preparation.ordered(pieces).map(\.name) == ["the format of a block", "n1", "n2", "g1", "r1", "g2", "r2"])
    }
}
