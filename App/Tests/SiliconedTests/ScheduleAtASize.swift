@testable import SiliconedKit

/// The pipelines shipped read their σ from a table, the same at every size: the tests that read one ask at 1024².
extension DenoisingModule {
    func sigmas(steps: Int) -> [Float] { sigmas(steps: steps, height: 1024, width: 1024) }
}
