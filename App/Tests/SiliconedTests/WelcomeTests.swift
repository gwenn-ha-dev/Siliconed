import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// The table of the first launch: every published model, whatever it is sorted by.
@MainActor @Suite struct WelcomeTests {
    @Test func everyOrderKeepsEveryModel() {
        let all = ModelCard.allCards
        #expect(Welcome.sorted(all, by: .catalog) == all)
        for order in [Welcome.Order.name, .steps, .disk] { #expect(Set(Welcome.sorted(all, by: order)) == Set(all)) }
    }

    @Test func theFiguresSortFromTheSmallest() {
        let steps = Welcome.sorted(ModelCard.allCards, by: .steps).map(\.defaultSteps)
        let disk = Welcome.sorted(ModelCard.allCards, by: .disk).map { $0.installedSize($0.preselectedStack) }
        #expect(steps == steps.sorted() && disk == disk.sorted())
    }
}
