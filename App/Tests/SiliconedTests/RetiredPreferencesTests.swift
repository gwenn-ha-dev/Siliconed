import XCTest
@testable import SiliconedKit

/// **What earlier versions kept, deleted** (`RetiredPreferences`): no choice of arithmetic survives, and what is still read
/// is left alone.
final class RetiredPreferencesTests: XCTestCase {
    private var defaults: UserDefaults!
    /// A domain a test: `swift test --parallel` runs them in several processes at once.
    private var suite: String { "siliconed.tests.retired-preferences." + name.filter(\.isLetter) }

    override func setUp() {
        UserDefaults().removePersistentDomain(forName: suite)
        defaults = UserDefaults(suiteName: suite)
    }

    override func tearDown() { UserDefaults().removePersistentDomain(forName: suite) }

    func testTheNeuralEngineSwitchedOffIsForgotten() {
        defaults.set(false, forKey: "neuralEngine")
        defaults.set("exact", forKey: "precision")
        RetiredPreferences.migrate(defaults)
        XCTAssertNil(defaults.object(forKey: "neuralEngine"))
        XCTAssertNil(defaults.object(forKey: "precision"))
    }

    func testWhatIsGoneGoesAndTheRestStays() {
        defaults.set(240.0, forKey: "labImagesBoxHeight")
        defaults.set(false, forKey: "glass")
        defaults.set("kept", forKey: "exportFormat")
        RetiredPreferences.migrate(defaults)
        XCTAssertNil(defaults.object(forKey: "labImagesBoxHeight"))
        XCTAssertNil(defaults.object(forKey: "glass"))
        XCTAssertEqual(defaults.string(forKey: "exportFormat"), "kept")
    }
}
