import XCTest
@testable import SiliconedKit

/// **The presets** (`Preset`, `PresetShelf`): kept and read back whole on a temporary library, one name one preset, a file that comes
/// from elsewhere never over another.
final class PresetTests: XCTestCase {
    private func settings(_ steps: Int, loras: [String] = []) -> KeptSettings {
        KeptSettings(RackSettings(loras: loras.map { .init(path: "/x/\($0)", strength: 0.8, on: true) }, steps: steps, solver: .euler, width: 1024, height: 1024),
                     keeping: nil, negativeStrengths: true)
    }

    func testAShelfIsReadBackWholeAndAnUnreadableOneIsNotTakenForEmpty() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-presets-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let library = Library(root: root)
        XCTAssertEqual(library.presets(), PresetShelf())
        var shelf = PresetShelf()
        shelf.save(Preset(name: "Night", model: "anima", settings: settings(8, loras: ["ink.safetensors"])))
        try library.keep(shelf)
        XCTAssertEqual(library.presets(), shelf)
        try Data("{".utf8).write(to: URL(fileURLWithPath: library.presetsFile))
        XCTAssertNil(library.presets())
    }

    func testANameIsOnePresetWhateverItsCapitals() {
        var shelf = PresetShelf()
        shelf.save(Preset(name: "Night", model: "anima", settings: settings(8)))
        shelf.save(Preset(name: "Day", model: "anima", settings: settings(8)))
        shelf.save(Preset(name: "night", model: "anima", settings: settings(4)))
        XCTAssertEqual(shelf.presets.map(\.name), ["night", "Day"])
        XCTAssertEqual(shelf.named("NIGHT")?.settings.steps, 4)
        XCTAssertFalse(shelf.rename("Night", to: "day"))
        XCTAssertTrue(shelf.rename("night", to: "Night"))
        XCTAssertFalse(shelf.rename("Dusk", to: "Dawn"))
        shelf.remove("DAY")
        XCTAssertEqual(shelf.presets.map(\.name), ["Night"])
    }

    func testAPresetFromAFileNeverReplacesAnother() throws {
        var shelf = PresetShelf()
        shelf.save(Preset(name: "Night", model: "anima", settings: settings(8)))
        let same = try XCTUnwrap(Preset.read(try XCTUnwrap(shelf.named("Night")).file()))
        XCTAssertEqual(shelf.take(same).name, "Night")
        XCTAssertEqual(shelf.take(Preset(name: "Night", model: "anima", settings: settings(4))).name, "Night 2")
        XCTAssertEqual(shelf.take(Preset(name: "Night", model: "krea2", settings: settings(8))).name, "Night 3")
        XCTAssertEqual(shelf.presets.count, 3)
        XCTAssertNil(Preset.read(Data("{\"name\":\"x\"}".utf8)))
        XCTAssertNil(Preset.read(try Preset(name: " \n ", model: "anima", settings: settings(8)).file()))
    }

    func testANameIsOneLineAndTheLoRAsGoneAreNamed() {
        XCTAssertEqual(Preset.name("  Night\nsky "), "Night sky")
        XCTAssertNil(Preset.name(" \n"))
        XCTAssertEqual(Preset.name(String(repeating: "a", count: 80))?.count, 60)
        let p = Preset(name: "Night", model: "anima", settings: settings(8, loras: ["ink.safetensors", "gone.safetensors"]))
        XCTAssertEqual(p.missing(among: ["/lib/ink.safetensors"]), ["gone.safetensors"])
    }
}
