import Foundation
import XCTest
@testable import SiliCore
@testable import SiliconedKit

/// **The compilations' mark**, beside their folder, says whose they are; what this Mac measured is read in the app space.
final class CompilationsTests: XCTestCase {
    /// What this Mac measured is read in the engine folder of the library's app space.
    func testTheMeasuresAreTheAppSpaces() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("measures-\(UUID().uuidString)")
        let (folder, file) = (Functions.folder, ThisMac.file)
        defer { try? fm.removeItem(at: root); Functions.folder = folder; ThisMac.file = file }
        let library = Library(root: root.appendingPathComponent("library"), local: root.appendingPathComponent("local"))
        // The JSON file an earlier version left is erased at the first launch, never read.
        let old = library.engineFolder.appendingPathComponent("this-mac.json")
        try fm.createDirectory(at: library.engineFolder, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: old)
        CoreAI.place(library, functions: root.appendingPathComponent("caches/functions"))
        XCTAssertFalse(fm.fileExists(atPath: old.path))
        XCTAssertEqual(ThisMac.url, library.local.appendingPathComponent("engine/this-mac.sqlite"))
        XCTAssertFalse(ThisMac.url.path.hasPrefix(library.root.path + "/"), "the measures stay on this Mac when the library moves")
    }

    func testTheMarkSaysWhoseTheCompilationsAre() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("mark-\(UUID().uuidString)")
        defer { try? fm.removeItem(at: root) }
        let functions = root.appendingPathComponent("Siliconed/functions")
        XCTAssertTrue(CoreAI.due(installed: "1.0 (1)", folder: functions))
        CoreAI.markCompiled(for: "1.0 (1)", folder: functions)
        XCTAssertFalse(CoreAI.due(installed: "1.0 (1)", folder: functions))
        XCTAssertTrue(CoreAI.due(installed: "1.1 (2)", folder: functions))
        // Erasing the assets leaves the mark: it is beside them.
        try fm.createDirectory(at: functions.appendingPathComponent("a-00.aimodel"), withIntermediateDirectories: true)
        try Data(count: 5000).write(to: functions.appendingPathComponent("a-00.aimodel/main.hash"))
        XCTAssertGreaterThanOrEqual(CoreAI.compiled(functions, under: root), 5000)
        Functions.erase(functions)
        XCTAssertEqual(CoreAI.compiled(functions, under: root), 0)
        XCTAssertFalse(CoreAI.due(installed: "1.0 (1)", folder: functions))
    }

    /// **The preparation's mark**: absent, every model is to be prepared; a model marked once its preparation ended, not
    /// again until this app or this macOS changes; stale, every model prepared again. Its own file beside the functions,
    /// apart from the compilations' mark.
    func testAModelIsPreparedOnceItsPreparationEndedForThisAppAndThisMacOS() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("prepared-\(UUID().uuidString)")
        defer { try? fm.removeItem(at: root) }
        let functions = root.appendingPathComponent("Siliconed/functions")
        let ids = ["z-image", "anima", "krea2"], models = ids.map { ($0, "bf16/bf16/bf16") }
        XCTAssertEqual(CoreAI.unprepared(models, folder: functions), ids, "no mark")
        CoreAI.markCompiled(for: CoreAI.preparedFor, folder: functions)
        XCTAssertEqual(CoreAI.unprepared(models, folder: functions), ids, "the compilations' mark is not the preparation's")
        CoreAI.markPrepared("z-image", version: "bf16/bf16/bf16", folder: functions)
        XCTAssertEqual(CoreAI.unprepared(models, folder: functions), ["anima", "krea2"], "the others' preparation left undone")
        CoreAI.markPrepared("krea2", version: "bf16/bf16/bf16", folder: functions)
        CoreAI.markPrepared("z-image", version: "bf16/bf16/bf16", folder: functions)
        XCTAssertEqual(CoreAI.unprepared(models, folder: functions), ["anima"])
        let mark = root.appendingPathComponent("Siliconed/prepared-for")
        XCTAssertEqual(try String(contentsOf: mark, encoding: .utf8),
                       [CoreAI.preparedFor, "z-image bf16/bf16/bf16", "krea2 bf16/bf16/bf16"].joined(separator: "\n"),
                       "beside the functions, not in them; a model once")
        // Another version installed: to prepare again; prepared, the mark names it in place of the other.
        let int8 = [("z-image", "int8/bf16/bf16"), ("anima", "bf16/bf16/bf16"), ("krea2", "bf16/bf16/bf16")]
        XCTAssertEqual(CoreAI.unprepared(int8, folder: functions), ["z-image", "anima"], "another version of z-image")
        CoreAI.markPrepared("z-image", version: "int8/bf16/bf16", folder: functions)
        XCTAssertEqual(CoreAI.unprepared(int8, folder: functions), ["anima"])
        XCTAssertEqual(CoreAI.unprepared(models, folder: functions), ["z-image", "anima"], "the first version again")
        try "0.34 (1) · Version 27.1 (Build 27B5)\nz-image bf16/bf16/bf16\nanima bf16/bf16/bf16\nkrea2 bf16/bf16/bf16".write(to: mark, atomically: true, encoding: .utf8)
        XCTAssertEqual(CoreAI.unprepared(models, folder: functions), ids, "another app or macOS")
    }

    /// **An erasure takes the preparation's mark with the compilations**: every model is to be prepared again, the
    /// compilations' own mark kept.
    func testAnErasureLeavesEveryModelToPrepare() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("erased-\(UUID().uuidString)")
        defer { try? fm.removeItem(at: root) }
        let functions = root.appendingPathComponent("Siliconed/functions")
        let ids = ["z-image", "anima"], models = ids.map { ($0, "bf16/bf16/bf16") }
        CoreAI.markCompiled(for: "1.0 (1)", folder: functions)
        for id in ids { CoreAI.markPrepared(id, version: "bf16/bf16/bf16", folder: functions) }
        XCTAssertEqual(CoreAI.unprepared(models, folder: functions), [])
        try fm.createDirectory(at: functions.appendingPathComponent("a-00.aimodel"), withIntermediateDirectories: true)
        try Data(count: 5000).write(to: functions.appendingPathComponent("a-00.aimodel/main.hash"))
        XCTAssertGreaterThanOrEqual(CoreAI.erase(functions, under: root), 5000)
        XCTAssertEqual(CoreAI.unprepared(models, folder: functions), ids)
        XCTAssertFalse(CoreAI.due(installed: "1.0 (1)", folder: functions), "the compilations' mark stays")
    }

    /// **The processes weighed and erased are the package's products** that compute, by the names Core AI files them under:
    /// a product renamed in `Package.swift` and not in `CoreAI.specializing` left its compilations on the disk, unweighed.
    func testTheProcessesThatSpecializeAreThePackagesProducts() throws {
        let package = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../Package.swift").standardizedFileURL
        let products = try String(contentsOf: package, encoding: .utf8)
            .matches(of: /\.executable\(name: "([^"]+)", targets: \["([^"]+)"\]\)/).map { (name: String($0.1), target: String($0.2)) }
        XCTAssertEqual(Set(products.map(\.target)), ["SiliconedApp", "Silicontrol", "Silicheck", "SiliconedWorker"],
                       "a new executable: does it compute?")
        let computing = products.filter { ["Silicheck", "SiliconedWorker"].contains($0.target) }.map(\.name)
        XCTAssertEqual(CoreAI.specializing.sorted(), computing.sorted())
    }

    /// **An erasure takes each of the app's processes' specializations**, and the retired command's; another app's stay.
    func testAnErasureTakesTheChecksAndTheRetiredCommandsSpecializations() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("specialized-\(UUID().uuidString)")
        defer { try? fm.removeItem(at: root) }
        let functions = root.appendingPathComponent("Siliconed/functions"), cache = root.appendingPathComponent("coreai-cache/26C91")
        for name in ["silicore-worker", "silicheck", "siliconed", "another"] {
            try fm.createDirectory(at: cache.appendingPathComponent(name), withIntermediateDirectories: true)
            try Data(count: 5000).write(to: cache.appendingPathComponent("\(name)/entry"))
        }
        XCTAssertGreaterThanOrEqual(CoreAI.compiled(functions, under: root), 10_000, "the engine's and the checks'")
        XCTAssertGreaterThanOrEqual(CoreAI.erase(functions, under: root), 15_000)
        XCTAssertEqual(try fm.contentsOfDirectory(atPath: cache.path), ["another"])
    }

    /// The mark names the engine's binary too: its UUID read from the Mach-O, this test's own process standing for it
    /// (universal or not); a file that is no binary has none.
    func testTheMarkReadsABinarysUUID() throws {
        let me = URL(fileURLWithPath: ProcessInfo.processInfo.arguments[0])
        let uuid = try XCTUnwrap(CoreAI.binaryUUID(me))
        XCTAssertEqual(uuid.count, 32)
        XCTAssertTrue(uuid.allSatisfy(\.isHexDigit))
        XCTAssertEqual(CoreAI.binaryUUID(me), uuid)
        let text = FileManager.default.temporaryDirectory.appendingPathComponent("not-a-binary-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: text) }
        try Data("not a binary at all, long enough to be read as a header".utf8).write(to: text)
        XCTAssertNil(CoreAI.binaryUUID(text))
    }
}
