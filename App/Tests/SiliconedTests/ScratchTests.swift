import Foundation
import XCTest
@testable import Measurement

/// **What a process writes in passing goes with it** (`Scratch`): kept while it lives, removed by the next one once it died.
final class ScratchTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-sweep-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: root) }

    private func exists(_ url: URL) -> Bool { FileManager.default.fileExists(atPath: url.path) }

    func testALivingProcessKeepsItsFolderAndADeadOneLosesIt() throws {
        let (url, held) = Scratch.make(in: root)
        try Data("film".utf8).write(to: url.appendingPathComponent("a.mp4"))
        Scratch.sweep(root)
        XCTAssertTrue(exists(url.appendingPathComponent("a.mp4")), "locked: its process lives")
        close(try XCTUnwrap(held))
        Scratch.sweep(root)
        XCTAssertFalse(exists(url), "its lock went with its process")
    }

    func testAnEarlierVersionsFilesGoOnceADayOldAndNothingElseDoes() throws {
        let old = ["silicore-latents-123", "siliconed-measure-9", "siliconed-\(UUID().uuidString).mp4"].map(root.appendingPathComponent)
        let kept = ["siliconed-notes.txt", "film.mp4"].map(root.appendingPathComponent)
        for url in old + kept { try Data("x".utf8).write(to: url) }
        Scratch.sweep(root)
        for url in old + kept { XCTAssertTrue(exists(url), "of today: \(url.lastPathComponent)") }
        for url in old + kept { try FileManager.default.setAttributes([.modificationDate: Date(timeIntervalSinceNow: -100_000)], ofItemAtPath: url.path) }
        Scratch.sweep(root)
        for url in old { XCTAssertFalse(exists(url), url.lastPathComponent) }
        for url in kept { XCTAssertTrue(exists(url), url.lastPathComponent) }
    }

    /// **Nothing is written in passing anywhere else**: a file of the library's or the interface's under the user's temporary
    /// folder, not in this one, is nobody's to remove once its process is killed.
    func testNothingElseWritesInTheTemporaryFolder() throws {
        let sources = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../Sources").standardizedFileURL
        for module in ["SiliconedKit", "SiliconedApp"] {
            let files = (FileManager.default.enumerator(at: sources.appendingPathComponent(module), includingPropertiesForKeys: nil)?
                .compactMap { $0 as? URL } ?? []).filter { $0.pathExtension == "swift" }
            XCTAssertGreaterThan(files.count, 20)
            for file in files {
                XCTAssertFalse(try String(contentsOf: file, encoding: .utf8).contains("emporaryDirectory"), file.lastPathComponent)
            }
        }
    }

    func testAFileIsInThisProcesssOwnFolder() {
        let (a, b) = (Scratch.file("mov"), Scratch.file("mov"))
        XCTAssertNotEqual(a, b)
        XCTAssertEqual(a.deletingLastPathComponent().path, b.deletingLastPathComponent().path)
        XCTAssertTrue(exists(a.deletingLastPathComponent()))
    }
}
