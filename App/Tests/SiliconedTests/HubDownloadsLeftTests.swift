import Foundation
import XCTest
@testable import SiliconedKit

/// **A download from the Hub stopped halfway stays until it is resumed or discarded**: lending this Mac empties what other
/// Macs sent, never it; « Discard » counts it and throws it away, but one being written.
final class HubDownloadsLeftTests: XCTestCase {
    /// The sheet names the model a download stopped is of; a file two models read, or one from the Hub, names none.
    func testAnInterruptedDownloadNamesItsModel() throws {
        let fm = FileManager.default, root = fm.temporaryDirectory.appendingPathComponent("siliconed-left-\(UUID())")
        defer { try? fm.removeItem(at: root) }
        let library = Library(root: root)
        func lay(_ place: String) throws {
            let path = Downloader.partial(library.map(place))
            try fm.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
            try Data(count: 1 << 12).write(to: URL(fileURLWithPath: path))
        }
        let readers = Dictionary(grouping: ModelCard.allCards.flatMap { m in Set(m.allFiles.map(\.place)).map { (m.name, $0) } }, by: \.1)
        let shared = try XCTUnwrap(readers.values.first { $0.count > 1 }), own = try XCTUnwrap(readers.values.first { $0.count == 1 })
        try lay(shared[0].1)
        XCTAssertEqual(library.interruptedModels(), [])
        try lay(own[0].1)
        XCTAssertEqual(library.interruptedModels(), [own[0].0])
        XCTAssertEqual(library.occupancy().downloading, [own[0].0])
    }

    func testLendingKeepsAHubDownloadAndDiscardTakesIt() throws {
        let fm = FileManager.default, root = fm.temporaryDirectory.appendingPathComponent("siliconed-hub-\(UUID())")
        defer { try? fm.removeItem(at: root) }
        let library = Library(root: root), waiting = UploadStore.directory(in: library)
        func lay(_ relative: String) throws -> String {
            let url = waiting.appendingPathComponent(relative)
            try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(count: 1 << 16).write(to: url)
            return url.path
        }
        let sent = try lay("0F-upload.safetensors"), stopped = try lay("hub-a--b-0123/model.safetensors.partiel"), running = try lay("hub-c--d-4567/model.safetensors.partiel")
        UploadStore.purge(waiting)
        XCTAssertFalse(fm.fileExists(atPath: sent))
        XCTAssertTrue(fm.fileExists(atPath: stopped))
        XCTAssertEqual(library.downloadsLeft(), 2 << 16)

        let fd = open(running, O_RDONLY)
        XCTAssertEqual(flock(fd, LOCK_EX | LOCK_NB), 0)
        XCTAssertEqual(try Installer(library: library).clean(), 1 << 16)
        XCTAssertFalse(fm.fileExists(atPath: (stopped as NSString).deletingLastPathComponent), "its folder goes with it")
        XCTAssertTrue(fm.fileExists(atPath: running), "one being written stays")
        close(fd)
    }
}
