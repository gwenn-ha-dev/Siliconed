import CryptoKit
import Foundation
import XCTest
@testable import SiliconedKit

/// **A published file the user brings** (`ModelManifest.Weights.brought`): no installation downloads it, the import
/// knows it by its size and sha256 and lays it at the catalogue's place. Sparse files of the pinned sizes and small
/// fabricated ones: no byte of weights, no network.
final class BroughtFileTests: XCTestCase {
    private var root: URL!
    private var library: Library { Library(root: root.appendingPathComponent("library")) }
    private var ideogram: ModelCard { .of(.ideogram46) }

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-brought-\(UUID())")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("library/store"), withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: root) }

    /// A file of `bytes` bytes that takes no room: a hole.
    private func lay(_ file: PublishedFile) throws {
        let path = library.map(file.place)
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        let fd = open(path, O_RDWR | O_CREAT, 0o644)
        XCTAssertTrue(fd >= 0 && ftruncate(fd, off_t(file.bytes)) == 0, path)
        close(fd)
    }

    private func written(_ name: String, _ text: String) throws -> String {
        let path = root.appendingPathComponent(name).path
        try Data(text.utf8).write(to: URL(fileURLWithPath: path))
        return path
    }

    /// A table of one brought file: `text`'s bytes, at the place of Ideogram's int8 DiT.
    private func table(_ text: String) throws -> [BroughtFile] {
        let place = try XCTUnwrap(ideogram.places(.int8)[.dit])
        var file = PublishedFile(Repository("someone/model", String(repeating: "0", count: 40)), "diffusion_models/dit.safetensors", at: place,
                                 bytes: text.utf8.count, sha256: SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined())
        file.brought = true
        return [BroughtFile(card: ideogram, component: .dit, file: file)]
    }

    func testIdeogramsDiTIsTheUsersToBringFromItsPublisher() {
        let brought = ModelImport.brought.filter { $0.card == ideogram }
        XCTAssertEqual(Set(brought.map(\.file.place)), Set(ideogram.stacks.compactMap { ideogram.places($0)[.dit] }))
        XCTAssertTrue(brought.allSatisfy { $0.component == .dit && $0.file.repository.name == "ideogram-ai/Ideogram-4.6-dev-Comfy" })
        XCTAssertEqual(brought.first?.file.downloadPage.path.hasPrefix("/ideogram-ai/Ideogram-4.6-dev-Comfy/tree/"), true)
        for card in ModelCard.allCards {
            XCTAssertFalse(card.allFiles.contains { $0.repository.name.hasPrefix("HuginnAI/") }, card.id)
        }
    }

    func testAnInstallationDownloadsAllButTheBroughtFile() throws {
        let installer = Installer(library: library)
        for stack in ideogram.stacks {
            let plan = installer.plan(ideogram, stack)
            XCTAssertFalse(plan.files.isEmpty)
            XCTAssertFalse(plan.files.contains(where: \.brought))
            XCTAssertEqual(plan.bytes, ideogram.files(stack).filter { !$0.brought }.reduce(0) { $0 + $1.bytes })
        }
        XCTAssertFalse(library.awaitsOnlyBrought(ideogram), "nothing installed yet")
        XCTAssertTrue(library.needsInstall(.ideogram46))

        for file in ideogram.files(.int8) where !file.brought { try lay(file) }
        XCTAssertTrue(installer.plan(ideogram, .int8).files.isEmpty)
        XCTAssertFalse(installer.isInstalled(ideogram, .int8))
        XCTAssertFalse(library.isReady(ideogram))
        XCTAssertTrue(library.awaitsOnlyBrought(ideogram))
        XCTAssertFalse(library.needsInstall(.ideogram46))
        XCTAssertEqual(library.part(ideogram).awaited, ideogram.weights(.dit).flatMap(\.files))

        try lay(try XCTUnwrap(ideogram.files(.int8).first(where: \.brought)))
        XCTAssertTrue(library.isReady(ideogram))
        XCTAssertEqual(installer.installed(ideogram), [.int8])
        XCTAssertTrue(library.part(ideogram).awaited.isEmpty)
    }

    func testAStackMakingRoomKeepsTheBroughtFile() throws {
        for file in ideogram.files(.float) { try lay(file) }
        let installer = Installer(library: library)
        let kept = try XCTUnwrap(ideogram.files(.float).first(where: \.brought))
        XCTAssertFalse(installer.leaving(ideogram, Set(ideogram.places(.float).values), keeping: .int8).contains(kept))
        try installer.uninstall(ideogram, stack: .float, keeping: .int8)
        XCTAssertTrue(installer.isPresent(kept))
        // The user's own removal takes it.
        try installer.uninstall(ideogram)
        XCTAssertFalse(installer.isPresent(kept))
    }

    /// Whatever its name, and with nothing of the family installed: the published bytes take the published place.
    func testABroughtFileIsLaidAtTheCataloguesPlace() async throws {
        let brought = try table("the publisher's bytes")
        let file = try written("renamed (1).safetensors", "the publisher's bytes")
        let (kind, family) = try await ModelImport.recognize(file, among: brought)
        XCTAssertEqual(kind, .published)
        XCTAssertEqual(family, .ideogram46)
        let outcome = try await ModelImport.importFile(file, in: library, among: brought)
        XCTAssertEqual(outcome.identifier, ideogram.id)
        XCTAssertEqual(outcome.path, library.map(brought[0].file.place))
        XCTAssertEqual(try String(contentsOfFile: outcome.path, encoding: .utf8), "the publisher's bytes")
        XCTAssertTrue(library.importedCards().isEmpty, "not a fine-tune")
    }

    func testOtherBytesOfTheSameSizeAreNotIt() async throws {
        let brought = try table("the publisher's bytes")
        let file = try written("dit.safetensors", "the publisher's bytez")
        do {
            _ = try await ModelImport.importFile(file, in: library, among: brought)
            XCTFail("imported")
        } catch {
            guard case .importRefused = error else { return XCTFail("\(error)") }
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: library.map(brought[0].file.place)))
    }

    /// The family waits for the publisher's file and gets Ideogram's tensors in other bytes: said, rather than asking to
    /// install what is installed.
    func testAWrongFileWhileWaitingIsRefusedByName() async throws {
        for file in ideogram.files(.int8) where !file.brought { try lay(file) }
        var header: [String: Any] = [:], offset = 0
        for (key, shape) in ModelImport.tensors(of: .ideogram46).sorted(by: { $0.key < $1.key }) {
            let bytes = shape.reduce(1, *) * 2
            header[key] = ["dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + bytes]]
            offset += bytes
        }
        let json = try JSONSerialization.data(withJSONObject: header)
        let path = root.appendingPathComponent("other.safetensors").path
        try (withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json).write(to: URL(fileURLWithPath: path))
        let handle = try XCTUnwrap(FileHandle(forWritingAtPath: path))
        try handle.truncate(atOffset: UInt64(8 + json.count + offset))
        try handle.close()
        do {
            _ = try await ModelImport.importFile(path, in: library)
            XCTFail("imported")
        } catch {
            guard case .importRefused(_, let detail) = error else { return XCTFail("\(error)") }
            XCTAssertTrue(detail.contains("byte for byte"), detail)
        }
    }
}
