import Foundation
import XCTest
@testable import SiliconedKit

/// **What the library holds and this app never reads is found and freed whole** — what version 0.21 forged, and under a
/// family's components every file its published files do not name; nothing this app reads goes with it.
final class LegacyFilesTests: XCTestCase {
    func testOnlyWhatNoPublishedFileNamesIsFreed() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-legacy-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let library = Library(root: root)
        func write(_ relative: String, _ bytes: Int) throws {
            let url = root.appendingPathComponent("store/" + relative)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(count: bytes).write(to: url)
        }
        let forged = ["z-image-turbo-dit.v1.silicon": 100, "anima-turbo-dit.v0.adaptateur.safetensors": 20,
                      "composants/moss-image/turbo.lora.silicon": 7, "composants/z-image/dit.json": 3,
                      "composants/anima/transformer.json": 2, "composants/qwen-image-2.1/vae.json": 1,
                      "composants/qwen-image-2.1/model_index.json": 4, "composants/qwen-image-2.1/scheduler.json": 5,
                      "composants/qwen-image-2.1/processor/tokenizer.json": 6,
                      // A file the family no longer publishes (MOSS-Image's DMD LoRA), and any other no published file names.
                      "composants/moss-image/MOSS-Image-SFT-8-steps-dmd/lora.safetensors": 30, "composants/anima/tokenizer/vae.json": 2,
                      "composants/anima/tokenizer/scheduler.json": 3,
                      // The DiT 0.35 installed for H3, at the root of the store.
                      "wuli_h3_turbo_8step_v1_comfyui_int8_convrot.safetensors": 40]
        let read = ["z_image_turbo_bf16.safetensors": 50, "composants/z-image/vae.safetensors": 9, "composants/z-image/tokenizer/tokenizer.json": 4,
                    "composants/z-image/variant": 1, "loras/z-image/style.safetensors": 5, "importes/z-image/mine.safetensors": 6,
                    "composants/z-image/hashed": 2, "composants/z-image/chosen": 1, "composants/z-image/writer": 1,
                    // What an interrupted download left is `downloadsLeft`'s, not of the files no longer read.
                    "composants/moss-image/vae.safetensors.partiel": 8, "composants/moss-image/vae.safetensors.morceaux.partiel": 1]
        for (name, bytes) in forged.merging(read, uniquingKeysWith: { a, _ in a }) { try write(name, bytes) }
        // 0.21's render cache, on this Mac: nothing reads it any more.
        let kv = root.appendingPathComponent("cache/kv/a.kv")
        try FileManager.default.createDirectory(at: kv.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(count: 10).write(to: kv)

        let found = library.legacyFiles()
        XCTAssertEqual(Set(found.map { $0.path.replacingOccurrences(of: root.path + "/store/", with: "") }), Set(forged.keys).union([kv.path]))
        XCTAssertEqual(library.occupancy().legacy, 233)
        XCTAssertEqual(try library.releaseLegacy(), 233)
        XCTAssertTrue(library.legacyFiles().isEmpty)
        for name in read.keys { XCTAssertTrue(FileManager.default.fileExists(atPath: root.appendingPathComponent("store/" + name).path), name) }
    }

    /// A family's folder linked to another app's: what no published file names there is that app's.
    func testAnotherAppsFilesBehindALinkAreNotFreed() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("siliconed-legacy-\(UUID())"), other = fm.temporaryDirectory.appendingPathComponent("other-\(UUID())")
        defer { for url in [root, other] { try? fm.removeItem(at: url) } }
        try fm.createDirectory(at: other.appendingPathComponent("vae"), withIntermediateDirectories: true)
        for name in ["theirs.safetensors", "vae/theirs.safetensors"] { try Data(count: 5).write(to: other.appendingPathComponent(name)) }
        let family = root.appendingPathComponent("store/composants/anima")
        try fm.createDirectory(at: family, withIntermediateDirectories: true)
        try fm.createSymbolicLink(at: family.appendingPathComponent("vae"), withDestinationURL: other.appendingPathComponent("vae"))
        try fm.createSymbolicLink(at: root.appendingPathComponent("store/composants/z-image"), withDestinationURL: other)
        XCTAssertEqual(Library(root: root).legacyFiles().map(\.path), [])
        XCTAssertEqual(try Library(root: root).releaseLegacy(), 0)
        for name in ["theirs.safetensors", "vae/theirs.safetensors"] { XCTAssertTrue(fm.fileExists(atPath: other.appendingPathComponent(name).path)) }
    }
}
