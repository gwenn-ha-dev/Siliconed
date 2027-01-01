import Foundation
import XCTest
import SiliCore
@testable import SiliconedKit

/// **A model brought by the user, copied in whole, listed by its library, refused where it is not one.** The files are
/// written here with names and shapes and no value: a header, then a hole of the data's length — the import reads no
/// further than the header. What each family's DiT reads is its graph's (`FamilyTraits.ditTensors`).
final class ModelImportTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-import-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: root) }

    private func file(_ name: String, _ tensors: [String: [Int]], dtype: String = "BF16", prefix: String = "") throws -> String {
        var header: [String: Any] = [:], offset = 0
        let width = dtype == "F32" ? 4 : 2
        for (key, shape) in tensors.sorted(by: { $0.key < $1.key }) {
            let bytes = shape.reduce(1, *) * width
            header[prefix + key] = ["dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes]]
            offset += bytes
        }
        let json = try JSONSerialization.data(withJSONObject: header)
        let path = root.appendingPathComponent(name).path
        try (withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json).write(to: URL(fileURLWithPath: path))
        let handle = try XCTUnwrap(FileHandle(forWritingAtPath: path))
        try handle.truncate(atOffset: UInt64(8 + json.count + offset))
        try handle.close()
        return path
    }

    /// A DiT's prefix, found by a key of its own: none, a checkpoint's, or no known one.
    func testADiTsPrefixIsFoundByItsOwnKey() throws {
        let marker = "blocks.0.attn.wq.weight"
        for prefix in [""] + MapWeights.checkpointPrefixes {
            let file = try SafeTensors(try file("dit-\(prefix.count).safetensors", [marker: [4, 4], "txtfusion.x": [4]], prefix: prefix))
            XCTAssertEqual(MapWeights.checkpointPrefix(of: file, marker: marker), prefix)
            XCTAssertNotNil(try SafeTensors(file.path, under: prefix).tensors[marker])
        }
        let other = try SafeTensors(try file("other.safetensors", [marker: [4, 4]], prefix: "unet."))
        XCTAssertNil(MapWeights.checkpointPrefix(of: other, marker: marker))
    }

    /// A MOSS-Image DiT saved as a whole checkpoint is read as the publisher's: its names found under the prefix, by the
    /// product its manifest names (`codes`).
    func testAMossDiTUnderACheckpointsPrefixIsRead() throws {
        let path = try file("moss-checkpoint.safetensors", ["final_norm_video.weight": [4], "layers.0.proj.qkv.weight": [12, 4]],
                            prefix: "model.diffusion_model.")
        let dit = try Family.mossImage.ditKind.file(path)
        XCTAssertNotNil(dit.tensors["final_norm_video.weight"])
        XCTAssertEqual(dit.tensors["layers.0.proj.qkv.weight"]?.shape, [12, 4])
        XCTAssertThrowsError(try Family.mossImage.ditKind.file(try file("not-moss.safetensors", ["blocks.0.attn.wq.weight": [4, 4]])))
    }

    /// An import replaces a file of the same name whole or not at all, and copies the file a link points to — never
    /// the link, never a partial copy left under the final name.
    func testAnImportCopiesTheFileItselfAndReplacesWhole() throws {
        let fm = FileManager.default
        let source = root.appendingPathComponent("source.safetensors").path, link = root.appendingPathComponent("link.safetensors").path
        let target = root.appendingPathComponent("in/target.safetensors").path
        try fm.createDirectory(atPath: (target as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        try Data("old".utf8).write(to: URL(fileURLWithPath: target))
        try Data("new bytes".utf8).write(to: URL(fileURLWithPath: source))
        try fm.createSymbolicLink(atPath: link, withDestinationPath: source)
        try ModelImport.copyIn(link, to: target)
        XCTAssertEqual(fm.contents(atPath: target), Data("new bytes".utf8))
        XCTAssertNil(try? fm.destinationOfSymbolicLink(atPath: target), "the file, not a link")
        XCTAssertFalse(fm.fileExists(atPath: Downloader.partial(target)))
        // The file already in place: nothing to do.
        try ModelImport.copyIn(target, to: target)
        XCTAssertEqual(fm.contents(atPath: target), Data("new bytes".utf8))
        // A source that does not read leaves the old file as it was.
        XCTAssertThrowsError(try ModelImport.copyIn(root.appendingPathComponent("absent").path, to: target))
        XCTAssertEqual(fm.contents(atPath: target), Data("new bytes".utf8))
    }

    /// **A file locked in the Finder imports**: the copy takes its name and can be removed; the user's own stays locked. A
    /// `.partiel` an earlier version left locked does not stop the next import.
    func testALockedFileIsImportedAndStaysLocked() throws {
        let fm = FileManager.default
        let source = root.appendingPathComponent("locked.safetensors").path, target = root.appendingPathComponent("in/locked.safetensors").path
        let partial = Downloader.partial(target)
        try fm.createDirectory(atPath: (target as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        defer { for path in [source, target, partial] { chflags(path, 0) } }
        for path in [source, partial] {
            try Data("weights".utf8).write(to: URL(fileURLWithPath: path))
            XCTAssertEqual(chflags(path, UInt32(UF_IMMUTABLE)), 0)
        }
        try ModelImport.copyIn(source, to: target)
        XCTAssertEqual(fm.contents(atPath: target), Data("weights".utf8))
        XCTAssertFalse(fm.fileExists(atPath: partial))
        XCTAssertNoThrow(try fm.removeItem(atPath: target))
        var info = stat()
        XCTAssertEqual(stat(source, &info), 0)
        XCTAssertEqual(info.st_flags & UInt32(UF_IMMUTABLE), UInt32(UF_IMMUTABLE))
    }

    /// **« Stop » during an import**: the copy throws `cancelled`, the library keeps the file it had under that name — never
    /// a partial one —, no `.partiel` is left, and the user's file is as it was. A token that is not raised copies whole.
    func testAStoppedImportLeavesTheLibraryAndTheUsersFileAsTheyWere() async throws {
        let fm = FileManager.default
        let source = root.appendingPathComponent("users.safetensors").path
        let target = root.appendingPathComponent("in/target.safetensors").path
        try fm.createDirectory(atPath: (target as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        let bytes = Data((0..<(3 << 20)).map { UInt8(truncatingIfNeeded: $0 &* 31) })
        try bytes.write(to: URL(fileURLWithPath: source))
        try Data("old".utf8).write(to: URL(fileURLWithPath: target))
        let stop = Cancellation()
        stop.cancel()
        XCTAssertThrowsError(try ModelImport.copyIn(source, to: target, cancellation: stop)) { error in
            XCTAssertEqual(error as? EngineError, .cancelled)
        }
        XCTAssertEqual(fm.contents(atPath: target), Data("old".utf8), "the library's file under that name, untouched")
        XCTAssertFalse(fm.fileExists(atPath: Downloader.partial(target)), "nothing half-copied left")
        XCTAssertEqual(fm.contents(atPath: source), bytes, "the user's file, only read")
        // The whole import stops before it reads the file: nothing in the library.
        let library = Library(root: root.appendingPathComponent("library"))
        await XCTAssertThrowsErrorAsync(try await ModelImport.importFile(source, in: library, cancellation: stop)) { error in
            XCTAssertEqual(error as? EngineError, .cancelled)
        }
        XCTAssertEqual(fm.contents(atPath: source), bytes)
        // Not raised, the token lets the copy through whole.
        try ModelImport.copyIn(source, to: target, cancellation: Cancellation())
        XCTAssertEqual(fm.contents(atPath: target), bytes)
        XCTAssertFalse(fm.fileExists(atPath: Downloader.partial(target)))
        XCTAssertEqual(fm.contents(atPath: source), bytes)
    }

    /// A render's LoRA is credited by its file's name and sha256 — what Civitai joins its hashes on.
    func testALoRAIsKnownByItsFilesSHA256() async throws {
        let path = root.appendingPathComponent("Pop_Art.safetensors").path
        try Data("lora".utf8).write(to: URL(fileURLWithPath: path))
        let origin = await Engine.Render.LoRAOrigin(LoRAEntry(path, strength: 0.7))
        XCTAssertEqual(origin.name, "Pop_Art")
        let sha = try await Downloader.sha256(path)
        XCTAssertEqual(origin.sha256, sha)
        XCTAssertEqual(origin.sha256?.count, 64)
        let gone = await Engine.Render.LoRAOrigin(LoRAEntry(root.appendingPathComponent("gone.safetensors").path))
        XCTAssertNil(gone.sha256)
    }

    /// A publisher's undistilled model is refused for its bytes: the size first, the hash only when a size agrees.
    func testAPublishedBaseModelIsRefused() async throws {
        let tuned = try file("tuned.safetensors", ["net.x": [4, 4]])

        let base = try XCTUnwrap(Family.anima.traits.baseCheckpoints.first)
        let sized = root.appendingPathComponent("sized.safetensors").path
        FileManager.default.createFile(atPath: sized, contents: nil)
        let handle = try XCTUnwrap(FileHandle(forWritingAtPath: sized))
        try handle.truncate(atOffset: UInt64(base.bytes))
        try handle.close()
        await XCTAssertThrowsErrorAsync(try await ModelImport.refuseBase(sized, .anima, hash: { _ in base.sha256 })) { error in
            guard case EngineError.importBaseModel(_, let model) = error else { return XCTFail("\(error)") }
            XCTAssertEqual(model, ModelCard.of(.anima).id)
        }
        try await ModelImport.refuseBase(sized, .anima, hash: { _ in "another" })
        try await ModelImport.refuseBase(tuned, .anima, hash: { _ in XCTFail("hashed at another size"); return "" })
        for family in Family.allCases {
            for known in family.traits.baseCheckpoints { XCTAssertEqual(known.sha256.count, 64, known.source) }
        }
    }

    /// A checkpoint says the text encoder and the VAE it holds beside its DiT, which no render reads; a DiT alone, under a
    /// checkpoint's prefix or not, holds none, and no family's own names are taken for one.
    func testACheckpointSaysWhatItHoldsBesideItsDiT() async throws {
        for f in Family.allCases {
            let under = ModelImport.besidePrefixes.flatMap(\.under)
            XCTAssertEqual(ModelImport.tensors(of: f).keys.filter { k in under.contains(where: k.hasPrefix) }, [], f.rawValue)
        }
        let dit = ModelImport.tensors(of: .zImage)
        let text = ["text_encoders.qwen3_4b.transformer.model.norm.weight": [4]], vae = ["vae.decoder.conv_in.weight": [4, 4]]
        for (n, (more, held)) in [([:], []), (text, [.text]), (vae, [.vae]), (text.merging(vae) { a, _ in a }, [.text, .vae])]
            .enumerated() as EnumeratedSequence<[([String: [Int]], [Component])]> {
            let path = try file("whole-\(n).safetensors", dit.merging(more) { a, _ in a })
            let recognized = try await ModelImport.recognize(path)
            XCTAssertEqual(recognized.0, .model)
            XCTAssertEqual(recognized.1, .zImage)
            XCTAssertEqual(ModelImport.beside(path), held)
        }
        XCTAssertEqual(ModelImport.beside(try file("prefixed.safetensors", dit, prefix: "model.diffusion_model.")), [])
    }

    /// A model of a family's width but deeper (Fn-Moment Anima V5: 40 blocks where Anima has 28) is its family's, and its
    /// DiT reads its file's depth; a checkpoint's other tensors (its VAE beside the DiT) are not depth.
    func testADeeperModelIsItsFamilysAtItsFilesDepth() async throws {
        let anima = ModelImport.tensors(of: .anima)
        // The blocks by their index, whatever prefix the family's names carry (`net.blocks.0.…`).
        func block(_ key: String) -> (head: String, n: Int, rest: String)? {
            guard let r = key.range(of: #"blocks\.\d+\."#, options: .regularExpression) else { return nil }
            return (String(key[..<r.lowerBound]), Int(key[r].dropFirst(7).dropLast())!, String(key[r.upperBound...]))
        }
        let reads = Set(anima.keys.compactMap { block($0)?.n }).count
        XCTAssertGreaterThan(reads, 0)
        let whole = try file("whole.safetensors", anima.merging(["vae.decoder.conv_in.weight": [4, 4]]) { a, _ in a })
        let recognized = try await ModelImport.recognize(whole)
        XCTAssertEqual(recognized.1, .anima)
        XCTAssertEqual(try Family.anima.ditKind.drawn(latentHeight: 64, latentWidth: 64, textRows: 512, file: Family.anima.ditKind.file(whole)).calls.count, reads)
        var deeper = anima
        for (key, shape) in anima {
            guard let b = block(key), b.n == 0 else { continue }
            for n in reads..<(reads + 12) { deeper[b.head + "blocks.\(n)." + b.rest] = shape }
        }
        let path = try file("deeper.safetensors", deeper)
        let deep = try await ModelImport.recognize(path)
        XCTAssertEqual(deep.0, .model)
        XCTAssertEqual(deep.1, .anima)
        XCTAssertEqual(try Family.anima.ditKind.drawn(latentHeight: 64, latentWidth: 64, textRows: 512, file: Family.anima.ditKind.file(path)).calls.count, reads + 12)
    }

    /// What is neither a model nor a LoRA is refused by name.
    func testWhatIsNotReadIsRefusedByName() async throws {
        let other = try file("other.safetensors", ["some.weight": [4, 4]])
        await XCTAssertThrowsErrorAsync(try await ModelImport.recognize(other)) { error in
            guard case EngineError.importRefused(_, let detail) = error else { return XCTFail("\(error)") }
            XCTAssertEqual(detail, "neither a LoRA nor a model of a family this app renders")
        }
    }

    /// A file that ends before its data is said incomplete; a `.gguf` that is none is not spoken of as a safetensors.
    func testACutFileAndAFalseGGUFAreSaidAsWhatTheyAre() async throws {
        let cut = try file("cut.safetensors", ["some.weight": [64, 64]])
        let handle = try XCTUnwrap(FileHandle(forWritingAtPath: cut))
        try handle.truncate(atOffset: try handle.seekToEnd() - 100)
        try handle.close()
        await XCTAssertThrowsErrorAsync(try await ModelImport.recognize(cut)) { error in
            XCTAssertEqual(error as? EngineError, .importRefused(file: "cut.safetensors", detail: ModelImport.incomplete))
        }
        for (name, bytes) in [("noise.gguf", Data(repeating: 0xA7, count: 5000)), ("short.gguf", Data([1, 2]))] {
            let path = root.appendingPathComponent(name)
            try bytes.write(to: path)
            await XCTAssertThrowsErrorAsync(try await ModelImport.recognize(path.path)) { error in
                guard case EngineError.importRefused(_, let detail) = error else { return XCTFail("\(error)") }
                XCTAssertTrue(detail.contains("GGUF") && !detail.contains("safetensors"), detail)
            }
        }
    }

    /// **A shards' index is refused**, even one whose shards make a whole DiT: the import copies one file. A shard alone
    /// lacks its family's tensors, and is refused as what it is not.
    func testAModelInShardsIsRefused() async throws {
        let anima = ModelImport.tensors(of: .anima).sorted { $0.key < $1.key }
        let half = anima.count / 2
        let shards = ["dit-00001-of-00002.safetensors", "dit-00002-of-00002.safetensors"]
        _ = try file(shards[0], Dictionary(uniqueKeysWithValues: anima[..<half].map { ($0.key, $0.value) }))
        _ = try file(shards[1], Dictionary(uniqueKeysWithValues: anima[half...].map { ($0.key, $0.value) }))
        let weightMap = Dictionary(uniqueKeysWithValues: anima.enumerated().map { ($1.key, shards[$0 < half ? 0 : 1]) })
        let index = root.appendingPathComponent("dit.safetensors.index.json")
        try JSONSerialization.data(withJSONObject: ["weight_map": weightMap]).write(to: index)
        XCTAssertEqual(try MapWeights(dit: index.path).keys.count, anima.count, "its shards make the whole DiT")
        await XCTAssertThrowsErrorAsync(try await ModelImport.recognize(index.path)) { error in
            XCTAssertEqual(error as? EngineError, .importRefused(file: "dit.safetensors.index.json",
                                                                 detail: "an import takes one .safetensors or .gguf file, not a model published in shards"))
        }
        await XCTAssertThrowsErrorAsync(try await ModelImport.recognize(root.appendingPathComponent(shards[0]).path)) { error in
            guard case EngineError.importRefused(_, let detail) = error else { return XCTFail("\(error)") }
            XCTAssertTrue(detail.contains("are not in it"), detail)
        }
    }

    /// The library lists what its folders hold: a card of the family's, under the file's name, reading its file —
    /// and removed with it.
    func testTheLibraryListsItsImportedModels() throws {
        let library = Library(root: root.appendingPathComponent("library"))
        let folder = library.importedFolder(.anima)
        try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
        try FileManager.default.copyItem(atPath: try file("my_model.safetensors", ["x": [1]]), toPath: folder + "/my_model.safetensors")
        let card = try XCTUnwrap(library.card("anima/my_model"))
        XCTAssertEqual(card.name, "my model")
        XCTAssertEqual(card.family, .anima)
        XCTAssertTrue(card.isImported)
        XCTAssertEqual(card.license, ModelCard.of(.anima).license)
        XCTAssertEqual(library.cards().map(\.id), ModelCard.allCards.map(\.id) + ["anima/my_model"])
        XCTAssertThrowsError(try ModelImport.remove(ModelCard.of(.anima), in: library))
        try ModelImport.remove(card, in: library)
        XCTAssertNil(library.card("anima/my_model"))
    }

    /// A GGUF holds four axes at most: its converter folds a vision tower's kernel, two axes that follow each other in one.
    func testAKernelFoldedIntoFourAxesIsATextEncodersAlone() {
        let want = ["k": [1152, 3, 2, 16, 16]]
        for have in [[3456, 2, 16, 16], [1152, 6, 16, 16]] {
            XCTAssertEqual(ModelImport.lacking(want, folded: true) { _ in have }, [], "\(have)")
            XCTAssertEqual(ModelImport.lacking(want) { _ in have }, ["k"], "\(have)")
        }
        XCTAssertEqual(ModelImport.lacking(want, folded: true) { _ in [1152, 2, 3, 256] }, ["k"])
    }
}
