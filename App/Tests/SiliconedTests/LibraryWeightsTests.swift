import XCTest
@testable import SiliconedKit

/// **The library holds files, each a component in a format** (`Library.weights`): several formats of a component side by
/// side, one of them chosen, any mix ready to render, a file removed alone.
final class LibraryWeightsTests: XCTestCase {
    private var root: URL!
    private var library: Library { Library(root: root) }

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-weights-\(UUID())")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("store"), withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: root) }

    /// A file of its pinned size, a hole but for a safetensors header of one matrix in `dtype`.
    private func lay(_ file: PublishedFile, _ dtype: String) throws {
        let path = library.map(file.place), width = ["I8": 1, "BF16": 2][dtype]!
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        let header = Data(#"{"w":{"dtype":"\#(dtype)","shape":[8,8],"data_offsets":[0,\#(64 * width)]}}"#.utf8)
        try (withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) } + header).write(to: URL(fileURLWithPath: path))
        XCTAssertEqual(truncate(path, off_t(file.bytes)), 0)
    }

    private func lay(_ f: ModelCard, _ c: Component, _ stack: Stack) throws {
        for file in try XCTUnwrap(f.weights(c).first { $0.place == f.places(stack)[c] }).files { try lay(file, stack == .int8 ? "I8" : "BF16") }
    }

    /// Krea 2 with both encoders and both DiTs: the int8 ones first, then those chosen, component by component.
    func testEachComponentIsChosenAlone() throws {
        let f = ModelCard.krea2, int8 = f.places(.int8), float = f.places(.float)
        for file in f.common { try lay(file, "I8") }
        try lay(f, .vae, .float)
        try lay(f, .dit, .int8)
        XCTAssertFalse(library.isReady(f), "no text encoder yet")
        try lay(f, .text, .float)
        XCTAssertTrue(library.isReady(f), "a mix renders")
        XCTAssertNil(library.stack(of: f))
        XCTAssertNil(f.missing(in: library))
        XCTAssertEqual(Installer(library: library).installed(f), [], "no stack whole")
        XCTAssertEqual(WeightFormat.read(at: library.map(library.weights(f, .text))), .bf16)

        try lay(f, .text, .int8)
        try lay(f, .dit, .float)
        XCTAssertEqual(library.present(f, .text).count, 2)
        XCTAssertEqual(library.places(f), int8, "none chosen: int8 first")
        try library.choose(f, [.text: XCTUnwrap(float[.text])])
        XCTAssertEqual(library.weights(f, .text), float[.text])
        XCTAssertEqual(library.weights(f, .dit), int8[.dit], "the others keep theirs")
        XCTAssertNil(library.stack(of: f))
        try library.choose(f, float)
        XCTAssertEqual(library.stack(of: f), .float)
    }

    /// **A render names its files** (`Request.weights`): read in place of the library's choice, which it leaves as it is; one
    /// gone is refused by its path, never replaced. A file is designated by its name, its stem or a format it alone is in.
    func testARenderNamesItsFiles() throws {
        let f = ModelCard.krea2, int8 = f.places(.int8), float = f.places(.float)
        for file in f.common { try lay(file, "I8") }
        for stack in Stack.allCases { for c in Component.allCases { try lay(f, c, stack) } }
        try library.choose(f, int8)
        let mixed = try library.places(f, naming: [.text: XCTUnwrap(float[.text])])
        XCTAssertEqual(mixed, int8.merging([.text: float[.text]!]) { _, new in new })
        XCTAssertEqual(library.places(f), int8)
        XCTAssertEqual(WeightFormats.read(mixed, in: library).text, .bf16)
        XCTAssertThrowsError(try library.places(f, naming: [.vae: "importes/krea2/vae/gone.safetensors"])) {
            XCTAssertEqual($0 as? EngineError, .fileMissing(path: library.map("importes/krea2/vae/gone.safetensors")))
        }
        let choices = library.choices(f)
        XCTAssertEqual(choices.chosen.map(\.place), Component.allCases.map { int8[$0]! })
        XCTAssertEqual(choices.formats, WeightFormats.read(card: f, in: library))
        for word in ["bf16", float[.dit]!, String(float[.dit]!.dropLast(12)).uppercased()] {
            XCTAssertEqual(choices.files(word, .dit).map(\.place), [float[.dit]!], word)
        }
        XCTAssertEqual(choices.files("fp8", .dit), [])
    }

    /// **An installation chooses its files once they are whole**: failed, the renders read what they read before, by choice (a VAE the
    /// user imported) or by default, whatever it brought meanwhile; done, they read its stack.
    func testAFailedInstallationLeavesTheChoice() async throws {
        let f = ModelCard.krea2, int8 = f.places(.int8), float = f.places(.float)
        for file in f.common { try lay(file, "BF16") }
        for c in Component.allCases { try lay(f, c, .float) }
        let mine = "importes/anima/vae/mine.safetensors"
        try write(ModelImport.tensors(of: .krea2, .vae), to: mine)
        try library.choose(f, [.vae: mine])
        try library.acceptLicense(f)
        let before = library.places(f)
        XCTAssertEqual(before, float.merging([.vae: mine]) { _, new in new })

        var installer = Installer(library: library)
        installer.journal = { _ in }
        // Its first file is being downloaded elsewhere: it fails before any request.
        let first = try XCTUnwrap(installer.plan(f, .int8).files.first)
        let held = try Downloader.hold(Downloader.partial(library.map(first.place)), label: first.label)
        await XCTAssertThrowsErrorAsync(try await installer.install(f, stack: .int8)) {
            XCTAssertEqual($0 as? EngineError, .downloadInProgress(file: first.label))
        }
        close(held)
        XCTAssertEqual(library.places(f), before)
        // What it would have brought before it stopped: int8, which the default takes first.
        try lay(f, .text, .int8)
        XCTAssertEqual(library.places(f), before)

        try lay(f, .dit, .int8)
        try await installer.install(f, stack: .int8)
        XCTAssertEqual(library.places(f), int8)
    }

    /// Making room for a stack removes the others, never what the user chose: the VAE they imported is still the one read.
    func testMakingRoomKeepsTheChoice() throws {
        let f = ModelCard.krea2, installer = Installer(library: library)
        for file in f.common { try lay(file, "BF16") }
        for c in Component.allCases { try lay(f, c, .float) }
        let mine = "importes/anima/vae/mine.safetensors"
        try write(ModelImport.tensors(of: .krea2, .vae), to: mine)
        try library.choose(f, [.vae: mine])
        try installer.uninstall(f, stack: .float, keeping: .int8)
        XCTAssertEqual(library.present(f, .vae).count, 2)
        XCTAssertEqual(library.weights(f, .vae), mine)
    }

    /// A safetensors file of `tensors`, in bf16, without its bytes.
    private func write(_ tensors: [String: [Int]], to place: String) throws {
        var at = 0, header: [String: Any] = [:]
        for (name, shape) in tensors.sorted(by: { $0.key < $1.key }) {
            let bytes = shape.reduce(2, *)
            header[name] = ["dtype": "BF16", "shape": shape, "data_offsets": [at, at + bytes]]
            at += bytes
        }
        let json = try JSONSerialization.data(withJSONObject: header), path = library.map(place)
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        try (withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json).write(to: URL(fileURLWithPath: path))
        XCTAssertEqual(truncate(path, off_t(8 + json.count + at)), 0)
    }

    /// One file goes, the family still renders with the other; the common files go with the last DiT.
    func testAFileIsRemovedAlone() throws {
        let f = ModelCard.krea2, int8 = f.places(.int8), float = f.places(.float), installer = Installer(library: library)
        for file in f.common { try lay(file, "I8") }
        for stack in Stack.allCases { for c in Component.allCases { try lay(f, c, stack) } }
        try library.choose(f, float)
        try installer.uninstall(f, weights: [XCTUnwrap(float[.text])])
        XCTAssertEqual(library.weights(f, .text), int8[.text], "the one left")
        XCTAssertTrue(library.isReady(f))
        try installer.uninstall(f, weights: [XCTUnwrap(float[.dit])])
        XCTAssertTrue(f.common.allSatisfy(installer.isPresent))
        try installer.uninstall(f, weights: [XCTUnwrap(int8[.dit])])
        XCTAssertFalse(f.common.contains(where: installer.isPresent), "gone with the last DiT")
        XCTAssertEqual(library.present(f, .text).map(\.place), [int8[.text]])
        XCTAssertFalse(library.isReady(f))
    }

    /// **Two models of a family choose their DiT apart, their text encoder together**, and the last keeps what the first leaves.
    func testTwoModelsOfAFamilyShareTheirEncoder() throws {
        let sft = ModelCard.mossImage, base = try XCTUnwrap(ModelCard.withID("moss-image-base")), installer = Installer(library: library)
        for file in sft.common { try lay(file, "I8") }
        for stack in Stack.allCases { for c in Component.allCases { try lay(sft, c, stack) } }
        XCTAssertTrue(library.isReady(sft))
        XCTAssertFalse(library.isReady(base), "its DiT is not there")
        XCTAssertEqual(installer.missing(base, .int8).map(\.place), [base.places(.int8)[.dit]], "nothing the other brought")
        XCTAssertFalse(library.part(base).present, "the encoder the other brought is no installation of it begun")
        for stack in Stack.allCases { try lay(base, .dit, stack) }

        try library.choose(sft, sft.places(.int8))
        try library.choose(base, [.dit: XCTUnwrap(base.places(.float)[.dit])])
        XCTAssertEqual(library.places(sft), sft.places(.int8))
        XCTAssertEqual(library.weights(base, .dit), base.places(.float)[.dit])
        XCTAssertEqual(library.weights(base, .text), sft.places(.int8)[.text])
        try library.choose(base, base.places(.float))
        XCTAssertEqual(library.stack(of: base), .float)
        XCTAssertEqual(library.weights(sft, .dit), sft.places(.int8)[.dit], "the other's DiT is its own choice")
        XCTAssertEqual(library.weights(sft, .text), sft.places(.float)[.text], "the encoder is the family's")

        try installer.uninstall(sft)
        XCTAssertFalse(library.isReady(sft))
        XCTAssertEqual(library.present(sft, .dit), [])
        XCTAssertTrue(library.isReady(base))
        XCTAssertEqual(library.stack(of: base), .float)
        XCTAssertEqual(installer.installed(base), [.float, .int8])
        try installer.uninstall(base)
        XCTAssertEqual(Library.regularFiles(under: root.appendingPathComponent("store").path).count, 0)
    }

    /// The version aimed at by the apps up to 0.35 is read no more, and leaves at the first choice.
    func testTheFormerVersionRecordIsDropped() throws {
        let f = ModelCard.krea2, former = library.components(f.family) + "/variant"
        try FileManager.default.createDirectory(atPath: library.components(f.family), withIntermediateDirectories: true)
        try Data("standard".utf8).write(to: URL(fileURLWithPath: former))
        XCTAssertTrue(library.legacyFiles().isEmpty)
        try library.choose(f, f.places(.int8))
        XCTAssertFalse(FileManager.default.fileExists(atPath: former))
    }
}
