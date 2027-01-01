import XCTest
@testable import SiliconedKit

/// **The turbo LoRAs the app offers** (`TurboLoRA`): what each manifest says of its model's, what an installation takes with
/// it and leaves behind, and what a model's kept settings become.
final class TurboLoRATests: XCTestCase {
    private func library() -> Library {
        let root = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("turbo-\(UUID().uuidString)")
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        return Library(root: root)
    }

    /// A file of the published size at its place, sparse.
    private func lay(_ file: PublishedFile, in b: Library) throws {
        let path = b.map(file.place)
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: path, contents: nil)
        XCTAssertEqual(truncate(path, off_t(file.bytes)), 0)
    }

    /// Each one lands among its family's LoRAs, pinned by its sha256, under a name that says steps its model's pipeline
    /// walks, fewer than the model's own; and it is none of the model's files, which an uninstallation removes.
    func testEachIsALoRAOfItsModelInFewerSteps() throws {
        var places = Set<String>()
        for card in ModelCard.allCards {
            guard let t = card.turbo else { continue }
            XCTAssertEqual((t.file.place as NSString).deletingLastPathComponent, "loras/\(card.family.rawValue)", card.id)
            XCTAssertTrue(places.insert(t.file.place).inserted, "\(card.id): a place taken twice")
            guard case .sha256(let hex) = t.file.digest else { XCTFail("\(card.id): no sha256"); continue }
            XCTAssertEqual(hex.count, 64, card.id)
            XCTAssertNotNil(t.recipe.walked(by: card.family), card.id)
            XCTAssertLessThan(t.recipe.steps, card.defaultSteps, card.id)
            XCTAssertEqual(t.recipe.guidance, 1, card.id)
            XCTAssertEqual(t.pages.last, t.file.repository.page("README.md"), card.id)
            XCTAssertFalse(card.family.allFiles.contains { $0.place == t.file.place }, card.id)
        }
        // The models rendered in their publisher's full schedule each have one.
        for card in ModelCard.allCards where card.defaultSteps > StatedRecipe.most { XCTAssertNotNil(card.turbo, card.id) }
    }

    func testAnImportedModelIsOfferedItsFamilys() {
        let imported = ModelCard.imported(id: "moss-image/mine", name: "mine", family: .mossImage, map: "importes/mine")
        XCTAssertEqual(imported.turbo, ModelCard.of(.mossImage).turbo)
    }

    /// Installed with the model when asked, never otherwise; not downloaded again once there; left by an uninstallation.
    func testAnInstallationTakesItOnlyWhenAsked() throws {
        let b = library(), installer = Installer(library: b), card = ModelCard.of(.mossImage)
        let turbo = try XCTUnwrap(card.turbo)
        let plain = installer.plan(card, .int8), with = installer.plan(card, .int8, turbo: true)
        XCTAssertFalse(plain.files.contains(turbo.file))
        XCTAssertEqual(with.files.last, turbo.file)
        XCTAssertEqual(with.bytes, plain.bytes + turbo.file.bytes)
        XCTAssertEqual(installer.turboLeft(card), turbo.file.bytes)
        try lay(turbo.file, in: b)
        XCTAssertEqual(installer.plan(card, .int8, turbo: true).files, plain.files)
        XCTAssertEqual(installer.turboLeft(card), 0)
        try installer.uninstall(card)
        XCTAssertTrue(installer.isPresent(turbo.file))
        XCTAssertFalse(b.legacyFiles().contains { $0.path == b.map(turbo.file.place) })
    }

    /// Nothing is downloaded before the license, the model's, is accepted.
    func testItWaitsForTheLicense() async throws {
        let b = library(), card = ModelCard.of(.mossImage)
        await XCTAssertThrowsErrorAsync(try await Installer(library: b).installTurbo(card)) {
            XCTAssertEqual($0 as? EngineError, .licenseNotAccepted(model: card.id))
        }
        await XCTAssertThrowsErrorAsync(try await Installer(library: b).installTurbo(.of(.zImage))) {
            XCTAssertEqual($0 as? EngineError, .unknownModel(model: "z-image turbo"))
        }
    }

    func testItIsFoundByItsPlaceAmongALendersLoRAs() throws {
        let turbo = try XCTUnwrap(ModelCard.of(.h3).turbo)
        func card(_ path: String) -> LoRACard { LoRACard(path: path, rawName: "x", target: "h3", rank: 64, smallestRank: 64) }
        XCTAssertNotNil(turbo.among([card("/Lender/Siliconed/store/" + turbo.file.place)]))
        XCTAssertNil(turbo.among([card("/Lender/Siliconed/store/loras/h3/other.safetensors")]))
    }

    /// A model the rack does not hold: the LoRA on at 1, the steps and the guidance its own unless the user chose others,
    /// another distilled LoRA off, an ordinary one left as it was.
    func testTheKeptSettingsTakeIt() throws {
        let card = ModelCard.of(.mossImage), turbo = try XCTUnwrap(card.turbo), file = turbo.name + ".safetensors"
        let fresh = KeptSettings.taking(turbo, over: nil, on: card, guidance: 3)
        XCTAssertEqual(fresh.loras, [.init(file: file, strength: 1, on: true)])
        XCTAssertEqual(fresh.steps, 8)
        XCTAssertEqual(fresh.guidance, 1)

        var chosen = fresh
        chosen.loras = [.init(file: "style.safetensors", strength: 0.6, on: true)]
        chosen.steps = 30; chosen.guidance = 4
        let kept = KeptSettings.taking(turbo, over: chosen, on: card, guidance: 3)
        XCTAssertEqual(kept.steps, 30)
        XCTAssertEqual(kept.guidance, 4)
        XCTAssertEqual(kept.loras.map(\.on), [true, true])

        var other = fresh
        other.loras = [.init(file: "moss-4step.safetensors", strength: 1, on: true)]
        other.steps = 4
        let swapped = KeptSettings.taking(turbo, over: other, on: card, guidance: 3)
        XCTAssertEqual(swapped.loras.map(\.on), [false, true])
        XCTAssertEqual(swapped.steps, 8)
        XCTAssertEqual(KeptSettings.taking(turbo, over: swapped, on: card, guidance: 3), swapped, "taken twice")

        XCTAssertNil(KeptSettings.taking(try XCTUnwrap(ModelCard.of(.h3).turbo), over: nil, on: .of(.h3), guidance: nil).guidance)
    }

    func testItCrossesToTheLender() throws {
        let card = ModelCard.of(.mossImage), places = card.places(.int8)
        XCTAssertNotEqual(LicenseDigest.of(card, places: places), LicenseDigest.of(card, places: places, turbo: true))
        let digest = LicenseDigest.of(card, places: places, turbo: true)
        let messages: [SessionMessage] = [
            .libraryAsk(.installTurbo(card.id, digest: nil)), .libraryAsk(.installTurbo(card.id, digest: digest)),
            .libraryAsk(.install(RemoteInstall(model: card.id, stack: .int8, replacing: false, turbo: true, digest: digest))),
            .libraryNews(.job(RemoteLibraryJob(task: .downloadingTurbo(card.id), progress: nil))),
        ]
        for m in messages { XCTAssertEqual(try WireJSON.decode(SessionMessage.self, from: WireJSON.encode(m)), m) }
        XCTAssertFalse(RemoteLibraryRequest.installTurbo(card.id, digest: nil).deletes(downloadsLeft: 9))
        let plan = RemotePlan(stack: .int8, needed: 10, toDownload: 8, fits: true, others: [], releasable: 5, fitsReplacing: false)
        XCTAssertTrue(plan.adding(4, free: 20).fits)
        XCTAssertEqual(plan.adding(4, free: 20).toDownload, 12)
        XCTAssertFalse(plan.adding(12, free: 20).fits)
        XCTAssertTrue(plan.adding(12, free: 20).fitsReplacing)
        XCTAssertFalse(plan.adding(20, free: 20).fitsReplacing)
    }
}
