import Foundation
import Synchronization
import XCTest
@testable import SiliconedKit

/// **Where the library lives, moving it, and the copy renders read** — on small files in a temporary
/// folder, without a byte of weights: a map is a name and a few bytes here.
final class LibraryPlaceTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-place-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        // A read-only folder made by a test must be writable again to go.
        _ = try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: root.appendingPathComponent("locked").path)
        try? FileManager.default.removeItem(at: root)
    }

    private func write(_ path: URL, _ text: String) throws {
        try FileManager.default.createDirectory(at: path.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(text.utf8).write(to: path)
    }

    private func read(_ path: URL) -> String? { (try? Data(contentsOf: path)).map { String(decoding: $0, as: UTF8.self) } }

    /// Where a library keeps Z-Image's small files (tokenizer, VAE).
    private func components(_ b: Library) -> String { b.root.appendingPathComponent("store/composants/\(Family.zImage.rawValue)").path }

    /// This Mac's space with Z-Image installed (its float stack) and its own files beside the models.
    private func space() throws -> Library {
        let local = root.appendingPathComponent("space")
        let b = Library(root: local)
        try write(URL(fileURLWithPath: b.map(ModelCard.zImage.places(.float)[.dit]!)), "dit")
        try write(URL(fileURLWithPath: b.map(ModelCard.zImage.places(.float)[.text]!)), "encoder")
        try write(URL(fileURLWithPath: components(b)).appendingPathComponent("vae.safetensors"), "vae")
        try write(URL(fileURLWithPath: b.map("flat.lora.safetensors")), "lora")
        try write(URL(fileURLWithPath: b.acceptedLicensesFile), "{}")
        try write(b.local.appendingPathComponent("cache/kv/a.kv"), "kv")
        return b
    }

    // ── moving ─────────────────────────────────────────────────────────────────────────────────

    /// **The models go, this Mac's own files stay**, and the space follows the library there: same
    /// bytes, same dates, the old place emptied but for the licenses and the cache.
    func testAMovedLibraryIsFollowedAndTheMachineFilesStay() async throws {
        let b = try space()
        let original = try FileManager.default.attributesOfItem(atPath: b.map(ModelCard.zImage.places(.float)[.dit]!))[.modificationDate] as? Date
        let destination = LibraryMove.destination(in: root.appendingPathComponent("disk"))
        XCTAssertEqual(destination.lastPathComponent, "Siliconed")
        let moved = try await LibraryMove.move(b, to: destination)

        XCTAssertEqual(moved.root.path, destination.path)
        XCTAssertEqual(moved.local.path, b.local.path)
        XCTAssertEqual(Library.placed(in: b.local).root.path, destination.path)
        XCTAssertEqual(read(URL(fileURLWithPath: moved.map(ModelCard.zImage.places(.float)[.dit]!))), "dit")
        XCTAssertEqual(read(URL(fileURLWithPath: moved.map("flat.lora.safetensors"))), "lora")
        let copied = try FileManager.default.attributesOfItem(atPath: moved.map(ModelCard.zImage.places(.float)[.dit]!))[.modificationDate] as? Date
        XCTAssertEqual(copied, original)
        XCTAssertFalse(FileManager.default.fileExists(atPath: b.map(ModelCard.zImage.places(.float)[.dit]!)))
        XCTAssertFalse(FileManager.default.fileExists(atPath: components(b)))
        XCTAssertFalse(FileManager.default.fileExists(atPath: destination.appendingPathComponent(".moving").path))
        // This Mac's files: where they were, and where the moved library looks for them.
        XCTAssertEqual(moved.acceptedLicensesFile, b.acceptedLicensesFile)
        XCTAssertEqual(moved.socket, b.socket)
        for kept in [b.acceptedLicensesFile, b.local.appendingPathComponent("cache/kv/a.kv").path] {
            XCTAssertTrue(FileManager.default.fileExists(atPath: kept), kept)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: destination.appendingPathComponent("store/profil.json").path))
        XCTAssertTrue(moved.isElsewhere)
        XCTAssertTrue(moved.isReachable)
    }

    /// **The rack's settings and the presets are this Mac's**: a move leaves them where they are, and the way back finds those
    /// written since, never the ones of before.
    func testAMoveLeavesTheRacksSettingsAndThePresets() async throws {
        let b = try space()
        try b.keep(KeptForm(model: "before"))
        try write(URL(fileURLWithPath: b.presetsFile), "before")
        let away = try await LibraryMove.move(b, to: LibraryMove.destination(in: root.appendingPathComponent("disk")))
        XCTAssertEqual(away.keptForm().model, "before")
        XCTAssertEqual(read(URL(fileURLWithPath: away.presetsFile)), "before")
        try away.keep(KeptForm(model: "since"))
        try write(URL(fileURLWithPath: away.presetsFile), "since")
        let home = try await LibraryMove.move(away, to: away.local)
        XCTAssertEqual(home.keptForm().model, "since")
        XCTAssertEqual(read(URL(fileURLWithPath: home.presetsFile)), "since")
    }

    /// **What an earlier version moved away comes back at launch**, where this Mac has none of its own: nothing written since is
    /// replaced, nothing leaves the other disk, and a folder that is another app's space keeps its own.
    func testTheSettingsMovedAwayComeBackAtLaunch() throws {
        let local = root.appendingPathComponent("space"), disk = root.appendingPathComponent("disk/Siliconed")
        try write(disk.appendingPathComponent("store/a.safetensors"), "dit")
        try write(disk.appendingPathComponent("kept-settings.json"), "gone")
        try write(disk.appendingPathComponent("presets.json"), "gone")
        try write(local.appendingPathComponent("library-location"), disk.path + "\n")
        try write(local.appendingPathComponent("presets.json"), "since")
        let b = Library.placed(in: local)
        // The licenses beside them: the space of an app, whose settings are its own.
        try write(disk.appendingPathComponent("accepted-licenses.json"), "{}")
        b.recallStrayed()
        XCTAssertNil(read(URL(fileURLWithPath: b.keptSettingsFile)))
        try FileManager.default.removeItem(at: disk.appendingPathComponent("accepted-licenses.json"))
        b.recallStrayed()
        XCTAssertEqual(read(URL(fileURLWithPath: b.keptSettingsFile)), "gone")
        XCTAssertEqual(read(URL(fileURLWithPath: b.presetsFile)), "since")
        XCTAssertEqual(read(disk.appendingPathComponent("kept-settings.json")), "gone")
        // This Mac's own library: nothing to bring.
        try Library(root: local).keep(KeptForm(model: "mine"))
        Library(root: local).recallStrayed()
        XCTAssertEqual(Library(root: local).keptForm().model, "mine")
    }

    /// **Every file the code places under `local` is one a move leaves there**: read in the sources, so that the next one
    /// written is not forgotten.
    func testEveryFileOfThisMacIsOneAMoveLeaves() throws {
        let sources = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../Sources").standardizedFileURL
        let files = (FileManager.default.enumerator(at: sources, includingPropertiesForKeys: nil)?.compactMap { $0 as? URL } ?? [])
            .filter { $0.pathExtension == "swift" }
        XCTAssertGreaterThan(files.count, 100)
        let placed = try NSRegularExpression(pattern: #"\blocal\.append\w*\((?:path: |component: )?([^,)]+)"#)
        var names: Set<String> = []
        for file in files {
            let text = try String(contentsOf: file, encoding: .utf8)
            for m in placed.matches(in: text, range: NSRange(text.startIndex..., in: text)) {
                let said = (text as NSString).substring(with: m.range(at: 1))
                switch said {
                case "locationName": names.insert(Library.locationName)
                case "strayedName": names.formUnion(Library.strayed)
                default: names.insert(String(said.trimmingCharacters(in: ["\""]).split(separator: "/")[0]))
                }
            }
        }
        XCTAssertTrue(names.isSuperset(of: ["engine", "kept-settings.json", Library.locationName]), "\(names)")
        XCTAssertEqual(names.subtracting(Library.machineFiles), [])
    }

    /// **A dry run moves nothing and says what a move would carry** (`silicontrol library move` without `--yes`): the files, their bytes, the room —
    /// and refuses what the move refuses.
    func testAPlanCountsWhatAMoveCarriesAndTouchesNothing() throws {
        let b = try space()
        let destination = LibraryMove.destination(in: root.appendingPathComponent("disk"))
        let plan = try LibraryMove.plan(b, to: destination)
        XCTAssertFalse(plan.pending.isEmpty)
        XCTAssertEqual(plan.bytes, plan.pending.reduce(0) { $0 + Library.size(b.root.appendingPathComponent($1).path) })
        XCTAssertNotNil(plan.room)
        XCTAssertFalse(FileManager.default.fileExists(atPath: destination.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: b.map(ModelCard.zImage.places(.float)[.dit]!)))
        XCTAssertThrowsError(try LibraryMove.plan(b, to: b.root.appendingPathComponent("store/inside"))) {
            guard case .libraryRefused(_, .sameLibrary) = $0 as? EngineError else { return XCTFail("\($0)") }
        }
    }

    /// **Back to this Mac**: the location file goes, and so does the emptied folder on the other disk.
    func testALibraryMovedBackComesHome() async throws {
        let b = try space()
        let away = try await LibraryMove.move(b, to: LibraryMove.destination(in: root.appendingPathComponent("disk")))
        let home = try await LibraryMove.move(away, to: away.local)
        XCTAssertEqual(home.root.path, b.local.path)
        XCTAssertFalse(home.isElsewhere)
        XCTAssertEqual(Library.placed(in: b.local).root.path, b.local.path)
        XCTAssertFalse(FileManager.default.fileExists(atPath: b.local.appendingPathComponent("library-location").path))
        XCTAssertEqual(read(URL(fileURLWithPath: home.map(ModelCard.zImage.places(.float)[.dit]!))), "dit")
        XCTAssertFalse(FileManager.default.fileExists(atPath: away.root.path))
    }

    /// **A move removes only what it carried**: a file of the user's that came beside the library, their folders, a file changed
    /// since its copy stay in the old place; what a stopped download left in the store goes.
    func testAMoveRemovesOnlyWhatItCarried() async throws {
        let b = try space()
        let away = try await LibraryMove.move(b, to: LibraryMove.destination(in: root.appendingPathComponent("disk")))
        let (cache, engine) = (away.root.appendingPathComponent("cache/mine.txt"), away.root.appendingPathComponent("engine/mine.txt"))
        try write(cache, "mine")
        try write(engine, "mine")
        try write(away.root.appendingPathComponent("store/half.safetensors.partiel"), "half")
        let late = away.root.appendingPathComponent("late.txt")
        let home = try await LibraryMove.move(away, to: away.local) { _ in
            if !FileManager.default.fileExists(atPath: late.path) { try? Data("late".utf8).write(to: late) }
        }
        XCTAssertEqual(read(URL(fileURLWithPath: home.map(ModelCard.zImage.places(.float)[.dit]!))), "dit")
        for (file, text) in [(cache, "mine"), (engine, "mine"), (late, "late")] { XCTAssertEqual(read(file), text, file.path) }
        XCTAssertFalse(FileManager.default.fileExists(atPath: away.root.appendingPathComponent("store").path))
    }

    /// **A library that holds nothing moves too**: its `store/` is there at the end, without which it would be said absent, its disk
    /// plugged in and no way back.
    func testAnEmptyLibraryIsReachableWhereItMoved() async throws {
        let b = Library(root: root.appendingPathComponent("space"))
        try FileManager.default.createDirectory(at: b.root.appendingPathComponent("store"), withIntermediateDirectories: true)
        let away = try await LibraryMove.move(b, to: LibraryMove.destination(in: root.appendingPathComponent("disk")))
        XCTAssertTrue(away.isReachable)
        XCTAssertTrue(Library.placed(in: b.local).isReachable)
        let home = try await LibraryMove.move(away, to: away.local)
        XCTAssertFalse(home.isElsewhere)
        XCTAssertTrue(home.isReachable)
        XCTAssertFalse(FileManager.default.fileExists(atPath: away.root.path))
    }

    /// **A library opened amid the user's files leaves without them**: nor carried, nor removed. What waits for its import goes along.
    func testAMoveLeavesTheUsersFilesBesideTheStore() async throws {
        let b = try space()
        let away = try await LibraryMove.move(b, to: LibraryMove.destination(in: root.appendingPathComponent("disk")))
        let photo = away.root.appendingPathComponent("mes-photos/a.jpg")
        try write(photo, "photo")
        try write(UploadStore.directory(in: away).appendingPathComponent("hub-a--b-0123/whole.safetensors"), "whole")
        XCTAssertFalse(try LibraryMove.plan(away, to: away.local).pending.contains { $0.hasPrefix("mes-photos") })
        let home = try await LibraryMove.move(away, to: away.local)
        XCTAssertEqual(read(photo), "photo")
        XCTAssertFalse(FileManager.default.fileExists(atPath: home.root.appendingPathComponent("mes-photos").path))
        XCTAssertEqual(read(UploadStore.directory(in: home).appendingPathComponent("hub-a--b-0123/whole.safetensors")), "whole")
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: away.root.path), ["mes-photos"])
    }

    /// What a download from the Hub left half-written goes with the old place, as the store's: no one would see it there. Another
    /// Mac's upload is not of it.
    func testAMoveRemovesWhatAHubDownloadLeftHalfWritten() async throws {
        let b = try space()
        let away = try await LibraryMove.move(b, to: LibraryMove.destination(in: root.appendingPathComponent("disk")))
        let waiting = UploadStore.directory(in: away), hub = waiting.appendingPathComponent("hub-a--b-0123"), sent = waiting.appendingPathComponent("0F-sent.partiel")
        try write(hub.appendingPathComponent("model.safetensors.partiel"), "half")
        try write(sent, "sent")
        _ = try await LibraryMove.move(away, to: away.local)
        XCTAssertFalse(FileManager.default.fileExists(atPath: hub.path))
        XCTAssertEqual(read(sent), "sent")
    }

    /// A linked file is carried as what it points to; the link goes, what it points to stays.
    func testAMoveRemovesALinkNeverWhatItPointsTo() async throws {
        let b = try space()
        let away = try await LibraryMove.move(b, to: LibraryMove.destination(in: root.appendingPathComponent("disk")))
        let (elsewhere, folder) = (root.appendingPathComponent("hub/blob"), root.appendingPathComponent("hub/tree"))
        try write(elsewhere, "blob")
        try write(folder.appendingPathComponent("deep.safetensors"), "deep")
        let fm = FileManager.default
        try fm.createSymbolicLink(at: away.root.appendingPathComponent("store/linked.safetensors"), withDestinationURL: elsewhere)
        try fm.createSymbolicLink(at: away.root.appendingPathComponent("store/tree"), withDestinationURL: folder)
        let home = try await LibraryMove.move(away, to: away.local)
        XCTAssertEqual(read(home.root.appendingPathComponent("store/linked.safetensors")), "blob")
        XCTAssertEqual(read(home.root.appendingPathComponent("store/tree/deep.safetensors")), "deep")
        XCTAssertEqual(read(elsewhere), "blob")
        XCTAssertEqual(read(folder.appendingPathComponent("deep.safetensors")), "deep")
        XCTAssertFalse(fm.fileExists(atPath: away.root.path))
    }

    /// **Refused before the first byte**: into the library itself, over another library's models, a
    /// folder that cannot be written to.
    func testAMoveIsRefusedIntoItselfOverAnotherLibraryOrReadOnly() async throws {
        let b = try space()
        await XCTAssertThrowsErrorAsync(try await LibraryMove.move(b, to: b.root.appendingPathComponent("store/inside"))) {
            XCTAssertEqual(($0 as? EngineError)?.code, "library_refused")
            guard case .libraryRefused(_, .sameLibrary) = $0 as? EngineError else { return XCTFail("\($0)") }
        }
        let other = root.appendingPathComponent("other/Siliconed")
        try write(other.appendingPathComponent("store/someone.safetensors"), "x")
        await XCTAssertThrowsErrorAsync(try await LibraryMove.move(b, to: other)) {
            guard case .libraryRefused(_, .alreadyALibrary) = $0 as? EngineError else { return XCTFail("\($0)") }
        }
        let locked = root.appendingPathComponent("locked")
        try FileManager.default.createDirectory(at: locked, withIntermediateDirectories: true)
        try FileManager.default.setAttributes([.posixPermissions: 0o555], ofItemAtPath: locked.path)
        await XCTAssertThrowsErrorAsync(try await LibraryMove.move(b, to: locked.appendingPathComponent("Siliconed"))) {
            guard case .libraryRefused(_, .readOnly) = $0 as? EngineError else { return XCTFail("\($0)") }
        }
        // Nothing moved, nothing switched.
        XCTAssertEqual(Library.placed(in: b.local).root.path, b.local.path)
        XCTAssertEqual(read(URL(fileURLWithPath: b.map(ModelCard.zImage.places(.float)[.dit]!))), "dit")
    }

    /// **Stopped, the library is the old one, untouched**; started again in the same folder, the move
    /// is recognized as its own (`.moving`) and ends.
    func testAStoppedMoveLeavesTheLibraryAndResumes() async throws {
        let b = try space()
        let destination = LibraryMove.destination(in: root.appendingPathComponent("disk"))
        let stop = Cancellation()
        stop.cancel()
        await XCTAssertThrowsErrorAsync(try await LibraryMove.move(b, to: destination, cancellation: stop)) {
            XCTAssertEqual($0 as? EngineError, .cancelled)
        }
        XCTAssertEqual(Library.placed(in: b.local).root.path, b.local.path)
        XCTAssertEqual(read(URL(fileURLWithPath: b.map(ModelCard.zImage.places(.float)[.dit]!))), "dit")
        XCTAssertTrue(FileManager.default.fileExists(atPath: destination.appendingPathComponent(".moving").path))
        // A file already there with the original's size and date is kept, not copied again.
        let first = LibraryMove.files(of: b)[0]
        try FileManager.default.createDirectory(at: destination.appendingPathComponent(first).deletingLastPathComponent(),
                                                withIntermediateDirectories: true)
        try FileCopy.copy(b.root.appendingPathComponent(first).path, destination.appendingPathComponent(first).path,
                          hashed: false, cancellation: nil) { _ in }
        let moved = try await LibraryMove.move(b, to: destination)
        XCTAssertEqual(read(URL(fileURLWithPath: moved.map(ModelCard.zImage.places(.float)[.text]!))), "encoder")
    }

    /// A move carries neither this Mac's files nor what a crash left half-written.
    func testAMoveCarriesNeitherTheMachineFilesNorPartials() throws {
        let b = try space()
        try write(URL(fileURLWithPath: b.map("half.safetensors.partiel")), "half")
        let files = LibraryMove.files(of: b)
        XCTAssertTrue(files.contains("store/" + ModelCard.zImage.places(.float)[.dit]!))
        XCTAssertFalse(files.contains { $0.hasSuffix(".partiel") || $0.hasPrefix("cache/") || $0 == "store/profil.json"
            || $0 == "accepted-licenses.json" }, "\(files)")
    }

    /// **A library made of links moves what they reach and leaves the targets alone**: a `store/` that
    /// is a link, or one whose map and components are links, arrives as files; the old place loses its
    /// links, never the files they pointed to.
    func testALibraryOfLinksMovesWhatTheLinksReach() async throws {
        let fm = FileManager.default
        let b = try space()
        let targets = [b.map(ModelCard.zImage.places(.float)[.dit]!), b.map(ModelCard.zImage.places(.float)[.text]!),
                       components(b) + "/vae.safetensors"]
        // A whole store linked.
        let whole = Library(root: root.appendingPathComponent("whole"))
        try fm.createDirectory(at: whole.root, withIntermediateDirectories: true)
        try fm.createSymbolicLink(atPath: whole.root.appendingPathComponent("store").path,
                                  withDestinationPath: b.root.appendingPathComponent("store").path)
        // A store of links: a map, and the components' folder (the text encoder's shards live there).
        let parts = Library(root: root.appendingPathComponent("parts"))
        try fm.createDirectory(at: parts.root.appendingPathComponent("store"), withIntermediateDirectories: true)
        try fm.createSymbolicLink(atPath: parts.map(ModelCard.zImage.places(.float)[.dit]!), withDestinationPath: b.map(ModelCard.zImage.places(.float)[.dit]!))
        try fm.createSymbolicLink(atPath: parts.root.appendingPathComponent("store/composants").path,
                                  withDestinationPath: b.root.appendingPathComponent("store/composants").path)

        for (source, name) in [(whole, "a"), (parts, "b")] {
            XCTAssertEqual(LibraryMove.files(of: source).filter { !$0.contains("lora") }.count, 3, "\(LibraryMove.files(of: source))")
            let plan = try LibraryMove.plan(source, to: root.appendingPathComponent("disk-\(name)/Siliconed"))
            XCTAssertEqual(plan.bytes, LibraryMove.files(of: source).reduce(0) { $0 + Library.size(source.root.appendingPathComponent($1).path) })
            let moved = try await LibraryMove.move(source, to: root.appendingPathComponent("disk-\(name)/Siliconed"))
            XCTAssertEqual(read(URL(fileURLWithPath: moved.map(ModelCard.zImage.places(.float)[.dit]!))), "dit")
            XCTAssertEqual(read(URL(fileURLWithPath: moved.components(.zImage) + "/vae.safetensors")), "vae")
            XCTAssertNil(try? fm.destinationOfSymbolicLink(atPath: moved.map(ModelCard.zImage.places(.float)[.dit]!)), "a file, not a link")
            XCTAssertNil(try? fm.destinationOfSymbolicLink(atPath: moved.root.appendingPathComponent("store").path))
            XCTAssertFalse(fm.fileExists(atPath: source.map(ModelCard.zImage.places(.float)[.dit]!)), "the old place emptied of its links")
            for t in targets { XCTAssertTrue(fm.fileExists(atPath: t), "the target stays: \(t)") }
        }
    }

    // ── opening, an absent disk ────────────────────────────────────────────────────────────────

    /// A folder with a library opens (itself, or its `Siliconed` subfolder); one without is refused;
    /// « this Mac's library » undoes the opening, nothing moved.
    func testOpeningAndGoingBackToThisMacsLibrary() throws {
        let b = try space()
        let elsewhere = root.appendingPathComponent("disk/Siliconed")
        try write(elsewhere.appendingPathComponent("store/other.safetensors"), "x")
        XCTAssertThrowsError(try b.opening(root.appendingPathComponent("disk/empty"))) {
            guard case .libraryRefused(_, .notALibrary) = $0 as? EngineError else { return XCTFail("\($0)") }
        }
        let opened = try b.opening(root.appendingPathComponent("disk"))
        XCTAssertEqual(opened.root.path, elsewhere.path)
        XCTAssertEqual(Library.placed(in: b.local).root.path, opened.root.path)
        let back = try opened.useLocal()
        XCTAssertEqual(back.root.path, b.local.path)
        XCTAssertEqual(Library.placed(in: b.local).root.path, b.local.path)
        XCTAssertEqual(read(elsewhere.appendingPathComponent("store/other.safetensors")), "x")
    }

    /// **A disk that is not there is said, never replaced**: the library stays where it is, named by its disk.
    func testAnAbsentDiskIsSaid() throws {
        let local = root.appendingPathComponent("space")
        let disk = "NoSuchDisk-\(UUID().uuidString.prefix(8))"
        try write(local.appendingPathComponent("library-location"), "/Volumes/\(disk)/Siliconed\n")
        let b = Library.placed(in: local)
        XCTAssertEqual(b.root.path, "/Volumes/\(disk)/Siliconed")
        XCTAssertFalse(b.isReachable)
        XCTAssertEqual(b.volumeName, disk)
        XCTAssertThrowsError(try b.checkReachable()) {
            XCTAssertEqual($0 as? EngineError, .libraryAbsent(path: "/Volumes/\(disk)/Siliconed", volume: disk))
        }
        // This Mac's own library is always there, even empty.
        XCTAssertTrue(Library(root: root.appendingPathComponent("nothing-yet")).isReachable)
    }

    // ── the working copy ───────────────────────────────────────────────────────────────────────
}
