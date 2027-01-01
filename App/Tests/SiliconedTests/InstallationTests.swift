import CryptoKit
import Synchronization
import XCTest
@testable import SiliconedKit

/// **An installation is a download of pinned published files** (`Installer`, `Downloader`) — on a temporary library
/// and sparse files of the pinned sizes: no byte of weights, no network.
final class InstallationTests: XCTestCase {
    private var root: URL!
    private var library: Library { Library(root: root) }

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-install-\(UUID())")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("store"), withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: root) }

    /// A file of `bytes` bytes that takes no room: a hole.
    private func lay(_ path: String, bytes: Int) throws {
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        let fd = open(path, O_RDWR | O_CREAT, 0o644)
        XCTAssertTrue(fd >= 0 && ftruncate(fd, off_t(bytes)) == 0, path)
        close(fd)
    }

    private func lay(_ family: ModelCard, _ v: Stack) throws {
        for file in family.files(v) { try lay(library.map(file.place), bytes: file.bytes) }
    }

    // ── the recipe ─────────────────────────────────────────────────────────────────────────────

    /// Every file of every version is pinned whole: a commit, a size, a digest of its kind, a place inside the store.
    func testEveryPublishedFileIsPinned() {
        let hex = Set("0123456789abcdef")
        for family in ModelCard.allCards {
            // The float stack is declared only where its bf16 has a Mac to run on.
            XCTAssertTrue(family.stacks.contains(.int8), "\(family.id)")
            for v in family.stacks {
                let files = family.files(v)
                XCTAssertFalse(files.isEmpty, "\(family.id) \(v)")
                XCTAssertEqual(Set(files.map(\.place)).count, files.count, "\(family.id) \(v): one file a place")
                for file in files {
                    XCTAssertTrue(file.repository.revision.count == 40 && file.repository.revision.allSatisfy(hex.contains), file.label)
                    XCTAssertGreaterThan(file.bytes, 0, file.label)
                    switch file.digest {
                    case .sha256(let d): XCTAssertTrue(d.count == 64 && d.allSatisfy(hex.contains), file.label)
                    case .gitBlob(let d):
                        XCTAssertTrue(d.count == 40 && d.allSatisfy(hex.contains), file.label)
                        XCTAssertLessThan(file.bytes, Downloader.chunkedFrom, "\(file.label): a git blob comes in one request")
                    }
                    XCTAssertFalse(file.place.hasPrefix("/") || file.place.contains(".."), file.place)
                    // A generic name lives in the folder of a family that publishes it, its own or the one it shares the file
                    // with, the same bytes; only a name that tells its model apart at the top.
                    let owner = Family.allCases.first { file.place.hasPrefix("composants/\($0.rawValue)/") }
                    XCTAssertTrue(!file.place.contains("/") || owner != nil, file.place)
                    if let owner, owner != family.family {
                        let theirs = ModelCard.allCards.filter { $0.family == owner }.flatMap { c in c.stacks.flatMap(c.files) }.first { $0.place == file.place }
                        XCTAssertEqual(theirs?.digest, file.digest, "\(file.place): not \(owner.rawValue)'s own file")
                        XCTAssertEqual(theirs?.bytes, file.bytes, file.place)
                    }
                    XCTAssertEqual(file.repository.url(file.path).absoluteString,
                                   "https://huggingface.co/\(file.repository.name)/resolve/\(file.repository.revision)/\(file.path.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed)!)")
                }
            }
        }
    }

    /// **What an installation lays down is what the model asks for**: with a version's files in place — and nothing
    /// else — the family is installed, the render reads that version, and its model builds.
    func testAnInstalledVersionBuildsItsModel() throws {
        for family in ModelCard.allCards {
            for v in family.stacks {
                try? FileManager.default.removeItem(at: root.appendingPathComponent("store"))
                let installer = Installer(library: library)
                XCTAssertFalse(installer.isInstalled(family, v))
                XCTAssertNotNil(family.missing(in: library), "\(family.id) \(v): nothing there yet")
                try lay(family, v)
                XCTAssertTrue(installer.isInstalled(family, v), "\(family.id) \(v)")
                XCTAssertEqual(installer.installed(family), [v])
                XCTAssertTrue(library.isReady(family))
                XCTAssertEqual(library.stack(of: family), v)
                XCTAssertTrue(Set(family.files(v).map(\.place)).isSuperset(of: family.places(v).values), "\(family.id) \(v)")
                XCTAssertNil(family.missing(in: library), "\(family.id) \(v)")
            }
        }
    }

    /// A shards' index comes with every shard it names.
    func testAShardedEncoderComesWhole() {
        let places = ModelCard.zImage.files(.float).map(\.place).filter { $0.contains("/text_encoder/") }
        XCTAssertEqual(places.count, 4)
        XCTAssertTrue(places.contains(ModelCard.zImage.places(.float)[.text]!))
    }

    // ── the plan ───────────────────────────────────────────────────────────────────────────────

    /// The plan counts what is missing, minus what an interrupted download already wrote; a file of another size is
    /// not there.
    func testThePlanCountsWhatIsLeftToDownload() throws {
        let installer = Installer(library: library)
        let files = ModelCard.anima.files(.int8), total = files.reduce(0) { $0 + $1.bytes }
        var plan = installer.plan(.anima, .int8)
        XCTAssertEqual([plan.files.count, plan.bytes, plan.resumed, plan.onDisk, plan.needed], [files.count, total, 0, 0, total])

        try lay(library.map(files[0].place), bytes: files[0].bytes)
        try lay(library.map(files[1].place), bytes: files[1].bytes - 1)
        plan = installer.plan(.anima, .int8)
        XCTAssertEqual(plan.files, Array(files.dropFirst()))

        // 3 MB written of an interrupted file: a `.partiel` as long as the file, holes but for them.
        let partial = Downloader.partial(library.map(files[2].place))
        try lay(partial, bytes: files[2].bytes)
        let handle = try XCTUnwrap(FileHandle(forWritingAtPath: partial))
        try handle.write(contentsOf: Data(repeating: 7, count: 3 << 20))
        try handle.close()
        // Without a ledger no chunk is known whole: its room is taken, nothing of it is kept.
        plan = installer.plan(.anima, .int8)
        XCTAssertGreaterThanOrEqual(plan.onDisk, 3 << 20)
        XCTAssertLessThan(plan.onDisk, 8 << 20)
        XCTAssertEqual(plan.resumed, 0)
        XCTAssertEqual(plan.needed, plan.bytes - plan.onDisk)
        XCTAssertEqual(plan.toDownload, plan.bytes)

        XCTAssertTrue(Installer.Plan(model: .anima, stack: .int8, files: files, bytes: 100, resumed: 20, onDisk: 40, free: 60).fits)
        XCTAssertFalse(Installer.Plan(model: .anima, stack: .int8, files: files, bytes: 100, resumed: 20, onDisk: 40, free: 59).fits)
    }

    /// Nothing is downloaded for a model whose license was not accepted — refused before the first request.
    func testNoByteBeforeTheLicense() async {
        await XCTAssertThrowsErrorAsync(try await Installer(library: library).install(.anima, stack: .int8)) {
            XCTAssertEqual($0 as? EngineError, .licenseNotAccepted(model: "anima"))
        }
        XCTAssertEqual(Library.regularFiles(under: root.path).count, 0)
    }

    /// The model's license files first, then the card of each third party the version also downloads from — once.
    func testTheLicensePagesNameEveryRepository() {
        let anima = Installer.licensePages(.anima, ModelCard.anima.files(.int8)).map(\.path)
        XCTAssertEqual(anima.count, 3)
        XCTAssertTrue(anima[0].hasSuffix("/LICENSE.md") && anima[2].hasPrefix("/Bedovyy/Anima-INT8/blob/") && anima[2].hasSuffix("/README.md"))
        XCTAssertEqual(Installer.licensePages(.anima, ModelCard.anima.files(.float)).count, 2)
        for family in ModelCard.allCards {
            for v in family.stacks {
                let pages = Installer.licensePages(family, family.files(v))
                XCTAssertEqual(Set(pages).count, pages.count)
                XCTAssertEqual(Array(pages.prefix(family.license.urls.count)), family.license.urls)
                for file in family.files(v) {
                    XCTAssertTrue(pages.contains { $0.path.hasPrefix("/\(file.repository.name)/blob/\(file.repository.revision)/") }, file.label)
                }
            }
        }
    }

    // ── removing ───────────────────────────────────────────────────────────────────────────────

    /// A version goes with its own files and leaves what the other installed version reads; the family goes whole,
    /// its folder with it. A linked file loses its link, never its target.
    func testUninstallingAVersionLeavesTheOthers() throws {
        let fm = FileManager.default
        let installer = Installer(library: library)
        try lay(.anima, .float)
        // The int8 stack's DiT is a link to a file elsewhere.
        let dit = try XCTUnwrap(ModelCard.anima.files(.int8).first { $0.place == ModelCard.anima.places(.int8)[.dit]! })
        let elsewhere = root.appendingPathComponent("elsewhere.safetensors").path
        try lay(elsewhere, bytes: dit.bytes)
        try fm.createSymbolicLink(atPath: library.map(dit.place), withDestinationPath: elsewhere)
        XCTAssertEqual(Set(installer.installed(.anima)), [.float, .int8])

        // A link gives back nothing of this volume, as the plan counts it: its target stays.
        let freed = try installer.uninstall(.anima, stack: .int8)
        XCTAssertEqual(freed, 0)
        XCTAssertTrue(fm.fileExists(atPath: elsewhere), "the target stays")
        XCTAssertEqual(installer.installed(.anima), [.float])
        XCTAssertNil(ModelCard.anima.missing(in: library))

        try lay(Downloader.partial(library.map(dit.place)), bytes: dit.bytes)
        try installer.uninstall(.anima)
        XCTAssertEqual(installer.installed(.anima), [])
        XCTAssertFalse(fm.fileExists(atPath: library.map("composants/anima")))
        XCTAssertEqual(Library.regularFiles(under: root.appendingPathComponent("store").path).count, 0)
    }

    /// **A model's folder linked from elsewhere loses its link, never what it holds**, and not even the link while a stack still reads behind it.
    func testALinkedFolderLosesItsLinkAlone() throws {
        let fm = FileManager.default
        let installer = Installer(library: library)
        try lay(.anima, .float); try lay(.anima, .int8)
        let folder = library.components(.anima), elsewhere = root.appendingPathComponent("elsewhere").path
        try fm.moveItem(atPath: folder, toPath: elsewhere)
        try fm.createSymbolicLink(atPath: folder, withDestinationPath: elsewhere)
        try lay(elsewhere + "/theirs.safetensors", bytes: 8)
        let held = Set(Library.regularFiles(under: elsewhere).map(\.path))
        XCTAssertGreaterThan(held.count, 1)

        let own = ModelCard.anima.files(.int8).first { $0.place == ModelCard.anima.places(.int8)[.dit]! }!
        let announced = installer.frees(.anima, stack: .int8)
        XCTAssertEqual(try installer.uninstall(.anima, stack: .int8), announced)
        XCTAssertGreaterThanOrEqual(announced, own.bytes, "its DiT lies beside the link")
        XCTAssertNotNil(try? fm.destinationOfSymbolicLink(atPath: folder), "the other version reads behind it")
        XCTAssertEqual(installer.installed(.anima), [.float])

        XCTAssertEqual(installer.staying(.anima).map { ($0 as NSString).lastPathComponent }, ["elsewhere"])
        try installer.uninstall(.anima)
        XCTAssertNil(try? fm.destinationOfSymbolicLink(atPath: folder))
        XCTAssertEqual(Set(Library.regularFiles(under: elsewhere).map(\.path)), held, "nothing behind it is touched")
        XCTAssertEqual(installer.installed(.anima), [])
    }

    /// **Removing a model says which imported ones it leaves without their encoder and VAE**: none while another of its versions
    /// brings them; its removal takes what it took before.
    func testARemovalSaysTheImportedModelsItStrands() throws {
        let installer = Installer(library: library)
        try lay(.krea2, .float); try lay(.krea2, .int8)
        try lay(library.importedFolder(.krea2) + "/mine.safetensors", bytes: 8)
        let mine = try XCTUnwrap(library.card("krea2/mine"))
        XCTAssertNil(mine.missing(in: library))
        XCTAssertEqual(installer.stranded(.krea2, stack: .int8), [], "the other version's encoder is left")
        XCTAssertEqual(installer.stranded(.krea2), [mine])
        XCTAssertEqual(installer.stranded(.zImage), [], "another family's")
        try installer.uninstall(.krea2, stack: .int8)
        XCTAssertNil(mine.missing(in: library))
        XCTAssertEqual(installer.stranded(.krea2, stack: .float), [mine])
        try installer.uninstall(.krea2)
        XCTAssertNotNil(mine.missing(in: library))
        XCTAssertEqual(installer.stranded(.krea2), [], "it renders no more already")
    }

    /// **A file belongs to every installed version that reads it, every model's**: where two models declare the same
    /// place (one encoder, two DiTs), removing one — or the version that reads it — leaves the file to the other,
    /// and the removal says it gives back nothing of it. The library's total counts it once.
    func testAFileTwoModelsReadStaysWithTheOther() throws {
        let fm = FileManager.default
        for f in ModelCard.allCards {
            for g in ModelCard.allCards where g != f {
                for v in f.stacks {
                    for w in g.stacks {
                        let shared = Set(f.files(v).map(\.place)).intersection(g.files(w).map(\.place))
                        guard !shared.isEmpty else { continue }
                        try? fm.removeItem(at: root.appendingPathComponent("store"))
                        let installer = Installer(library: library)
                        try lay(f, v)
                        try lay(g, w)
                        XCTAssertTrue(installer.isInstalled(f, v) && installer.isInstalled(g, w), "\(f.id) \(v), \(g.id) \(w)")
                        // The parts count a file both declare twice — the other's format too, where two models are of one family.
                        let both = Set(f.allFiles.map(\.place)).intersection(g.allFiles.map(\.place))
                        XCTAssertEqual(library.occupancy().shared, both.reduce(0) { $0 + (Library.fileSize(library.map($1)) ?? 0) }, "\(f.id) \(g.id): counted once")
                        XCTAssertEqual(library.occupancy().total, Library.regularFiles(under: root.appendingPathComponent("store").path)
                            .filter { !Library.records.contains(($0.path as NSString).lastPathComponent) }.reduce(0) { $0 + Int($1.info.st_size) }, "\(f.id) \(g.id)")
                        XCTAssertFalse(installer.leaving(f, Set(f.places(v).values)).contains { shared.contains($0.place) }, "\(f.id) \(v)")
                        try installer.uninstall(f)
                        for place in shared { XCTAssertTrue(fm.fileExists(atPath: library.map(place)), "\(place) stays with \(g.id)") }
                        XCTAssertTrue(installer.isInstalled(g, w), "\(g.id) \(w) whole")
                        try installer.uninstall(g)
                        for place in shared { XCTAssertFalse(fm.fileExists(atPath: library.map(place)), "\(place) goes with the last") }
                    }
                }
            }
        }
    }

    // ── the writer alone ───────────────────────────────────────────────────────────────────────

    /// The writer's files laid, and its record: what a whole `installWriter` leaves.
    private func layWriter(_ f: Family, _ v: Stack) throws {
        for file in f.writerFiles(v) { try lay(library.map(file.place), bytes: file.bytes) }
        let installer = Installer(library: library)
        try Data(ModelCard.of(f).places(v)[.text]!.utf8).write(to: URL(fileURLWithPath: installer.writerMarker(f)))
    }

    /// **The writer installs alone, without its image model**: its files are its family's, which its family's installation
    /// then does not download again; on disk, they are the writer's line, not the family's.
    func testTheWriterAloneInstallsAndItsModelDownloadsNoneOfItAgain() throws {
        let f = try XCTUnwrap(Family.writers.first)
        let installer = Installer(library: library)
        XCTAssertNil(installer.writer(f))
        try layWriter(f, .int8)
        XCTAssertEqual(installer.writer(f), ModelCard.of(f).places(.int8)[.text])
        XCTAssertEqual(installer.installed(.of(f)), [])
        XCTAssertEqual(library.writerEncoder(f), ModelCard.of(f).places(.int8)[.text])
        XCTAssertEqual(installer.writerPlan(f, .int8).files, [])
        let plan = installer.plan(.of(f), .int8)
        XCTAssertFalse(plan.files.contains { f.writerFiles(.int8).contains($0) }, "nothing the writer brought")
        XCTAssertEqual(plan.bytes, ModelCard.of(f).installedSize(.int8) - f.writerSize(.int8))
        XCTAssertEqual(library.part(.of(f)).bytes, 0)
        XCTAssertEqual(library.writerPart(f).bytes, f.writerSize(.int8))
        XCTAssertEqual(library.occupancy().total, f.writerSize(.int8))
        // With its family installed in the float stack, the writer installed alone in int8 is the one it reads.
        try lay(.of(f), .float)
        XCTAssertEqual(library.writerEncoder(f), ModelCard.of(f).places(.int8)[.text])
    }

    /// **A writer the apps up to 0.35 installed is still one**: their record says a version, and its encoder stays when the
    /// model goes.
    func testTheWriterOfAnEarlierVersionIsRead() throws {
        let f = try XCTUnwrap(Family.writers.first), installer = Installer(library: library)
        for (word, stack) in [("standard", Stack.float), ("compact", .int8)] {
            try lay(.of(f), stack)
            try layWriter(f, stack)
            try Data(word.utf8).write(to: URL(fileURLWithPath: installer.writerMarker(f)))
            XCTAssertEqual(installer.writer(f), ModelCard.of(f).places(stack)[.text], word)
            try installer.uninstall(.of(f))
            for file in f.writerFiles(stack) { XCTAssertTrue(FileManager.default.fileExists(atPath: library.map(file.place)), "\(word) \(file.place)") }
        }
    }

    /// **Removing one keeps what the other reads**: the family goes, the writer's files stay; the writer goes, the family
    /// still renders; the last takes the files.
    func testRemovingTheWriterOrItsModelKeepsWhatTheOtherReads() throws {
        let fm = FileManager.default
        let f = try XCTUnwrap(Family.writers.first)
        let installer = Installer(library: library)
        try lay(.of(f), .int8)
        try layWriter(f, .int8)
        XCTAssertEqual(library.writerPart(f).bytes, 0, "every file of the writer is the family's too")
        XCTAssertEqual(try installer.uninstallWriter(f), 0)
        XCTAssertNil(installer.writer(f))
        XCTAssertEqual(installer.installed(.of(f)), [.int8])

        try layWriter(f, .int8)
        try installer.uninstall(.of(f))
        XCTAssertEqual(installer.writer(f), ModelCard.of(f).places(.int8)[.text])
        for file in ModelCard.of(f).files(.int8) {
            XCTAssertEqual(fm.fileExists(atPath: library.map(file.place)), f.writerFiles(.int8).contains(file), file.place)
        }
        XCTAssertEqual(try installer.uninstallWriter(f), f.writerSize(.int8))
        XCTAssertFalse(fm.fileExists(atPath: library.components(f)))
        XCTAssertEqual(Library.regularFiles(under: root.appendingPathComponent("store").path).count, 0)
    }

    /// No byte of the writer before its family's license.
    func testNoByteOfTheWriterBeforeTheLicense() async throws {
        let f = try XCTUnwrap(Family.writers.first)
        await XCTAssertThrowsErrorAsync(try await Installer(library: library).installWriter(f, stack: .int8)) {
            XCTAssertEqual($0 as? EngineError, .licenseNotAccepted(model: f.traits.card.id))
        }
        XCTAssertEqual(Library.regularFiles(under: root.path).count, 0)
    }

    // ── a restorer ─────────────────────────────────────────────────────────────────────────────

    /// **A restorer and the family of its VAE share that file**: whoever comes second downloads none of it, whoever goes first
    /// leaves it, and the disk counts it once.
    func testARestorerSharesTheVAEOfItsFamily() throws {
        let fm = FileManager.default, installer = Installer(library: library)
        let r = try XCTUnwrap(Restorer.all.first), card = ModelCard.of(r.family)
        XCTAssertEqual(r.vaeFiles.count, 1)
        XCTAssertNil(installer.installed(r))
        for file in r.files(.int8) { try lay(library.map(file.place), bytes: file.bytes) }
        XCTAssertEqual(installer.installed(r), .int8)
        XCTAssertNotNil(installer.paths(r))
        XCTAssertEqual(library.part(card).bytes, 0, "the VAE is the restorer's while its family is not there")
        XCTAssertEqual(library.occupancy().total, r.size(.int8))
        XCTAssertEqual(library.legacyFiles().count, 0)

        try lay(card, .int8)
        XCTAssertEqual(library.occupancy().total, card.installedSize(.int8) + r.file(.int8)!.bytes, "the VAE counted once")
        try installer.uninstall(card)
        XCTAssertEqual(installer.installed(r), .int8, "the family gone, the restorer still reads its VAE")

        try lay(card, .int8)
        XCTAssertEqual(try installer.uninstall(r), r.file(.int8)!.bytes)
        XCTAssertEqual(installer.installed(card), [.int8])
        try installer.uninstall(card)

        for file in r.files(.int8) { try lay(library.map(file.place), bytes: file.bytes) }
        XCTAssertEqual(try installer.uninstall(r), r.size(.int8))
        XCTAssertFalse(fm.fileExists(atPath: library.components(r.family)))
    }

    func testNoByteOfARestorerBeforeItsLicense() async throws {
        let r = try XCTUnwrap(Restorer.all.first)
        await XCTAssertThrowsErrorAsync(try await Installer(library: library).install(r, stack: .int8)) {
            XCTAssertEqual($0 as? EngineError, .licenseNotAccepted(model: r.id))
        }
        XCTAssertEqual(Library.regularFiles(under: root.path).count, 0)
        XCTAssertEqual(r.licensePages.count, 3)
        try library.acceptLicense(r)
        XCTAssertTrue(library.isLicenseAccepted(r))
    }

    /// The disk may take a version only in place of the other: the plan says what the other gives back — its own
    /// files, never what the new version reads too —, and removing it for that keeps those.
    func testAVersionMayTakeTheOthersPlace() throws {
        let installer = Installer(library: library)
        try lay(.anima, .int8)
        let plan = installer.plan(.anima, .float)
        let float = Set(ModelCard.anima.files(.float).map(\.place))
        let own = ModelCard.anima.files(.int8).filter { !float.contains($0.place) }
        XCTAssertFalse(own.isEmpty)
        XCTAssertEqual(plan.others, [.int8])
        XCTAssertEqual(plan.releasable, own.reduce(0) { $0 + $1.bytes })
        XCTAssertEqual(installer.plan(.anima, .int8).others, [])

        func room(_ free: Int) -> Installer.Plan {
            var p = Installer.Plan(model: .anima, stack: .float, files: plan.files, bytes: 100, resumed: 0, onDisk: 0, free: free)
            p.others = [.int8]; p.releasable = 30
            return p
        }
        XCTAssertEqual([room(100).fits, room(100).fitsReplacing], [true, false])
        XCTAssertEqual([room(70).fits, room(70).fitsReplacing], [false, true])
        XCTAssertEqual([room(69).fits, room(69).fitsReplacing], [false, false])

        // The int8 stack goes for the float one: the files both read stay, though the float stack is not whole yet.
        let freed = try installer.uninstall(.anima, stack: .int8, keeping: .float)
        XCTAssertEqual(freed, plan.releasable)
        XCTAssertEqual(Set(installer.missing(.anima, .float).map(\.place)), Set(plan.files.map(\.place)))
        XCTAssertEqual(installer.installed(.anima), [])
    }

    /// With both versions whole on disk, the render reads the one the user picked; the occupancy counts a file both
    /// read once, and what an interrupted download left apart.
    func testBothVersionsLiveSideBySide() throws {
        XCTAssertEqual(library.occupancy().models.first { $0.card == .anima }, .init(card: .anima, installed: [], isReady: false, stack: nil, bytes: 0))
        try lay(.anima, .float)
        try lay(.anima, .int8)
        for stack in Stack.allCases {
            try library.choose(.anima, ModelCard.anima.places(stack))
            XCTAssertEqual(library.stack(of: .anima), stack)
        }

        let partial = Downloader.partial(library.map(ModelCard.zImage.places(.int8)[.dit]!))
        try lay(partial, bytes: 1 << 20)
        let handle = try XCTUnwrap(FileHandle(forWritingAtPath: partial))
        try handle.write(contentsOf: Data(repeating: 7, count: 1 << 20))
        try handle.close()

        let o = library.occupancy()
        let anima = try XCTUnwrap(o.models.first { $0.card == .anima })
        let places = Set((ModelCard.anima.files(.float) + ModelCard.anima.files(.int8)).map(\.place))
        let unique = Dictionary((ModelCard.anima.files(.float) + ModelCard.anima.files(.int8)).map { ($0.place, $0.bytes) }, uniquingKeysWith: { a, _ in a })
        XCTAssertLessThan(places.count, ModelCard.anima.files(.float).count + ModelCard.anima.files(.int8).count, "the versions share files")
        XCTAssertEqual(anima.bytes, unique.values.reduce(0, +))
        XCTAssertEqual(Set(anima.installed), [.float, .int8])
        XCTAssertEqual(anima.stack, .int8)
        XCTAssertGreaterThanOrEqual(o.downloads, 1 << 20)
        XCTAssertEqual(o.total, anima.bytes + o.downloads)
        XCTAssertEqual(o.models.first { $0.card == .zImage }?.present, false)
        try library.emptyDownloads()
        XCTAssertEqual(library.occupancy().downloads, 0)
    }

    /// What an interrupted download left goes; one being written (locked) stays.
    func testCleaningLeavesADownloadBeingWritten() throws {
        let installer = Installer(library: library)
        let dead = library.map("a.safetensors.partiel"), live = library.map("composants/anima/b.safetensors.partiel")
        try lay(dead, bytes: 10)
        try lay(live, bytes: 10)
        try lay(library.map("kept.safetensors"), bytes: 10)
        let held = open(live, O_RDONLY)
        XCTAssertEqual(flock(held, LOCK_EX | LOCK_NB), 0)
        try installer.clean()
        XCTAssertFalse(FileManager.default.fileExists(atPath: dead))
        XCTAssertTrue(FileManager.default.fileExists(atPath: live))
        close(held)
        try installer.clean()
        XCTAssertFalse(FileManager.default.fileExists(atPath: live))
        XCTAssertTrue(FileManager.default.fileExists(atPath: library.map("kept.safetensors")))
    }

    /// What a removal gives back, counted one way by the plan, the removal, the cleaning and the occupancy: a link
    /// nothing, a `.partiel` the blocks it holds (as long as its file, a hole beyond), a file its size.
    func testWhatARemovalGivesBack() throws {
        let file = library.map("a.safetensors"), partial = library.map("b.safetensors.partiel"), link = library.map("c.safetensors")
        try Data(repeating: 1, count: 5000).write(to: URL(fileURLWithPath: file))
        try lay(partial, bytes: 1 << 30)
        let handle = try XCTUnwrap(FileHandle(forWritingAtPath: partial))
        try handle.write(contentsOf: Data(repeating: 7, count: 1 << 20))
        try handle.close()
        try FileManager.default.createSymbolicLink(atPath: link, withDestinationPath: file)
        XCTAssertEqual(Library.reclaimable(file), 5000)
        XCTAssertEqual(Library.reclaimable(link), 0)
        XCTAssertGreaterThanOrEqual(Library.reclaimable(partial), 1 << 20)
        XCTAssertLessThan(Library.reclaimable(partial), 1 << 29, "the hole is not counted")
        XCTAssertEqual(Library.reclaimable(library.map("absent")), 0)
        let expected = Library.reclaimable(partial)
        XCTAssertEqual(try Installer(library: library).clean(), expected)
    }

    /// Two downloads of one file never write it together: the second is refused by name before a byte is asked —
    /// a large file's (chunks and ledger) as a small one's.
    func testASecondDownloadOfTheSameFileIsRefused() async throws {
        let r = Repository("a/b", String(repeating: "0", count: 40))
        let sha = String(repeating: "a", count: 64)
        for bytes in [1000, Downloader.chunkedFrom + 1] {
            let file = PublishedFile(r, "x.safetensors", at: "x.safetensors", bytes: bytes, sha256: sha)
            let destination = library.map("x-\(bytes).safetensors")
            let held = try Downloader.hold(Downloader.partial(destination), label: file.label)
            defer { close(held) }
            await XCTAssertThrowsErrorAsync(try await Downloader.fetch(file, to: destination, journal: { _ in })) {
                XCTAssertEqual($0 as? EngineError, .downloadInProgress(file: "b/x.safetensors"))
            }
            XCTAssertFalse(FileManager.default.fileExists(atPath: Downloader.ledger(destination)), "nothing of the other's touched")
        }
    }

    /// Only a lock another holds says a download under way: a volume that takes none downloads without.
    func testOnlyALockHeldElsewhereIsADownloadInProgress() {
        XCTAssertTrue(Downloader.isHeldElsewhere(EWOULDBLOCK))
        for code in [ENOTSUP, EOPNOTSUPP, ENOLCK, EINVAL, EIO] { XCTAssertFalse(Downloader.isHeldElsewhere(code), "\(code)") }
    }

    /// What a resumption keeps is what its ledger says is whole: the chunks cut short come again, though their bytes take
    /// room already; a file that comes in one request keeps nothing.
    func testAResumptionKeepsOnlyItsWholeChunks() throws {
        let r = Repository("a/b", String(repeating: "0", count: 40))
        let sha = String(repeating: "a", count: 64)
        let size = Downloader.chunkedFrom + 1
        let file = PublishedFile(r, "x.safetensors", at: "x.safetensors", bytes: size, sha256: sha)
        let destination = library.map("x.safetensors")
        try lay(Downloader.partial(destination), bytes: size)
        XCTAssertEqual(Downloader.resumable(file, at: destination), 0, "no ledger")
        let all = Downloader.chunks(size: size)
        try Downloader.ledgerText(size: size, digest: sha, done: [0, 2]).write(toFile: Downloader.ledger(destination), atomically: true, encoding: .utf8)
        XCTAssertEqual(Downloader.resumable(file, at: destination), all[0].count + all[2].count)
        // A ledger of another file resumes nothing, as `downloadInChunks` reads it.
        let other = PublishedFile(r, "x.safetensors", at: "x.safetensors", bytes: size, sha256: String(repeating: "b", count: 64))
        XCTAssertEqual(Downloader.resumable(other, at: destination), 0)
        let small = PublishedFile(r, "y.json", at: "y.json", bytes: 1000, sha256: sha)
        try lay(Downloader.partial(library.map("y.json")), bytes: 1000)
        XCTAssertEqual(Downloader.resumable(small, at: library.map("y.json")), 0)
    }

    /// A resumption rewrites its ledger whole before appending: a last line a crash cut is not glued to the next
    /// chunk's into one never written ("1" + "5" was read back as chunk 15).
    func testAResumedLedgerIsRewrittenWhole() {
        let sha = String(repeating: "a", count: 64)
        let cut = "200 \(sha) 10\n0\n1"
        let done = Downloader.resumedChunks(ledger: cut, size: 200, digest: sha, chunk: 10)
        XCTAssertEqual(done, [0])
        let rewritten = Downloader.ledgerText(size: 200, digest: sha, done: done, chunk: 10)
        XCTAssertEqual(rewritten, "200 \(sha) 10\n0\n")
        XCTAssertEqual(Downloader.resumedChunks(ledger: rewritten + "5\n", size: 200, digest: sha, chunk: 10), [0, 5])
        XCTAssertEqual(Downloader.resumedChunks(ledger: cut + "5\n", size: 200, digest: sha, chunk: 10), [0, 15], "what appending alone did")
        XCTAssertEqual(Downloader.ledgerText(size: 200, digest: sha, done: [], chunk: 10), "200 \(sha) 10\n")
    }

    // ── the download's pure parts ──────────────────────────────────────────────────────────────

    /// A digest is computed in the file's kind: the sha256 of an LFS object, git's blob id of a small file.
    func testAFileIsJudgedByItsKindOfDigest() async throws {
        let path = root.appendingPathComponent("abc").path
        try Data("abc".utf8).write(to: URL(fileURLWithPath: path))
        let r = Repository("a/b", String(repeating: "0", count: 40))
        let lfs = PublishedFile(r, "x", at: "x", bytes: 3, sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        let blob = PublishedFile(r, "x", at: "x", bytes: 3, gitBlob: "f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f")
        let (asLFS, asBlob) = (try await lfs.digest(of: path), try await blob.digest(of: path))
        XCTAssertEqual(asLFS, lfs.digest)
        XCTAssertEqual(asBlob, blob.digest)
        XCTAssertNotEqual(asLFS, blob.digest)
        XCTAssertEqual(lfs.label, "b/x")
    }

    func testDownloadChunksCoverTheFile() {
        for size in [1, 64 << 20, (64 << 20) + 1, 1_000_000_007, 9_349_769_248] {
            let c = Downloader.chunks(size: size)
            XCTAssertEqual(c.first?.lowerBound, 0)
            XCTAssertEqual(c.last?.upperBound, size)
            for (a, b) in zip(c, c.dropFirst()) { XCTAssertEqual(a.upperBound, b.lowerBound) }
            XCTAssertTrue(c.allSatisfy { !$0.isEmpty && $0.count <= 64 << 20 }, "\(size)")
            XCTAssertEqual(c.count, (size + (64 << 20) - 1) / (64 << 20))
        }
    }

    /// A resumed download keeps only the chunks of the same file; a damaged ledger starts over.
    func testDownloadResumesOnlyTheSameFile() {
        let sha = String(repeating: "a", count: 64)
        let ledger = "100 \(sha) 10\n0\n3\n7\n"                    // 10 chunks of 10 bytes
        XCTAssertEqual(Downloader.resumedChunks(ledger: ledger, size: 100, digest: sha, chunk: 10), [0, 3, 7])
        XCTAssertEqual(Downloader.resumedChunks(ledger: ledger, size: 101, digest: sha, chunk: 10), [])
        XCTAssertEqual(Downloader.resumedChunks(ledger: ledger, size: 100, digest: String(repeating: "b", count: 64), chunk: 10), [])
        XCTAssertEqual(Downloader.resumedChunks(ledger: "", size: 100, digest: sha, chunk: 10), [])
        // A line a crash cut ("1" of "12") is not a chunk; nor is a head without its newline.
        XCTAssertEqual(Downloader.resumedChunks(ledger: "100 \(sha) 10\n2\n1", size: 100, digest: sha, chunk: 10), [2])
        XCTAssertEqual(Downloader.resumedChunks(ledger: "100 \(sha) 10", size: 100, digest: sha, chunk: 10), [])
        // The head the downloader writes is the one it reads back.
        XCTAssertEqual(Downloader.resumedChunks(ledger: Downloader.ledgerHead(size: 100, digest: sha) + "\n0\n", size: 100, digest: sha), [0])
        for tail in ["2\n-1\n", "2\n10\n", "2\nx\n", "2\n9223372036854775807\n"] {
            XCTAssertEqual(Downloader.resumedChunks(ledger: "100 \(sha) 10\n" + tail, size: 100, digest: sha, chunk: 10), [], tail)
        }
        XCTAssertEqual(Downloader.resumedChunks(ledger: "100 \(sha) 20\n2\n", size: 100, digest: sha, chunk: 10), [])
    }

    /// The running hash takes each chunk once it and every one before it are whole, in any order of arrival; stopped
    /// before the end (the token raised, which the run tells it: the token wakes no one), it gives no digest.
    func testTheRunningHashWaitsForEachChunkInOrder() async throws {
        let size = (3 << 20) + 777
        var generator = SystemRandomNumberGenerator()
        let data = Data((0..<size).map { _ in UInt8.random(in: 0...255, using: &generator) })
        let path = root.appendingPathComponent("download.partiel").path, ledgerPath = path + ".morceaux"
        try data.write(to: URL(fileURLWithPath: path))
        FileManager.default.createFile(atPath: ledgerPath, contents: nil)
        let ledger = try XCTUnwrap(FileHandle(forWritingAtPath: ledgerPath))
        defer { try? ledger.close() }
        let chunks = Downloader.chunks(size: size, chunk: 256 << 10)
        let run = Downloader.ChunkRun(fd: -1, ledger: ledger, size: size, label: "test", whole: [0, 3], already: 0,
                                      cancellation: nil, journal: { _ in })
        let hash = Downloader.runningHash(path: path, chunks: chunks, run: run)
        for k in chunks.indices.reversed() where k != 0 && k != 3 { run.written(k) }
        let expected = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        let (running, whole) = (try await hash.value, try await Downloader.sha256(path))
        XCTAssertEqual(running, expected)
        XCTAssertEqual(whole, expected)
        let stopping = Cancellation()
        let cut = Downloader.ChunkRun(fd: -1, ledger: ledger, size: size, label: "test", whole: [0], already: 0,
                                      cancellation: stopping, journal: { _ in })
        let partial = Downloader.runningHash(path: path, chunks: chunks, run: cut)
        stopping.cancel()
        cut.fail(.cancelled)
        let stopped = try await partial.value
        XCTAssertNil(stopped)
    }

    /// A download says where it stands at once — what a resumed one already holds —, then every megabyte and at the
    /// last byte: never once a write.
    func testADownloadTellsItsBytesByTheMegabyte() throws {
        let ledgerPath = root.appendingPathComponent("told.morceaux").path
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: ledgerPath, contents: nil)
        let ledger = try XCTUnwrap(FileHandle(forWritingAtPath: ledgerPath))
        defer { try? ledger.close() }
        let told = Mutex<[Int]>([])
        let size = (5 << 20) + 100, already = 2 << 20
        let run = Downloader.ChunkRun(fd: -1, ledger: ledger, size: size, label: "test", whole: [], already: already,
                                      cancellation: nil, progress: { n in told.withLock { $0.append(n) } }, journal: { _ in })
        XCTAssertEqual(told.withLock { $0 }, [already])
        for _ in 0..<48 { run.add(64 << 10) }   // 3 MiB in 64-KiB writes
        XCTAssertEqual(told.withLock { $0 }, [2 << 20, 3 << 20, 4 << 20, 5 << 20])
        run.add(100)
        XCTAssertEqual(told.withLock { $0 }.last, size)
    }

    /// **Behind a folder linked from elsewhere, such a file is refused and stays**: another app may read it. The refusal names the folder.
    func testASharedFileBehindALinkedFolderIsRefusedAndStays() async throws {
        let z = ModelCard.zImage, fm = FileManager.default
        try lay(z, .int8)
        let folder = library.components(.zImage), elsewhere = root.appendingPathComponent("elsewhere").path
        try fm.moveItem(atPath: folder, toPath: elsewhere)
        try fm.createSymbolicLink(atPath: folder, withDestinationPath: elsewhere)
        let held = Set(Library.regularFiles(under: elsewhere).map(\.path))
        var installer = Installer(library: library)
        installer.journal = { _ in }
        for _ in 0..<2 {
            do { try await installer.checkShared(z); XCTFail("refused") } catch {
                guard case .linkedFileCorrupt(_, let named) = error else { return XCTFail("\(error)") }
                XCTAssertEqual((named as NSString).lastPathComponent, "elsewhere")
                XCTAssertTrue(error.localizedDescription.contains(named))
            }
        }
        XCTAssertEqual(Set(Library.regularFiles(under: elsewhere).map(\.path)), held)
        XCTAssertTrue(installer.isInstalled(z, .int8))
    }

    /// The shared files an older app left are taken on their size: hashed once a render is judged (`checkShared`), one
    /// that is not the pinned bytes is removed and refused, and the family is no longer installed. A DiT and an
    /// encoder published in several formats are never among them (Z-Image's text encoder, 8 GB).
    func testASharedFileOfTheRightSizeButWrongBytesIsRemoved() async throws {
        let z = ModelCard.zImage
        XCTAssertEqual(Set(Installer(library: library).shared(z).map(\.place)),
                       ["composants/z-image/tokenizer/tokenizer.json", "composants/z-image/vae.safetensors"])
        try lay(z, .int8)
        var installer = Installer(library: library)
        installer.journal = { _ in }
        XCTAssertTrue(installer.isInstalled(z, .int8))
        var refused: [String] = []
        for _ in 0..<3 {
            do { try await installer.checkShared(z) } catch {
                guard case .corruptMap(let file?) = error else { return XCTFail("\(error)") }
                refused.append((file as NSString).lastPathComponent)
            }
        }
        XCTAssertEqual(refused.sorted(), ["tokenizer.json", "vae.safetensors"])
        XCTAssertFalse(installer.isInstalled(z, .int8))
        XCTAssertEqual(installer.missing(z, .int8).map(\.place).sorted(),
                       ["composants/z-image/tokenizer/tokenizer.json", "composants/z-image/vae.safetensors"])
    }
}
