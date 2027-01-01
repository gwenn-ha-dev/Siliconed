import Foundation

/// **Installing a model is downloading its published files** — nothing is converted, nothing is written but what a
/// publisher published: each file a stack names (`ModelCard.files(_:)`) goes from its repository, at its pinned
/// commit, to its place under `store/`, and bears its name only once its bytes have the pinned size and digest.
///
///     store/<published name>              a DiT, an encoder: one file each, as published
///     store/composants/<family>/…         tokenizers, VAE, shards behind their index, the family's own LoRA
///     store/composants/<family>/chosen    the file a render reads for each component (`Library.weights`)
///     store/composants/<family>/hashed    the shared files hashed in this library, and their digests (`checkShared`)
///
/// A file the user brings (`PublishedFile.brought`) is never downloaded: the import lays it at its place, and a stack
/// that names it is whole only then.
///
/// A download cut short keeps what it had (`….partiel` and its ledger, beside the final name) and resumes; a file
/// already there with the pinned size is not downloaded again. A family's components are each a file, in as many formats
/// as were installed: a file several stacks or several models of the family name is there once, and the render reads the ones the last installation
/// brought.
package struct Installer {
    package let library: Library
    package var journal: @Sendable (String) -> Void = { print($0) }
    /// Once raised, it stops the installation between two files or in the middle of one (`EngineError.cancelled`).
    /// What was downloaded stays, and the next attempt resumes from it.
    package var cancellation: Cancellation?
    /// Where the installation is, as it moves: what an app draws (the journal is a terminal's).
    package var progress: (@Sendable (Progress) -> Void)?

    package init(library: Library) { self.library = library }

    /// **Where an installation is**: the file coming, and the bytes of the whole installation on disk so far — those an
    /// interrupted attempt left included, so that a resumed installation starts where it stopped.
    package struct Progress: Sendable, Equatable {
        /// `Z-Image-Turbo/vae/diffusion_pytorch_model.safetensors` (`PublishedFile.label`).
        package let file: String
        /// The file's rank among those to download, from 1, and how many there are.
        package let index: Int, count: Int
        package let received: Int, total: Int
        package init(file: String, index: Int, count: Int, received: Int, total: Int) {
            (self.file, self.index, self.count, self.received, self.total) = (file, index, count, received, total)
        }
        package var fraction: Double { total > 0 ? min(1, Double(received) / Double(total)) : 1 }
    }

    // MARK: - What is there

    package func path(_ file: PublishedFile) -> String { library.map(file.place) }

    /// There, with the pinned size. The digest was checked when the file took its name (`Downloader.fetch`).
    package func isPresent(_ file: PublishedFile) -> Bool { Library.fileSize(path(file)) == file.bytes }

    /// The files of a stack that are not there yet.
    package func missing(_ m: ModelCard, _ s: Stack) -> [PublishedFile] { m.files(s).filter { !isPresent($0) } }

    package func isInstalled(_ m: ModelCard, _ s: Stack) -> Bool { missing(m, s).isEmpty }

    /// The stacks of a model that are whole on disk.
    package func installed(_ m: ModelCard) -> [Stack] { m.stacks.filter { isInstalled(m, $0) } }

    // MARK: - The plan

    /// **What an installation would do**, known before its first byte: the files to download, their bytes, what an
    /// interrupted attempt already holds of them, and the room on the volume.
    package struct Plan: Sendable {
        package let model: ModelCard
        package let stack: Stack
        /// What it downloads: never a file the user brings.
        package let files: [PublishedFile]
        /// The bytes of `files`.
        package let bytes: Int
        /// The bytes of `files` a resumption keeps: the chunks an interrupted download wrote whole (`Downloader.resumable`).
        package let resumed: Int
        /// The room its `.partiel` files already take — the chunks cut short included, rewritten in place: what the volume
        /// does not have to give again. At least `resumed`, by up to `Downloader.parallelChunks` chunks a file.
        package let onDisk: Int
        package let free: Int?
        /// The model's other stacks whole on disk, and the bytes their removal would give back: their files that
        /// this stack does not name.
        package var others: [Stack] = []
        package var releasable = 0
        /// The bytes still to download.
        package var toDownload: Int { bytes - resumed }
        /// The bytes the volume still has to take.
        package var needed: Int { bytes - onDisk }
        package var fits: Bool { free.map { needed <= $0 } ?? true }
        /// **The volume takes this stack only in place of the others**: what an app offers when the room is short
        /// (`install(_:stack:replacing:)`). Until the installation is done the model then renders nothing.
        package var fitsReplacing: Bool { !fits && releasable > 0 && free.map { needed <= $0 + releasable } ?? false }
    }

    // MARK: - What a file belongs to

    /// **What of the store is read by another than the renders of `models`**, all of one family, by place: every published file
    /// of the other families ready to render — two families may read one published file at one place (one encoder, two DiTs),
    /// downloaded once (`isPresent`) —, what the family's other models read (`rendered`), and what each writer installed alone
    /// writes with (`writer`), but `writerGoing`'s, and the VAE of each restorer installed, but `restorerGoing`'s.
    func placesRead(besides models: [ModelCard], writerGoing: Family? = nil, restorerGoing: Restorer? = nil) -> Set<String> {
        let families = Set(models.map(\.family))
        let others = Family.allCases.filter { !families.contains($0) && library.isReady($0) }.flatMap(\.allFiles)
            + families.flatMap(\.models).filter { !models.contains($0) }.flatMap(rendered)
        let writers = Family.allCases.filter { $0 != writerGoing }.flatMap { g in writer(g).map { g.writerFiles($0) } ?? [] }
        let restorers = Restorer.all.filter { $0.id != restorerGoing?.id && installed($0) != nil }.flatMap(\.vaeFiles)
        return Set((others + writers + restorers).map(\.place))
    }

    /// What the renders of `m` read, once it is ready: the files chosen, and those of its stacks whole on disk.
    func rendered(_ m: ModelCard) -> [PublishedFile] {
        guard library.isReady(m) else { return [] }
        let places = library.places(m)
        // The encoder whose tower a language half takes.
        let tower = places[.text].flatMap { try? library.tower(m.family, beside: $0) }.map { m.files([.text: $0]) } ?? []
        return m.files(places) + tower + installed(m).flatMap { m.files($0) }
    }

    /// **The files that leave with the weights of `m` at `places`**: theirs, and the common ones with its family's last DiT — but
    /// those another reads (`placesRead`), and those of `keeping`, installed or not: the stack about to take their place.
    func leaving(_ m: ModelCard, _ places: Set<String>, keeping: Stack? = nil) -> [PublishedFile] {
        let going = Component.allCases.flatMap { m.weights($0) }.filter { places.contains($0.place) }.flatMap(\.files)
        let common = library.presentDiTs(m.family).contains { !places.contains($0.place) } ? [] : m.common
        // A stack making room for another never takes what the user brought: no installation could give it back.
        let spared = keeping.map { m.files($0) + m.allFiles.filter(\.brought) } ?? []
        let kept = placesRead(besides: [m]).union(spared.map(\.place))
        return Array(Set(going + common).filter { !kept.contains($0.place) })
    }

    /// The weights a stack has to itself among those whole on disk; every one of the model's for `nil`.
    private func own(_ m: ModelCard, _ stacks: [Stack]?) -> Set<String> {
        guard let stacks else { return Set(Component.allCases.flatMap { m.weights($0).map(\.place) }) }
        func places(_ s: [Stack]) -> Set<String> { Set(s.flatMap { m.places($0).values }) }
        return places(stacks).subtracting(places(installed(m).filter { !stacks.contains($0) }))
    }

    /// **What removing a stack, or the whole model (`stack: nil`), gives back**, in bytes on disk: the files that leave
    /// with it (`leaving`). A linked file gives back nothing.
    package func frees(_ m: ModelCard, stack: Stack? = nil) -> Int {
        leaving(m, own(m, stack.map { [$0] })).filter { library.linkedFolder(of: path($0)) == nil }.reduce(0) { $0 + Library.reclaimable(path($1)) }
    }

    /// **The imported models ready to render that removing a stack, or the whole model, would leave without a file they read**: an import
    /// brings its DiT alone, and its family's encoder, VAE and common files go with the published model's.
    package func stranded(_ m: ModelCard, stack: Stack? = nil) -> [ModelCard] {
        let files = leaving(m, own(m, stack.map { [$0] })), links = linksGoing(files)
        let going = Set(files.filter { f in library.linkedFolder(of: path(f)).map(links.contains) ?? true }.map(\.place))
        return library.importedCards().filter { card in
            guard card.missing(in: library) == nil else { return false }
            if card.common.contains(where: { going.contains($0.place) }) { return true }
            return [Component.text, .vae].contains { c in
                library.present(card, c).allSatisfy { w in w.files.contains { going.contains($0.place) } || borrows(w, card.family, from: going) }
            }
        }
    }

    /// Whether `w`, a language half, takes its vision tower from an encoder of `going`.
    private func borrows(_ w: ComponentWeights, _ f: Family, from going: Set<String>) -> Bool {
        (try? library.tower(f, beside: w.place)).map { $0 != w.place && going.contains($0) } ?? false
    }

    /// **Where the files stay that removing a stack, or the whole model, would have taken**: the folders linked from elsewhere they are
    /// reached through, as the links name them.
    package func staying(_ m: ModelCard, stack: Stack? = nil) -> [String] {
        let links = leaving(m, own(m, stack.map { [$0] })).filter { Library.fileSize(path($0)) != nil }.compactMap { library.linkedFolder(of: path($0)) }
        return Set(links).sorted().map(target)
    }

    /// Where a link leads, as it is said.
    private func target(_ link: String) -> String { Library.withoutHome(URL(fileURLWithPath: link).resolvingSymlinksInPath().path) }

    /// `turbo`: with the model's turbo LoRA, unless it is there.
    package func plan(_ m: ModelCard, _ s: Stack, turbo: Bool = false) -> Plan {
        let files = missing(m, s).filter { !$0.brought } + (turbo ? missingTurbo(m) : [])
        let resumed = files.reduce(0) { $0 + Downloader.resumable($1, at: path($1)) }
        let onDisk = files.reduce(0) { $0 + min($1.bytes, Library.reclaimable(Downloader.partial(path($1)))) }
        var plan = Plan(model: m, stack: s, files: files, bytes: files.reduce(0) { $0 + $1.bytes }, resumed: resumed,
                        onDisk: max(resumed, onDisk), free: library.freeSpace())
        plan.others = installed(m).filter { $0 != s }
        // A linked file gives back nothing of this volume: its link goes, its target stays.
        plan.releasable = leaving(m, own(m, plan.others), keeping: s).reduce(0) { sum, file in
            (try? FileManager.default.destinationOfSymbolicLink(atPath: path(file))) == nil && library.linkedFolder(of: path(file)) == nil ? sum + file.bytes : sum
        }
        return plan
    }

    // MARK: - The license

    /// **What a user reads before the first byte**: the model's license files, then the card of each repository
    /// `files` also come from — a third party publishes no license file, its card declares the publisher's and
    /// says whose bytes these are.
    package static func licensePages(_ m: ModelCard, _ files: [PublishedFile]) -> [URL] {
        var pages = m.license.urls
        for repository in files.map(\.repository) {
            let card = repository.page("README.md")
            let named = pages.contains { $0.path.hasPrefix("/\(repository.name)/") }
            if !named && !pages.contains(card) { pages.append(card) }
        }
        return pages
    }

    // MARK: - Installing

    /// **Installs a stack of a model**: its missing files, one after the other, each verified. Refused before the
    /// first byte when the license is not accepted or the volume cannot take what is left to download.
    /// `replacing`: when the volume takes this stack only in place of the model's others (`Plan.fitsReplacing`),
    /// they are removed first — the user was told, and the model renders nothing until this stack is whole.
    /// `turbo`: its turbo LoRA with it, last: stopped before it, the model renders.
    package func install(_ m: ModelCard, stack s: Stack, replacing: Bool = false, turbo: Bool = false) async throws(EngineError) {
        guard m.stacks.contains(s) else { throw .unknownModel(model: "\(m.id) \(s.rawValue)") }
        guard Licenses.implicit || library.isLicenseAccepted(m) else { throw .licenseNotAccepted(model: m.id) }
        var plan = plan(m, s, turbo: turbo)
        journal("── \(m.name) (\(s.rawValue))")
        try cancellation.check()
        for c in Component.allCases { try library.holdChoice(m, c) }
        if replacing && plan.fitsReplacing {
            for other in plan.others {
                let freed = try uninstall(m, stack: other, keeping: s)
                journal(String(format: "  removed the %@ stack to make room: %.2f GB freed", other.rawValue, Double(freed) / 1e9))
            }
            plan = self.plan(m, s, turbo: turbo)
        }
        guard plan.fits else { throw .diskFull(needed: plan.needed, available: plan.free) }
        let files = plan.files, total = plan.bytes
        try await fetch(files, of: m, total: total)
        // Chosen once whole: until then, stopped or failed, the renders read what they read before.
        try library.choose(m, m.places(s))
        journal(files.isEmpty ? "  already installed" : Self.installed(files, total))
    }

    /// **The files fetched one by one**, the progress told as the whole installation's, a file every render of `m`
    /// reads (`shared`) recorded as it lands.
    func fetch(_ files: [PublishedFile], of m: ModelCard, total: Int) async throws(EngineError) {
        try await EngineError.boundary {
            var before = 0
            for (k, file) in files.enumerated() {
                try cancellation.check()
                try await Downloader.fetch(file, to: path(file), cancellation: cancellation,
                                     received: told(file, index: k + 1, count: files.count, before: before, total: total),
                                     journal: journal)
                before += file.bytes
                if shared(m).contains(file) { record(m.family, file) }
            }
        }
    }

    /// The journal's line of an installation done: `installed: 3 files, 12.40 GB`.
    static func installed(_ files: [PublishedFile], _ total: Int) -> String {
        String(format: "  installed: %d file%@, %.2f GB", files.count, files.count == 1 ? "" : "s", Double(total) / 1e9)
    }

    /// What `Downloader.fetch` tells of one file, as the progress of the whole installation: `before` bytes came with
    /// the files before it.
    func told(_ file: PublishedFile, index: Int, count: Int, before: Int, total: Int) -> (@Sendable (Int) -> Void)? {
        guard let progress else { return nil }
        let label = file.label
        return { progress(Progress(file: label, index: index, count: count, received: before + $0, total: total)) }
    }

    // MARK: - The shared files, hashed once

    /// **The files every render of a model reads**: its common ones, and those of a component published in one format —
    /// its VAE, 0.2 to 1.5 GB a family, against gigabytes for a DiT or an encoder in several; an encoder in one is
    /// shared too (Anima's Qwen3 0.6B, 1.2 GB).
    func shared(_ m: ModelCard) -> [PublishedFile] {
        m.common + Component.allCases.map { m.weights($0) }.filter { $0.count == 1 }.flatMap { $0[0].files }
    }

    /// The record of the shared files hashed in this library: a line `<place>\t<digest>` each.
    func hashedPath(_ f: Family) -> String { library.components(f) + "/hashed" }

    private func hashed(_ f: Family) -> Set<String> {
        guard let text = try? String(contentsOfFile: hashedPath(f), encoding: .utf8) else { return [] }
        return Set(text.split(separator: "\n").map(String.init))
    }

    private func line(_ file: PublishedFile) -> String { "\(file.place)\t\(file.digest.text)" }

    /// A record that cannot be written costs a second hash at the next render, never the render itself.
    func record(_ f: Family, _ file: PublishedFile) {
        let lines = hashed(f).union([line(file)]).sorted()
        try? (lines.joined(separator: "\n") + "\n").write(toFile: hashedPath(f), atomically: true, encoding: .utf8)
    }

    /// **Hashes once the shared files of `m` this library never hashed** — those an older version of the app left,
    /// which this one takes on their size alone (`isPresent`). One whose bytes are not the pinned ones is removed and
    /// refused (`corruptMap`): the model is then not installed, and installing it again downloads that file alone. Behind a folder
    /// linked from elsewhere it is refused and stays (`linkedFileCorrupt`), as a removal leaves it (`remove`).
    /// Under a second a family; afterwards, the read of a few lines. Issue 17: a Qwen whose renders all came out
    /// non-finite after the update from 0.21 was cured by removing its `composants/` folder, whose files are these.
    package func checkShared(_ m: ModelCard) async throws(EngineError) {
        let f = m.family, done = hashed(f)
        for file in shared(m) where !done.contains(line(file)) && isPresent(file) {
            try cancellation.check()
            try await EngineError.boundary {
                guard try await file.digest(of: path(file)) == file.digest else {
                    if let link = library.linkedFolder(of: path(file)) {
                        throw EngineError.linkedFileCorrupt(file: (file.place as NSString).lastPathComponent, folder: target(link))
                    }
                    journal("✗ \(file.place): not the pinned bytes, removed")
                    try FileManager.default.removeItem(atPath: path(file))
                    throw EngineError.corruptMap(file: path(file))
                }
                record(f, file)
            }
        }
    }

    // MARK: - Removing

    /// **Removes the weights of a model at `places`** (`Library.present`): their files, what an interrupted download left
    /// of them, and the family's folder once empty; the common files go with the family's last DiT. What another model ready to
    /// render reads stays, and what a writer installed alone writes with (`leaving`) — and `keeping`'s, installed or not:
    /// the stack about to take their place. Returns the bytes freed. A linked file loses its link, never its target, nor
    /// does a linked folder (`remove`).
    @discardableResult
    package func uninstall(_ m: ModelCard, weights places: Set<String>, keeping: Stack? = nil) throws(EngineError) -> Int {
        let freed = try remove(leaving(m, places, keeping: keeping))
        // Making room for another stack is no goodbye to the family: its records wait for it.
        tidy(m.family, records: keeping == nil)
        return freed
    }

    /// Removes what a stack has to itself among those whole on disk — or the whole model (`stack: nil`).
    @discardableResult
    package func uninstall(_ m: ModelCard, stack: Stack? = nil, keeping: Stack? = nil) throws(EngineError) -> Int {
        try uninstall(m, weights: own(m, stack.map { [$0] }), keeping: keeping)
    }

    /// Deletes `files` with what an interrupted download left of them; returns the bytes freed. **Through a folder linked from elsewhere, no
    /// file goes**: another app may read it. The link goes instead, once nothing the library still reads lies behind it.
    func remove(_ files: [PublishedFile]) throws(EngineError) -> Int {
        let fm = FileManager.default
        var freed = 0
        try EngineError.boundary {
            let links = linksGoing(files)
            for file in files {
                let link = library.linkedFolder(of: path(file))
                for p in [link == nil ? path(file) : nil, Downloader.partial(path(file)), Downloader.ledger(path(file))].compactMap({ $0 }) where (try? fm.attributesOfItem(atPath: p)) != nil {
                    freed += Library.reclaimable(p)
                    try fm.removeItem(atPath: p)
                }
            }
            for link in links { try fm.removeItem(atPath: link) }
        }
        return freed
    }

    /// The folders linked from elsewhere that `files` are reached through, but those the library still reads another file behind.
    private func linksGoing(_ files: [PublishedFile]) -> Set<String> {
        let links = Set(files.compactMap { library.linkedFolder(of: path($0)) })
        guard !links.isEmpty else { return [] }
        let going = Set(files.map(\.place))
        let read = Set(Family.allCases.flatMap(\.allFiles).map(\.place)).subtracting(going).map(library.map) + library.importedWeights().map { library.map($0.place) }
        return links.filter { link in !read.contains { $0.hasPrefix(link + "/") && FileManager.default.fileExists(atPath: $0) } }
    }

    /// **The family's folder once no DiT of it is there**: its records go (`records`), and the folders the files
    /// leave empty, deepest first — never one that still holds something, nor anything in a folder linked from elsewhere.
    func tidy(_ f: Family, records: Bool = true) {
        let fm = FileManager.default
        guard library.linkedFolder(of: library.components(f) + "/hashed") == nil else { return }
        if records, library.presentDiTs(f).isEmpty {
            for name in Library.records where name != "writer" && (name != "hashed" || writer(f) == nil) {
                try? fm.removeItem(atPath: library.components(f) + "/" + name)
            }
        }
        let folder = library.components(f)
        let folders = (fm.enumerator(atPath: folder)?.allObjects as? [String] ?? []).filter { Library.isFolder(folder + "/" + $0) }
        for sub in folders.sorted(by: { $0.count > $1.count }) + [""] {
            let p = sub.isEmpty ? folder : folder + "/" + sub
            if (try? fm.contentsOfDirectory(atPath: p).filter { $0 != ".DS_Store" })?.isEmpty == true { try? fm.removeItem(atPath: p) }
        }
    }

    /// **Throws away what interrupted downloads left** (`Library.interrupted`) — never one being written: a download holds its
    /// `.partiel` locked. Returns the bytes freed.
    @discardableResult
    package func clean() throws(EngineError) -> Int {
        var freed = 0
        try EngineError.boundary {
            for path in library.interrupted() {
                let fd = open(path, O_RDONLY)
                guard fd >= 0 else { continue }
                defer { close(fd) }
                guard flock(fd, LOCK_EX | LOCK_NB) == 0 else { continue }      // being written
                freed += Library.reclaimable(path)
                try FileManager.default.removeItem(atPath: path)
                // A folder of the Hub's goes with its last file (`rmdir` takes an empty one alone).
                let folder = (path as NSString).deletingLastPathComponent
                if (folder as NSString).lastPathComponent.hasPrefix(UploadStore.hub) { rmdir(folder) }
            }
        }
        return freed
    }
}
