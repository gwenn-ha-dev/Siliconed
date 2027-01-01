import Foundation

// **The writer installed alone** (`FamilyTraits.writerAlone`): the files a family's text encoder writes with — its
// encoder and its tokenizer, a part of the family's own — downloaded without its image model, so that the Prompt Lab
// writes on a Mac that does not render with that family. It is an installation of its own:
//
//     store/composants/<family>/writer    the text encoder it writes with, by its place, written before its first byte
//
// Its files are the family's, at the family's places: installing the family afterwards downloads none of them again, and
// removing either keeps what the other still reads (`Installer.placesRead`).

extension Family {
    /// The published files the family's writer reads with the text encoder at `encoder`; none when it has no writer to
    /// install alone, or no such encoder.
    package func writerFiles(_ encoder: String) -> [PublishedFile] {
        guard let alone = traits.writerAlone, let weights = weights(.text).first(where: { $0.place == encoder }) else { return [] }
        return weights.files + alone.tokenizers
    }

    /// Those of the text encoder of `stack`.
    package func writerFiles(_ stack: Stack) -> [PublishedFile] { ModelCard.of(self).places(stack)[.text].map { writerFiles($0) } ?? [] }

    /// The families whose writer installs alone.
    package static var writers: [Family] { allCases.filter { $0.traits.writerAlone != nil } }

    /// What the writer takes on disk with the text encoder of `stack`.
    package func writerSize(_ stack: Stack) -> Int { writerFiles(stack).reduce(0) { $0 + $1.bytes } }
}

extension Installer {
    /// The record of the writer's installation: its text encoder's place.
    func writerMarker(_ f: Family) -> String { library.components(f) + "/writer" }

    /// **The text encoder the family's writer was installed alone with**, by its place, once its files are whole; `nil` otherwise — never
    /// installed, removed, or still downloading.
    package func writer(_ f: Family) -> String? {
        guard let text = try? String(contentsOfFile: writerMarker(f), encoding: .utf8) else { return nil }
        let word = text.trimmingCharacters(in: .whitespacesAndNewlines)
        // The apps up to 0.35 recorded a version: its stack's encoder. Unread, the encoder went with the model.
        let encoder = Self.versions[word].flatMap { ModelCard.of(f).places($0)[.text] } ?? word
        let files = f.writerFiles(encoder)
        return !files.isEmpty && files.allSatisfy(isPresent) ? encoder : nil
    }
    private static let versions: [String: Stack] = ["standard": .float, "compact": .int8]

    /// **What installing the writer alone would do**: its files not on disk yet — none of those the family's
    /// installation already brought.
    package func writerPlan(_ f: Family, _ s: Stack) -> Plan {
        let files = f.writerFiles(s).filter { !isPresent($0) }
        let resumed = files.reduce(0) { $0 + Downloader.resumable($1, at: path($1)) }
        let onDisk = files.reduce(0) { $0 + min($1.bytes, Library.reclaimable(Downloader.partial(path($1)))) }
        return Plan(model: ModelCard.of(f), stack: s, files: files, bytes: files.reduce(0) { $0 + $1.bytes }, resumed: resumed,
                    onDisk: max(resumed, onDisk), free: library.freeSpace())
    }

    /// **Installs the family's writer alone**, under the family's license: refused before the first byte when it is not
    /// accepted or the volume cannot take what is left. An encoder installed alone takes the other's place once whole: the
    /// other goes, unless a render reads it.
    package func installWriter(_ f: Family, stack s: Stack) async throws(EngineError) {
        let card = ModelCard.of(f)
        guard let encoder = card.places(s)[.text], !f.writerFiles(encoder).isEmpty else { throw .unknownModel(model: "\(f.rawValue) writer \(s.rawValue)") }
        guard Licenses.implicit || library.isLicenseAccepted(card) else { throw .licenseNotAccepted(model: card.id) }
        let plan = writerPlan(f, s)
        journal("── \(f.traits.writerAlone?.name ?? f.name) (\(s.rawValue))")
        try cancellation.check()
        guard plan.fits else { throw .diskFull(needed: plan.needed, available: plan.free) }
        let marker = writerMarker(f), before = writer(f)
        let files = plan.files, total = plan.bytes
        try await fetch(files, of: card, total: total)
        // Recorded once whole: until then, stopped or the app gone, the one installed still writes.
        try EngineError.boundary {
            try FileManager.default.createDirectory(atPath: (marker as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
            try Data(encoder.utf8).write(to: URL(fileURLWithPath: marker), options: .atomic)
        }
        if let before, before != encoder {
            let kept = placesRead(besides: f.models).union(rendered(f))
            _ = try remove(f.writerFiles(before).filter { !kept.contains($0.place) })
        }
        journal(files.isEmpty ? "  already there" : Self.installed(files, total))
    }

    /// **The writer's files no render reads**: what removing the writer gives back, and what the writer's own line counts on
    /// disk (`Library.Occupancy.writers`).
    package func writerOwn(_ f: Family) -> [PublishedFile] {
        guard let encoder = writer(f) else { return [] }
        let kept = placesRead(besides: f.models, writerGoing: f).union(rendered(f))
        return f.writerFiles(encoder).filter { !kept.contains($0.place) }
    }

    /// What the family's own renders read, by place: its models' (`rendered(_:)`).
    private func rendered(_ f: Family) -> Set<String> { Set(f.models.flatMap { rendered($0) }.map(\.place)) }

    /// **Removes the family's writer**: its record, then its files no render reads, of any family. Returns the
    /// bytes freed.
    @discardableResult
    package func uninstallWriter(_ f: Family) throws(EngineError) -> Int {
        let going = writerOwn(f)
        try? FileManager.default.removeItem(atPath: writerMarker(f))
        let freed = try remove(going)
        tidy(f)
        return freed
    }
}
