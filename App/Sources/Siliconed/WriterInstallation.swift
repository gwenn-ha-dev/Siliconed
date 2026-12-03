import Foundation

// **The writer installed alone** (`FamilyTraits.writerAlone`): the files a family's text encoder writes with — its
// encoder and its tokenizer, a part of the family's own — downloaded without its image model, so that the Prompt Lab
// writes on a Mac that does not render with that family. It is an installation of its own:
//
//     store/composants/<family>/writer    the version the writer was installed in, written before its first byte
//
// Its files are the family's, at the family's places: installing the family afterwards downloads none of them again, and
// removing either keeps what the other still reads (`Installer.placesRead`).

extension Family {
    /// The published files the family's writer reads in version `v`; none when it has no writer to install alone.
    package func writerFiles(_ v: Variant) -> [PublishedFile] { traits.writerAlone?.files[v] ?? [] }

    /// The families whose writer installs alone.
    package static var writers: [Family] { allCases.filter { $0.traits.writerAlone != nil } }

    /// What the writer takes on disk in version `v`.
    package func writerSize(_ v: Variant) -> Int { writerFiles(v).reduce(0) { $0 + $1.bytes } }
}

extension Installer {
    /// The record of the writer's installation: its version.
    func writerMarker(_ f: Family) -> String { library.components(f) + "/writer" }

    /// **The version the family's writer was installed alone in**, once its files are whole; `nil` otherwise — never
    /// installed, removed, or still downloading.
    package func writer(_ f: Family) -> Variant? {
        guard let text = try? String(contentsOfFile: writerMarker(f), encoding: .utf8),
              let v = Variant(rawValue: text.trimmingCharacters(in: .whitespacesAndNewlines)),
              !f.writerFiles(v).isEmpty, f.writerFiles(v).allSatisfy(isPresent) else { return nil }
        return v
    }

    /// **What installing the writer alone would do**: its files not on disk yet — none of those the family's installed
    /// versions already brought.
    package func writerPlan(_ f: Family, _ v: Variant) -> Plan {
        let files = f.writerFiles(v).filter { !isPresent($0) }
        let resumed = files.reduce(0) { $0 + Downloader.resumable($1, at: path($1)) }
        let onDisk = files.reduce(0) { $0 + min($1.bytes, Library.reclaimable(Downloader.partial(path($1)))) }
        return Plan(family: f, variant: v, files: files, bytes: files.reduce(0) { $0 + $1.bytes }, resumed: resumed,
                    onDisk: max(resumed, onDisk), free: library.freeSpace())
    }

    /// **Installs the family's writer alone**, under the family's license: refused before the first byte when it is not
    /// accepted or the volume cannot take what is left. A version installed alone takes the other's place once whole: the
    /// other's files go, but those a version of the family reads.
    package func installWriter(_ f: Family, variant v: Variant) async throws(EngineError) {
        guard !f.writerFiles(v).isEmpty else { throw .unknownModel(model: "\(f.rawValue) writer \(v.rawValue)") }
        let card = f.traits.card
        guard Licenses.implicit || library.isLicenseAccepted(card) else { throw .licenseNotAccepted(model: card.id) }
        let plan = writerPlan(f, v)
        journal("── \(f.traits.writerAlone?.name ?? f.name) (\(v.rawValue))")
        try cancellation.check()
        guard plan.fits else { throw .diskFull(needed: plan.needed, available: plan.free) }
        let marker = writerMarker(f), before = writer(f)
        try EngineError.boundary {
            try FileManager.default.createDirectory(atPath: (marker as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
            try Data(v.rawValue.utf8).write(to: URL(fileURLWithPath: marker), options: .atomic)
        }
        let files = plan.files, total = plan.bytes
        try await EngineError.boundary {
            var before = 0
            for (k, file) in files.enumerated() {
                try cancellation.check()
                try await Downloader.fetch(file, to: path(file), cancellation: cancellation,
                                           received: told(file, index: k + 1, count: files.count, before: before, total: total),
                                           journal: journal)
                before += file.bytes
                if shared(f).contains(file) { record(f, file) }
            }
        }
        if let before, before != v {
            let kept = placesRead(besides: [])
            _ = try remove(f.writerFiles(before).filter { !kept.contains($0.place) })
        }
        journal(files.isEmpty ? "  already there" : String(format: "  installed: %d file%@, %.2f GB", files.count, files.count == 1 ? "" : "s", Double(total) / 1e9))
    }

    /// **The writer's files no installed version of the family reads**: what removing the writer gives back, and what the
    /// writer's own line counts on disk (`Library.Occupancy.writers`).
    package func writerOwn(_ f: Family) -> [PublishedFile] {
        guard let v = writer(f) else { return [] }
        return f.writerFiles(v).filter { !placesRead(besides: [], writerGoing: f).contains($0.place) }
    }

    /// **Removes the family's writer**: its record, then its files no installed version reads, of any family. Returns the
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
