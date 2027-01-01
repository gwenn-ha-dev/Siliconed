import Foundation

// **Installing a restorer**: its DiT, and the VAE of the family it reads, at the place that family's own installation gives
// it — downloaded once, whoever comes first. No record: its DiT is read by nothing else, so whole on disk, it is installed.

extension Restorer {
    /// The family's VAE it reads: the one published in the publisher's precision, its file pinned.
    package var vaeFiles: [PublishedFile] {
        let card = ModelCard.of(family)
        return card.places(.float)[.vae].map { card.files([.vae: $0]) }?.filter { f in card.weights(.vae).contains { $0.files.contains(f) } } ?? []
    }

    /// Every file `stack` reads.
    package func files(_ stack: Stack) -> [PublishedFile] { (file(stack).map { [$0] } ?? []) + vaeFiles }

    /// What `stack` takes on disk.
    package func size(_ stack: Stack) -> Int { files(stack).reduce(0) { $0 + $1.bytes } }

    /// The stack to install unless told: the lighter.
    package var preselectedStack: Stack { stacks.contains(.int8) ? .int8 : .float }

    /// **What the user reads before the first byte**: its license's pages, then the card of the repository its VAE comes from.
    package var licensePages: [URL] {
        let own = license.pages.map { Repository($0[0], repositories[$0[0]]!).page($0[1]) }
        return vaeFiles.map { $0.repository.page("README.md") }.reduce(into: own) { if !$0.contains($1) { $0.append($1) } }
    }
}

extension Library {
    /// Accepted, and for the license the manifest states today.
    package func isLicenseAccepted(_ r: Restorer) -> Bool { acceptedLicenses()[r.id] == r.license.text }

    /// Records that the user accepted `r`'s license.
    package func acceptLicense(_ r: Restorer) throws(EngineError) { try acceptLicense(r.license.text, of: r.id) }
}

extension Installer {
    /// **The stack `r` enlarges with**: the one whose every file is whole; `nil` where none is.
    package func installed(_ r: Restorer) -> Stack? {
        ([r.preselectedStack] + r.stacks).first { r.files($0).allSatisfy(isPresent) }
    }

    /// The paths `r` enlarges with, its DiT's and its VAE's; `nil` where it is not installed.
    package func paths(_ r: Restorer) -> (dit: String, vae: String)? {
        guard let stack = installed(r), let dit = r.file(stack), let vae = r.vaeFiles.first else { return nil }
        return (path(dit), path(vae))
    }

    /// What installing it would do.
    package func plan(_ r: Restorer, _ s: Stack) -> Plan {
        let files = r.files(s).filter { !isPresent($0) }
        let resumed = files.reduce(0) { $0 + Downloader.resumable($1, at: path($1)) }
        let onDisk = files.reduce(0) { $0 + min($1.bytes, Library.reclaimable(Downloader.partial(path($1)))) }
        return Plan(model: ModelCard.of(r.family), stack: s, files: files, bytes: files.reduce(0) { $0 + $1.bytes }, resumed: resumed,
                    onDisk: max(resumed, onDisk), free: library.freeSpace())
    }

    /// **Installs it**, under its own license: refused before the first byte when it is not accepted or the volume cannot take
    /// what is left. A stack installed takes the other's place once whole.
    package func install(_ r: Restorer, stack s: Stack) async throws(EngineError) {
        guard r.stacks.contains(s) else { throw .unknownModel(model: "\(r.id) \(s.rawValue)") }
        guard Licenses.implicit || library.isLicenseAccepted(r) else { throw .licenseNotAccepted(model: r.id) }
        let plan = plan(r, s)
        journal("── \(r.name) (\(s.rawValue))")
        try cancellation.check()
        guard plan.fits else { throw .diskFull(needed: plan.needed, available: plan.free) }
        try await fetch(plan.files, of: ModelCard.of(r.family), total: plan.bytes)
        _ = try remove(r.stacks.filter { $0 != s }.compactMap(r.file))
        journal(plan.files.isEmpty ? "  already there" : Self.installed(plan.files, plan.bytes))
    }

    /// **The files of `r` nothing else reads**: what removing it gives back, and what its own line counts on disk.
    package func own(_ r: Restorer) -> [PublishedFile] {
        let dits = r.stacks.compactMap(r.file)
        guard installed(r) != nil else { return dits }
        let kept = placesRead(besides: r.family.models, restorerGoing: r).union(r.family.models.flatMap { rendered($0) }.map(\.place))
        return dits + r.vaeFiles.filter { !kept.contains($0.place) }
    }

    /// Removes it, and returns the bytes freed.
    @discardableResult
    package func uninstall(_ r: Restorer) throws(EngineError) -> Int {
        let freed = try remove(own(r))
        tidy(r.family)
        return freed
    }
}
