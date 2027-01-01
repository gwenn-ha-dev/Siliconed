import Foundation

// **A model's turbo LoRA, downloaded** (`TurboLoRA`): with the model (`install(_:stack:turbo:)`) or alone, over a model
// installed. The same download as the model's files: resumed, stopped, its size and its digest checked before it bears its name.

extension Installer {
    /// The model's turbo LoRA when it is not there yet.
    package func missingTurbo(_ m: ModelCard) -> [PublishedFile] { [m.turbo?.file].compactMap(\.self).filter { !isPresent($0) } }

    /// What an interrupted attempt left out of the turbo LoRA's bytes.
    package func turboLeft(_ m: ModelCard) -> Int {
        missingTurbo(m).reduce(0) { $0 + $1.bytes - Downloader.resumable($1, at: path($1)) }
    }

    /// **Downloads the model's turbo LoRA alone**, under the model's license, which is its own: refused before the first
    /// byte when it is not accepted or the volume cannot take what is left.
    package func installTurbo(_ m: ModelCard) async throws(EngineError) {
        guard let turbo = m.turbo else { throw .unknownModel(model: "\(m.id) turbo") }
        guard Licenses.implicit || library.isLicenseAccepted(m) else { throw .licenseNotAccepted(model: m.id) }
        journal("── \(turbo.name)")
        try cancellation.check()
        let files = missingTurbo(m), left = turboLeft(m)
        if let free = library.freeSpace(), left > free { throw .diskFull(needed: left, available: free) }
        try await fetch(files, of: m, total: files.reduce(0) { $0 + $1.bytes })
        journal(files.isEmpty ? "  already there" : Self.installed(files, turbo.file.bytes))
    }
}
