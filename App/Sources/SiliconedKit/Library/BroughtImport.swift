import Foundation

// **A published file the user brings** (`ModelManifest.Weights.brought`): its publisher serves it to an account and a
// license accepted in a browser, and the app handles no key. The user downloads it there and imports it: known by its
// size and its sha256, whatever its name, it is copied to the place the catalogue gives it, and renders as the published
// model's own.

/// One such file: the model and the component it is.
package struct BroughtFile: Sendable {
    package let card: ModelCard
    package let component: Component
    package let file: PublishedFile
    package init(card: ModelCard, component: Component, file: PublishedFile) {
        (self.card, self.component, self.file) = (card, component, file)
    }
}

extension ModelImport {
    /// Every file of the catalogue the user brings.
    package static let brought: [BroughtFile] = ModelCard.allCards.flatMap { card in
        Component.allCases.flatMap { c in
            card.weights(c).flatMap(\.files).filter(\.brought).map { BroughtFile(card: card, component: c, file: $0) }
        }
    }

    /// Which of `among` the file at `path` is, byte for byte; `nil` when none. The size first: the hash — seconds on a
    /// large file — only when a size agrees. `sha256`: the digest its publisher already said.
    static func broughtFile(_ path: String, among: [BroughtFile], sha256: String? = nil) async throws -> BroughtFile? {
        guard let bytes = Library.fileSize(path) else { return nil }
        let sized = among.filter { $0.file.bytes == bytes }
        guard !sized.isEmpty else { return nil }
        let digest = if let sha256 { sha256 } else { try await Hashes.shared.sha256(path) }
        return sized.first { $0.file.digest == .sha256(digest) }
    }

    /// **The brought file copied to its place**, whole or not at all (`copyIn`), and what an earlier download left
    /// there thrown away.
    static func lay(_ found: BroughtFile, from file: String, in b: Library, cancellation: Cancellation?) throws -> Outcome {
        let target = b.map(found.file.place), name = ((file as NSString).lastPathComponent as NSString).deletingPathExtension
        try FileManager.default.createDirectory(atPath: (target as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        try copyIn(file, to: target, cancellation: cancellation)
        try? FileManager.default.removeItem(atPath: Downloader.ledger(target))
        let family = found.card.family
        return Outcome(kind: .published, family: family, families: [family], name: name, path: target,
                       identifier: found.component == .dit ? found.card.id : nil)
    }
}
