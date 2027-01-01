import Foundation

// **What the library holds of a model, component by component, and which file a render reads.** Several formats of a
// component stand side by side; the one read is the one chosen. The text encoder and the VAE are the family's, chosen once
// for its models; a DiT is its model's, each with its own choice:
//
//     store/composants/<family>/chosen    a line `<component>\t<place>` for each component chosen, one a model for the DiT
//
// An installation writes the files it brings there once they are all whole; before its first byte, the ones read by default are
// written by name (`holdChoice`): stopped or failed, no render reads another file.

extension Library {
    /// The weights of `component` whole on disk: the published ones in the manifest's order, then those the user imported
    /// (`importedPlaces`), which no published file makes; a language half only beside an encoder whose tower it takes (`tower`).
    package func present(_ card: ModelCard, _ component: Component) -> [ComponentWeights] {
        let installer = Installer(library: self)
        return card.weights(component).filter { $0.files.allSatisfy(installer.isPresent) }
            + importedPlaces(component).filter {
                $0.families.contains(card.family) && (component != .text || !rendering(map($0.place), [card.family]).isEmpty)
            }.map { ComponentWeights(place: $0.place, files: []) }
    }

    /// The published DiTs of the family whole on disk, whichever its models.
    func presentDiTs(_ f: Family) -> [ComponentWeights] { f.models.flatMap { present($0, .dit) } }

    /// **The file a render reads for `component`**, by its place in `store/`: the one chosen where it is there; else the
    /// only one there, or of several the first in int8 — the smallest, and the target is the small Macs —, else the first.
    /// With none there, the one chosen or the first published: the file said missing.
    package func weights(_ card: ModelCard, _ component: Component) -> String {
        let present = present(card, component), chosen = chosen(card)[component]
        if let chosen, present.contains(where: { $0.place == chosen }) { return chosen }
        if present.count > 1 {
            let formats = present.map { WeightFormat.read(at: map($0.place)) }
            if let k = formats.firstIndex(of: .int8) { return present[k].place }
        }
        guard let place = present.first?.place ?? card.weights(component).first(where: { $0.place == chosen })?.place ?? card.weights(component).first?.place else {
            fatalError("\(card.id)'s manifest publishes no \(component.rawValue)")
        }
        return place
    }

    /// The file a render of `card` reads for each component, the DiT its own where it was imported.
    package func places(_ card: ModelCard) -> [Component: String] {
        Dictionary(uniqueKeysWithValues: Component.allCases.map { c in (c, (c == .dit ? card.map : nil) ?? weights(card, c)) })
    }

    /// **A render of the published model `card` has every file it reads**: a file of each component, and the common ones.
    package func isReady(_ card: ModelCard) -> Bool {
        card.common.allSatisfy(Installer(library: self).isPresent) && Component.allCases.allSatisfy { !present(card, $0).isEmpty }
    }

    /// The files the user has still to bring for a render of `card`: those of each component it has no file of.
    package func awaited(_ card: ModelCard) -> [PublishedFile] {
        Component.allCases.filter { present(card, $0).isEmpty }.flatMap { card.weights($0).flatMap(\.files).filter(\.brought) }
    }

    /// **All `card` lacks is what the user brings**: its common files are there, and every component without a file is one
    /// no installation downloads.
    package func awaitsOnlyBrought(_ card: ModelCard) -> Bool {
        !awaited(card).isEmpty && card.common.allSatisfy(Installer(library: self).isPresent)
            && Component.allCases.allSatisfy { c in !present(card, c).isEmpty || card.weights(c).allSatisfy { $0.files.allSatisfy(\.brought) } }
    }

    /// Whether `f` must be installed before a model of it is imported: neither ready nor waiting for the user's file alone.
    package func needsInstall(_ f: Family) -> Bool { !isReady(f) && !f.models.contains(where: awaitsOnlyBrought) }

    /// One of its models at least is ready: what an imported DiT needs of the family is there.
    package func isReady(_ f: Family) -> Bool { f.models.contains(where: isReady) }

    /// The stack a render reads, where the files chosen are one whole (`ModelCard.stack`); `nil`, a mix.
    package func stack(of card: ModelCard) -> Stack? { card.stack(places(card)) }

    /// **The text encoder the family's writer reads**: the one it was installed alone with (`Installer.writer`) — an int8
    /// one taken for a Mac's memory writes, whichever renders —, else the render's.
    package func writerEncoder(_ f: Family) -> String { Installer(library: self).writer(f) ?? weights(ModelCard.of(f), .text) }

    // MARK: - The choice

    func chosenPath(_ f: Family) -> String { components(f) + "/chosen" }

    /// What the library's records of a family are named, beside its files: never a leftover (`legacyFiles`). `variant`:
    /// the version aimed at of the apps up to 0.35, read no more, removed at the first choice.
    static let records = ["chosen", "writer", "hashed", "variant"]

    private func choices(_ f: Family) -> [(component: Component, place: String)] {
        guard let text = try? String(contentsOfFile: chosenPath(f), encoding: .utf8) else { return [] }
        return text.split(separator: "\n").compactMap { line in
            let parts = line.split(separator: "\t", maxSplits: 1).map(String.init)
            guard parts.count == 2, let c = Component(rawValue: parts[0]) else { return nil }
            return (c, parts[1])
        }
    }

    /// A line of the DiT is a model's by its place, which one model alone publishes.
    private func isChoice(_ line: (component: Component, place: String), of card: ModelCard) -> Bool {
        line.component != .dit || card.weights(.dit).contains { $0.place == line.place }
    }

    func chosen(_ card: ModelCard) -> [Component: String] {
        choices(card.family).filter { isChoice($0, of: card) }.reduce(into: [:]) { $0[$1.component] = $1.place }
    }

    /// **The files a render of `card` reads from now on**, for the components `places` names; the others keep theirs. A text
    /// encoder and a VAE are chosen for every model of its family.
    package func choose(_ card: ModelCard, _ places: [Component: String]) throws(EngineError) {
        let f = card.family
        let others = choices(f).filter { places[$0.component] == nil || !isChoice($0, of: card) }
        let all = others + places.map { (component: $0.key, place: $0.value) }
        let lines = Component.allCases.flatMap { c in all.filter { $0.component == c }.map { "\(c.rawValue)\t\($0.place)\n" } }.joined()
        try EngineError.boundary {
            try FileManager.default.createDirectory(atPath: components(f), withIntermediateDirectories: true)
            try Data(lines.utf8).write(to: URL(fileURLWithPath: chosenPath(f)), options: .atomic)
            try? FileManager.default.removeItem(atPath: components(f) + "/variant")
        }
    }
}
