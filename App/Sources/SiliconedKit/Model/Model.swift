import Foundation

// **A model: a preset chain, a name and a license.** Each family's folder holds its modules, its card and the
// constructor of its chain; `construct` below reaches each through its family's traits, naming none.

/// **A model is a preset chain, a name and a license.** Its files are read from a `Library`
/// and checked at construction: a missing file throws here, before a minute of computation, with
/// its full path.
///
/// The constructors and `named` take the library under the same label, `in:` — that of
/// `ModelCard.missing(in:)`. A custom chain becomes a model through
/// `Model(card:chain:)`: it is the only thing `render` and `renderBatch` take.
package struct Model: Sendable {
    /// The name, the license, the recommended formats: what the catalog knows without opening anything.
    package let card: ModelCard
    package let chain: Chain
    /// The library it was built from, every file checked there (`Model.named`): whose licenses a render reads, and
    /// whose installation it holds the render lock of (`Preflight.run`). `nil` for a hand-composed chain.
    package let library: Library?
    /// **How the installed weights are stored** (`WeightFormats`), read once with the model; empty for a hand-composed chain.
    package var formats = WeightFormats()
    /// The place of each component's file it was built on; empty for a hand-composed chain.
    package var places: [Component: String] = [:]

    /// A hand-composed chain, under the sheet of the model whose denoiser it holds.
    package init(card: ModelCard, chain: Chain) { self.card = card; self.chain = chain; self.library = nil }

    package init(card: ModelCard, library: Library, chain: Chain) {
        self.card = card; self.chain = chain; self.library = library
    }

    /// `z-image` — what `--model` accepts; an imported model is
    /// called `<family>/<name>` (`z-image/my-model`).
    package var identifier: String { card.id }
    package var name: String { card.name }
    /// The architecture — the target a LoRA declares.
    package var family: Family { card.family }

    package static let identifiers = ModelCard.allCards.map(\.id)

    package enum Failure: Error, CustomStringConvertible {
        case unknown(String)
        package var description: String {
            switch self {
            case .unknown(let name):
                return "unknown model '\(name)' — \(Model.identifiers.joined(separator: ", "))"
            }
        }
    }

    /// The model `identifier` of the library — `EngineError.modelNotInstalled` if a file is missing
    /// (`ModelCard.missing(in:)` says which), `unknownModel` if there is no such model.
    /// `weights`: the files it is built on, for the components it names (`Request.weights`); the library's for the others.
    package static func named(_ identifier: String, in b: Library, weights: [Component: String] = [:]) throws(EngineError) -> Model {
        try building(identifier) { try make(identifier, in: b, weights: weights) }
    }

    /// **The door of a model's construction**: a missing file is a model not installed.
    static func building(_ identifier: String, _ body: () throws -> Model) throws(EngineError) -> Model {
        do { return try body() } catch is MissingFile {
            throw .modelNotInstalled(model: identifier)
        } catch {
            throw EngineError(error)
        }
    }

    /// `named`, with the internal failure that says which file is missing.
    package static func make(_ identifier: String, in b: Library, weights: [Component: String] = [:]) throws -> Model {
        guard let card = b.card(identifier) else { throw Failure.unknown(identifier) }
        let places = try b.places(card, naming: weights)
        var model = try card.traits.model(b, card, places)
        model.formats = WeightFormats.read(places, in: b)
        model.places = places
        return model
    }

    /// **Every component's codes turned as it computes them**, else refused by the file's name: a model built — its chain says
    /// what the form offers —, never rendered. A DiT's by ConvRot's groups of 256, a text encoder's by those or not at all, of
    /// what its family reads, a VAE's not at all (`CodeNotes`).
    package func admitFormats() throws(EngineError) {
        for (component, format) in [(Component.dit, formats.dit), (.text, formats.text), (.vae, formats.vae)] {
            guard let format, [.int8, .int4].contains(format), let path = file(component) else { continue }
            let notes = CodeNotes([path]), turned = !notes.turned.isEmpty || !notes.turnedOtherwise.isEmpty
            if component == .vae, turned { throw .formatNotComputed(file: places[.vae] ?? path, format: "\(format.label) ConvRot") }
            if component == .dit, !notes.unturned.isEmpty || !notes.turnedOtherwise.isEmpty {
                throw .formatNotComputed(file: places[.dit] ?? path, format: "\(format.label) without ConvRot by 256")
            }
            // What the family reads there alone: MOSS-Image's encoder, as published, keeps a vision tower turned by 64 and by 16
            // that no graph of its reads.
            if component == .text, case let read = ModelImport.tensors(of: card.family, .text),
               notes.turnedOtherwise.contains(where: { read[$0 + ".weight"] != nil }) {
                throw .formatNotComputed(file: places[.text] ?? path, format: "\(format.label) ConvRot by another group than 256")
            }
        }
    }

    /// Where `component`'s file lies on this Mac; nil for a hand-composed chain's.
    private func file(_ component: Component) -> String? {
        if component == .vae, let vae = chain.decoding as? any FileModule { return vae.path }
        return places[component].flatMap { $0.hasPrefix("/") ? $0 : library?.map($0) }
    }

    /// The files it reads, each with its format: what its images' metadata name.
    package var files: [WeightsFile] {
        [(Component.dit, formats.dit), (.text, formats.text), (.vae, formats.vae)].compactMap { c, format in
            places[c].map { WeightsFile(component: c, place: $0, format: format) }
        }
    }

    /// The card's chain over the library's files, each checked: what `missing(in:)` asks, without the formats.
    static func construct(_ card: ModelCard, in b: Library) throws -> Model {
        try card.traits.model(b, card, b.places(card))
    }

    /// The library's `store/<name>` map, if it is there (`MissingFile` otherwise, folded into
    /// `modelNotInstalled` by `building`).
    static func map(_ name: String, _ b: Library) throws -> String {
        let path = name.hasPrefix("/") ? name : b.map(name)
        guard FileManager.default.fileExists(atPath: path) else { throw MissingFile(path, .map) }
        return path
    }
}
