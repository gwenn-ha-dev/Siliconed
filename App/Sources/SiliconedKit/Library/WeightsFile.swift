import Foundation
import Measurement

/// **A file a component is read from**, among those the library holds: its place in `store/` and its format, read in its
/// header. What the rack's menus list, what a render's metadata name, what the kept settings keep.
package struct WeightsFile: Codable, Sendable, Hashable, Identifiable {
    package var component: Component
    /// Its place in `store/`, the same wherever the library is moved.
    package var place: String
    package var format: WeightFormat?
    package var id: String { place }

    package init(component: Component, place: String, format: WeightFormat?) {
        (self.component, self.place, self.format) = (component, place, format)
    }

    /// **The file as one names it**: its file's name; shards behind an index, their folder's.
    package var name: String {
        let path = place as NSString
        return place.hasSuffix(".index.json") ? (path.deletingLastPathComponent as NSString).lastPathComponent : path.lastPathComponent
    }

    /// Its name without the extension: a menu's line.
    package var stem: String { Self.isWeights(name) ? (name as NSString).deletingPathExtension : name }

    /// **The files a component is read from**, by their extension: a LoRA is a `.safetensors` alone.
    package static let extensions = ["safetensors", "gguf"]
    package static func isWeights(_ name: String) -> Bool { extensions.contains((name as NSString).pathExtension.lowercased()) }

    /// `krea2_turbo_int8_convrot.safetensors:int8`: a PNG's key, the format after the last colon as a LoRA's strength is.
    package var text: String { name + ":" + (format?.label ?? "unknown") }

    /// `text` read back: the name and the format, no place — a library has to be asked for it (`WeightChoices.file`).
    package static func parse(_ text: String) -> (name: String, format: WeightFormat?)? {
        guard let colon = text.lastIndex(of: ":"), colon != text.startIndex else { return nil }
        let format = String(text[text.index(after: colon)...])
        guard format == "unknown" || WeightFormat(rawValue: format) != nil else { return nil }
        return (String(text[..<colon]), WeightFormat(rawValue: format))
    }
}

extension Component {
    /// Its name on a command line: `--text-encoder`, `set text-encoder`.
    package var argument: String { self == .text ? "text-encoder" : rawValue }
    /// Its key in the metadata of an image and in the remote control's JSON.
    package var key: String { self == .text ? "text_encoder" : rawValue }
    /// Its key in A1111's text (`Infotext`).
    package var infotext: String {
        switch self {
        case .text: "Text encoder"
        case .dit: "DiT"
        case .vae: "VAE"
        }
    }

    /// The flags that name a component's file: `--text-encoder`, `--dit`, `--vae`.
    package static let flags = Set(allCases.map { "--" + $0.argument })
    /// The files a command line names by them, as typed.
    package static func named(in flags: Flags) -> [Component: String] {
        Dictionary(uniqueKeysWithValues: allCases.compactMap { c in flags.value("--" + c.argument).map { (c, $0) } })
    }

    package init?(argument: String) {
        guard let c = Self.allCases.first(where: { $0.argument == argument }) else { return nil }
        self = c
    }
}

/// **What a model may be made of**: every file the library holds for each of its components, and the one a render reads.
package struct WeightChoices: Codable, Sendable, Equatable {
    package var files: [WeightsFile]
    /// The place read for each component.
    package var read: [Component: String]

    package init(files: [WeightsFile] = [], read: [Component: String] = [:]) { (self.files, self.read) = (files, read) }

    package func of(_ c: Component) -> [WeightsFile] { files.filter { $0.component == c } }
    /// The file read for `c`, where it is there.
    package func file(_ c: Component) -> WeightsFile? { files.first { $0.component == c && $0.place == read[c] } }
    /// Those read, in the components' order.
    package var chosen: [WeightsFile] { Component.allCases.compactMap(file) }

    package var formats: WeightFormats {
        WeightFormats(dit: file(.dit)?.format, text: file(.text)?.format, vae: file(.vae)?.format)
    }

    /// **The files `word` designates for `c`**, as one writes it: a place, a file's name with or without its extension, or a
    /// format — several where the word does not tell them apart.
    package func files(_ word: String, _ c: Component) -> [WeightsFile] {
        let all = of(c), w = word.lowercased()
        if let exact = all.first(where: { $0.place == word }) { return [exact] }
        let named = all.filter { $0.name.lowercased() == w || $0.stem.lowercased() == w }
        return named.isEmpty ? all.filter { $0.format?.label == w } : named
    }

    /// The file an image's metadata name (`WeightsFile.parse`): of that name and in that format; `nil` once it is gone.
    package func file(named name: String, format: WeightFormat?, _ c: Component) -> WeightsFile? {
        of(c).first { $0.name == name && $0.format == format }
    }
}

extension Library {
    /// Every file a render of `card` may read, component by component, and those it reads. An imported model is its own
    /// DiT: it has no other.
    package func choices(_ card: ModelCard) -> WeightChoices {
        let files = Component.allCases.flatMap { c -> [WeightsFile] in
            admitted(card, c).map { WeightsFile(component: c, place: $0, format: WeightFormat.read(at: path($0))) }
        }
        return WeightChoices(files: files, read: places(card))
    }

    /// The places a render of `card` may read `c` at.
    private func admitted(_ card: ModelCard, _ c: Component) -> [String] {
        if c == .dit, let own = card.map { return [own] }
        return present(card, c).map(\.place)
    }

    func path(_ place: String) -> String { place.hasPrefix("/") ? place : map(place) }

    /// **The files a render of `card` reads when it names some of them** (`Request.weights`): those, the others the
    /// library's. One no longer there, or never the component's, is refused by its path: another in its place would be
    /// another image.
    package func places(_ card: ModelCard, naming weights: [Component: String]) throws(EngineError) -> [Component: String] {
        for (c, place) in weights where !admitted(card, c).contains(place) { throw .fileMissing(path: path(place)) }
        return places(card).merging(weights) { _, named in named }
    }

    /// **The choice as it stands, written**: what a render reads of `c` by default is read by name from now on, so that a file
    /// arriving beside it changes no render. Nothing where the library holds no file of `c`.
    func holdChoice(_ card: ModelCard, _ c: Component) throws(EngineError) {
        guard !present(card, c).isEmpty else { return }
        let read = weights(card, c)
        if chosen(card)[c] != read { try choose(card, [c: read]) }
    }
}
