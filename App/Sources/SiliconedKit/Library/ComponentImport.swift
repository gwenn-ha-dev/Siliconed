import Foundation
import os

// **A text encoder or a VAE the user brings**, in whatever format its author saved it: recognized by the tensors its
// family's graphs read in it (`FamilyTraits.tensors(_:)`), copied as it is beside the published ones, and one more file a
// render may read (`Library.present`):
//
//     store/importes/<family>/text/<name>.safetensors
//     store/importes/<family>/vae/<name>.safetensors
//
// **One file, every family whose graphs it fits**: Anima and Krea 2 read one VAE. It is kept once, under the first of them,
// and the others find it there. Unlike a model, it needs no family installed first: it is what one is made of.

extension ModelImport {
    /// **The families whose `component` the tensors are**: those whose graphs lack none. `tower`: the file holds a vision
    /// tower. A text encoder is a family's only if its own does or does not likewise: Qwen3-VL-4B, less its tower, has the
    /// names and the shapes of Qwen3-4B, and one read as the other gives a plausible, wrong picture.
    static func families(_ component: Component, tower: Bool, shape: (String) -> [Int]?) -> [Family] {
        Family.allCases.filter { f in
            guard !tensors(of: f, component).isEmpty else { return false }
            if component == .text, f.traits.manifest.text?.hasTower != tower { return false }
            return lacking(f, component, shape: shape).isEmpty
        }
    }

    /// A language half alone (`MapWeights.towerApart`) is also, after those that read it whole, of every family that lacks
    /// nothing in it but the tower: it renders there with the tower of another encoder (`Library.tower`).
    static func families(_ component: Component, of map: MapWeights) -> [Family] {
        let whole = families(component, tower: map.towerApart || map.keys.contains { $0.hasPrefix("visual.") || $0.hasPrefix("model.visual.") }, shape: map.ownShape)
        guard component == .text, map.towerApart else { return whole }
        return whole + Family.allCases.filter { f in
            guard f.readsTower, !whole.contains(f), let tower = try? f.traits.towerTensors() else { return false }
            return lacking(f, .text, shape: map.ownShape).allSatisfy { tower[$0] != nil }
        }
    }

    /// Whether the text encoder at `path` is a language half, its tower in a file of its own; read once (`ReadOnce`).
    static func towerApart(_ path: String) -> Bool { halves.value(path) { LlamaNames.apartFromItsTower([path]) } }
    private static let halves = ReadOnce<Bool>()

    /// The same of a file of the library, read once (`ReadOnce`): `Library.present` asks at every look at a family.
    static func families(_ component: Component, at path: String) -> [Family] {
        fitting.value(path) {
            let map = try? MapWeights(path)
            return Dictionary(uniqueKeysWithValues: [Component.text, .vae].map { c in (c, map.map { families(c, of: $0) } ?? []) })
        }[component] ?? []
    }
    private static let fitting = ReadOnce<[Component: [Family]]>()

    /// **Where a file named `stem` goes in `folder`**: under its own name, unless another file has it — the name of a
    /// trainer's every output (`pytorch_lora_weights`) or of a repository's every model. Both are kept, the newcomer's format
    /// said in its name where it tells them apart (`vae-fp32`), else a number (« tuned 2 »). `held`: the very file is there
    /// already, byte for byte, nothing to copy.
    static func place(_ stem: String, of file: String, in folder: String) -> (stem: String, path: String, held: Bool) {
        let own = (file as NSString).pathExtension.lowercased()
        // The file of that name already there, whichever its extension: an identifier is a name without it.
        func base(_ s: String) -> String { (folder as NSString).appendingPathComponent(s) }
        func there(_ s: String) -> String? { WeightsFile.extensions.map { base(s) + "." + $0 }.first(where: FileManager.default.fileExists) }
        func same(_ path: String) -> Bool {
            Library.fileSize(path) == Library.fileSize(file) && FileManager.default.contentsEqual(atPath: path, andPath: file)
        }
        guard let first = there(stem) else { return (stem, base(stem) + "." + own, false) }
        if same(first) { return (stem, first, true) }
        let format = WeightFormat.read(at: file), told = format != nil && format != WeightFormat.read(at: first)
        let named = told ? "\(stem)-\(format!.label)" : stem
        var n = told ? 1 : 2
        while true {
            let s = n == 1 ? named : "\(named) \(n)"
            guard let held = there(s) else { return (s, base(s) + "." + own, false) }
            if same(held) { return (s, held, true) }
            n += 1
        }
    }

    /// Removes a text encoder or a VAE the user imported: its file. A render that read it reads another (`Library.weights`).
    package static func remove(_ weights: ImportedWeights, in b: Library) throws(EngineError) {
        try EngineError.boundary { try FileManager.default.removeItem(atPath: b.map(weights.place)) }
    }
}

/// **A text encoder or a VAE the user imported**, as the library lists it.
package struct ImportedWeights: Sendable, Identifiable, Equatable, Codable {
    package let component: Component
    /// The families that read it, the first the one it is kept under.
    package let families: [Family]
    /// Its file's name, without its extension.
    package let stem: String
    package let format: WeightFormat?
    package let bytes: Int
    /// Its place in `store/`.
    package let place: String
    /// The families that render with it by another encoder's vision tower (`Library.tower`); nil from an app that does not say.
    package var borrowing: [Family]?

    package init(component: Component, families: [Family], stem: String, format: WeightFormat?, bytes: Int, place: String, borrowing: [Family] = []) {
        self.borrowing = borrowing
        (self.component, self.families, self.stem, self.format, self.bytes, self.place) = (component, families, stem, format, bytes, place)
    }

    /// `krea2/vae/my_vae`: what a removal names.
    package var id: String { "\(families[0].rawValue)/\(component.rawValue)/\(stem)" }
    package var name: String { stem.replacingOccurrences(of: "_", with: " ") }
}

extension Family {
    /// Its text reads pictures, through the tower in its encoder's file.
    var readsTower: Bool { traits.manifest.text?.vision != nil }
}

extension Library {
    /// **The file whose vision tower a render of `f` reads beside the text encoder at `encoder`** (places in `store/`, or absolute): the
    /// encoder's own, or, for a language half, that of the first encoder of the family there that has one — the publisher's, not
    /// the half's author's. Missing where there is none.
    package func tower(_ f: Family, beside encoder: String) throws -> String {
        guard f.readsTower, ModelImport.towerApart(path(encoder)) else { return encoder }
        guard let whole = towered(f).first else { throw MissingFile(path(f.weights(.text).first?.place ?? encoder), .map) }
        return whole
    }

    /// The text encoders of `f` there that hold a tower.
    private func towered(_ f: Family) -> [String] {
        let installer = Installer(library: self)
        return f.weights(.text).filter { $0.files.allSatisfy(installer.isPresent) }.map(\.place)
            + importedPlaces(.text).filter { $0.families.contains(f) && !ModelImport.towerApart(map($0.place)) }.map(\.place)
    }

    /// **The families of `families` that render with the text encoder at `path`**: a language half needs another encoder's tower
    /// for those that read one.
    func rendering(_ path: String, _ families: [Family]) -> [Family] {
        guard ModelImport.towerApart(path) else { return families }
        return families.filter { !$0.readsTower || !towered($0).isEmpty }
    }

    /// The same of a file about to be imported; refused where every family that reads it lacks a tower, by what to install.
    @discardableResult
    package func admitEncoder(_ file: String) throws(EngineError) -> [Family] {
        let families = ModelImport.families(.text, at: file), rendering = rendering(file, families)
        guard rendering.isEmpty, let first = families.first else { return rendering }
        throw .importNeedsTower(file: (file as NSString).lastPathComponent, model: ModelCard.of(first).id)
    }

    /// Those of `families` that take their tower elsewhere to render with the text encoder at `path`.
    package func borrowing(_ path: String, _ families: [Family]) -> [Family] {
        ModelImport.towerApart(path) ? rendering(path, families).filter(\.readsTower) : []
    }

    /// The folder of the text encoders or the VAEs kept under `family`.
    package func importedFolder(_ family: Family, _ component: Component) -> String { importedFolder(family) + "/" + component.rawValue }

    /// The imported files of `component` (the text encoder, the VAE; a DiT is a model of its own, `importedCards`), by
    /// family then by name: the place of each, and the families that read it.
    func importedPlaces(_ component: Component) -> [(place: String, stem: String, families: [Family])] {
        guard component != .dit else { return [] }
        return Family.allCases.flatMap { owner -> [(place: String, stem: String, families: [Family])] in
            let folder = importedFolder(owner, component)
            let names = (try? FileManager.default.contentsOfDirectory(atPath: folder)) ?? []
            return names.filter(WeightsFile.isWeights).sorted().compactMap { name in
                let families = ModelImport.families(component, at: folder + "/" + name)
                guard families.first == owner else { return nil }
                return ("importes/\(owner.rawValue)/\(component.rawValue)/\(name)", (name as NSString).deletingPathExtension, families)
            }
        }
    }

    /// The text encoders and the VAEs the user imported, each with its format and its bytes.
    package func importedWeights() -> [ImportedWeights] {
        Component.allCases.flatMap { c in
            importedPlaces(c).map { p in
                ImportedWeights(component: c, families: p.families, stem: p.stem, format: WeightFormat.read(at: map(p.place)),
                                bytes: Self.fileSize(map(p.place)) ?? 0, place: p.place,
                                borrowing: c == .text ? borrowing(map(p.place), p.families) : [])
            }
        }
    }
}
