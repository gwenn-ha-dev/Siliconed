import Foundation

/// **A preset: a rack set up once and kept under a name** — the model, the file of each component, the LoRAs, the steps, the guidance,
/// the solver, the size. Never a prompt, a seed nor an image: settings, not what was made. Read against the library when it is used
/// (`KeptSettings.restored`), so that one made on another Mac opens on this one with what is here.
package struct Preset: Codable, Equatable, Sendable, Identifiable {
    package var name: String
    package var model: String
    package var settings: KeptSettings
    package var id: String { name }

    package init(name: String, model: String, settings: KeptSettings) { (self.name, self.model, self.settings) = (name, model, settings) }

    /// A name as it is kept: one line, no space around it, 60 characters at most; `nil` when nothing is left.
    package static func name(_ typed: String) -> String? {
        let line = typed.split(whereSeparator: \.isNewline).joined(separator: " ").trimmingCharacters(in: .whitespaces)
        return line.isEmpty ? nil : String(line.prefix(60))
    }

    /// The files it names that the library no longer has among `available`: said when it is used.
    package func missing(among available: [String]) -> [String] {
        let here = Set(available.map { ($0 as NSString).lastPathComponent })
        return settings.loras.map(\.file).filter { !here.contains($0) }
    }

    // ── A file of its own ──

    package static let fileExtension = "siliconedpreset"
    package func file() throws -> Data { try PresetShelf.encoder.encode(self) }
    /// `nil`: not a preset, or one with no name or no model.
    package static func read(_ data: Data) -> Preset? {
        guard var p = try? JSONDecoder().decode(Preset.self, from: data), let name = name(p.name), !p.model.isEmpty else { return nil }
        p.name = name
        return p
    }
}

/// **The presets of this Mac**, in the order they were made. A name is one preset's, whatever its capitals.
package struct PresetShelf: Codable, Equatable, Sendable {
    package private(set) var presets: [Preset] = []
    package init() {}

    fileprivate static var encoder: JSONEncoder {
        let e = JSONEncoder()
        e.outputFormatting = [.prettyPrinted, .sortedKeys]
        return e
    }

    private func place(_ name: String) -> Int? { presets.firstIndex { $0.name.compare(name, options: .caseInsensitive) == .orderedSame } }
    package func named(_ name: String) -> Preset? { place(name).map { presets[$0] } }

    /// Kept in the place of the one of that name, or last.
    package mutating func save(_ p: Preset) {
        if let i = place(p.name) { presets[i] = p } else { presets.append(p) }
    }

    package mutating func remove(_ name: String) { if let i = place(name) { presets.remove(at: i) } }

    /// `false` when there is none of that name, or when another preset has the new one.
    package mutating func rename(_ name: String, to new: String) -> Bool {
        guard let i = place(name), place(new) == nil || place(new) == i else { return false }
        presets[i].name = new
        return true
    }

    /// **One that comes from a file**: never over another of the same name — « Night 2 » beside « Night », unless they are the same.
    package mutating func take(_ p: Preset) -> Preset {
        var p = p
        let name = p.name
        var n = 2
        while let there = named(p.name) {
            if there.model == p.model, there.settings == p.settings { return there }
            p.name = "\(name) \(n)"
            n += 1
        }
        presets.append(p)
        return p
    }
}

extension Library {
    /// `<local>/presets.json`, beside the settings kept per model.
    package var presetsFile: String { local.appendingPathComponent("presets.json").path }

    /// The presets kept; none if the file is absent. `nil` if it is there and does not read: it is then never written over.
    package func presets() -> PresetShelf? {
        guard let data = FileManager.default.contents(atPath: presetsFile) else { return PresetShelf() }
        return try? JSONDecoder().decode(PresetShelf.self, from: data)
    }

    package func keep(_ shelf: PresetShelf) throws {
        try FileManager.default.createDirectory(at: local, withIntermediateDirectories: true)
        try PresetShelf.encoder.encode(shelf).write(to: URL(fileURLWithPath: presetsFile), options: .atomic)
    }
}
