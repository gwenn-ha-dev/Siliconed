// **The presets, as the line and `silicontrol preset` use them** (`Preset`): a rack kept under a name, taken back, sent and received
// as a file. They are this Mac's, whichever Mac the window follows: a model or a LoRA that one has not is said when a preset is used.

import AppKit
import SiliconedKit
import UniformTypeIdentifiers

extension AppState {
    /// Why no preset can be kept or used now; `nil` when it can.
    var presetRefusal: String? {
        if !libraryReachable { return libraryBlocker ?? String(localized: "The library’s disk isn’t connected.") }
        if presetsUnread { return String(localized: "The presets’ file can’t be read: \(Library.withoutHome(library.presetsFile))") }
        return nil
    }

    /// **The preset the line is set to**: the one it equals, the one chosen last first; else that one, retouched since
    /// (`presetRetouched`) — not for the recipe of an image looked at, which it is not set to.
    var preset: Preset? {
        let now = keptRack, chosen = lastPreset
        if let chosen, chosen.settings == now { return chosen }
        return presets.presets.first { $0.model == identifier && $0.settings == now } ?? (lineState.untouched ? nil : chosen)
    }
    var presetRetouched: Bool { preset.map { $0.settings != keptRack } ?? false }

    /// The preset chosen last, for this model.
    private var lastPreset: Preset? { chosenPreset.flatMap(presets.named).flatMap { $0.model == identifier ? $0 : nil } }

    /// **The preset « Update » writes these settings in**: the one chosen last, when they are not its own — an image rendered from it and
    /// looked at included.
    var presetToUpdate: Preset? { lastPreset.flatMap { $0.settings == keptRack ? nil : $0 } }

    /// What a preset is, beside its name in the menu: its model, then what sets it apart, its LoRAs or its size.
    func presetWords(_ p: Preset) -> String {
        let on = p.settings.loras.filter(\.on)
        let rest = switch on.count {
        case 0: Figures.size(p.settings.width, p.settings.height)
        case 1: "\(loraName(on[0].file)) \(on[0].strength.formatted())"
        default: String(localized: "\(on.count) LoRAs")
        }
        return modelName(p.model) + " · " + rest
    }

    /// The rack under `name`: a new preset, or the one of that name replaced.
    @discardableResult
    func savePreset(_ typed: String) -> Preset? {
        guard presetRefusal == nil, card != nil, let name = Preset.name(typed) else { return nil }
        let p = Preset(name: name, model: identifier, settings: keptRack)
        guard change({ $0.save(p) }) else { return nil }
        chosenPreset = name
        flash(String(localized: "Preset saved: \(name)"))
        return p
    }

    /// **The rack set as the preset says**: its model, then its settings, read against the library as when a model comes back
    /// (`modelChanged`). The prompt, the images and the seed stay. `false`: its model is not installed here.
    @discardableResult
    func use(_ p: Preset) -> Bool {
        guard presetRefusal == nil, readySet.contains(p.model) else { return false }
        kept.models[p.model] = p.settings
        chosenPreset = p.name
        if identifier == p.model { quietly { modelChanged() }; settingsCameBack() } else { identifier = p.model }
        let gone = p.missing(among: compatibleLoras.map(\.path))
        if !gone.isEmpty { flash(String(localized: "Not in the library: \(gone.joined(separator: ", "))")) }
        return true
    }

    @discardableResult
    func rename(_ p: Preset, to typed: String) -> Bool {
        guard presetRefusal == nil, let name = Preset.name(typed) else { return false }
        var done = false
        guard change({ done = $0.rename(p.name, to: name) }), done else { return false }
        if chosenPreset == p.name { chosenPreset = name }
        return true
    }

    @discardableResult
    func remove(_ p: Preset) -> Bool {
        guard presetRefusal == nil, change({ $0.remove(p.name) }) else { return false }
        if chosenPreset == p.name { chosenPreset = nil }
        return true
    }

    /// A preset's file taken in, beside those there (`PresetShelf.take`), and not used: importing never changes the rack.
    func importPreset(_ url: URL) -> Preset? {
        guard presetRefusal == nil, let data = try? Data(contentsOf: url), let p = Preset.read(data) else { return nil }
        var taken: Preset?
        return change { taken = $0.take(p) } ? taken : nil
    }

    /// The shelf changed and written at once; what could not be written is said, and nothing changes.
    private func change(_ edit: (inout PresetShelf) -> Void) -> Bool {
        var shelf = presets
        edit(&shelf)
        do { try library.keep(shelf) } catch {
            flash(String(localized: "The presets couldn’t be written: \(error.localizedDescription)"))
            return false
        }
        presets = shelf
        return true
    }

    // ── With a panel ──

    private static let presetType = UTType(filenameExtension: Preset.fileExtension) ?? .json

    func exportPreset(_ p: Preset) {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [Self.presetType]
        panel.nameFieldStringValue = p.name.replacingOccurrences(of: "/", with: "-") + "." + Preset.fileExtension
        panel.canCreateDirectories = true
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try p.file().write(to: url, options: .atomic)
            flash(String(localized: "Saved: \(url.lastPathComponent)"))
        } catch {
            flash(String(localized: "The presets couldn’t be written: \(error.localizedDescription)"))
        }
    }

    func chooseAPreset() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [Self.presetType]
        panel.allowsMultipleSelection = true
        panel.prompt = String(localized: "Import")
        guard panel.runModal() == .OK else { return }
        takePresets(panel.urls)
    }

    /// Files chosen or dropped: each said, with « Use » when there is one.
    func takePresets(_ urls: [URL]) {
        var taken: [Preset] = [], refused: [String] = []
        for url in urls {
            if let p = importPreset(url) { taken.append(p) } else { refused.append(url.lastPathComponent) }
        }
        if !taken.isEmpty, !refused.isEmpty {
            // Both said: a file refused among others would otherwise pass for imported.
            flash([String(localized: "Presets imported: \(taken.map(\.name).joined(separator: ", "))"),
                   String(localized: "Not a Siliconed preset: \(refused.joined(separator: ", "))")].joined(separator: "\n"))
        } else if taken.count == 1, let p = taken.first, readySet.contains(p.model) {
            flash(String(localized: "Preset imported: \(p.name)"), offering: ToastOffer(help: String(localized: "Sets the line as this preset says"), act: { [weak self] in self?.use(p) }))
        } else if taken.isEmpty {
            flash(presetRefusal ?? String(localized: "Not a Siliconed preset."))
        } else {
            flash(String(localized: "Presets imported: \(taken.map(\.name).joined(separator: ", "))"))
        }
    }

    func confirmRemoving(_ p: Preset) {
        let alert = NSAlert()
        alert.messageText = String(localized: "Delete the preset “\(p.name)”?")
        alert.addButton(withTitle: String(localized: "Delete"))
        alert.addButton(withTitle: String(localized: "Cancel"))
        alert.buttons[0].hasDestructiveAction = true
        if alert.runModal() == .alertFirstButtonReturn { remove(p) }
    }

    /// What was dropped without the presets, taken in (`takePresets`).
    func takingPresets(_ items: [DroppedImage]) -> [DroppedImage] {
        func preset(_ item: DroppedImage) -> URL? {
            if case .file(let url) = item, url.pathExtension.lowercased() == Preset.fileExtension { url } else { nil }
        }
        let files = items.compactMap(preset)
        if !files.isEmpty { takePresets(files) }
        return items.filter { preset($0) == nil }
    }
}
