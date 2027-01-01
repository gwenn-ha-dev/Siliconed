// The presets at the head of the panel of every setting: made, updated, renamed, exported, deleted here. They are chosen in the menu of
// the model too (`ModelMenu`).

import AppKit
import SiliconedKit
import SwiftUI

/// The block's filled button. The system's prominent one goes grey in a window without the keyboard, which the panel never takes.
private struct KeepStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label.fontWeight(.medium).foregroundStyle(.white)
            .padding(.horizontal, 12).frame(minHeight: 26)
            .background(RoundedRectangle(cornerRadius: Corner.control, style: .continuous).fill(Palette.control).brightness(configuration.isPressed ? -0.1 : 0))
            .contentShape(Rectangle())
    }
}

/// **The presets, first and in color**: a click takes one, the filled button keeps the settings as a new one, or updates the one they
/// were taken from. A name is typed in place.
struct PresetBlock: View {
    let app: AppState
    private enum Naming: Equatable { case new, renaming(Preset) }
    @State private var naming: Naming?
    @State private var name = ""
    @FocusState private var typing: Bool
    @State private var height: CGFloat = 26

    /// Six rows; beyond, they scroll.
    private static let maximumHeight: CGFloat = 156

    var body: some View {
        let all = app.presets.presets, current = app.preset, moved = app.presetToUpdate
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Image(systemName: "bookmark.fill").foregroundStyle(Palette.control).accessibilityHidden(true)
                Text("My Presets").font(.headline)
                Spacer(minLength: 4)
                // On the title's line: the model comes first in the panel, a preset is kept now and then.
                if naming == nil, moved == nil, current == nil {
                    Button { start(.new, "") } label: { Text("Save These Settings…") }
                        .buttonStyle(.bordered).controlSize(.small).help(Self.kept)
                }
                management
            }
            if !all.isEmpty {
                ScrollView(.vertical) {
                    VStack(alignment: .leading, spacing: 0) {
                        ForEach(all) { p in
                            MenuRow(name: p == moved ? p.name + " •" : p.name, detail: app.presetWords(p), on: p == current) { app.use(p) }
                                .unavailable(app.readySet.contains(p.model) ? nil : String(localized: "Its model isn’t installed"))
                        }
                    }
                    .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { height = $0 }
                }
                .scrollBounceBehavior(.basedOnSize)
                .frame(height: min(height, Self.maximumHeight))
            }
            if naming != nil {
                HStack(spacing: 8) {
                    TextField("Name", text: $name).textFieldStyle(.roundedBorder).focused($typing)
                        .onSubmit(commit).onExitCommand { naming = nil }
                    Button("Cancel") { naming = nil }
                    Button("Save", action: commit).disabled(Preset.name(name) == nil)
                }
            } else if let moved {
                HStack(spacing: 8) {
                    Button { app.savePreset(moved.name) } label: { Text("Update “\(moved.name)”").lineLimit(1).truncationMode(.middle) }
                        .buttonStyle(KeepStyle())
                    Button("Save…") { start(.new, "") }.help(Self.kept)
                }
            }
        }
        .font(.callout)
        .unavailable(app.presetRefusal)
    }

    private static let kept: LocalizedStringKey = "A preset keeps the model, its files, its LoRAs, the steps, the guidance, the solver and the size — never the prompt nor an image"

    /// Every preset, the ones whose model is gone too: they cannot be chosen, they can be deleted.
    private var management: some View {
        Menu {
            ForEach(app.presets.presets) { p in
                Menu {
                    Button("Rename…") { start(.renaming(p), p.name) }
                    Button("Export…") { app.exportPreset(p) }
                    Button("Delete…", role: .destructive) { app.confirmRemoving(p) }
                } label: { Text(verbatim: p.name) }
            }
            if !app.presets.presets.isEmpty { Divider() }
            Button("Import a Preset…") { app.chooseAPreset() }
        } label: {
            Image(systemName: "ellipsis").frame(height: 14)
        }
        .menuIndicator(.hidden).controlSize(.small).fixedSize()
        .help("Rename, export or delete a preset")
        .accessibilityLabel(Text("Manage Presets"))
    }

    private func start(_ what: Naming, _ text: String) {
        (naming, name) = (what, text)
        // The field exists once the block is drawn.
        DispatchQueue.main.async { typing = true }
    }

    private func commit() {
        guard Preset.name(name) != nil else { return }
        switch naming {
        case .renaming(let p):
            guard app.rename(p, to: name) else { app.flash(String(localized: "Another preset has this name.")); return }
        case .new:
            // A name already taken is not written over from here: « Update » does that, on the preset itself.
            guard app.presets.named(Preset.name(name) ?? "") == nil else { app.flash(String(localized: "Another preset has this name.")); return }
            guard app.savePreset(name) != nil else { return }
        case nil: break
        }
        naming = nil
    }
}
