// The menu of the line's first word: the presets, the models installed. Its files, its license and what is done
// with a preset are in the panel of every setting (`SettingsPanel`).

import AppKit
import SiliconedKit
import SwiftUI

/// **What the line can be set to, by one click**: a model with the settings kept for it, or a preset. Either is a change like another —
/// it begins a new image, the prompt kept. What is not installed is not here: « Models… » has it.
struct ModelMenu: View {
    @Bindable var app: AppState
    @State private var height: CGFloat = 200

    /// Beyond, the rows scroll: the menu holds over the line on the smallest screen.
    private static let maximumHeight: CGFloat = 520

    var body: some View {
        let ready = app.visibleCards.filter { app.readySet.contains($0.id) }
        let presets = app.presetRefusal == nil ? app.presets.presets : []
        let current = app.presetRetouched ? nil : app.preset
        VStack(alignment: .leading, spacing: 0) {
            ScrollView(.vertical) {
                VStack(alignment: .leading, spacing: 0) {
                    if !presets.isEmpty {
                        title("My Presets")
                        ForEach(presets) { p in
                            MenuRow(name: p.name, detail: app.presetWords(p), on: p == current) { choose { app.use(p) } }
                                .unavailable(app.readySet.contains(p.model) ? nil : String(localized: "Its model isn’t installed"))
                        }
                    }
                    if !ready.isEmpty {
                        title("Models")
                        ForEach(ready) { card in
                            MenuRow(name: card.name, detail: app.costOnceChosen(card).map { "≈ " + Figures.duration($0) }, on: card.id == app.identifier) { choose { app.identifier = card.id } }
                        }
                    }
                }
                .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { height = $0 }
            }
            .scrollBounceBehavior(.basedOnSize)
            .frame(height: min(height, Self.maximumHeight))
            Divider().padding(.horizontal, 10).padding(.vertical, 5)
            MenuRow(name: String(localized: "Models…"), detail: "⇧⌘M", on: false) { choose { app.managementOpen = true } }
                .help("Install, import, remove — and what each takes on disk (⇧⌘M)")
        }
    }

    private func title(_ words: LocalizedStringKey) -> some View {
        Text(words).font(.caption.weight(.medium)).foregroundStyle(Palette.secondary)
            .padding(.horizontal, 10).padding(.top, 8).padding(.bottom, 3)
            .accessibilityAddTraits(.isHeader)
    }

    /// A menu closes on what is chosen in it.
    private func choose(_ act: () -> Void) {
        LineModel.shared.close()
        act()
    }
}

/// A choice of the menu: checked when it is the line's, what it takes at its right.
struct MenuRow: View {
    let name: String
    let detail: String?
    let on: Bool
    let act: () -> Void
    @State private var hover = false

    var body: some View {
        Button(action: act) {
            HStack(spacing: 8) {
                Image(systemName: "checkmark").font(.caption.weight(.semibold)).opacity(on ? 1 : 0).accessibilityHidden(true)
                Text(verbatim: name).lineLimit(1).truncationMode(.middle)
                Spacer(minLength: 12)
                if let detail { Text(verbatim: detail).monospacedDigit().foregroundStyle(Palette.secondary).lineLimit(1).truncationMode(.middle) }
            }
            .font(.callout)
            .padding(.horizontal, 10).frame(minHeight: 26)
            .background(RoundedRectangle(cornerRadius: Corner.control, style: .continuous).fill(Palette.well).opacity(hover ? 1 : 0))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hover = $0 }
        .accessibilityAddTraits(on ? .isSelected : [])
    }
}
