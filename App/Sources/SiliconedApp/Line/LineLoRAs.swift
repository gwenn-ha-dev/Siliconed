// **The line's LoRAs**: every one of the model's, ticked when it goes into the render, its strength and its trigger words under it then.
// They stand in the line's settings and in the bubble of its LoRA word (`LineSettings.swift`).

import AppKit
import SiliconedKit
import SwiftUI

/// **The model's LoRAs, a box each**: ticking one is all it takes. No limit in number: the planned memory counts each one, a render
/// beyond memmax is refused before it starts. Those of the recipe come first as the list opens, and nothing moves under the pointer afterwards.
struct LoRAList: View {
    let app: AppState
    @State private var order: [String] = []
    @State private var sought = ""
    @State private var height: CGFloat = 60

    /// Beyond, the rows scroll; from this many LoRAs on, a field finds one.
    private static let maximumHeight: CGFloat = 340, findable = 9

    var body: some View {
        let known = app.loras.map(\.path) + app.compatibleLoras.map(\.path)
        let all = order.filter(known.contains) + known.filter { !order.contains($0) }.uniqued()
        let word = sought.trimmingCharacters(in: .whitespaces)
        VStack(alignment: .leading, spacing: 6) {
            if all.count >= Self.findable {
                TextField("Find a LoRA", text: $sought).textFieldStyle(.roundedBorder).controlSize(.small)
            }
            if !all.isEmpty {
                ScrollView(.vertical) {
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(all.filter { word.isEmpty || LoRARow.name(app, $0).localizedCaseInsensitiveContains(word) }, id: \.self) { LoRARow(app: app, path: $0) }
                    }
                    .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { height = $0 }
                }
                .scrollBounceBehavior(.basedOnSize)
                .frame(height: min(height, Self.maximumHeight))
            }
        }
        .onAppear { order = known.uniqued() }
    }
}

private extension [String] {
    /// Each once, at its first place.
    func uniqued() -> [String] {
        var seen = Set<String>()
        return filter { seen.insert($0).inserted }
    }
}

/// **A LoRA of the model**: its box and its name, one button; ticked, a card with its strength — a slider, and the figure, which can be
/// typed past the slider's range (`LoRAStrength`) — then its trigger words when its file gives them: without them many LoRAs do nothing.
/// Unticked, a strength set by hand is kept for the next time. Right-click: Reset to 0.8 (1 for a distilled one), Bracket….
struct LoRARow: View {
    let app: AppState
    let path: String

    /// The card's right column: the strength's ±.
    private static let gutter: CGFloat = 22

    static func name(_ app: AppState, _ path: String) -> String { app.loraCard(path)?.name ?? LoRACard.rawName(path: path) }

    var body: some View {
        let slot = app.loras.first { $0.path == path }, on = slot?.on == true
        VStack(alignment: .leading, spacing: 4) {
            Toggle(isOn: Binding(get: { on }, set: { app.tick(path, $0) })) {
                Text(verbatim: Self.name(app, path)).fontWeight(on ? .medium : .regular).lineLimit(1).truncationMode(.middle)
                    .frame(maxWidth: .infinity, alignment: .leading).contentShape(Rectangle())
            }
            .toggleStyle(.checkbox).tint(Palette.control).help(details)
            if let slot, on { settings(app.loraBinding(slot)) }
        }
        .contextMenu {
            if let slot, on {
                let own = LoRASlot.entering(path), ownText = own.formatted()
                Button("Reset to \(ownText)") { app.loraBinding(slot).wrappedValue.strength = own }
                Button("Bracket…") { app.bracketing = .loraStrength(path) }
            }
        }
        .font(.callout)
        .padding(.horizontal, 8).padding(.vertical, on ? 6 : 2)
        .background(RoundedRectangle(cornerRadius: Corner.control, style: .continuous).fill(Palette.well).opacity(on ? 1 : 0))
    }

    @ViewBuilder private func settings(_ slot: Binding<LoRASlot>) -> some View {
        HStack(spacing: 8) {
            Slider(value: slot.strength, in: app.loraStrengthRange)
                .controlSize(.small).tint(Palette.control)
                .accessibilityLabel(Text("Strength"))
            TextField(value: typed(slot), format: FigureFormat()) { Text("Strength") }
                .labelsHidden().textFieldStyle(.roundedBorder).controlSize(.small).monospacedDigit()
                .multilineTextAlignment(.trailing).frame(width: 48)
                .help("Strength: 0.8 attenuates, 1 as trained, more emphasizes")
        }
        .bracketable(app, .loraStrength(path), menu: false, gutter: Self.gutter)
        .padding(.leading, 22)
        if let card = app.loraCard(path), !card.triggers.isEmpty {
            VStack(alignment: .leading, spacing: 3) {
                ForEach(card.triggers, id: \.self) { trigger in TriggerButton(app: app, trigger: trigger) }
            }
            .padding(.leading, 22)
        }
    }

    /// The figure, typed: taken as it is when the rule takes it (`LoRAStrength`), the slider's range aside; otherwise the
    /// strength stays.
    private func typed(_ slot: Binding<LoRASlot>) -> Binding<Double> {
        let negative = app.negativeLoRAStrengths
        return Binding(get: { slot.wrappedValue.strength }, set: { if LoRAStrength.accepts($0, negative: negative) { slot.wrappedValue.strength = $0 } })
    }

    /// The name's tooltip: what the file says of itself.
    private var details: String {
        guard let f = app.loraCard(path) else { return Self.name(app, path) }
        let line = ([f.name, (f.smallestRank == f.rank ? String(localized: "rank \(f.rank)") : String(localized: "ranks \(f.smallestRank)–\(f.rank)")), f.resolution.map { String(localized: "trained at \($0)") }, f.trainedOn]
            .compactMap { $0 }).joined(separator: " · ")
        return ([line] + f.fromItsMetadata).joined(separator: "\n")
    }
}

extension AppState {
    /// **A LoRA's box**: ticked, it is in the stack at the strength it had, or enters at its own. Unticked, it leaves; one whose strength
    /// was set by hand stays off instead, so that the image can be seen without it, and back.
    func tick(_ path: String, _ on: Bool) {
        guard let i = loras.firstIndex(where: { $0.path == path }) else {
            if on { loras.append(LoRASlot(entering: path)) }
            return
        }
        if on || loras[i].strength != LoRASlot.entering(path) { loras[i].on = on } else { loras.remove(at: i) }
    }
}

/// **A figure with decimals, typed**: the point and the comma both read as the decimal mark, whatever the region — the system's format
/// takes the other one for a thousands separator: in French, « 1.25 » was read 125 and « 0.8 », 0. What does not read whole is
/// refused, and the field keeps its value. Shown as the region writes it, without thousands, so that it reads back.
struct FigureFormat: ParseableFormatStyle {
    /// Shown and typed in hundredths, without decimals.
    var percent = false
    var locale = Locale.autoupdatingCurrent

    func locale(_ locale: Locale) -> Self { Self(percent: percent, locale: locale) }

    func format(_ value: Double) -> String {
        percent ? value.formatted(.percent.precision(.fractionLength(0)).grouping(.never).locale(locale))
            : value.formatted(.number.precision(.fractionLength(2)).grouping(.never).locale(locale))
    }

    var parseStrategy: Reading { Reading(percent: percent) }

    struct Reading: ParseStrategy {
        var percent: Bool

        func parse(_ typed: String) throws -> Double {
            var text = typed.trimmingCharacters(in: .whitespacesAndNewlines)
            if percent { text = text.trimmingCharacters(in: .whitespaces.union(CharacterSet(charactersIn: "%"))) }
            text = text.replacingOccurrences(of: ",", with: ".").replacingOccurrences(of: "\u{2212}", with: "-")
            // `Double` alone would also take « 1e5 », « 0x1 » and « nan ».
            guard text.wholeMatch(of: #/[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)/#) != nil, let value = Double(text), value.isFinite else {
                throw CocoaError(.formatting)
            }
            return percent ? value / 100 : value
        }
    }
}

/// **A trigger word, a click from the prompt**: it goes at the head of the text, where LoRAs are trained to find it; once
/// there, the button says so and does nothing more.
private struct TriggerButton: View {
    let app: AppState
    let trigger: String

    var body: some View {
        let there = app.prompt.localizedCaseInsensitiveContains(trigger)
        Button {
            let text = app.prompt.trimmingCharacters(in: .whitespacesAndNewlines)
            app.prompt = text.isEmpty ? trigger : trigger + ", " + text
        } label: {
            Label { Text(verbatim: trigger).lineLimit(2).multilineTextAlignment(.leading) }
                icon: { Image(systemName: there ? "checkmark" : "plus") }
                .font(.caption)
        }
        .buttonStyle(.bordered).controlSize(.small)
        .help("Its trigger words, as its file gives them: a click puts them at the head of the prompt.")
        .unavailable(there ? String(localized: "In the prompt") : nil)
    }
}

extension LoRACard {
    /// What the file says of itself beyond its name, one line each: the trainer's name when it is
    /// not the one shown, the trigger words when the file states them. Empty for a file that says neither — then nothing is shown.
    var fromItsMetadata: [String] {
        var lines: [String] = []
        if let trainerName { lines.append(String(localized: "Named “\(trainerName)” in its metadata")) }
        if !triggers.isEmpty {
            lines.append(String(localized: "Trigger words: \(triggers.joined(separator: ", "))"))
        }
        return lines
    }
}
