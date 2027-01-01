// « Bracket… »: the bubble that sets a series' values and its axis.

import AppKit
import SiliconedKit
import SwiftUI

/// **« Bracket… »**: the values as pills, each with its ✕, a + — for strengths a step and a count that make them again
/// around the knob's value —, the axis they make (and what it replaces), Remove, Bracket.
struct BracketBubble: View {
    @Bindable var app: AppState
    let target: BracketTarget
    let close: () -> Void

    @State private var draft: Bracket
    @State private var words: [String]
    @State private var step: Double
    @State private var slot: Int

    init(app: AppState, target: BracketTarget, close: @escaping () -> Void) {
        self.app = app
        self.target = target
        self.close = close
        let key: SeriesKey
        var words: [String] = []
        switch target {
        case .key(let k):
            key = k
            if case .group(let g) = k, app.promptGroups.indices.contains(g) { words = app.promptGroups[g] }
        case let .words(range, prompt):
            key = .group(-1)
            words = [(prompt as NSString).substring(with: range), "", ""]
        }
        _draft = State(initialValue: app.draftBracket(key))
        _words = State(initialValue: words)
        _step = State(initialValue: key == .startStrength ? 0.15 : key == .guidance ? 1 : 0.2)
        let layout = app.seriesLayout
        _slot = State(initialValue: layout.slot(of: key) ?? layout.freeSlot)
    }

    private var key: SeriesKey { draft.key }
    private var exists: Bool { if case .key(let k) = target { app.varies(k) } else { false } }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(verbatim: String(localized: "Bracket · \(app.knobName(key))")).font(.headline)
            // Return in a field is the field's, and never reached the default button.
            values.onSubmit { commit() }
            if !valid {
                Text(hint).font(.caption).foregroundStyle(Palette.secondary).fixedSize(horizontal: false, vertical: true)
            }
            axis
            HStack {
                if exists {
                    Button("Remove") {
                        if case .key(let k) = target { app.removeAxis(k) }
                        close()
                    }
                }
                Spacer()
                Button("Cancel", action: close).keyboardShortcut(.cancelAction)
                Button("Bracket") { commit() }.keyboardShortcut(.defaultAction).tint(Palette.control).unavailable(valid ? nil : hint)
            }
        }
        .padding(14)
        .frame(width: 340)
        .settlesBeforeRender { commit() }
    }

    // ── the values ──

    @ViewBuilder private var values: some View {
        switch key {
        case .group: wordPills
        // « N images », beside « Generate », sets the lot: it has no ±.
        case .seeds: EmptyView()
        case .loraStrength, .startStrength, .guidance: numberPills
        case .seed: seedPills
        case .solver:
            choicePills(app.offeredSolvers, label: \.choice, selected: Binding(get: { draft.solvers }, set: { draft.solvers = $0 }))
        case .weights:
            let files = app.weightChoices.of(.dit)
            choicePills(files.map(\.place), label: { p in
                files.first { $0.place == p }.map { f in f.format.map { "\(f.stem) · \($0.label)" } ?? f.stem } ?? p
            }, selected: Binding(get: { draft.files }, set: { draft.files = $0 }))
        case .comparedLoRAs:
            VStack(alignment: .leading, spacing: 8) {
                choicePills([""] + app.compatibleLoras.map(\.path), label: { $0.isEmpty ? String(localized: "No LoRA") : app.loraName($0) },
                            selected: Binding(get: { draft.loras }, set: { draft.loras = $0 }))
                HStack {
                    Text("Strength").foregroundStyle(Palette.secondary)
                    Slider(value: $draft.strength, in: app.loraStrengthRange).controlSize(.small).tint(Palette.control)
                    Text(verbatim: Figures.strength(draft.strength)).monospacedDigit().frame(width: 36, alignment: .trailing)
                }
                .font(.callout)
            }
        }
    }

    private var isPercent: Bool { if case .startStrength = key { true } else { false } }
    /// Where the values stay: 0 to 1 for the start's strength; for a LoRA's, the strengths the rule takes (`LoRAStrength`).
    private var range: ClosedRange<Double> { isPercent ? 0...1 : key == .guidance ? AddOrder.guidances : LoRAStrength.taken(negative: app.negativeLoRAStrengths) }
    /// What lies between two values: by its smallest.
    private var steps: ClosedRange<Double> { key == .guidance ? 0.5...3 : 0.05...0.5 }
    private var center: Double {
        switch key {
        case .startStrength: app.startStrength
        case .guidance: app.guidance ?? 1
        case .loraStrength(let path): app.loras.first { $0.path == path }?.strength ?? LoRASlot().strength
        default: 0
        }
    }

    private var numberPills: some View {
        VStack(alignment: .leading, spacing: 8) {
            FlowRow {
                ForEach(Array(draft.numbers.enumerated()), id: \.offset) { i, _ in
                    pill {
                        numberField(i)
                    } remove: { draft.numbers.remove(at: i) }
                }
                Button { addNumber() } label: { Image(systemName: "plus") }
                    .buttonStyle(.bordered).controlSize(.small)
                    .help("One more value, a step after the last")
                    .accessibilityLabel(Text("One more value, a step after the last"))
            }
            HStack(spacing: 14) {
                Stepper(value: Binding(get: { step }, set: { step = min(max(($0 * 100).rounded() / 100, steps.lowerBound), steps.upperBound); regenerate() }),
                        in: steps, step: steps.lowerBound) {
                    Text(verbatim: String(localized: "Step \(isPercent ? StartWords.percent(step) : Figures.strength(step))")).monospacedDigit()
                }
                Stepper(value: Binding(get: { draft.numbers.count }, set: { regenerate(count: $0) }), in: 2...9) {
                    Text(verbatim: String(localized: "Count \(String(draft.numbers.count))")).monospacedDigit()
                }
            }
            .font(.callout)
            .help("The values again, around the knob’s")
        }
    }

    /// A value as the knob says it: a percentage for the start's strength, two decimals for a LoRA's.
    @ViewBuilder private func numberField(_ i: Int) -> some View {
        if isPercent {
            TextField(value: number(i), format: FigureFormat(percent: true)) { EmptyView() }
                .labelsHidden().accessibilityLabel(Self.valueName(i)).textFieldStyle(.plain).monospacedDigit().frame(width: 40)
        } else {
            TextField(value: number(i), format: FigureFormat()) { EmptyView() }
                .labelsHidden().accessibilityLabel(Self.valueName(i)).textFieldStyle(.plain).monospacedDigit().frame(width: 36)
        }
    }

    /// What VoiceOver says of a pill's field, which has no title on screen.
    private static func valueName(_ i: Int) -> Text { Text(verbatim: String(localized: "Value \(String(i + 1))")) }

    private func number(_ i: Int) -> Binding<Double> {
        Binding(get: { draft.numbers.indices.contains(i) ? draft.numbers[i] : 0 },
                set: { v in
                    guard draft.numbers.indices.contains(i), v.isFinite else { return }
                    draft.numbers[i] = min(max((v * 100).rounded() / 100, range.lowerBound), range.upperBound)
                })
    }

    private func addNumber() {
        let next = min(max(((draft.numbers.last ?? center) + step) * 100, range.lowerBound * 100), range.upperBound * 100).rounded() / 100
        if !draft.numbers.contains(next) { draft.numbers.append(next) }
    }

    private func regenerate(count: Int? = nil) {
        draft.numbers = Bracketing.around(center, step: step, count: count ?? max(1, draft.numbers.count), in: range)
    }

    /// Seeds typed one by one, a count that follows the first, or as many drawn.
    private var seedPills: some View {
        VStack(alignment: .leading, spacing: 8) {
            FlowRow {
                ForEach(Array(draft.seeds.enumerated()), id: \.offset) { i, _ in
                    pill {
                        TextField(value: Binding(get: { draft.seeds.indices.contains(i) ? draft.seeds[i] : 0 },
                                                 set: { if draft.seeds.indices.contains(i) { draft.seeds[i] = $0 } }),
                                  format: .number.grouping(.never)) { EmptyView() }
                            .labelsHidden().accessibilityLabel(Self.valueName(i)).textFieldStyle(.plain).monospacedDigit().frame(width: 84)
                    } remove: { draft.seeds.remove(at: i) }
                }
            }
            HStack(spacing: 14) {
                Stepper(value: Binding(get: { draft.seeds.count }, set: { n in
                    while draft.seeds.count > n { draft.seeds.removeLast() }
                    while draft.seeds.count < n { draft.seeds.append(draft.seeds.last.map { $0 &+ 1 } ?? app.seed) }
                }), in: 2...9) {
                    Text(verbatim: String(localized: "Count \(String(draft.seeds.count))")).monospacedDigit()
                }
                Button("Draw Others", systemImage: "dice") { draft.seeds = draft.seeds.map { _ in Request.drawnSeed() } }
                    .buttonStyle(.bordered).controlSize(.small)
                    .help("As many seeds, at random")
            }
            .font(.callout)
        }
    }

    private var wordPills: some View {
        FlowRow {
            ForEach(Array(words.enumerated()), id: \.offset) { i, _ in
                pill {
                    TextField("word", text: Binding(get: { words.indices.contains(i) ? words[i] : "" },
                                                    set: { if words.indices.contains(i) { words[i] = $0 } }))
                        .textFieldStyle(.plain).frame(minWidth: 50, maxWidth: 140).fixedSize()
                } remove: { words.remove(at: i) }
            }
            Button { words.append("") } label: { Image(systemName: "plus") }
                .buttonStyle(.bordered).controlSize(.small)
                .help("One more word")
                .accessibilityLabel(Text("One more word"))
        }
    }

    private func choicePills<T: Hashable>(_ all: [T], label: @escaping (T) -> String, selected: Binding<[T]>) -> some View {
        FlowRow {
            ForEach(all, id: \.self) { value in
                let on = selected.wrappedValue.contains(value)
                Button {
                    // In the order offered: the cells' order is the list's.
                    if on { selected.wrappedValue.removeAll { $0 == value } }
                    else { selected.wrappedValue = all.filter { selected.wrappedValue.contains($0) || $0 == value } }
                } label: {
                    Text(verbatim: label(value)).lineLimit(1)
                        .padding(.horizontal, 8).padding(.vertical, 3)
                        .background(Capsule().fill(on ? Palette.bracketFill.opacity(0.3) : Palette.well))
                        .overlay(Capsule().strokeBorder(on ? Palette.bracket : Palette.hairline))
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(on ? .isSelected : [])
            }
        }
    }

    private func pill<Content: View>(@ViewBuilder _ content: () -> Content, remove: @escaping () -> Void) -> some View {
        HStack(spacing: 3) {
            content()
            Button(action: remove) { Image(systemName: "xmark.circle.fill") }
                .buttonStyle(.borderless).foregroundStyle(Palette.secondary)
                .accessibilityLabel(Text("Remove"))
        }
        .padding(.leading, 8).padding(.trailing, 4).padding(.vertical, 3)
        .background(Capsule().fill(Palette.well))
    }

    // ── the axis ──

    private var axis: some View {
        VStack(alignment: .leading, spacing: 4) {
            Picker("Axis", selection: $slot) {
                Label("Columns", systemImage: "arrow.left.and.right").tag(0)
                Label("Rows", systemImage: "arrow.up.and.down").tag(1)
            }
            .pickerStyle(.segmented).tint(Palette.control)
            if let r = replaced {
                Text(verbatim: String(localized: "Replaces: \(app.axisWords(r))"))
                    .font(.caption).foregroundStyle(Palette.caution)
            }
        }
    }

    /// What this place holds now, which the bracket would push out.
    private var replaced: SeriesKey? {
        let placing: SeriesKey = { if case .key(let k) = target { k } else { .group(-1) } }()
        let r = SeriesLayout.place(placing, at: slot, present: app.seriesPresent, placed: app.seriesPlaced).replaced
        return r == placing ? nil : r
    }

    // ── done ──

    /// Why « Bracket » waits.
    private var hint: String {
        if case .comparedLoRAs = key { return String(localized: "Choose a LoRA to compare with the image without.") }
        return String(localized: "Two values at least: one alone is the setting itself.")
    }

    private var cleanWords: [String] { words.filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty } }

    /// Two values or more: one is the knob itself (`Bracket.values`).
    private var valid: Bool {
        switch key {
        case .group: cleanWords.count > 1
        default: draft.values > 1
        }
    }

    @discardableResult private func commit() -> Bool {
        guard valid else { return false }
        switch key {
        case .group: app.setGroup(cleanWords, target: target, at: slot)
        case .seed:
            // One typed twice is one image.
            var b = draft, seen = Set<UInt64>()
            b.seeds = b.seeds.filter { seen.insert($0).inserted }
            app.setBracket(b, at: slot)
        default: app.setBracket(draft, at: slot)
        }
        close()
        return true
    }
}
