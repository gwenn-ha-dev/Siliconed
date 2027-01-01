// The line's small parts: a setting's row, the choice of a component's file, a tag, a size typed by hand, a problem, and
// where the render computes.

import AppKit
import SiliconedKit
import SwiftUI

/// **A setting's row**: its name on the left, its controls on the right — or under it, when the
/// column is too narrow for both on one line. **At its right, one column every line keeps, filled or not** (`BracketMark.gutter`):
/// the line's one mark — the ± of a knob that can vary (`bracket`), or else its accessory (`accessory`: the pencil of a size,
/// the ✕ that brings a value back, a lock). So every control ends on one line and every mark stands in one column: an
/// accessory among the controls pushed them in by its width, and a ✕ that comes and goes moved its stepper (issue 16: five
/// right edges in the DiT's box). A line with a ± keeps what else it has among its controls.
struct Field<Controls: View, Accessory: View>: View {
    let title: LocalizedStringKey
    var app: AppState? = nil
    var bracket: SeriesKey? = nil
    @ViewBuilder var controls: Controls
    @ViewBuilder var accessory: Accessory

    var body: some View {
        if let app, let bracket {
            line.bracketable(app, bracket)
        } else {
            HStack(spacing: 0) {
                line
                // The column is kept whether the accessory is there or not (a ✕ that comes and goes), and its glyph is centered
                // where a ± is: as wide as it, against the column's right edge.
                Color.clear.frame(width: BracketMark.gutter, height: 16)
                    .overlay(alignment: .trailing) { accessory.frame(width: 16) }
            }
        }
    }

    private var line: some View {
        TitledRow {
            Text(title).foregroundStyle(Palette.secondary)
            HStack(spacing: 8) { controls }
        }
        .font(.callout)
    }
}

extension Field where Accessory == EmptyView {
    init(title: LocalizedStringKey, app: AppState? = nil, bracket: SeriesKey? = nil, @ViewBuilder controls: () -> Controls) {
        self.init(title: title, app: app, bracket: bracket, controls: controls, accessory: { EmptyView() })
    }
}

/// **The file a component is read from, among those the library holds**: a menu named by the format read, a line a file.
/// Any mix renders. Nothing where there is no choice to make.
struct WeightsMenu: View {
    let app: AppState
    let component: Component
    /// The component's name, for VoiceOver: the menus follow one another.
    let title: LocalizedStringKey

    static func offered(_ app: AppState, _ c: Component) -> Bool { app.weightChoices.of(c).count > 1 }

    var body: some View {
        if Self.offered(app, component) {
            let read = app.weightChoices.file(component)
            Menu {
                Picker("Weights", selection: Binding(get: { read?.place ?? "" }, set: { app.read([component: $0]) })) {
                    ForEach(app.weightChoices.of(component)) { file in
                        Text(verbatim: file.format.map { "\(file.stem) · \($0.label)" } ?? file.stem).tag(file.place)
                    }
                }
                .pickerStyle(.inline).labelsHidden()
            } label: {
                Text(verbatim: read?.format?.label ?? "—")
            }
            .menuStyle(.borderlessButton)
            .fixedSize()
            .help(read.map { Text("Read from \($0.name). Choose another of the library’s files: any mix renders.") } ?? Text(verbatim: ""))
            .accessibilityLabel(Text(title))
            .accessibilityValue(Text(verbatim: read.map { "\($0.stem) \($0.format?.label ?? "")" } ?? ""))
            .unavailable(app.weightsRefusal)
        }
    }
}

/// **How a module's weights are stored** (`WeightFormat`): « weights int8 », the name verbatim and the word said in the user's
/// language. The hover says what it is in plain words.
struct WeightsTag: View {
    let format: WeightFormat?
    var body: some View {
        if let format {
            Tag(text: Text("weights \(format.label)"), symbol: "shippingbox")
                .help(Self.explanation(format))
        }
    }

    static func explanation(_ f: WeightFormat) -> String {
        switch f {
        case .int8: String(localized: "The weights are stored in 8 bits (int8), as published: a quarter of fp32’s size.")
        case .fp8: String(localized: "The weights are stored in 8 bits (fp8). Siliconed computes them in int8 or bf16; the file is not changed.")
        case .bf16: String(localized: "The weights are stored in bf16, as the publisher released them: half of fp32’s size.")
        case .fp16: String(localized: "The weights are stored in fp16: half of fp32’s size.")
        case .fp32: String(localized: "The weights are stored in fp32.")
        case .q8, .q6, .q5: String(localized: "The weights are stored in GGUF (\(f.label)) and computed in bf16.")
        case .q4, .q3, .q2: String(localized: "The weights are stored in GGUF (\(f.label)). Siliconed quantizes them again, to int8, as it reads them; the file is not changed.")
        case .nvfp4: String(localized: "The weights are stored in 4 bits (nvfp4). Siliconed computes them in int8 or bf16; the file is not changed.")
        case .int4: String(localized: "The weights are stored in 4 bits (int4).")
        }
    }
}

/// A label: a small capsule, neutral — or with a dot of color (the latent's wire).
struct Tag: View {
    let text: Text
    var symbol: String? = nil
    var dot: Color? = nil
    var body: some View {
        HStack(spacing: 4) {
            if let dot { Circle().fill(dot).frame(width: 6, height: 6) }
            if let symbol { Image(systemName: symbol).imageScale(.small) }
            text
        }
        .font(.caption2.weight(.medium))
        .foregroundStyle(Palette.secondary)
        .lineLimit(1)
        .padding(.horizontal, 7).padding(.vertical, 2.5)
        .background(Capsule().fill(Palette.well))
    }
}

/// **A size typed by hand**, judged by the engine's own rules before it is taken.
struct CustomSize: View {
    let app: AppState
    @State private var text = ""
    @State private var refusal: Problem?
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Size").font(.headline)
            HStack {
                TextField("Size", text: $text, prompt: Text(verbatim: Figures.size(832, 1216)))
                    .labelsHidden()
                    .frame(width: 140)
                    .onSubmit { apply() }
                Button("Use") { apply() }.keyboardShortcut(.defaultAction).tint(Palette.control)
            }
            if let refusal {
                Text(refusal.title).font(.caption).foregroundStyle(Palette.failure)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                // The chosen model's rules (`Format.check`): never a multiple, a side nor an area it would refuse.
                Group {
                    if let most = app.formatMaximumArea, let n = app.formatMaximumRatio {
                        Text("Width × height: each side a multiple of \(String(app.formatMultiple)), from 1:\(String(n)) to \(String(n)):1, the area \(Format.areaLabel(most)) at most.")
                    } else if app.formatMinimumArea > 0 {
                        Text("Width × height: each side from 512 to \(String(app.formatMaximumSide)) and a multiple of \(String(app.formatMultiple)), the area \(Format.areaLabel(app.formatMinimumArea)) at least.")
                    } else {
                        Text("Width × height: each side from 512 to \(String(app.formatMaximumSide)) and a multiple of \(String(app.formatMultiple)).")
                    }
                    // The other way to write it (issue 21): the sides worked out at the multiple, judged by the same rules.
                    Text("Or a proportion and megapixels, like 21:9@1.5.")
                }
                .font(.caption).foregroundStyle(Palette.secondary)
                .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(14)
        .frame(width: 280)
        .settlesBeforeRender { apply() }
        .onAppear { text = Figures.size(app.format.width, app.format.height) }
    }

    /// Whether the size is taken.
    @discardableResult private func apply() -> Bool {
        let refused = app.setCustomFormat(text)
        refusal = refused
        if refused == nil { dismiss() }
        return refused == nil
    }
}

/// **A problem, as the user reads it**: the sentence, what to do, and — smaller, selectable — the
/// engine's technical detail when there is one (an issue quotes it).
struct ProblemView: View {
    let problem: Problem
    var close: (() -> Void)? = nil

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(Palette.failure)
            VStack(alignment: .leading, spacing: 3) {
                if problem.failures > 1 {
                    Text("\(problem.failures) renders failed. The last one:").foregroundStyle(Palette.secondary)
                }
                Text(problem.title).fontWeight(.medium)
                if let render = problem.render { Text(render).font(.caption).monospacedDigit().foregroundStyle(Palette.secondary) }
                if let s = problem.suggestion { Text(s).foregroundStyle(Palette.secondary) }
                if let d = problem.detail {
                    Text(d).font(.caption.monospaced()).foregroundStyle(Palette.secondary).lineLimit(4)
                }
            }
            .textSelection(.enabled)
            .frame(maxWidth: .infinity, alignment: .leading)
            if let close {
                Button(action: close) { Image(systemName: "xmark").frame(width: 24, height: 24).contentShape(Rectangle()) }
                    .buttonStyle(.borderless).help("Close")
                    .accessibilityLabel(Text("Close"))
            }
        }
        .font(.callout)
        .padding(8)
        .background(RoundedRectangle(cornerRadius: Corner.control).fill(Palette.failure.opacity(0.1)))
    }
}

// MARK: - Where the chain computes

/// **« On: This Mac ▾ »**, in the line beside the price and at the head of the settings' panel: the whole chain moves to a paired Mac, or
/// back (`MainWindow.compute(on:)`) — the Render menu's « Compute On », where the hand already is. Shown only once a
/// Mac is paired to compute on, and seen with the column folded; one Bonjour does not see is grayed, and says so.
struct ComputeOnMenu: View {
    let app: AppState

    var body: some View {
        let w = MainWindow.shared
        if let borrowed = w.otherMacs.pairings?.borrowed, !borrowed.isEmpty {
            let shown = borrowed.first { $0.id == w.carrier.showing }
            Menu {
                Toggle("This Mac", isOn: Binding(get: { shown == nil }, set: { if $0 { w.compute(on: nil) } }))
                Divider()
                ForEach(borrowed, id: \.id) { b in
                    let found = w.otherMacs.found[b.id] != nil
                    Toggle(isOn: Binding(get: { shown?.id == b.id }, set: { if $0 { w.compute(on: b) } })) {
                        if found || shown?.id == b.id { Text(verbatim: b.name) }
                        else { Text("\(b.name) — not on the network") }
                    }
                    .disabled(!found && shown?.id != b.id)
                    // What is known of it: chip, memory, B, map, models.
                    if let machine = w.otherMacs.machines[b.id] { Text(verbatim: machine.summary) }
                }
                Divider()
                if w.otherMacs.networkDenied {
                    Text("macOS blocks the local network")
                    Button("Open Local Network Settings…", action: LocalNetworkDenied.openSettings)
                }
                Button("Other Macs…") { SettingsWindow.shared.show(.macs) }
            } label: {
                // By their middles: on a baseline, the Mac's icon — an image, its baseline its foot — stood above the words.
                HStack(alignment: .center, spacing: 6) {
                    MacIcon(hardwareModel: app.computingHardwareModel).frame(width: 20, height: 20)
                    Text("On: \(shown?.name ?? String(localized: "This Mac"))").font(.callout)
                        .lineLimit(1).truncationMode(.middle)
                }
            }
            .menuStyle(.borderlessButton)
            .fixedSize()
            .help(shown.map { OtherMacsSection.state(w.otherMacs.links[$0.id], found: w.otherMacs.found[$0.id] != nil) }
                  ?? String(localized: "Computing on this Mac"))
        }
    }
}

/// **The line's edge while another Mac computes**: blue while connected, orange and dashed while the
/// link is being made or retried, red once refused — a line where the chain is, not a tint over it.
struct LinkEdge: View {
    let app: AppState
    let shape: RoundedRectangle

    var body: some View {
        let w = MainWindow.shared
        if app.mirror != nil, let id = w.carrier.showing {
            let (color, dashed): (Color, Bool) = switch w.otherMacs.links[id] {
            case .connected?: (Palette.link, false)
            case .refused?: (Palette.failure, false)
            default: (Palette.caution, true)
            }
            shape
                .strokeBorder(color, style: StrokeStyle(lineWidth: 2, dash: dashed ? [6, 4] : []))
                .allowsHitTesting(false)
        }
    }
}

// MARK: - A control greyed, and why

extension View {
    /// **A control that cannot act now, saying why on hover** — the app's one rule for a greyed button: `reason` `nil`, the
    /// control as it is, its own help; a reason, it is greyed and the reason is its help. A disabled control shows no help
    /// (AppKit gives a disabled control no tooltip), so the reason is carried by a clear layer over it, outside the
    /// disabled subtree — which also keeps the click from reaching it. VoiceOver reads the reason as the control's hint.
    func unavailable(_ reason: String?) -> some View { modifier(Unavailable(reason: reason)) }
}

private struct Unavailable: ViewModifier {
    let reason: String?

    func body(content: Content) -> some View {
        content
            .disabled(reason != nil)
            .accessibilityHint(reason.map { Text(verbatim: $0) } ?? Text(verbatim: ""))
            .overlay {
                if let reason {
                    Rectangle().fill(.clear).contentShape(Rectangle()).help(reason).accessibilityHidden(true)
                }
            }
    }
}
