// **Settings › Writer: what the writer is told, the user's to read and to change** — the assistant's preferences, then the system turn of
// each Rewrite, Describe and edit, one per model.
//
// - **An instruction is one text, whole, as it is sent**, in English whatever the app's language; « Restore » brings ours back
//   (`PromptWriterInstructions.Edits`).
// - **The assistant's are texts with marks**, which the app fills with what is installed and on the screen (`Assistant.Instructions`); one it
//   could not follow is kept as typed, said, and not sent. What it all comes to is read under them (`Assistant.everything`).
// - **An AppKit text view, not a `TextEditor`**: the prompt's caret and selection (`Palette.ink`), and an undo of its own.

import AppKit
import SiliconedKit
import SwiftUI

struct SettingsWriter: View {
    typealias Kind = PromptWriterInstructions.Kind
    let app: AppState
    @Bindable private var writer = WriterGesture.shared
    @State private var chosen: Family?
    @State private var wanted = Kind.rewrite
    @State private var whole = false
    @State private var own = false
    @State private var pass = Assistant.Pass.request

    /// The families installed, and those with an instruction of the user's.
    private var families: [Family] {
        let installed = Set(app.visibleReady.map(\.family))
        let shown = Family.allCases.filter { f in installed.contains(f) || Kind.of(f).contains { writer.edits.isEdited(f, $0) } }
        return shown.isEmpty ? Family.allCases : shown
    }

    init(app: AppState) { self.app = app }

    var body: some View {
        let families = families
        let family = chosen.flatMap { families.contains($0) ? $0 : nil } ?? app.card.map(\.family).flatMap { families.contains($0) ? $0 : nil } ?? families[0]
        let kinds = Kind.of(family), kind = kinds.contains(wanted) ? wanted : .rewrite
        if !app.hasWriter {
            Text("Needs the writer: install it from Models (⇧⌘M).").font(.callout).foregroundStyle(Palette.caution)
        }
        SettingsGroup("Assistant", footer: "Told to the assistant for each new image or video, in your own words. A request that says otherwise wins.") {
            VStack(alignment: .leading, spacing: 10) {
                field($writer.wishes, label: "Your Preferences", height: 74, most: Assistant.mostWishes)
                    .overlay(alignment: .topLeading) {
                        if writer.wishes.isEmpty {
                            Text("For example: for photos, always take \(families[0].name).").font(.callout).foregroundStyle(.tertiary)
                                .padding(.leading, 11).padding(.top, 6).allowsHitTesting(false)
                        }
                    }
                DisclosureGroup("Its instructions", isExpanded: $own) {
                    if own { ownInstructions }
                }
                .font(.callout)
                DisclosureGroup("Everything it is told", isExpanded: $whole) {
                    if whole {
                        field(.constant(app.assistantTold), label: "Everything it is told", height: 220, edits: false)
                    }
                }
                .font(.callout)
            }
            .padding(12)
        }
        SettingsGroup("Instructions",
                      footer: "Sent to the writer as written, best in English. What you leave untouched follows Siliconed’s own instructions from version to version.") {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Picker("Model", selection: Binding(get: { family }, set: { chosen = $0 })) {
                        ForEach(families, id: \.self) { f in
                            // A dot after a model with an instruction of the user's.
                            Text(verbatim: Kind.of(f).contains { writer.edits.isEdited(f, $0) } ? "\(f.name)  •" : f.name).tag(f)
                        }
                    }
                    .fixedSize()
                    Spacer()
                    Picker("Instruction", selection: Binding(get: { kind }, set: { wanted = $0 })) {
                        ForEach(kinds, id: \.self) { Text(name($0)).tag($0) }
                    }
                    .pickerStyle(.segmented).tint(Palette.control).fixedSize()
                }
                .labelsHidden()
                field(Binding(get: { writer.edits.text(family, kind) }, set: { writer.edits.set($0, for: family, kind) }), label: "Instruction", height: 260)
                    // Another instruction, another field: its undo does not bring back this one's text.
                    .id("\(family.rawValue).\(kind.rawValue)")
                HStack(alignment: .firstTextBaseline) {
                    let edited = writer.edits.isEdited(family, kind)
                    Text(!edited ? "Siliconed’s instruction, as this version sends it."
                         : writer.edits.text(family, kind).allSatisfy(\.isWhitespace) ? "Empty: Siliconed’s instruction is sent instead." : "Yours: sent instead of Siliconed’s.")
                        .font(.caption).foregroundStyle(edited ? Palette.link : Palette.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer()
                    Button("Restore") { writer.edits.set(nil, for: family, kind) }
                        .unavailable(edited ? nil : String(localized: "This is Siliconed’s instruction already."))
                }
            }
            .padding(12)
        }
    }

    /// The assistant's four, one at a time.
    @ViewBuilder private var ownInstructions: some View {
        let edited = writer.assistant.isEdited(pass), text = writer.assistant.text(pass)
        VStack(alignment: .leading, spacing: 8) {
            Picker("Instruction", selection: $pass) {
                ForEach(Assistant.Pass.allCases, id: \.self) { p in
                    // A dot after one that is the user's.
                    Text(verbatim: p.title + (writer.assistant.isEdited(p) ? "  •" : "")).tag(p)
                }
            }
            .labelsHidden().fixedSize()
            field(Binding(get: { writer.assistant.text(pass) }, set: { writer.assistant.set($0, for: pass) }), label: "Instruction", height: 260)
                .id(pass)
            if pass == .request {
                Text(writer.assistant.converses ? "It converses: your text goes as it is, the answer is shown, and nothing is run."
                     : "It pilots the app, asking for “do” and “skill”. Without them, it only converses: the answer is shown, and nothing is run.")
                    .font(.caption).foregroundStyle(writer.assistant.converses ? Palette.link : Palette.secondary).fixedSize(horizontal: false, vertical: true)
            }
            if !pass.marks.isEmpty {
                Text("Siliconed writes in the place of \(pass.marks.map { "{\($0)}" }.joined(separator: ", ")) what it knows.")
                    .font(.caption).foregroundStyle(Palette.secondary).fixedSize(horizontal: false, vertical: true)
            }
            HStack(alignment: .firstTextBaseline) {
                Text(!edited ? "Siliconed’s instruction, as this version sends it."
                     : text.allSatisfy(\.isWhitespace) ? "Empty: Siliconed’s instruction is sent instead." : "Yours: sent instead of Siliconed’s.")
                    .foregroundStyle(edited ? Palette.link : Palette.secondary)
                    .font(.caption).fixedSize(horizontal: false, vertical: true)
                Spacer()
                Button("Restore") { writer.assistant.set(nil, for: pass) }
                    .unavailable(edited ? nil : String(localized: "This is Siliconed’s instruction already."))
            }
        }
        .padding(.top, 6)
    }

    private func name(_ kind: Kind) -> LocalizedStringKey {
        switch kind {
        case .rewrite: "Rewrite"
        case .describe: "Describe"
        case .edit: "Edit"
        }
    }

    private func field(_ text: Binding<String>, label: LocalizedStringResource, height: CGFloat, most: Int? = nil, edits: Bool = true) -> some View {
        InstructionField(text: text, label: String(localized: label), most: most, edits: edits)
            .padding(6).frame(height: height)
            .background(Palette.well, in: RoundedRectangle(cornerRadius: Corner.control, style: .continuous))
    }
}

extension Assistant.Pass {
    /// Its name in the window.
    var title: String {
        switch self {
        case .request: String(localized: "Every request")
        case .screen: String(localized: "The image on the screen, to change")
        case .plan: String(localized: "Something new")
        case .prompt: String(localized: "A prompt, changed")
        }
    }
}

/// Plain text in the callout font, the chart's caret and selection; `most`: the characters it takes.
private struct InstructionField: NSViewRepresentable {
    @Binding var text: String
    let label: String, most: Int?, edits: Bool

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeNSView(context: Context) -> NSScrollView {
        let scroll = NSTextView.scrollableTextView()
        let view = scroll.documentView as! NSTextView
        view.isRichText = false
        view.importsGraphics = false
        view.allowsUndo = true
        view.isEditable = edits
        view.drawsBackground = false
        view.font = .preferredFont(forTextStyle: .callout)
        view.textColor = edits ? .labelColor : .secondaryLabelColor
        view.textContainerInset = .zero
        // An instruction is sent as typed: no curled quote, no dash made of two.
        view.isAutomaticQuoteSubstitutionEnabled = false
        view.isAutomaticDashSubstitutionEnabled = false
        Palette.ink(view)
        view.string = text
        view.delegate = context.coordinator
        view.setAccessibilityLabel(label)
        scroll.drawsBackground = false
        scroll.borderType = .noBorder
        scroll.autohidesScrollers = true
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        context.coordinator.field = self
        guard let view = scroll.documentView as? NSTextView, view.string != text, !view.hasMarkedText() else { return }
        view.string = text
        context.coordinator.undo.removeAllActions()
    }

    @MainActor final class Coordinator: NSObject, NSTextViewDelegate {
        var field: InstructionField
        /// Its own history, not the window's.
        let undo = UndoManager()
        init(_ field: InstructionField) { self.field = field }

        func undoManager(for view: NSTextView) -> UndoManager? { undo }

        func textView(_ view: NSTextView, shouldChangeTextIn range: NSRange, replacementString new: String?) -> Bool {
            guard let most = field.most, let new, let r = Range(range, in: view.string) else { return true }
            let fits = view.string.count - view.string[r].count + new.count <= most || new.count <= view.string[r].count
            if !fits { NSSound.beep() }
            return fits
        }

        func textDidChange(_ notification: Notification) {
            guard let view = notification.object as? NSTextView else { return }
            field.text = view.string
        }
    }
}
