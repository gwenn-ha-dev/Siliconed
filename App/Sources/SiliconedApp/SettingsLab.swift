// **Settings › Prompt Lab: the writer's instructions, the user's to read and to rewrite** — the system turn
// sent to Qwen3-VL before each Rewrite and each Describe, one per family and gesture.
//
//     INSTRUCTIONS
//     ┌───────────────────────────────────────────────────────┐
//     │ [<model> ▾]                       [Rewrite|Describe]  │
//     │ ┌───────────────────────────────────────────────────┐ │
//     │ │ You rewrite a text-to-image prompt for <model>.   │ │
//     │ │ Keep every element of the user's text: …          │ │
//     │ └───────────────────────────────────────────────────┘ │
//     │ Yours: sent instead of ours.               [Restore]  │
//     └───────────────────────────────────────────────────────┘
//     Sent in English, as written, …
//
// - **The whole text, as it is sent**: our three parts (the rules every family shares, the family's
//   style, the answer's contract) are one text here, and changing a shared rule changes it for this family alone.
// - **What is not touched follows ours** from version to version; « Restore » brings ours back
//   (`PromptWriterInstructions.Edits`, whose rules are the engine's and tested there).
// - **Shown in English whatever the app's language**: it is what the writer reads.
// - **The Prompt Lab says it** when an instruction of the model it writes for is the user's (the Text box, `LabBoxes.swift`), and
//   opens this pane on it.
// - **An AppKit text view, not a `TextEditor`**: the prompt's caret and selection (`Palette.ink`), which SwiftUI's editor
//   leaves in the system's blue.

import AppKit
import Siliconed
import SwiftUI

/// The pane: one instruction at a time, chosen by its model and its gesture.
struct LabInstructionsPane: View {
    @Bindable var selection: SettingsSelection
    let lab = LabModel.shared

    private var family: Family { selection.instructionFamily }
    private var gesture: PromptWriterInstructions.Gesture { selection.instructionGesture }

    var body: some View {
        SettingsGroup("Renders") {
            @Bindable var lab = lab
            SettingRow(Text("Write Out Short Prompts"),
                       Text(lab.writesShortPrompts ? "A model that reads only a detailed description has a short prompt written out by the writer, as its render’s first stage." as LocalizedStringKey
                                                   : "Every prompt is rendered as typed."),
                       detail: "The image keeps both: the prompt written, which renders it again, and the one typed.") {
                IconTile(symbol: "text.append", color: Palette.sky, side: 26)
            } trailing: {
                SettingSwitch("Write Out Short Prompts", isOn: $lab.writesShortPrompts)
            }
        }
        SettingsGroup("Instructions",
                      footer: "Sent in English, as written, to the writer before each Rewrite or Describe for this model. What you leave untouched follows Siliconed’s own instructions from version to version.") {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Picker("Model", selection: $selection.instructionFamily) {
                        ForEach(Family.allCases, id: \.self) { f in
                            // A dot after a model with an instruction of the user's.
                            let edited = lab.instructions.isEdited(f, .rewrite) || lab.instructions.isEdited(f, .describe)
                            Text(verbatim: edited ? "\(f.name)  •" : f.name).tag(f)
                        }
                    }
                    .labelsHidden().fixedSize()
                    Spacer()
                    Picker("Gesture", selection: $selection.instructionGesture) {
                        Text("Rewrite").tag(PromptWriterInstructions.Gesture.rewrite)
                        Text("Describe").tag(PromptWriterInstructions.Gesture.describe)
                    }
                    .pickerStyle(.segmented).labelsHidden().fixedSize().tint(Palette.control)
                }
                InstructionEditor(text: Binding(get: { lab.instructions.text(family, gesture) },
                                                set: { lab.instructions.set($0, for: family, gesture) }))
                    .padding(6)
                    .frame(height: 260)
                    .background(Palette.well, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                HStack(alignment: .firstTextBaseline) {
                    state.font(.caption).foregroundStyle(lab.instructions.isEdited(family, gesture) ? Palette.link : Palette.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer()
                    Button("Restore") { lab.instructions.set(nil, for: family, gesture) }
                        .help("Brings back Siliconed’s instruction for this model and gesture.")
                        .unavailable(lab.instructions.isEdited(family, gesture) ? nil : String(localized: "This is Siliconed’s instruction already."))
                }
            }
            .padding(12)
        }
    }

    /// Whose text the field holds, and what is sent.
    private var state: Text {
        guard lab.instructions.isEdited(family, gesture) else { return Text("Siliconed’s instruction, as this version sends it.") }
        guard lab.instructions.sent(family, gesture) != nil else { return Text("Empty: Siliconed’s instruction is sent instead.") }
        return Text("Yours: sent instead of Siliconed’s.")
    }
}

/// **The instruction's field**: plain text in the callout font, the chart's caret and selection. A text set from outside
/// (another model or gesture, « Restore ») starts a new undo history: ⌘Z never brings back another instruction's text.
private struct InstructionEditor: NSViewRepresentable {
    @Binding var text: String

    func makeCoordinator() -> Coordinator { Coordinator(text: $text) }

    func makeNSView(context: NSViewRepresentableContext<Self>) -> NSScrollView {
        let scroll = NSTextView.scrollableTextView()
        let view = scroll.documentView as! NSTextView
        view.isRichText = false
        view.importsGraphics = false
        view.allowsUndo = true
        view.drawsBackground = false
        view.font = .preferredFont(forTextStyle: .callout)
        view.textContainerInset = .zero
        Palette.ink(view)
        view.string = text
        view.delegate = context.coordinator
        view.setAccessibilityLabel(String(localized: "Instruction"))
        scroll.drawsBackground = false
        scroll.borderType = .noBorder
        scroll.autohidesScrollers = true
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: NSViewRepresentableContext<Self>) {
        context.coordinator.text = $text
        guard let view = scroll.documentView as? NSTextView, view.string != text, !view.hasMarkedText() else { return }
        view.string = text
        context.coordinator.undo.removeAllActions()
    }

    @MainActor final class Coordinator: NSObject, NSTextViewDelegate {
        var text: Binding<String>
        /// The field's own history, not the Settings window's.
        let undo = UndoManager()
        init(text: Binding<String>) { self.text = text }

        func undoManager(for view: NSTextView) -> UndoManager? { undo }

        func textDidChange(_ notification: Notification) {
            guard let view = notification.object as? NSTextView else { return }
            text.wrappedValue = view.string
        }
    }
}
