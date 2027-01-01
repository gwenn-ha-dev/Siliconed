// **The assistant's prompt**: one field over the image, under the band, away from the line, which is seen being set below:
//
//     ╭──────────────────────────────────────────╮
//     │ (▣×) What do you want to make?           │   ▣: a picture dropped or pasted, that goes with the request
//     │ ──────────────────────────────────────── │
//     │ (what was asked)                         │
//     │ (what it does, or its answer; its steps) │
//     ╰──────────────────────────────────────────╯
//
// No button: Return asks or confirms, Esc and a click beside it close it, ⌘. stops it, ↑ in the empty field shows the thread
// (`MainWindow.watchKeys`). The latest exchange is first: the field never moves.

import SiliconedKit
import SwiftUI
import UniformTypeIdentifiers

struct AssistantPrompt: View {
    let app: AppState
    @Bindable var assistant: AssistantModel
    @FocusState private var typing: Bool
    /// The thread's own height: a scroll view takes all it is given.
    @State private var tall: CGFloat = 0
    /// A picture is dragged over it.
    @State private var targeted = false

    static let width: CGFloat = 600
    /// Said on hover of its badge, here and in Settings.
    static let beta: LocalizedStringKey = "Beta: it can misread a request. It says what it did each time, and ⌘Z brings back the images it removed."
    private static let mostThread: CGFloat = 300
    private static let shape = RoundedRectangle(cornerRadius: Corner.glass, style: .continuous)

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 14) {
                if let picture = assistant.picture { attached(picture) }
                TextField("What do you want to make?", text: $assistant.draft)
                    .textFieldStyle(.plain).font(.system(size: 19)).tint(Palette.peach)
                    .focused($typing)
                    .onSubmit {
                        assistant.submit(app)
                        typing = true
                    }
                BetaBadge(help: Self.beta)
            }
            .padding(.horizontal, 24).frame(height: 58)
            if let notice = assistant.notice {
                Text(verbatim: notice).font(.callout).foregroundStyle(Palette.caution)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 24).padding(.bottom, 18)
            }
            if !assistant.shown.isEmpty { thread }
        }
        .frame(maxWidth: Self.width)
        .lineGlass(Self.shape)
        .overlay { if targeted { Self.shape.strokeBorder(Palette.live, lineWidth: 2) } }
        .overlay { PictureTaker(app: app, assistant: assistant, targeted: $targeted) }
        .shadow(color: .black.opacity(0.28), radius: 26, y: 12)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text("Assistant"))
        .task { typing = true }
    }

    private func attached(_ picture: AssistantPicture) -> some View {
        vignette(picture.image.vignette, side: 38)
            .accessibilityLabel(Text(verbatim: picture.image.name))
            .overlay(alignment: .topTrailing) {
                Button {
                    assistant.removePicture()
                    typing = true
                } label: {
                    Image(systemName: "xmark.circle.fill").symbolRenderingMode(.palette).foregroundStyle(.white, .black.opacity(0.7))
                }
                .buttonStyle(.plain).offset(x: 6, y: -6)
                .help("Remove This Picture")
                .accessibilityLabel(Text("Remove This Picture"))
            }
    }

    private func vignette(_ image: NSImage, side: CGFloat) -> some View {
        Image(nsImage: image).resizable().scaledToFill().frame(width: side, height: side).clipShape(RoundedRectangle(cornerRadius: 6))
    }

    private var thread: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                ForEach(assistant.shown.reversed()) { exchange($0) }
            }
            .padding(.horizontal, 24).padding(.bottom, 20)
            .frame(maxWidth: .infinity, alignment: .leading)
            .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { tall = $0 }
        }
        .scrollBounceBehavior(.basedOnSize)
        .frame(height: min(tall, Self.mostThread))
    }

    private func exchange(_ e: AssistantModel.Exchange) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            Divider().padding(.bottom, 7)
            if let image = e.vignette { vignette(image, side: 34).accessibilityHidden(true) }
            Text(verbatim: e.asked).font(.callout).foregroundStyle(Palette.secondary)
            if let answer = e.answer {
                // Nothing said before what waits for Return: no empty line.
                if !answer.isEmpty { Text(verbatim: answer).font(.system(size: 15)).textSelection(.enabled) }
            } else if let doing = assistant.doing {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text(said(doing)).font(.system(size: 15)).foregroundStyle(Palette.live)
                    Spacer(minLength: 8)
                    Text("⌘. to stop").font(.callout).foregroundStyle(Palette.secondary)
                }
            }
            // Named in the answer already.
            if !e.touched.isEmpty {
                HStack(spacing: 6) { ForEach(Array(e.touched.enumerated()), id: \.offset) { vignette($0.element, side: 34) } }.accessibilityHidden(true)
            }
            ForEach(e.steps) { step in
                HStack(alignment: .firstTextBaseline, spacing: 12) {
                    mark(step)
                    Text(verbatim: step.what).lineLimit(2)
                    Spacer(minLength: 8)
                    Text(verbatim: [step.model, step.seconds.map(Figures.duration)].compactMap { $0 }.joined(separator: " · "))
                        .monospacedDigit().foregroundStyle(Palette.secondary)
                }
                .font(.callout)
            }
            if let hint = e.hint { Text(verbatim: hint).font(.callout).foregroundStyle(Palette.live) }
        }
        .fixedSize(horizontal: false, vertical: true)
    }

    /// Its number, then what became of it.
    @ViewBuilder private func mark(_ step: AssistantModel.Exchange.Step) -> some View {
        switch step.state {
        case .waiting: Text(verbatim: "\(step.id)").foregroundStyle(Palette.live).monospacedDigit()
        case .rendering: ProgressView().controlSize(.mini).accessibilityLabel(Text("Rendering"))
        case .done: Image(systemName: "checkmark").foregroundStyle(Palette.live).accessibilityLabel(Text("Done"))
        case .failed: Image(systemName: "exclamationmark.triangle").foregroundStyle(Palette.caution).accessibilityLabel(Text("Failed"))
        }
    }

    private func said(_ doing: AssistantModel.Doing) -> LocalizedStringKey {
        switch doing {
        case .waiting: "After the image under way…"
        case .machine: "Waiting for another program’s render to finish"
        case .loading: "Loading the writer…"
        case .choosing: "Working out what to do…"
        case .writing: "Writing the prompt…"
        case .acting: "At work…"
        }
    }
}

/// **The pictures brought to the prompt**: one view over all of it, that takes the drags and ⌘V and lets every click through. In AppKit,
/// because the field's editor is a drag destination and a paste target of its own: it would write the file's path or name as text, and a
/// SwiftUI drop destination is behind it.
private struct PictureTaker: NSViewRepresentable {
    let app: AppState
    let assistant: AssistantModel
    @Binding var targeted: Bool

    func makeNSView(context: Context) -> Taker {
        let view = Taker()
        view.registerForDraggedTypes([.fileURL, .png])
        return view
    }

    func updateNSView(_ view: Taker, context: Context) {
        view.targeted = { targeted = $0 }
        view.dropped = { items in if let last = items.last { assistant.attach(last, app) } }
        view.paste = {
            let pasteboard = NSPasteboard.general
            // What `pasteImage` takes for the line, the last file alone.
            let files = (pasteboard.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL] ?? [])
                .filter { UTType(filenameExtension: $0.pathExtension)?.conforms(to: .image) == true }
            if let url = files.last {
                assistant.attach(.file(url), app)
                return true
            }
            let kinds: [NSPasteboard.PasteboardType] = [.png, .tiff] + NSImage.imageTypes.map { NSPasteboard.PasteboardType($0) }
            guard let kind = pasteboard.availableType(from: kinds), let bytes = pasteboard.data(forType: kind) else { return false }
            assistant.attach(pixels: bytes, isPNG: kind == .png, app)
            return true
        }
    }

    final class Taker: NSView {
        var targeted: (Bool) -> Void = { _ in }
        var dropped: ([DroppedImage]) -> Void = { _ in }
        var paste: () -> Bool = { false }

        override func hitTest(_ point: NSPoint) -> NSView? { nil }

        override func draggingEntered(_ sender: any NSDraggingInfo) -> NSDragOperation {
            guard PromptTextView.dropsOnLine(sender.draggingPasteboard) else { return [] }
            targeted(true)
            return .copy
        }

        override func draggingUpdated(_ sender: any NSDraggingInfo) -> NSDragOperation {
            PromptTextView.dropsOnLine(sender.draggingPasteboard) ? .copy : []
        }

        override func draggingExited(_ sender: (any NSDraggingInfo)?) { targeted(false) }
        override func draggingEnded(_ sender: any NSDraggingInfo) { targeted(false) }

        override func performDragOperation(_ sender: any NSDraggingInfo) -> Bool {
            let items = PromptTextView.dropped(sender.draggingPasteboard)
            dropped(items)
            return !items.isEmpty
        }

        /// ⌘V by its character (AZERTY), asked of the views before the menu. Only while the keyboard is in the prompt's own field: the
        /// line's stays the line's.
        override func performKeyEquivalent(with event: NSEvent) -> Bool {
            guard event.modifierFlags.intersection([.command, .shift, .option, .control]) == .command,
                  event.charactersIgnoringModifiers?.lowercased() == "v",
                  let editor = window?.firstResponder as? NSTextView, editor.isFieldEditor,
                  bounds.intersects(convert(editor.bounds, from: editor)),
                  PromptTextView.pastesImage(.general), paste() else { return super.performKeyEquivalent(with: event) }
            return true
        }
    }
}

/// **Its button, always the last of the band**: at work, it moves; an answer that waits is a dot on it.
struct AssistantButton: View {
    let app: AppState
    let assistant: AssistantModel

    var body: some View {
        Button { assistant.toggle(app) } label: {
            Label("Assistant", systemImage: assistant.works ? "ellipsis.bubble" : "bubble.left")
                .symbolEffect(.pulse, isActive: assistant.works)
                .foregroundStyle(assistant.works || assistant.open ? AnyShapeStyle(Palette.live) : AnyShapeStyle(.primary))
                .overlay(alignment: .topTrailing) {
                    if assistant.waits { Circle().fill(Palette.peach).frame(width: 8, height: 8).offset(x: 4, y: -3) }
                }
        }
        .help(assistant.waits ? "Assistant: an answer is waiting (⌘K)" : assistant.works ? "Assistant: at work (⌘K)" : "Assistant: say what you want (⌘K)")
    }
}
