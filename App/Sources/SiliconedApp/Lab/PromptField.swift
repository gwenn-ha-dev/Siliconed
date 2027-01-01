// **The Prompt Lab's text: `@alice` drawn as a chip, in the text itself.**
//
//     typed      woman posing with @alice in @red-coat and @bob
//     drawn      woman posing with (▣ alice) in (▣ red-coat) and @bob
//                                  └ rose       └ rose           └ unknown: dotted underline
//
// **Greyed where the model does not read it** (`reading`, the rule is `LabInputs.inert`): under a model that takes no image,
// a subject's chip is drawn grey, its thumbnail faded; a reference to an image the render does not carry (`<image3>` with two)
// is grey too. The hover says why. The render leaves them out (`AppState.namedJob`); the text keeps them, for when they are
// read again.
//
// **The text stays text.** A chip is the characters `@alice`, styled — not an attachment: copying gives
// `@alice`, pasting `@alice` makes a chip, the caret and the selection go through it as through a word,
// undo is the text's, and VoiceOver reads what is written. The `@` is not drawn: its advance is widened
// (`.kern`) to make room for the thumbnail, drawn there by the layout manager with the chip's fill and
// edge (`SubjectLayoutManager`). The view is plain text (`isRichText = false`): the pasteboard never
// carries the styling.
//
// **Completion at `@`**: typing `@` and letters opens a list of the subjects whose name starts so,
// thumbnails first, under the caret (`SubjectCompletion`); ↑ ↓ choose, Return or Tab take, Esc closes.
// The window's key monitor leaves Esc to it while it is open (`PromptTextView.listShown`).
//
// **A series' group is a chip too** (`{red|blue}`, `PromptAlternatives`): drawn in the series' yellow (`Palette.bracket`), its
// braces and bars not drawn — a dot between its words. A click on it opens its bubble (`BracketBubble`), whose words rewrite the
// group where it is typed; braces typed by hand make one as well. Words become a group by the ± at the card's right (`PromptBracketMark`: the
// selection, or the word at the caret) or by « Vary This Word… » at the head of the right-click menu — added by the delegate
// (`textView(_:menu:for:at:)`): with an override of `menu(for:)`, only the system's menu shows. The
// text stays the characters typed, as for a subject.
//
// TextKit 1 on purpose: `drawBackground` / `drawGlyphs` of an `NSLayoutManager` subclass are the one
// stable place to draw behind and above given glyphs, and a prompt is a few hundred characters.

import AppKit
import SiliconedKit
import SwiftUI

extension NSAttributedString.Key {
    /// A known subject's chip: `<kind>:<key>` (`NamedSubjects.key`), read by the layout manager.
    static let subjectChip = NSAttributedString.Key("SiliconedSubjectChip")
    /// A chip the model does not read: drawn grey (`PromptField.inert`).
    static let subjectChipInert = NSAttributedString.Key("SiliconedSubjectChipInert")
    /// A series' group, from `{` to `}`: its rank in the text (`SeriesKey.group`).
    static let seriesGroup = NSAttributedString.Key("SiliconedSeriesGroup")
    /// A group's `|`: not drawn, a dot in its place.
    static let seriesSeparator = NSAttributedString.Key("SiliconedSeriesSeparator")
}

/// **The field, for SwiftUI**: the same font as a `TextEditor`.
struct PromptField: NSViewRepresentable {
    @Binding var text: String
    let subjects: SubjectLibrary
    @Binding var focused: Bool
    /// Off while the writer writes: the text it will replace does not move under it.
    var editable = true
    /// What the writer has written so far, shown in the place of `text`, which is as it was until it is whole.
    var arriving: String? = nil
    /// `text` is the writer's, as it gave it: in the colour of what is alive.
    var written = false
    /// The prompt a new image was begun from: the words that are no longer its are in that same colour.
    var before: String? = nil
    /// What the model aimed at reads of the text, or `nil`: nothing greyed.
    var reading: PromptReading? = nil
    /// The rack whose series the text's groups are: a group's bubble, « Vary This Word… ». `nil`: groups drawn, no bubble.
    var series: AppState? = nil
    /// Changes when the text is another recipe's (`AppState.lineTurns`), not a change of the one before.
    var turn = 0
    /// The least height it takes, its text growing it beyond (`sizeThatFits`): the whole field is a place to click.
    var minimumHeight: CGFloat = 22
    /// The most: a longer text scrolls in the field, the caret kept in sight.
    var maximumHeight: CGFloat = .infinity

    func makeCoordinator() -> Coordinator { Coordinator(text: $text, subjects: subjects, focused: $focused) }

    func makeNSView(context: NSViewRepresentableContext<Self>) -> NSScrollView {
        let storage = NSTextStorage()
        let layout = SubjectLayoutManager()
        storage.addLayoutManager(layout)
        let container = NSTextContainer(size: NSSize(width: 0, height: CGFloat.greatestFiniteMagnitude))
        container.widthTracksTextView = true
        layout.addTextContainer(container)
        let view = PromptTextView(frame: .zero, textContainer: container)
        view.isRichText = false
        view.importsGraphics = false
        view.allowsUndo = true
        // The prompt goes as typed: no curled quote, no dash made of two, no word put in the place of another. The spelling's
        // underline stays the user's choice.
        view.isAutomaticQuoteSubstitutionEnabled = false
        view.isAutomaticDashSubstitutionEnabled = false
        view.isAutomaticSpellingCorrectionEnabled = false
        view.isAutomaticTextReplacementEnabled = false
        view.drawsBackground = false
        view.isVerticallyResizable = true
        view.isHorizontallyResizable = false
        view.autoresizingMask = [.width]
        view.minSize = .zero
        view.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
        // A chip reaches 2 pt above and below its line (`SubjectLayoutManager.chips`): room for the first.
        view.textContainerInset = NSSize(width: 0, height: 3)
        view.font = PromptStyle.font
        view.typingAttributes = PromptStyle.base
        Palette.ink(view)
        view.delegate = context.coordinator
        view.focusChanged = { [weak coordinator = context.coordinator] typing in
            coordinator?.focused.wrappedValue = typing
            // The list leaves with the keyboard: left open, it would keep Esc from every other field.
            if !typing { coordinator?.completion.close() }
        }
        view.listShown = { [weak coordinator = context.coordinator] in coordinator?.completion.isShown ?? false }
        view.setAccessibilityLabel(String(localized: "Prompt"))
        view.setAccessibilityHelp(String(localized: "Write @ and a subject’s name to cite it."))
        layout.thumbnail = { [weak coordinator = context.coordinator] key in coordinator?.thumbnail(key) }
        context.coordinator.series = series
        view.openBracket = { [weak coordinator = context.coordinator] target, rect in coordinator?.openBracket(target, at: rect) }
        // Pictures are the line's, as by its ＋ and its own drop.
        view.pasteImage = { [weak coordinator = context.coordinator] in coordinator?.series?.pasteImage() ?? false }
        view.takeDrop = { [weak coordinator = context.coordinator] items in
            guard let app = coordinator?.series else { return }
            for item in app.takingPresets(items) { LabModel.shared.load(item) }
        }
        context.coordinator.view = view
        PromptTextView.current = view

        let scroll = NSScrollView()
        scroll.documentView = view
        // No scroller: the field is as tall as its text (`sizeThatFits`), then scrolls by the wheel and the caret. With legacy scrollers (a mouse,
        // or « Show scroll bars: Always ») one appeared on a paste longer than the field, took its width from the text,
        // which wrapped to more lines than measured and spilled below the box (issue 18).
        scroll.hasVerticalScroller = false
        scroll.drawsBackground = false
        scroll.borderType = .noBorder
        view.string = text
        context.coordinator.restyle()
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: NSViewRepresentableContext<Self>) {
        let c = context.coordinator
        guard let view = c.view else { return }
        c.series = series
        // Read here, so that a change of either redraws: the text set elsewhere (the rack's prompt taken, a
        // rewrite), a subject created, renamed or deleted.
        let text = self.text, version = subjects.version
        // Told from what is being composed, which the text does not hold yet: only the first ends a composition.
        let outside = c.given != text
        c.given = text
        if view.isEditable != editable { view.isEditable = editable }
        if c.reading != reading || c.before != before, !view.hasMarkedText() {
            (c.reading, c.before) = (reading, before)
            c.restyle()
        }
        if let arriving {
            // Shown, not typed: no undo step a token. The field's own text is kept aside, whose ranges its undo stack holds.
            if c.held == nil { c.held = view.hasMarkedText() ? text : view.string }
            c.written = true
            if view.string != arriving {
                c.dropComposition()
                view.string = arriving
                settle(view, c)
                view.scrollToEndOfDocument(nil)
            }
            return
        }
        if let held = c.held {
            c.held = nil
            view.string = held
            // The line was put again meanwhile (⌘Z took a setting back), its prompt the same: what the writer wrote is still a change of it.
            if written, c.turn != turn {
                c.turn = turn
                c.undo.removeAllActions()
            }
            c.written = written
            c.restyle()
        }
        if c.written != written {
            c.written = written
            if !view.hasMarkedText() { c.restyle() }
        }
        if c.turn != turn {
            // Another image's recipe: its text is not a change of the one before. The field has nothing of its own to undo any
            // more, and ⌘Z reaches the window's stack (`PromptTextView.stack`), where the way back to the image is.
            c.turn = turn
            c.undo.removeAllActions()
            if view.string != text {
                // Left in place, a character being composed kept the text of the image before, written over this one's at the next key.
                c.dropComposition()
                view.string = text
                settle(view, c)
            }
        } else if view.string != text, outside || !view.hasMarkedText() {
            // Through the text system, as a paste would be: one undo step. `string =` would leave the
            // undo stack holding ranges of the old text — ⌘Z would then undo into the wrong place.
            let selection = view.selectedRange()
            let all = NSRange(location: 0, length: (view.string as NSString).length)
            if !c.dropComposition(), view.shouldChangeText(in: all, replacementString: text) {
                view.textStorage?.replaceCharacters(in: all, with: text)
                view.didChangeText()
                view.undoManager?.setActionName(PromptStyle.changeName)
                // What is typed next is a step of its own: ⌘Z took it back together with this one.
                view.breakUndoCoalescing()
            } else {
                view.string = text
                c.undo.removeAllActions()
            }
            view.setSelectedRange(NSRange(location: min(selection.location, (text as NSString).length), length: 0))
            settle(view, c)
        } else if c.styledVersion != version, !view.hasMarkedText() {
            c.restyle()
        }
        c.styledVersion = version
    }

    /// After a text set from outside.
    private func settle(_ view: PromptTextView, _ c: Coordinator) {
        // It is not being typed: no completion list for it.
        c.completion.close()
        c.restyle()
        // The whole field drawn again, at the layer: the text view invalidates only what is visible of it, and a text
        // set while the column has scrolled the field out of sight (`reuse` with the rack on the DiT) kept the old
        // lines past the new text's end in the layer, drawn when the field came back.
        view.needsDisplay = true
        view.layer?.setNeedsDisplay()
    }

    /// **As tall as its text**: the text grows it up to `maximumHeight`, the line's
    /// (`LineView`); beyond, it scrolls.
    ///
    /// The height is measured on a copy of the text (`Coordinator.height`), never on the view shown: its container follows
    /// its frame, not the proposal, and laying it out while the column's scroller came or went (a paste longer than the
    /// column, legacy scrollers) re-entered its layout mid-pass and read an empty rect — the field said its least height,
    /// the text spilled over the boxes below, and the two widths could relay each other out without end (issue 28).
    func sizeThatFits(_ proposal: ProposedViewSize, nsView scroll: NSScrollView, context: NSViewRepresentableContext<Self>) -> CGSize? {
        guard let view = scroll.documentView as? NSTextView, let storage = view.textStorage, let container = view.textContainer,
              let width = proposal.width, width.isFinite, width > 0 else { return nil }
        let text = width - 2 * view.textContainerInset.width
        let height = context.coordinator.height(of: storage, width: text, padding: container.lineFragmentPadding)
            + 2 * view.textContainerInset.height
        return CGSize(width: width, height: min(max(height.rounded(.up), minimumHeight), maximumHeight))
    }

    static func dismantleNSView(_ scroll: NSScrollView, coordinator: Coordinator) {
        coordinator.completion.close()
        if PromptTextView.current === coordinator.view { PromptTextView.current = nil }
    }

    @MainActor
    final class Coordinator: NSObject, NSTextViewDelegate {
        var text: Binding<String>
        let subjects: SubjectLibrary
        var focused: Binding<Bool>
        weak var view: PromptTextView?
        weak var series: AppState?
        var styledVersion = -1
        var turn = 0
        /// The prompt as last given or typed: another one comes from outside the field.
        var given: String?
        /// The subjects' names the spelling already leaves alone.
        private var ignored = Set<String>()
        var reading: PromptReading?
        /// The field's text while the writer's is shown in its place.
        var held: String?
        var written = false
        var before: String?
        let completion = SubjectCompletion()

        init(text: Binding<String>, subjects: SubjectLibrary, focused: Binding<Bool>) {
            self.text = text
            self.subjects = subjects
            self.focused = focused
        }

        /// The last height measured: SwiftUI asks again on each layout of the column, the text and width unchanged.
        private var measured: (text: NSAttributedString, width: CGFloat, padding: CGFloat, height: CGFloat)?

        /// **The text's height at a width, laid out apart**: its own storage, layout manager and container, so that
        /// measuring never moves the view shown. The layout manager shown only draws (`SubjectLayoutManager`): a plain one
        /// lays the same lines out.
        func height(of text: NSAttributedString, width: CGFloat, padding: CGFloat) -> CGFloat {
            if let m = measured, m.width == width, m.padding == padding, m.text.isEqual(to: text) { return m.height }
            let copy = NSAttributedString(attributedString: text)
            let storage = NSTextStorage(attributedString: copy)
            let layout = NSLayoutManager()
            storage.addLayoutManager(layout)
            let container = NSTextContainer(size: NSSize(width: width, height: .greatestFiniteMagnitude))
            container.lineFragmentPadding = padding
            layout.addTextContainer(container)
            layout.ensureLayout(for: container)
            let height = layout.usedRect(for: container).height
            measured = (copy, width, padding, height)
            return height
        }

        func thumbnail(_ key: String) -> NSImage? {
            subjects.all.first { $0.id == key }.flatMap { subjects.thumbnail($0) }
        }

        /// A group's bubble, or words to vary: over the text, where they are.
        func openBracket(_ target: BracketTarget, at rect: NSRect) {
            guard let series, let view else { return }
            BracketPopover.show(series, target: target, relativeTo: rect, of: view)
        }

        /// **« Vary This Word… » at the head of the right-click menu**: the selection, or the word under the click.
        func textView(_ textView: NSTextView, menu: NSMenu, for event: NSEvent, at charIndex: Int) -> NSMenu? {
            (textView as? PromptTextView)?.addVary(to: menu, at: charIndex)
            return menu
        }

        // ── the text changes ──

        /// **The text's own undo**, not the window's: the line at rest takes the field away, and the window's stack does not retain
        /// what it calls — ⌘Z after an image was removed called the field freed, and the app went down.
        let undo = UndoManager()
        func undoManager(for view: NSTextView) -> UndoManager? { undo }

        /// **Gives up the character being composed**, before a text from outside is set: `true` when there was one. The input method
        /// forgets it here; the view does at `string =`, never by `unmarkText`, which would send the old text as typed.
        @discardableResult func dropComposition() -> Bool {
            guard let view, view.hasMarkedText() else { return false }
            view.inputContext?.discardMarkedText()
            return true
        }

        func textDidChange(_ notification: Notification) {
            // The writer's text shown in its place is not typed: `string =` says a change when it ends a composition.
            guard let view, held == nil else { return }
            given = view.string
            if text.wrappedValue != view.string { text.wrappedValue = view.string }
            // A character being composed (a dead key: ^ then e on an AZERTY keyboard) keeps its
            // marked-text styling until it is committed.
            guard !view.hasMarkedText() else { return }
            restyle()
            complete()
        }

        func textViewDidChangeSelection(_ notification: Notification) {
            // The style of the character before the caret must not leak into what is typed next.
            view?.typingAttributes = PromptStyle.base
            if completion.isShown { complete() }
        }

        func textView(_ textView: NSTextView, shouldChangeTextIn range: NSRange, replacementString: String?) -> Bool {
            textView.typingAttributes = PromptStyle.base
            return true
        }

        /// **The chips**: every mention restyled — known ones as chips, unknown ones underlined.
        /// Attributes only: no undo step, no text change.
        func restyle() {
            guard let view, let storage = view.textStorage else { return }
            let text = storage.string
            let all = NSRange(location: 0, length: storage.length)
            storage.beginEditing()
            storage.setAttributes(PromptStyle.base, range: all)
            if written {
                storage.addAttribute(.foregroundColor, value: Palette.liveInk, range: all)
            } else if let before, let new = PromptChange.range(in: text, since: before) {
                storage.addAttribute(.foregroundColor, value: Palette.liveInk, range: NSRange(new, in: text))
            }
            var names: [String] = []
            let inert = reading.map {
                LabInputs.inert(in: text, known: Set(subjects.all.map(\.id)), reads: $0.reads, carried: $0.carried)
            } ?? []
            let greyedSubjects = Set(inert.filter { $0.why == .subject }.map(\.range.lowerBound))
            for m in NamedSubjects.mentions(in: text) {
                let greyed = greyedSubjects.contains(m.range.lowerBound)
                let r = NSRange(m.range, in: text)
                if let s = subjects.subject(named: m.name) {
                    names.append(contentsOf: s.name.split(whereSeparator: { $0 == "-" || $0 == "_" }).map(String.init))
                    let why = greyed ? String(localized: "\(reading?.model ?? "") does not read subjects") : s.kind.label
                    storage.addAttributes([.subjectChip: "\(s.kind.rawValue):\(s.id)", .toolTip: "@\(s.name) — \(why)"], range: r)
                    if greyed {
                        // Secondary, not tertiary as the greyed words: on the chip's fill, tertiary left the name unreadable
                        // (seen on capture); the faded thumbnail and the grey edge already say it does not go.
                        storage.addAttributes([.subjectChipInert: true, .foregroundColor: Palette.secondaryInk], range: r)
                    }
                    // The `@`, not drawn: its advance makes the thumbnail's room.
                    storage.addAttributes([.foregroundColor: NSColor.clear, .kern: PromptStyle.atKern],
                                          range: NSRange(location: r.location, length: 1))
                    storage.addAttribute(.kern, value: PromptStyle.trailing, range: NSRange(location: r.upperBound - 1, length: 1))
                } else {
                    storage.addAttributes([.underlineStyle: NSUnderlineStyle.single.rawValue | NSUnderlineStyle.patternDot.rawValue,
                                           .underlineColor: NSColor.systemRed.withAlphaComponent(0.75),
                                           .foregroundColor: Palette.secondaryInk,
                                           .toolTip: String(localized: "No subject is called @\(m.name).")], range: r)
                }
            }
            // The series' groups: the whole group a chip, its braces and bars not drawn.
            let groupHelp = String(localized: "A series: Generate renders each of these words. Click to change them.")
            for (g, span) in PromptAlternatives.spans(text).enumerated() {
                let r = NSRange(span.range, in: text)
                storage.addAttributes([.seriesGroup: g, .toolTip: groupHelp], range: r)
                storage.addAttributes([.foregroundColor: NSColor.clear, .kern: PromptStyle.groupPadding],
                                      range: NSRange(location: r.location, length: 1))
                storage.addAttribute(.foregroundColor, value: NSColor.clear, range: NSRange(location: r.upperBound - 1, length: 1))
                for a in span.alternatives.dropLast() {
                    let bar = NSRange(location: NSRange(a, in: text).upperBound, length: 1)
                    storage.addAttributes([.foregroundColor: NSColor.clear, .seriesSeparator: true, .kern: PromptStyle.groupPadding],
                                          range: bar)
                }
            }
            for word in inert {
                guard case .image(let n) = word.why else { continue }
                storage.addAttributes([.foregroundColor: NSColor.tertiaryLabelColor,
                                       .toolTip: String(localized: "No image \(String(n)) goes with this render: these words are left out.")],
                                      range: NSRange(word.range, in: text))
            }
            storage.endEditing()
            view.typingAttributes = PromptStyle.base
            // A subject's name is no spelling mistake. Added, never set: the list also holds the user's « Ignore Spelling ».
            for name in names where ignored.insert(name).inserted {
                NSSpellChecker.shared.ignoreWord(name, inSpellDocumentWithTag: view.spellCheckerDocumentTag)
            }
        }

        // ── completion ──

        /// The mention being typed: `@` and name characters up to the caret, `@` after a space or at
        /// the start — its range and what follows the `@`.
        private func typedMention() -> (range: NSRange, prefix: String)? {
            guard let view, view.selectedRange().length == 0 else { return nil }
            let text = view.string as NSString
            let caret = view.selectedRange().location
            var i = caret
            while i > 0 {
                let c = text.substring(with: NSRange(location: i - 1, length: 1))
                if c == "@" {
                    let before = i - 1 > 0 ? text.substring(with: NSRange(location: i - 2, length: 1)) : " "
                    guard !(before.first.map { $0.isLetter || $0.isNumber || $0 == "@" } ?? false) else { return nil }
                    return (NSRange(location: i - 1, length: caret - i + 1), text.substring(with: NSRange(location: i, length: caret - i)))
                }
                guard let ch = c.first, ch.isLetter || ch.isNumber || ch == "-" || ch == "_" else { return nil }
                i -= 1
            }
            return nil
        }

        func complete() {
            guard let view, view.window != nil, let typed = typedMention() else { completion.close(); return }
            let key = NamedSubjects.key(typed.prefix)
            let matches = subjects.all.filter { $0.id.hasPrefix(key) && $0.id != key }
                + subjects.all.filter { $0.id == key }
            guard !matches.isEmpty, !(matches.count == 1 && matches[0].id == key) else { completion.close(); return }
            let caret = view.firstRect(forCharacterRange: NSRange(location: typed.range.location, length: 0), actualRange: nil)
            completion.show(matches.prefix(8).map { s in (s, subjects.thumbnail(s)) }, under: caret, parent: view.window!) { [weak self] s in
                self?.accept(s, replacing: typed.range)
            }
        }

        private func accept(_ s: NamedSubjects.Subject, replacing range: NSRange) {
            guard let view else { return }
            completion.close()
            // The range is re-read: the click came later than the keystroke that opened the list.
            let r = typedMention()?.range ?? range
            view.insertText("@\(s.name) ", replacementRange: r)
        }

        func textView(_ textView: NSTextView, doCommandBy selector: Selector) -> Bool {
            guard completion.isShown else { return false }
            switch selector {
            case #selector(NSResponder.moveDown(_:)): completion.move(1)
            case #selector(NSResponder.moveUp(_:)): completion.move(-1)
            case #selector(NSResponder.insertNewline(_:)), #selector(NSResponder.insertTab(_:)): completion.accept()
            // Esc reaches a text view as `cancelOperation:` or, from its own binding, `complete:`.
            case #selector(NSResponder.cancelOperation(_:)), #selector(NSTextView.complete(_:)): completion.close()
            default: return false
            }
            return true
        }
    }
}

/// **What the model aimed at reads of the text**: whether it reads images, how many the render carries (the edit's images
/// and the subjects' pictures, not an img2img's start), its name for the hover.
struct PromptReading: Equatable {
    var reads: Bool
    var carried: Int
    var model: String
}

/// The field's type: its metrics, and how much room the `@` makes for the thumbnail.
enum PromptStyle {
    /// The undo step of a text set or replaced from outside the keyboard (a gesture of the writer, `reuse`, `lab text`).
    static var changeName: String { String(localized: "Change Prompt") }
    nonisolated(unsafe) static let font = NSFont.systemFont(ofSize: 15)
    /// A little air between lines: two chips on consecutive lines do not touch.
    nonisolated(unsafe) static let paragraph: NSParagraphStyle = {
        let p = NSMutableParagraphStyle()
        p.lineSpacing = 4
        return p
    }()
    nonisolated(unsafe) static let base: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: NSColor.textColor, .paragraphStyle: paragraph]
    /// The thumbnail's side, and the chip's height around the text.
    static let thumbnail: CGFloat = 14
    static let leading: CGFloat = 2, gap: CGFloat = 4, trailing: CGFloat = 5
    /// The room after a group's `{` and around its dots.
    static let groupPadding: CGFloat = 3
    /// The `@`'s added advance: its own glyph is invisible, the thumbnail and its margins take its place.
    static let atKern: CGFloat = {
        let at = ("@" as NSString).size(withAttributes: [.font: font]).width
        return leading + thumbnail + gap - at
    }()
}
