// The prompt's text view: its focus, a mention inserted, a group's bubble opened from the text.

import AppKit
import SiliconedKit
import SwiftUI
import UniformTypeIdentifiers

/// **The text view**: it says when it takes or loses the keyboard, and inserts a mention where the caret is
/// (a click on a subject of the lab's Images zone).
final class PromptTextView: NSTextView {
    /// The field on screen — at most one: the lab has one text.
    @MainActor static weak var current: PromptTextView?
    var focusChanged: ((Bool) -> Void)?
    /// Whether the list of subjects is shown under the caret: Esc closes it before it leaves the field.
    var listShown: (() -> Bool)?
    /// A group clicked, or words to vary: the bubble, at this rectangle of the view.
    var openBracket: ((BracketTarget, NSRect) -> Void)?
    /// The pasteboard's image, to the line (`AppState.pasteImage`): `false` when it could not.
    var pasteImage: (() -> Bool)?
    /// Files or pixels dropped on the text, to the line.
    var takeDrop: (([DroppedImage]) -> Void)?
    /// What is dragged over the text is the line's: decided as it enters.
    private var dragIsForLine = false

    /// **A click on a group** places the caret, as in any word, and opens the group's bubble.
    override func mouseDown(with event: NSEvent) {
        super.mouseDown(with: event)
        guard event.clickCount == 1, let openBracket, let storage = textStorage, selectedRange().length == 0 else { return }
        let caret = selectedRange().location
        guard caret < storage.length else { return }
        var r = NSRange()
        guard let g = storage.attribute(.seriesGroup, at: caret, effectiveRange: &r) as? Int, caret > r.location else { return }
        openBracket(.key(.group(g)), rect(of: r))
    }

    /// **The words a series would vary**: the selection when `index` falls in it (or no index is given: the card's ±), else the
    /// word at `index` or just before the caret — never blank. Inside a group: that group, to change its words.
    func varyTarget(at index: Int?) -> BracketTarget? {
        guard openBracket != nil, isEditable, let storage = textStorage, storage.length > 0 else { return nil }
        let length = storage.length
        let chosen = selectedRange()
        let at = min(max(index ?? chosen.location, 0), length)
        var r = NSRange()
        for probe in [min(at, length - 1), max(at - 1, 0)] {
            if let g = storage.attribute(.seriesGroup, at: probe, effectiveRange: &r) as? Int, chosen.length == 0 || index != nil {
                return .key(.group(g))
            }
        }
        let text = string as NSString
        func blank(_ r: NSRange) -> Bool { text.substring(with: r).trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        var words: NSRange
        if chosen.length > 0, index == nil || NSLocationInRange(at, chosen) {
            words = chosen
        } else {
            words = selectionRange(forProposedRange: NSRange(location: min(at, length - 1), length: 0), granularity: .selectByWord)
            if blank(words), at > 0 {
                words = selectionRange(forProposedRange: NSRange(location: at - 1, length: 0), granularity: .selectByWord)
            }
        }
        guard !blank(words) else { return nil }
        var inGroup = false
        storage.enumerateAttribute(.seriesGroup, in: words) { v, _, stop in if v != nil { inGroup = true; stop.pointee = true } }
        return inGroup ? nil : .words(words, prompt: string)
    }

    /// Adds « Vary This Word… » at the head of `menu` when there are words to vary at `index`.
    func addVary(to menu: NSMenu, at index: Int) {
        guard let target = varyTarget(at: index) else { return }
        var title = String(localized: "Vary This Word…")
        if case .key = target { title = String(localized: "Change These Words…") }
        let item = NSMenuItem(title: title, action: #selector(varyFromMenu(_:)), keyEquivalent: "")
        item.target = self
        item.representedObject = index
        menu.insertItem(item, at: 0)
        menu.insertItem(.separator(), at: 1)
    }

    @objc private func varyFromMenu(_ sender: NSMenuItem) { vary(at: sender.representedObject as? Int) }

    /// **The bubble for the words at `index`** (nil: the selection or the caret): `false` when there is nothing to vary there.
    @discardableResult
    func vary(at index: Int? = nil) -> Bool {
        guard let target = varyTarget(at: index) else { return false }
        switch target {
        case let .words(words, _):
            setSelectedRange(words)
            openBracket?(target, rect(of: words))
        case .key(.group(let g)):
            var r = NSRange(location: 0, length: 0)
            textStorage?.enumerateAttribute(.seriesGroup, in: NSRange(location: 0, length: textStorage?.length ?? 0)) { v, range, stop in
                if v as? Int == g { r = range; stop.pointee = true }
            }
            openBracket?(target, rect(of: r))
        default:
            return false
        }
        return true
    }

    /// The first line's rectangle of these characters, in the view.
    private func rect(of range: NSRange) -> NSRect {
        guard let layout = layoutManager, let container = textContainer else { return bounds }
        let glyphs = layout.glyphRange(forCharacterRange: range, actualCharacterRange: nil)
        var rect = NSRect.zero
        layout.enumerateEnclosingRects(forGlyphRange: glyphs, withinSelectedGlyphRange: NSRange(location: NSNotFound, length: 0),
                                       in: container) { r, stop in rect = r; stop.pointee = true }
        return rect.offsetBy(dx: textContainerOrigin.x, dy: textContainerOrigin.y)
    }

    override func becomeFirstResponder() -> Bool {
        let ok = super.becomeFirstResponder()
        if ok { focusChanged?(true) }
        return ok
    }

    override func resignFirstResponder() -> Bool {
        let ok = super.resignFirstResponder()
        if ok { focusChanged?(false) }
        return ok
    }

    // ── images: the line's, never the text's ──

    private static let filesOnly: [NSPasteboard.ReadingOptionKey: Any] = [.urlReadingFileURLsOnly: true]

    /// **Whether a paste is an image's**: image files copied (the Finder puts their names beside them), or pixels without text — a
    /// word processor copies its text with a picture of it, and the text is what is pasted here.
    static func pastesImage(_ pasteboard: NSPasteboard) -> Bool {
        let files = pasteboard.readObjects(forClasses: [NSURL.self], options: filesOnly) as? [URL] ?? []
        if !files.isEmpty { return files.contains { UTType(filenameExtension: $0.pathExtension)?.conforms(to: .image) == true } }
        return pasteboard.availableType(from: [.string]) == nil && pasteboard.canReadObject(forClasses: [NSImage.self])
    }

    /// **Whether a drag is the line's**: files — the text took their path —, or a PNG without text (an image of the gallery).
    static func dropsOnLine(_ pasteboard: NSPasteboard) -> Bool {
        pasteboard.canReadObject(forClasses: [NSURL.self], options: filesOnly)
            || pasteboard.availableType(from: [.string]) == nil && pasteboard.availableType(from: [.png]) != nil
    }

    static func dropped(_ pasteboard: NSPasteboard) -> [DroppedImage] {
        let files = pasteboard.readObjects(forClasses: [NSURL.self], options: filesOnly) as? [URL] ?? []
        if !files.isEmpty { return files.map(DroppedImage.file) }
        return (pasteboard.pasteboardItems ?? []).compactMap { $0.data(forType: .png) }.map(DroppedImage.png)
    }

    override func paste(_ sender: Any?) {
        if Self.pastesImage(.general), pasteImage?() == true { return }
        super.paste(sender)
    }

    override func pasteAsPlainText(_ sender: Any?) {
        if Self.pastesImage(.general), pasteImage?() == true { return }
        super.pasteAsPlainText(sender)
    }

    override func draggingEntered(_ sender: any NSDraggingInfo) -> NSDragOperation {
        dragIsForLine = takeDrop != nil && Self.dropsOnLine(sender.draggingPasteboard)
        return dragIsForLine ? .copy : super.draggingEntered(sender)
    }

    override func draggingUpdated(_ sender: any NSDraggingInfo) -> NSDragOperation {
        dragIsForLine ? .copy : super.draggingUpdated(sender)
    }

    override func prepareForDragOperation(_ sender: any NSDraggingInfo) -> Bool {
        dragIsForLine || super.prepareForDragOperation(sender)
    }

    override func performDragOperation(_ sender: any NSDraggingInfo) -> Bool {
        guard dragIsForLine else { return super.performDragOperation(sender) }
        let items = Self.dropped(sender.draggingPasteboard)
        takeDrop?(items)
        return !items.isEmpty
    }

    override func concludeDragOperation(_ sender: (any NSDraggingInfo)?) {
        if !dragIsForLine { super.concludeDragOperation(sender) }
        dragIsForLine = false
    }

    // ── ⌘Z ──

    /// **The stack ⌘Z reaches from the field**: its own while it holds a change of the text, then the window's — the image a
    /// new one replaced, the way back to a recipe, a removal: the caret in the text must not hide them.
    func stack(redo: Bool) -> UndoManager? {
        if let own = undoManager, redo ? own.canRedo : own.canUndo { return own }
        return window?.undoManager
    }

    @objc func undo(_ sender: Any?) { stack(redo: false)?.undo() }
    @objc func redo(_ sender: Any?) { stack(redo: true)?.redo() }

    /// `validateMenuItem`, which a text view has: AppKit asks it before `validateUserInterfaceItem`.
    override func validateMenuItem(_ item: NSMenuItem) -> Bool {
        // Plain text only, the text view greys Paste over an image.
        if item.action == #selector(paste(_:)) || item.action == #selector(pasteAsPlainText(_:)), Self.pastesImage(.general) { return true }
        let redo = item.action == #selector(redo(_:))
        guard redo || item.action == #selector(undo(_:)) else { return super.validateMenuItem(item) }
        guard let m = stack(redo: redo) else { return false }
        item.title = redo ? m.redoMenuItemTitle : m.undoMenuItemTitle
        return redo ? m.canRedo : m.canUndo
    }

    func insertMention(_ name: String) {
        window?.makeFirstResponder(self)
        let r = selectedRange()
        let text = string as NSString
        let glue = r.location > 0 && !(text.substring(with: NSRange(location: r.location - 1, length: 1)).first?.isWhitespace ?? true)
        insertText((glue ? " " : "") + "@\(name) ", replacementRange: r)
    }
}
