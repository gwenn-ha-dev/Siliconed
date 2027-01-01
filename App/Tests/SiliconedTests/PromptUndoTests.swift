import AppKit
import SwiftUI
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// **The prompt's undo dies with its field**: left in the window's stack, which does not retain what it calls, it brought the app
/// down at the first ⌘Z after the line had gone to rest.
@MainActor struct PromptUndoTests {
    @Test func theWindowKeepsNothingOfAFieldTakenAway() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-undo-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let subjects = SubjectLibrary(library: Library(root: root))
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 400, height: 200), styleMask: [.titled], backing: .buffered, defer: true)
        window.isReleasedWhenClosed = false
        let host = NSHostingView(rootView: PromptField(text: .constant("a fox"), subjects: subjects, focused: .constant(false)))
        window.contentView = host
        host.layoutSubtreeIfNeeded()
        let view = try #require(PromptTextView.current)
        view.insertText("a red fox", replacementRange: NSRange(location: 0, length: 5))
        #expect(view.undoManager?.canUndo == true, "the field undoes its own text")
        #expect(window.undoManager?.canUndo != true)
        #expect(view.undoManager !== window.undoManager)
    }

    /// The field's own stack, as `PromptField.Coordinator` gives it.
    @MainActor final class Own: NSObject, NSTextViewDelegate {
        let undo = UndoManager()
        func undoManager(for view: NSTextView) -> UndoManager? { undo }
    }

    /// ⌘Z with the caret in the text: its own changes first, then the window's.
    @Test func theFieldUndoesItsTextThenTheWindow() throws {
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 200, height: 100), styleMask: [.titled], backing: .buffered, defer: true)
        window.isReleasedWhenClosed = false
        let view = PromptTextView(frame: NSRect(x: 0, y: 0, width: 200, height: 100)), own = Own()
        view.allowsUndo = true
        view.delegate = own
        window.contentView = view
        let stack = try #require(window.undoManager)
        #expect(stack !== own.undo)

        var undone: [String] = []
        for (m, name) in [(stack, "window"), (own.undo, "text")] {
            m.groupsByEvent = false
            m.beginUndoGrouping()
            m.registerUndo(withTarget: view) { _ in MainActor.assumeIsolated { undone.append(name) } }
            m.setActionName(name)
            m.endUndoGrouping()
        }
        let item = NSMenuItem(title: "", action: #selector(PromptTextView.undo(_:)), keyEquivalent: "")
        #expect(view.validateMenuItem(item) && item.title == own.undo.undoMenuItemTitle)
        view.undo(nil)
        #expect(undone == ["text"])
        #expect(view.validateMenuItem(item) && item.title.contains("window"))
        view.undo(nil)
        #expect(undone == ["text", "window"])
        #expect(!view.validateMenuItem(item))
    }
}
