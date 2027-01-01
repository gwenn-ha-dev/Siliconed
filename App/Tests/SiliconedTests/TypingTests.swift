import AppKit
import SwiftUI
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// **What is typed, pasted and dropped arrives as given**, and the keys go to what has the keyboard.
@MainActor struct TypingTests {
    @Test(arguments: ["fr_FR", "en_US"])
    func aFigureReadsWithAPointOrAComma(_ region: String) throws {
        let figure = FigureFormat(locale: Locale(identifier: region)), read = figure.parseStrategy
        for (typed, value) in [("1.25", 1.25), ("1,25", 1.25), ("0.8", 0.8), ("0,8", 0.8), (" 2 ", 2), (".5", 0.5), ("1,", 1), ("-0,5", -0.5), ("\u{2212}1.5", -1.5)] {
            #expect(try read.parse(typed) == value, "\(typed)")
        }
        for refused in ["", ".", "1.2.3", "1,234.5", "1 2", "1e5", "0x1", "nan", "0.8x", "80 %"] {
            #expect(throws: (any Error).self, "\(refused)") { try read.parse(refused) }
        }
        #expect(figure.format(1.25) == (region == "fr_FR" ? "1,25" : "1.25"))
        // No ceiling on a strength (`LoRAStrength`): what is shown reads back.
        #expect(try read.parse(figure.format(12345.5)) == 12345.5)
        #expect(try read.parse(figure.format(-0.75)) == -0.75)

        let percent = FigureFormat(percent: true, locale: Locale(identifier: region))
        for typed in ["35", "35%", "35 %", "35\u{202F}%", "35,0", percent.format(0.35)] {
            #expect(try percent.parseStrategy.parse(typed) == 0.35, "\(typed)")
        }
    }

    // ── who has the keyboard ──

    private final class Pressed: NSView { override var acceptsFirstResponder: Bool { true } }

    private func window(_ content: NSView) -> NSWindow {
        let w = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 400, height: 200), styleMask: [.titled], backing: .buffered, defer: true)
        w.isReleasedWhenClosed = false
        w.contentView = content
        return w
    }

    @Test func aViewInsideTheContentKeepsItsKeys() {
        let content = Pressed(), control = Pressed(), text = NSTextView()
        content.addSubview(control)
        content.addSubview(text)
        let w = window(content)
        w.makeFirstResponder(nil)
        #expect(!MainWindow.controlHasKeyboard(w), "nothing: the strip's keys")
        w.makeFirstResponder(content)
        #expect(!MainWindow.controlHasKeyboard(w), "the content as the window opens: the strip's keys")
        w.makeFirstResponder(text)
        #expect(!MainWindow.controlHasKeyboard(w), "a text is the typing's, judged apart")
        w.makeFirstResponder(control)
        #expect(MainWindow.controlHasKeyboard(w))
    }

    // ── the pasteboard ──

    private func pasteboard(_ fill: (NSPasteboard) -> Void) -> NSPasteboard {
        let p = NSPasteboard.withUniqueName()
        p.clearContents()
        fill(p)
        return p
    }

    @Test func imagesGoToTheLineAndTextStaysText() {
        let png = Data([0x89, 0x50, 0x4E, 0x47])
        let text = pasteboard { $0.setString("a fox", forType: .string) }
        let pixels = pasteboard { $0.setData(png, forType: .png) }
        let both = pasteboard { $0.setString("a fox", forType: .string); $0.setData(png, forType: .png) }
        let image = pasteboard { $0.writeObjects([URL(fileURLWithPath: "/tmp/a.png") as NSURL]) }
        let other = pasteboard { $0.writeObjects([URL(fileURLWithPath: "/tmp/a.txt") as NSURL]) }
        defer { for p in [text, pixels, both, image, other] { p.releaseGlobally() } }

        #expect([text, pixels, both, image, other].map(PromptTextView.pastesImage) == [false, true, false, true, false])
        #expect([text, pixels, both, image, other].map(PromptTextView.dropsOnLine) == [false, true, false, true, true])
        guard case .file(let url)? = PromptTextView.dropped(image).first else { Issue.record("a file is dropped as a file"); return }
        #expect(url.path == "/tmp/a.png")
        guard case .png(let data)? = PromptTextView.dropped(pixels).first else { Issue.record("pixels are dropped as a PNG"); return }
        #expect(data == png)
    }

    // ── the field ──

    private final class Box { var text: String; init(_ text: String) { self.text = text } }

    private func field(_ box: Box, _ subjects: SubjectLibrary, turn: Int = 0) -> PromptField {
        PromptField(text: Binding(get: { box.text }, set: { box.text = $0 }), subjects: subjects, focused: .constant(false), turn: turn)
    }

    private func subjects() -> SubjectLibrary {
        SubjectLibrary(library: Library(root: FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-typing-\(UUID())")))
    }

    @Test func thePromptIsLeftAsTyped() throws {
        let host = NSHostingView(rootView: field(Box("a fox"), subjects()))
        let w = window(host)
        host.layoutSubtreeIfNeeded()
        let view = try #require(PromptTextView.current)
        #expect(!view.isAutomaticQuoteSubstitutionEnabled && !view.isAutomaticDashSubstitutionEnabled)
        #expect(!view.isAutomaticSpellingCorrectionEnabled && !view.isAutomaticTextReplacementEnabled)
        withExtendedLifetime(w) {}
    }

    /// A dead key pressed, then another image opened: its prompt is shown, and the one before is not written over it. By a new
    /// recipe (`turn`) or by the prompt alone.
    @Test(arguments: [1, 0])
    func aCompositionDoesNotCarryThePromptToAnotherImage(_ turn: Int) throws {
        let box = Box("a fox"), subjects = subjects()
        let host = NSHostingView(rootView: field(box, subjects))
        let w = window(host)
        host.layoutSubtreeIfNeeded()
        let view = try #require(PromptTextView.current)
        let end = NSRange(location: NSNotFound, length: 0)
        view.setSelectedRange(NSRange(location: 5, length: 0))
        view.setMarkedText("^", selectedRange: NSRange(location: 1, length: 0), replacementRange: end)
        // Drawn again meanwhile, nothing changed outside: the composition goes on.
        host.rootView = field(box, subjects)
        host.layoutSubtreeIfNeeded()
        #expect(view.hasMarkedText())

        box.text = "a boat"
        host.rootView = field(box, subjects, turn: turn)
        host.layoutSubtreeIfNeeded()
        #expect(!view.hasMarkedText())
        #expect(view.string == "a boat" && box.text == "a boat")
        view.insertText("s", replacementRange: end)
        #expect(!box.text.contains("fox"))
        withExtendedLifetime(w) {}
    }
}
