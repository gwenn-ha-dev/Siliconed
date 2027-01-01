import AppKit
import SwiftUI
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// **The top band as AppKit holds it**: a window of the app's view, never put on screen, with images made here.
@MainActor struct BandTests {
    @MainActor final class Shown {
        let w = LineRecipeTests.Window()
        let window: NSWindow
        var app: AppState { w.app }

        init() {
            let host = NSHostingController(rootView: MainView(app: w.app))
            host.sizingOptions = []
            host.sceneBridgingOptions = [.toolbars]
            window = NSWindow(contentViewController: host)
            window.isReleasedWhenClosed = false
            window.styleMask = [.titled, .resizable, .fullSizeContentView]
            window.setContentSize(NSSize(width: 960, height: 640))
        }

        /// The buttons, the spaces left out.
        var buttons: [NSToolbarItem] { (window.toolbar?.items ?? []).filter { $0.toolTip != nil } }
        /// A button drawn in words (the way back, « Stop ») gives the toolbar no label: its help begins with its name.
        var names: [String] { buttons.map { $0.label.isEmpty ? String($0.toolTip!.prefix { $0.isLetter }) : $0.label } }

        /// SwiftUI hands its toolbar to the window a turn or more later.
        func settles(_ names: [String]) async -> Bool {
            for _ in 0..<100 {
                window.layoutIfNeeded()
                if self.names == names { return true }
                try? await Task.sleep(for: .milliseconds(50))
            }
            return false
        }
    }

    static let ofAnImage = ["Gallery", "Information", "Image Alone", "Star", "Retouch", "Export", "Remove from Gallery"]
    /// The app's two windows, whatever is on screen.
    static let ofTheApp = ["Models", "Machine"]

    @Test func anEmptyWindowHasTheAppsTwoWindows() async {
        let s = Shown()
        #expect(await s.settles(Self.ofTheApp), "\(s.names)")
        for (item, key) in zip(s.buttons, ["⇧⌘M", "⌥⌘U"]) { #expect(item.toolTip?.contains(key) == true) }
    }

    @Test func anImageHasTheWayBackAndSixIcons() async throws {
        let s = Shown(), app = s.app
        let a = try s.w.image(1, "a quay"), b = try s.w.image(2, "a dune")
        app.show(a.id)
        #expect(await s.settles(Self.ofAnImage + Self.ofTheApp), "\(s.names)")
        // Each says its name and its key.
        for (item, key) in zip(s.buttons, ["Esc", "⌘I", "Space", "( . )", "(the C key)", "⌘S", "⌫", "⇧⌘M", "⌥⌘U"]) {
            #expect(item.toolTip?.contains(key) == true, "\(item.label): \(item.toolTip ?? "")")
            #expect(item.toolTip?.lowercased().hasPrefix(item.label.lowercased()) == true)
        }
        // Another image chosen: the same items, not new ones (AppKit lays them out again, dearer each time).
        let before = s.buttons.map(ObjectIdentifier.init)
        app.show(b.id)
        try await Task.sleep(for: .milliseconds(300))
        #expect(s.buttons.map(ObjectIdentifier.init) == before)
        // Starred, the star is the same item, which says how to take it off.
        app.toggleStar(app.targets)
        var starred = Self.ofAnImage
        starred[3] = "Remove Star"
        #expect(await s.settles(starred + Self.ofTheApp), "\(s.names)")
        #expect(s.buttons.map(ObjectIdentifier.init) == before)
        #expect(s.buttons[3].toolTip?.hasPrefix("Remove Star") == true)
        app.toggleStar(app.targets)
        #expect(await s.settles(Self.ofAnImage + Self.ofTheApp), "\(s.names)")
        // Over the gallery and back, the same ones still, greyed there where they do nothing.
        app.galleryOpen = true
        try await Task.sleep(for: .milliseconds(300))
        #expect(s.buttons.map(ObjectIdentifier.init) == before)
        app.galleryOpen = false
        try await Task.sleep(for: .milliseconds(300))
        #expect(s.buttons.map(ObjectIdentifier.init) == before)
        // The image alone: the same ones, in a view AppKit can hide.
        app.componentsAway = true
        try await Task.sleep(for: .milliseconds(300))
        #expect(s.buttons.map(ObjectIdentifier.init) == before)
        #expect(s.window.toolbarView != nil)
    }

    /// The bubble a click closed as it went down is not opened again as it goes up.
    @Test func aSecondClickClosesTheBubble() {
        BubbleClick.dismissed("steps", at: 10.01)
        #expect(BubbleClick.closed("steps", pressed: 10))
        // Said once.
        #expect(!BubbleClick.closed("steps", pressed: 10))
        // Closed by a click elsewhere, by another word's, or by Esc: this click opens.
        BubbleClick.dismissed("steps", at: 10.01)
        #expect(!BubbleClick.closed("steps", pressed: 12))
        BubbleClick.dismissed("size", at: 10.01)
        #expect(!BubbleClick.closed("steps", pressed: 10))
        BubbleClick.dismissed("steps", at: 10.01)
        #expect(!BubbleClick.closed("steps", pressed: nil))
    }

    /// The image's buttons stay beside it, the same ones in the gallery: made again there, they were half of its opening beside a render.
    @Test func aRenderLookedAtHasStopInWords() async throws {
        let s = Shown(), app = s.app
        let a = try s.w.image(1, "a quay")
        app.currentJob = LineRecipeTests.job(5, "a dune")
        app.followsRender = true
        #expect(await s.settles(Self.ofAnImage + ["Stop"] + Self.ofTheApp), "\(s.names)")
        #expect(app.seenTargets.isEmpty)
        let before = s.buttons.map(ObjectIdentifier.init)
        app.galleryOpen = true
        try await Task.sleep(for: .milliseconds(300))
        #expect(s.buttons.map(ObjectIdentifier.init) == before)
        app.galleryOpen = false
        try await Task.sleep(for: .milliseconds(300))
        #expect(s.buttons.map(ObjectIdentifier.init) == before)
        // An image looked at meanwhile has its icons; the way back carries the render.
        app.show(a.id)
        #expect(await s.settles(Self.ofAnImage + Self.ofTheApp), "\(s.names)")
        app.currentJob = nil
    }

    /// « Start From This Image » is greyed with its reason where the model of the line starts from none.
    @Test func startingFromAnImageSaysWhyNot() throws {
        let w = LineRecipeTests.Window()
        let a = try w.image(1, "a quay")
        #expect(w.app.startRefusal != nil)
        w.app.startFrom(a)
        #expect(w.app.inputs.isEmpty && w.app.lineState.untouched)
    }
}
