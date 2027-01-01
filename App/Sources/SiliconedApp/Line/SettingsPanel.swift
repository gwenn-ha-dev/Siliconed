// **Every setting of the next image, in a panel beside the image** (« All Settings », ⌥⌘R): the rows of the line's words
// (`SettingRows`), all at once, off the image they are meant to correct; the presets at their head (`PresetBlock`).
//
// - **Only the settings**: the prompt, the price and « Generate » stay in the line, which comes back as soon as a setting changes.
// - **Beside the window** where the screen has the room, against the screen's edge otherwise; moved by hand, it opens again where it
//   was left, on another screen too. As tall as its rows, scrolled when the screen is shorter.
// - **It never takes the keyboard from the prompt**, except for a field typed in; Esc gives it back.
// - **Above Siliconed's windows, never above another app's.** It leaves with the main window, and while the components are aside.

import AppKit
import SiliconedKit
import SwiftUI

@MainActor
final class SettingsPanel: NSObject, NSWindowDelegate {
    private let carrier: Carrier
    private let local: AppState
    private(set) var panel: NSPanel?
    /// Dragged by hand, now or in an earlier session: it stays where it was put.
    private var moved = false
    /// The rows' height, as they were last laid out.
    private var content: CGFloat = 480

    private static let width: CGFloat = 384
    private static let gap: CGFloat = 12
    private static let frameName = "NextImageSettings"

    init(carrier: Carrier, local: AppState) {
        (self.carrier, self.local) = (carrier, local)
        super.init()
        for (name, level) in [(NSApplication.didBecomeActiveNotification, NSWindow.Level.floating), (NSApplication.didResignActiveNotification, .normal)] {
            NotificationCenter.default.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.panel?.level = level }
            }
        }
    }

    func show(beside window: NSWindow?) {
        let p = panel ?? make()
        panel = p
        if !p.isVisible { fit(p, top: moved && isOnScreen(p) ? nil : place(beside: window)) }
        p.level = NSApp.isActive ? .floating : .normal
        p.orderFront(nil)
    }

    func hide() { panel?.orderOut(nil) }

    private func make() -> NSPanel {
        let p = KeyboardLender(contentRect: NSRect(x: 0, y: 0, width: Self.width, height: content),
                               styleMask: [.titled, .closable, .utilityWindow, .nonactivatingPanel], backing: .buffered, defer: false)
        p.title = String(localized: "All Settings")
        p.becomesKeyOnlyIfNeeded = true
        p.hidesOnDeactivate = false
        p.isRestorable = false
        p.isReleasedWhenClosed = false
        // Over the main window in full screen too.
        p.collectionBehavior = [.fullScreenAuxiliary]
        let host = NSHostingController(rootView: SettingsRoot(carrier: carrier, local: local) { [weak self] in self?.grew(to: $0) })
        host.sizingOptions = []
        p.contentViewController = host
        moved = p.setFrameUsingName(Self.frameName)
        p.delegate = self
        return p
    }

    private func isOnScreen(_ p: NSPanel) -> Bool {
        NSScreen.screens.contains { $0.visibleFrame.insetBy(dx: 40, dy: 40).intersects(p.frame) }
    }

    /// Its top left corner, beside `window`.
    private func place(beside window: NSWindow?) -> NSPoint? {
        guard let window, let screen = window.screen?.visibleFrame else { return nil }
        return Self.place(width: Self.width, beside: window.frame, in: screen)
    }

    /// At the right of the window, else at its left; without the room, against the screen's edge, under the band — the right
    /// one while it leaves the line whole, else the left one: « Generate » is at the line's right.
    static func place(width: CGFloat, beside f: NSRect, in screen: NSRect) -> NSPoint {
        let top = min(f.maxY, screen.maxY)
        if f.maxX + gap + width <= screen.maxX { return NSPoint(x: f.maxX + gap, y: top) }
        if f.minX - gap - width >= screen.minX { return NSPoint(x: f.minX - gap - width, y: top) }
        let line = f.midX + min(LineView.width, f.width) / 2
        let right = screen.maxX - width - 8 >= line
        return NSPoint(x: right ? screen.maxX - width - 8 : screen.minX + 8, y: top - 60)
    }

    private func grew(to height: CGFloat) {
        guard height > 0, abs(height - content) > 0.5 else { return }
        content = height
        if let panel { fit(panel, top: nil) }
    }

    /// As tall as the rows, its top left corner still (or put at `top`), down to the screen's foot at most.
    private func fit(_ p: NSPanel, top: NSPoint?) {
        let at = top ?? NSPoint(x: p.frame.minX, y: p.frame.maxY)
        let screen = NSScreen.screens.first { $0.frame.contains(NSPoint(x: at.x + Self.width / 2, y: at.y - 1)) } ?? p.screen
        let whole = p.frameRect(forContentRect: NSRect(x: 0, y: 0, width: Self.width, height: content)).height
        let height = min(whole, max(200, at.y - (screen?.visibleFrame.minY ?? 0) - 8))
        p.setFrame(NSRect(x: at.x, y: at.y - height, width: Self.width, height: height), display: true)
    }

    // The hand's move alone is kept: `fit` moves nothing, `show` places it only while the hand has not.
    func windowDidMove(_ notification: Notification) {
        guard let panel, panel.isVisible, NSEvent.pressedMouseButtons & 1 == 1 else { return }
        moved = true
        panel.saveFrame(usingName: Self.frameName)
    }

    /// A figure typed here counts as soon as the hand goes back to the main window, « Generate » included.
    func windowDidResignKey(_ notification: Notification) { panel?.makeFirstResponder(nil) }

    func windowWillClose(_ notification: Notification) { LineModel.shared.detached = false }
}

/// The panel gives the keyboard back to the main window on Esc, and stays.
private final class KeyboardLender: NSPanel {
    override func cancelOperation(_ sender: Any?) {
        makeFirstResponder(nil)
        MainWindow.shared.window?.makeKey()
    }
}

private struct SettingsRoot: View {
    let carrier: Carrier
    let local: AppState
    let grew: (CGFloat) -> Void

    var body: some View {
        let app = carrier.mirror ?? local
        AllSettings(app: app, line: LineModel.shared, grew: grew).id(ObjectIdentifier(app))
    }
}

/// **Every setting, a card per word of the line**; the word clicked in the line lights its card.
private struct AllSettings: View {
    let app: AppState
    let line: LineModel
    let grew: (CGFloat) -> Void

    private static let card = RoundedRectangle(cornerRadius: Corner.card, style: .continuous)

    var body: some View {
        ScrollViewReader { scroll in
            ScrollView(.vertical) {
                VStack(spacing: 8) {
                    // Which Mac these settings are for: the panel stands apart from the line that says it.
                    ComputeOnMenu(app: app).frame(maxWidth: .infinity, alignment: .leading)
                    carded(PresetBlock(app: app), wash: Palette.control.opacity(0.24))
                        .overlay(Self.card.strokeBorder(Palette.control.opacity(0.6)))
                    ForEach(LineWord.allCases, id: \.self) { word in
                        carded(SettingRows(app: app, word: word))
                            .overlay(Self.card.strokeBorder(Palette.control, lineWidth: 2).opacity(line.pointed == word ? 1 : 0))
                            .id(word)
                    }
                }
                .padding(12)
                .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { grew($0) }
            }
            .scrollBounceBehavior(.basedOnSize)
            .task(id: line.pointed) {
                guard let word = line.pointed else { return }
                withAnimation(MainView.away) { scroll.scrollTo(word) }
                try? await Task.sleep(for: .seconds(1.2))
                if !Task.isCancelled { withAnimation(Motion.pick(.easeOut(duration: 0.4))) { line.pointed = nil } }
            }
        }
    }

    private func carded(_ rows: some View, wash: Color = .clear) -> some View {
        rows.padding(11)
            .frame(maxWidth: .infinity, alignment: .topLeading)
            .background(Self.card.fill(wash))
            .background(Self.card.fill(Color(nsColor: .controlBackgroundColor).opacity(0.8)))
            .overlay(Self.card.strokeBorder(Palette.hairline))
    }
}
