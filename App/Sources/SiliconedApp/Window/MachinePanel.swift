// **The « Machine » window**: a floating panel that says what the Mac does, in time — the Mac, what Core AI compiles, and the render's
// memory and compute on one time axis (`MachineInspector.swift`). The render's progress opens it, and Core AI's light in the line.
//
// A panel and not a pane of the window: a pane would cover the image or resize it at each opening. It keeps nothing — neither position
// nor restored state (incognito) — and follows the switch to another Mac's mirror by itself. Closed, its view goes, with its clocks; the
// panel stays, for its place.
//
// **What one render did** is no window: it is over its image (`Information.swift`).

import AppKit
import SiliconedKit
import SwiftUI

@MainActor
final class MachinePanel: NSObject, NSWindowDelegate {
    private let carrier: Carrier
    private let local: AppState
    private var panel: NSPanel?
    private let host: NSHostingController<MachineRoot>

    init(carrier: Carrier, local: AppState) {
        (self.carrier, self.local) = (carrier, local)
        host = NSHostingController(rootView: MachineRoot(carrier: carrier, local: local, open: false))
        super.init()
    }

    func hide() { panel?.close() }
    /// By its button, ⌘W or `hide`.
    func windowWillClose(_ notification: Notification) { fill(false) }
    private func fill(_ open: Bool) { host.rootView = MachineRoot(carrier: carrier, local: local, open: open) }

    func toggle(beside window: NSWindow?) {
        if panel?.isVisible == true { hide() } else { show(beside: window) }
    }

    func show(beside window: NSWindow?) {
        let p = panel ?? make(beside: window)
        panel = p
        fill(true)
        p.orderFront(nil)
    }

    private func make(beside window: NSWindow?) -> NSPanel {
        let size = NSSize(width: 460, height: 680)
        let p = NSPanel(contentRect: NSRect(origin: .zero, size: size),
                        styleMask: [.titled, .closable, .resizable, .fullSizeContentView, .utilityWindow, .nonactivatingPanel],
                        backing: .buffered, defer: false)
        // The Mac's name is the title one reads; the window's own stays for VoiceOver, Window and `snapshot --window`.
        p.title = String(localized: "Machine")
        p.titleVisibility = .hidden
        p.titlebarAppearsTransparent = true
        p.backgroundColor = Palette.columnInk
        // A floating panel goes neither to the Dock nor full screen: greyed, the two buttons said nothing.
        p.standardWindowButton(.miniaturizeButton)?.isHidden = true
        p.standardWindowButton(.zoomButton)?.isHidden = true
        p.isFloatingPanel = true
        p.hidesOnDeactivate = false
        p.isRestorable = false
        p.isReleasedWhenClosed = false
        p.delegate = self
        // The panel's own size kept: the content does not size it.
        host.sizingOptions = []
        p.contentViewController = host
        p.setContentSize(size)
        if let f = window?.frame {
            p.setFrameTopLeftPoint(NSPoint(x: f.maxX - size.width - 20, y: f.maxY - 60))
        } else {
            p.center()
        }
        return p
    }
}

/// The state the window shows now, this Mac's or a mirror's.
private struct MachineRoot: View {
    let carrier: Carrier
    let local: AppState
    let open: Bool

    var body: some View {
        if open {
            let app = carrier.mirror ?? local
            MachineInspector(app: app).id(ObjectIdentifier(app))
        }
    }
}
