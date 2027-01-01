// **A panel or an alert asked from a task of the main actor**: a sheet of the main window, awaited.
//
// `runModal` there stops the app: the task holds the main queue for as long as the panel is open, and everything that comes
// by it waits — the render that ends and the next one, the other Macs, `silicontrol`, a time limit. It is for a gesture's own
// event (a menu, a button), which leaves the main queue served.

import AppKit

extension MainWindow {
    /// The window a sheet goes on: the main one, shown first if it was closed — or the last sheet it already has, since a
    /// second one on the window itself would wait, unseen, for the first to close.
    func sheetHost() -> NSWindow {
        var host = show()
        while let sheet = host.attachedSheet { host = sheet }
        return host
    }
}

extension NSSavePanel {
    /// Shown, `true` once a place is chosen. One such panel at a time: a second is not shown.
    func asked() async -> Bool {
        let host = MainWindow.shared.sheetHost()
        guard !(host is NSSavePanel) else { return false }
        return await beginSheetModal(for: host) == .OK
    }
}

extension NSAlert {
    func asked() async -> NSApplication.ModalResponse { await beginSheetModal(for: MainWindow.shared.sheetHost()) }
}
