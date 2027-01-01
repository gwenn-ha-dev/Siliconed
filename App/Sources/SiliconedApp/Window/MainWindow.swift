// The main window: the state it shows (`Carrier`), its creation, its inspectors, quitting, its minimum size.

import AppKit
import SiliconedKit
import SilicontrolHelp
import SwiftUI

/// Which state the window shows: observed, so that the menus follow the switch.
@MainActor @Observable
final class Carrier {
    var mirror: AppState?
    /// The other Mac's `id` while its mirror is shown.
    var showing: String?
    /// The main window (or a sheet of it) is the key window: « Generate » of the Render menu answers ⌘↩ then,
    /// and only then (`MainWindow.watchKeyWindow`).
    var mainIsKey = true
}

/// The window's content: the state the carrier shows, rebuilt from scratch at each switch (`id`), so
/// that nothing of one state's views — a field being typed, a popover — passes to the other.
struct Shown: View {
    let carrier: Carrier
    let local: AppState

    var body: some View {
        let app = carrier.mirror ?? local
        MainView(app: app)
            .id(ObjectIdentifier(app))
    }
}

/// The window, created on demand and kept as long as it is open. The state (`AppState`) lives
/// as long as the process: closing then reopening the window finds the history again.
@MainActor
final class MainWindow: NSObject, NSWindowDelegate {
    static let shared = MainWindow()

    private(set) var window: NSWindow?
    /// **The state shown**: this Mac's, or another Mac's mirror (`compute(on:)`) — every window and
    /// menu reads it here, so that the switch moves them all.
    var app: AppState { carrier.mirror ?? local }
    let carrier = Carrier()
    /// This Mac's own state: the queue, the history and the library; untouched while a mirror is shown.
    private(set) lazy var local = AppState(library: {
        // What earlier versions kept and this one no longer reads, deleted before the state reads the preferences.
        RetiredPreferences.migrate(.standard)
        // The user's B, before the state reads it (`AppState.memoryCeiling`) and the engine's process is launched.
        AppState.restoreMemoryBudget()
        // `SILICONED_ROOT` names the app's space, as `Library.standard` does: a library moved
        // elsewhere is followed (`Library.placed`), and never made where its disk is absent.
        let space = ProcessInfo.processInfo.environment["SILICONED_ROOT"].flatMap { $0.isEmpty ? nil : $0 }
            .map { URL(fileURLWithPath: $0) } ?? Library.standard.root
        let b = Library.placed(in: space)
        b.recallStrayed()
        try? FileManager.default.createDirectory(atPath: Library(root: space).map(""), withIntermediateDirectories: true)
        return b
    }())
    private(set) lazy var remote = RemoteControl(app: local)
    /// The other Macs of the network (`OtherMacs.swift`).
    private(set) lazy var otherMacs: OtherMacs = {
        let o = OtherMacs(local: local)
        o.leaveShown = { [weak self] name in self?.left(name) }
        return o
    }()

    @discardableResult
    func show() -> NSWindow {
        if let window {
            NSApp.activate()
            window.makeKeyAndOrderFront(nil)
            return window
        }
        let f = NSWindow(contentViewController: makeRoot())
        // The title is hidden but kept: the Window menu, Mission Control and `silicontrol snapshot --window` read it.
        f.title = [String(localized: "Siliconed"), Self.instanceName].filter { !$0.isEmpty }.joined(separator: " — ")
        // **No bar**: the content runs under the toolbar to the window's top edge. The system's toolbar stays,
        // transparent — it is the zone that moves the window, and the rack's header lives in it (`MainView`).
        f.styleMask = [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView]
        f.titleVisibility = .hidden
        f.titlebarAppearsTransparent = true
        f.toolbarStyle = .unified
        f.titlebarSeparatorStyle = .none
        f.setContentSize(NSSize(width: 1480, height: 940))
        f.isReleasedWhenClosed = false
        f.delegate = self
        // Incognito: no state restored at the next launch. The window's frame is kept: it says nothing of what was made.
        f.isRestorable = false
        f.center()
        f.setFrameAutosaveName("Main")
        window = f
        app.undoManager = f.undoManager
        watchKeys()
        BubbleClick.watch()
        watchKeyWindow()
        NSApp.activate()
        f.makeKeyAndOrderFront(nil)
        // First launch (nothing comes preinstalled): the canvas welcomes and offers the models
        // (`Welcome`, MainView.swift) — no sheet thrown at the user before they have seen the window.
        return f
    }

    /// Two instances on one Mac (`SILICONED_ROOT`, the remote Mac's test): each window's title says which it is.
    private static var instanceName: String {
        ProcessInfo.processInfo.environment["SILICONED_ROOT"].map { _ in shared.otherMacs.shownName } ?? ""
    }

    /// One host for the window's life: the switch changes the state it shows (`Shown`), never the
    /// host — a new `contentViewController` rebuilt SwiftUI's toolbar half-bridged (short, its items
    /// on the left, seen on macOS 27).
    private func makeRoot() -> NSHostingController<Shown> {
        let host = NSHostingController(rootView: Shown(carrier: carrier, local: local))
        host.sizingOptions = []
        // SwiftUI's toolbar (`.toolbar`) becomes the window's.
        host.sceneBridgingOptions = [.toolbars]
        return host
    }

    /// **The switch**: the window, its inspectors and the menus show `mac`'s state, or this Mac's (`nil`).
    /// The form follows, filtered by the other
    /// Mac's catalog when it arrives (`AppState.receive`). A queue running here goes on.
    func compute(on mac: Pairings.Borrowed?) {
        guard mac?.id != carrier.showing else { return }
        let from = app
        from.leaveMirror()
        // Its Mac no longer has them: this one's history takes them in, before the state that holds them goes.
        if from.mirror != nil { local.adopt(from.history.filter(\.isHereAlone), saved: from.saved) }
        otherMacs.show(nil, in: nil)
        if let mac {
            let link = MirrorLink(macName: mac.name, send: { [weak self] m in self?.otherMacs.send(m, to: mac.id) },
                                  sendBlob: { [weak self] d, id in self?.otherMacs.send(blob: d, id: id, to: mac.id) },
                                  uploadPort: UploadPort(
                                    linked: { [weak self] in self?.otherMacs.isJoined(mac.id) ?? false },
                                    send: { [weak self] id, source in self?.otherMacs.send(stream: source, id: id, to: mac.id) },
                                    cancel: { [weak self] id in self?.otherMacs.cancel(stream: id, to: mac.id) }))
            let m = AppState(mirroring: link, library: local.library, subjects: local.subjects)
            m.copyForm(from: from)
            m.takePresets(of: from)
            carrier.mirror = m
            carrier.showing = mac.id
            otherMacs.show(mac, in: m)
        } else {
            carrier.mirror = nil
            carrier.showing = nil
            local.takePresets(of: from)
        }
        guard let window else { return }
        app.undoManager = window.undoManager
    }

    /// The Mac the window showed was disconnected or forgotten in Settings: the window shows this Mac again, and says why.
    private func left(_ name: String) {
        compute(on: nil)
        local.problem = Problem(String(localized: "Disconnected from “\(name)”: the window shows this Mac again."))
    }

    /// The project's page: each new version and its notes. The app does not update itself: `Updates` only says
    /// whether a newer version is published, and where to get it.
    static let website = URL(string: "https://gwenn-ha-dev.github.io/Siliconed/")!

    /// **The edition**: each version is named after a beach or a coast of the Celtic Atlantic — Ireland, Wales,
    /// Cornwall, Brittany, Galicia. A place name, the same in every language; the pages and the pictures of a
    /// version are that place's. Shown at the right of the window's top band and in "About", nowhere else.
    static let edition = "Dossen"
    /// As it is shown: the place, then the word — a proper name, the same in every language.
    static let editionLine = edition + " edition"

    /// "About": what the app is, its edition, the library it reads, and where a new version is found.
    func about() {
        let style: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: NSFont.smallSystemFontSize),
                                                    .foregroundColor: Palette.secondaryInk]
        let credits = NSMutableAttributedString(
            string: String(localized: "An image engine for Apple silicon, in Swift on Core AI, verified stage by stage against the reference.\n\nLibrary: \(app.library.shownPath)")
                + "\n\n" + String(localized: "New versions:") + " ",
            attributes: style)
        var link = style
        link[.link] = Self.website
        credits.append(NSAttributedString(string: "gwenn-ha-dev.github.io/Siliconed", attributes: link))
        NSApp.orderFrontStandardAboutPanel(options: [
            .applicationName: String(localized: "Siliconed"),
            .applicationVersion: [Infotext.appVersion, Self.editionLine].compactMap { $0 }.joined(separator: " · "),
            .credits: credits,
        ])
        NSApp.activate()
    }

    /// **The « Machine » window** (`MachinePanel.swift`).
    private(set) lazy var machinePanel = MachinePanel(carrier: carrier, local: local)

    func toggleMachine() { machinePanel.toggle(beside: window) }
    /// The Machine window shown (`CoreAIMark`).
    func showMachine() { machinePanel.show(beside: window) }

    /// **Every setting of the next image** (`SettingsPanel.swift`): shown and hidden by `LineModel.detached`.
    private lazy var settings = SettingsPanel(carrier: carrier, local: local)
    func settingsPanel(_ shown: Bool) { if shown { settings.show(beside: window) } else { settings.hide() } }

    /// **The top band out of sight, its buttons kept** (the image alone): taken out and made again, AppKit laid the band out for 130 to
    /// 150 ms of the main thread at each return (M1 Pro). The band alone: the toolbar hidden brings the window's title back.
    func band(hidden: Bool) {
        guard let bar = window?.toolbarView, bar.isHidden != hidden || bar.alphaValue < 1 else { return }
        bar.isHidden = false
        guard Motion.pick(.default) != nil else { bar.alphaValue = hidden ? 0 : 1; bar.isHidden = hidden; return }
        NSAnimationContext.runAnimationGroup { context in
            context.duration = 0.2
            bar.animator().alphaValue = hidden ? 0 : 1
        } completionHandler: { [weak self] in
            // Asked back meanwhile, it stays.
            MainActor.assumeIsolated { bar.isHidden = self?.app.componentsAway == true }
        }
    }

    @ObservationIgnored private var keyWindowObservers: [NSObjectProtocol] = []

    /// Which window is key, for the menus: the Render menu's ⌘↩ belongs to the main window only.
    private func watchKeyWindow() {
        guard keyWindowObservers.isEmpty else { return }
        let center = NotificationCenter.default
        for name in [NSWindow.didBecomeKeyNotification, NSWindow.didResignKeyNotification] {
            keyWindowObservers.append(center.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.refreshKeyWindow() }
            })
        }
    }

    private func refreshKeyWindow() {
        guard window != nil else { return }
        // No key window (the app is in the background): the menu is not reachable anyway.
        carrier.mainIsKey = NSApp.keyWindow.map(isMain) ?? true
    }

    /// The main window, a sheet of it, the settings' panel, or a bubble over one of them — a bubble opened from a bubble too.
    func isMain(_ key: NSWindow) -> Bool {
        if key.sheetParent != nil { return key.sheetParent === window }
        return sequence(first: key, next: { $0.parent }).contains { $0 === window || $0 === settings.panel }
    }

    /// The pages Help opens: the docs on GitHub, in French when the app speaks it.
    enum Page { case help, remoteControl, problem }

    func open(_ page: Page) {
        let french = Bundle.main.preferredLocalizations.first?.hasPrefix("fr") ?? false
        let base = "https://github.com/gwenn-ha-dev/Siliconed/"
        let url: String = switch page {
        case .help: base + "blob/main/docs/" + (french ? "APP.fr.md" : "APP.md")
        case .remoteControl: base + "blob/main/docs/" + (french ? "REMOTE-CONTROL.fr.md" : "REMOTE-CONTROL.md")
        // GitHub's chooser of issue templates; nothing is attached.
        case .problem: base + "issues/new/choose"
        }
        if let url = URL(string: url) { NSWorkspace.shared.open(url) }
    }

    /// Takes the keyboard from the prompt, or from a control reached by Tab (a click on an image): the arrows then walk the strip.
    func releaseTextFocus() {
        guard let w = window, w.firstResponder is NSText || Self.controlHasKeyboard(w) else { return }
        w.makeFirstResponder(nil)
    }

    /// **The keys of the strip**, as in Photos and the Finder — only when nothing is being typed (the
    /// prompt, a seed, a size; Esc leaves the field), no control has the keyboard and no sheet is open: ← → walk along it (⇧ marks the run), Home and
    /// End go to its ends, Space moves the components aside, ⌫ removes from the history (⌘Z
    /// undoes), ⌘A marks every image, Esc closes the history's grid, brings the components back, leaves the curtain or leaves only the one
    /// image shown.
    var keyMonitor: Any?


    /// What quitting decides: now, not at all, or once what was never saved is exported.
    enum QuitDecision { case now, cancel, afterExport([Entry]) }

    /// **Quit, from the menu, ⌘Q or an Apple event** (`Delegate.quitEvent`): decided here, before AppKit's `terminate`, which
    /// refuses silently while a sheet is open — the Models sheet made ⌘Q do nothing and an AppleScript `quit` answer « user
    /// canceled ». Decided, it quits without asking again (`quitDecided`). `false` when the alert's Cancel kept it open.
    @discardableResult
    func quit() -> Bool {
        switch decideQuit() {
        case .now: quitDecided(); return true
        case .cancel: return false
        case .afterExport(let lost): Task { if await exportsAll(lost) { quitDecided() } }; return true
        }
    }

    /// An export is under way before quitting: ⌘Q again asks nothing more, its panel is on the window.
    private var exporting = false

    /// `lost` exported, and what a render finished meanwhile: `true` once nothing is lost that the user did not choose to lose.
    private func exportsAll(_ lost: [Entry]) async -> Bool {
        exporting = true
        defer { exporting = false }
        return await Self.leaves(lost, export: { [local, carrier] entries in
            let written = await local.export(entries)
            // Exported by this Mac's state, another Mac's image shown here is saved there too: it would be asked for without end.
            carrier.mirror?.saved.formUnion(local.saved.intersection(entries.map(\.id)))
            return written
        }, unsaved: { [self] in unsaved }, decide: { [self] in
            guard let (alert, lost) = quitQuestion() else { return .now }
            return Self.decision(await alert.asked(), lost)
        })
    }

    /// **After its export, quitting is decided again**: the queue went on meanwhile, and an image finished since is on no disk.
    /// Nothing unsaved left, it quits without asking: what else quitting ends was said by the first question.
    static func leaves(_ lost: [Entry], export: ([Entry]) async -> Bool, unsaved: () -> [Entry],
                       decide: () async -> QuitDecision) async -> Bool {
        var lost = lost
        while true {
            guard await export(lost) else { return false }
            if unsaved().isEmpty { return true }
            switch await decide() {
            case .now: return true
            case .cancel: return false
            case .afterExport(let more): lost = more
            }
        }
    }

    /// The images on no disk: this Mac's, and those of the other Mac shown.
    private var unsaved: [Entry] { Self.unsaved(shown: carrier.mirror?.unsaved, here: local.unsaved) }

    /// `shown` is `nil` when this Mac's own state is shown: its images are not counted twice.
    static func unsaved(shown: [Entry]?, here: [Entry]) -> [Entry] { (shown ?? []) + here }

    /// **Decided, the app ends as `terminate` ends it** — the end announced (`willTerminateNotification`: the delegate stops
    /// the worker, the socket, the other Macs), then the process exits — without `terminate` itself: it refuses silently while a
    /// sheet is open, and a SwiftUI sheet is held by SwiftUI's state, which `endSheet` does not end (the Models sheet stayed).
    private func quitDecided() {
        NotificationCenter.default.post(name: NSApplication.willTerminateNotification, object: NSApp)
        exit(0)
    }

    /// **AppKit's own way to quit** (`applicationShouldTerminate`), for whatever calls `terminate` itself: the same decision.
    func mayQuit() -> NSApplication.TerminateReply {
        switch decideQuit() {
        case .now: return .terminateNow
        case .cancel: return .terminateCancel
        case .afterExport(let lost):
            Task { NSApp.reply(toApplicationShouldTerminate: await exportsAll(lost)) }
            return .terminateLater
        }
    }

    private func decideQuit() -> QuitDecision {
        guard !exporting else { return .cancel }
        guard let (alert, lost) = quitQuestion() else { return .now }
        return Self.decision(alert.runModal(), lost)
    }

    private static func decision(_ answer: NSApplication.ModalResponse, _ lost: [Entry]) -> QuitDecision {
        switch answer {
        case .alertFirstButtonReturn: lost.isEmpty ? .now : .afterExport(lost)
        case .alertThirdButtonReturn: .now
        default: .cancel
        }
    }

    /// Nothing to lose, it quits (`nil`). Otherwise the alert says what would be lost — a render or an installation under way, the named subjects
    /// (the Prompt Lab's, in memory only), images never saved, another Mac's shown here included: they are in this window only — and offers to export what was never saved first.
    private func quitQuestion() -> (alert: NSAlert, lost: [Entry])? {
        let lost = unsaved, subjects = local.subjects.all.count, installs = local.installationRuns
        guard !lost.isEmpty || local.busy || installs || subjects > 0 else { return nil }
        let alert = NSAlert()
        let named = subjects == 1 ? String(localized: "The named subject disappears when the app quits.")
                                  : String(localized: "\(subjects) named subjects disappear when the app quits.")
        if lost.isEmpty {
            alert.messageText = local.busy ? String(localized: "A render is in progress.")
                : installs ? String(localized: "An installation is in progress.")
                           : String(localized: "Siliconed keeps nothing on disk.")
            alert.informativeText = [local.busy ? String(localized: "Quitting stops it, and empties the queue.") : nil,
                                     installs ? Self.installationStops(also: local.busy) : nil,
                                     subjects > 0 ? named : nil].compactMap { $0 }.joined(separator: "\n\n")
            alert.addButton(withTitle: String(localized: "Quit"))
            alert.addButton(withTitle: String(localized: "Cancel"))
            return (alert, lost)
        }
        alert.messageText = lost.count == 1 ? String(localized: "One image was never saved.")
                                            : String(localized: "\(lost.count) images were never saved.")
        alert.informativeText = String(localized: "Siliconed keeps nothing on disk: what is not saved disappears when the app quits.")
            + (local.busy ? "\n\n" + String(localized: "Quitting also stops the render in progress.") : "")
            + (installs ? "\n\n" + Self.installationStops(also: true) : "")
            + (subjects > 0 ? "\n\n" + named : "")
        alert.addButton(withTitle: String(localized: "Export…"))
        alert.addButton(withTitle: String(localized: "Cancel"))
        alert.addButton(withTitle: String(localized: "Quit Without Saving"))
        alert.buttons[2].hasDestructiveAction = true
        return (alert, lost)
    }

    private static func installationStops(also: Bool) -> String {
        also ? String(localized: "Quitting also stops the installation in progress. What was downloaded is kept: install again to resume.")
             : String(localized: "Quitting stops it. What was downloaded is kept: install again to resume.")
    }

    /// **The smallest the window gets** (`MinimumContent`): a 13-inch screen's half and a little more. The history at its
    /// usual thumbnails (124 pt) leaves the line 800, where its words and its button hold on one line or two.
    static let minimumContent = NSSize(width: 960, height: 640)

    func windowWillResize(_ sender: NSWindow, to frameSize: NSSize) -> NSSize {
        sender === window ? MinimumContent.clamp(frameSize, of: sender, to: Self.minimumContent) : frameSize
    }

    /// **⌘W with a render under way or waiting asks**, as ⌘Q does: closing stops them (`windowWillClose`).
    func windowShouldClose(_ sender: NSWindow) -> Bool {
        guard sender === window, local.busy else { return true }
        let alert = NSAlert()
        alert.messageText = String(localized: "A render is in progress.")
        alert.informativeText = String(localized: "Closing the window stops it, and empties the queue. The images stay in the gallery until the app quits.")
        alert.addButton(withTitle: String(localized: "Close"))
        alert.addButton(withTitle: String(localized: "Cancel"))
        return alert.runModal() == .alertFirstButtonReturn
    }

    // In the Dock, the window takes its settings with it.
    func windowDidMiniaturize(_ notification: Notification) { settings.hide() }
    func windowDidDeminiaturize(_ notification: Notification) { settingsPanel(LineModel.shared.showsPanel(app)) }

    func windowWillClose(_ notification: Notification) {
        // The inspector closes by itself; only the main window tears down, and takes it with it.
        guard (notification.object as? NSWindow) === window else { return }
        machinePanel.hide()
        LineModel.shared.detached = false
        settings.hide()
        // Nothing must keep occupying this Mac's GPU with no view to show the result. Only this Mac's queue: a mirror shown
        // leaves the other Mac's queue to it (its own window, and the other clients, still follow it).
        local.unmount()
        window = nil
    }
}

/// **A window's minimum, held by its delegate.** `contentMinSize` does not hold under SwiftUI: the hosting controller sets it
/// back to zero once it lays the window out (read on macOS 27: 0 × 0 on the main window and the Prompt Lab's,
/// both set to more before), and a window could then be dragged down to its title bar (issue #7).
enum MinimumContent {
    /// The frame size a live resize asks for, grown so that its content is never smaller than `minimum`.
    @MainActor static func clamp(_ frameSize: NSSize, of window: NSWindow, to minimum: NSSize) -> NSSize {
        let content = window.contentRect(forFrameRect: NSRect(origin: .zero, size: frameSize)).size
        return NSSize(width: frameSize.width + max(0, minimum.width - content.width),
                      height: frameSize.height + max(0, minimum.height - content.height))
    }
}

extension NSWindow {
    /// The view AppKit draws the toolbar in: beside the lights, whose own view holds it.
    var toolbarView: NSView? {
        func find(in view: NSView) -> NSView? {
            view.className == "NSToolbarView" ? view : view.subviews.lazy.compactMap(find).first
        }
        return standardWindowButton(.closeButton)?.superview.flatMap(find)
    }
}
