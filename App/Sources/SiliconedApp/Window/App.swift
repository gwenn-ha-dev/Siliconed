// **Siliconed.app — the product.**
//
// What a user of Draw Things or ComfyUI downloads
// — the families of `Family.allCases` in front, nothing preinstalled, each license accepted
// before its first byte, a measure of the machine that it can report. A client of the `Siliconed` library in the same package (`import`,
// never `@testable`): everything it calls is `package`.
//
// The files: `App.swift` (the app, its menus), `MainWindow.swift` (its window), `AppState.swift` and `AppState+….swift` (the state and the
// calls to the library), `MainView.swift` (the window's view and the canvas), `LineView.swift`
// (the line: the text, the images, the settings, « Generate »), `ModelsSheet.swift` (install,
// import, remove), `LicenseSheet.swift` (a license to accept),
// `Problems.swift` (each `EngineError`, in the
// user's language), `MachinePanel.swift` (the Machine window), `RemoteControl.swift` and `RemoteControlSocket.swift` (the
// socket that `silicontrol …` drives, `docs/REMOTE-CONTROL.md`; its `help` text is the module
// `SilicontrolHelp`, shared with `silicontrol`); the phrases are in `Localizable.xcstrings` (English source, then fr de es it ja zh-Hans). To launch it:
// `tools/app.sh` (builds `Siliconed.app` at the repository root, translations included, and opens
// it), or `swift run SiliconedApp` (in English, no icon). **The models live in the app's space**
// (`Library.standard`, `~/Library/Application Support/Siliconed/`), which it fills itself — install,
// import, remove: the Models sheet —, or on another disk the user moved them to (Settings,
// `AppState+Place.swift`). `SILICONED_ROOT=<folder>` designates another space.

import AppKit
import SiliconedKit
import SilicontrolHelp
import SwiftUI

@main
struct SiliconedApplication: App {
    @NSApplicationDelegateAdaptor(Delegate.self) private var delegate

    var body: some Scene {
        // The window is an NSWindow opened by the delegate (like Draw Things Headless's Generate
        // window): a single `AppState` per process,
        // and nothing of what SwiftUI would retain from a scene (position, restored state).
        Settings { EmptyView() }
            .commands { AppCommands(window: .shared) }
    }
}

/// **The menus**: everything the app does from the keyboard. The shortcuts live here, not on the
/// buttons: a single place, and they work whatever has the focus.
private struct AppCommands: Commands {
    let window: MainWindow
    private var app: AppState { window.app }

    var body: some Commands {
        CommandGroup(replacing: .appInfo) {
            Button("About Siliconed") { window.about() }
            Button("Check for Updates…") { Updates.shared.check() }
            // The socket did not open (another Siliconed listening, a library path too long): said
            // here, greyed, where the remote control is — `silicontrol` cannot tell it from outside.
            if let reason = window.remote.failureMessage {
                Button("Remote control off: \(reason)") {}
                    .disabled(true)
            }
        }
        // Quit decided by the app before AppKit's `terminate` (`MainWindow.quit`): a sheet open no longer swallows ⌘Q.
        CommandGroup(replacing: .appTermination) {
            Button("Quit Siliconed") { window.quit() }
                .keyboardShortcut("q")
        }
        // The app's settings, in a window of ours (`SettingsWindow.swift`): SwiftUI's would keep its frame.
        CommandGroup(replacing: .appSettings) {
            Button("Settings…") { SettingsWindow.shared.show() }
                .keyboardShortcut(",")
        }
        CommandGroup(replacing: .help) {
            Button("Siliconed Help") { window.open(.help) }
            Button("Remote Control Help") { window.open(.remoteControl) }
            Button("Report a Problem…") { window.open(.problem) }
        }
        CommandGroup(replacing: .newItem) {
            Button("Models…") { app.managementOpen = true }
                .keyboardShortcut("m", modifiers: [.command, .shift])
            Button("Import a Model or LoRA…") { app.chooseToImport() }
                .disabled(!app.importPossible)
        }
        CommandGroup(replacing: .saveItem) {
            // `.saveItem` holds the system's Close: replaced, ⌘W must be given back.
            Button("Close Window") { NSApp.keyWindow?.performClose(nil) }
                .keyboardShortcut("w")
            Button("Export Image…") { if let e = app.chosenEntry { Task { await app.save(e) } } }
                .keyboardShortcut("s")
                .disabled(app.chosenEntry == nil || app.chosenUnseen)
            Button(app.targets.count > 1 ? "Export \(app.targets.count) Images…" : "Export the Whole Gallery (\(app.history.count) Images)…") {
                Task { await app.export(app.targets.count > 1 ? app.targets : app.history) }
            }
            .keyboardShortcut("e", modifiers: [.command, .shift])
            .disabled(app.history.isEmpty)
        }
        CommandGroup(after: .pasteboard) {
            Divider()
            Button(app.targets.count > 1 ? "Copy \(app.targets.count) Images" : "Copy Image") { app.copyImages(app.seenTargets) }
                .keyboardShortcut("c", modifiers: [.command, .shift])
                .disabled(app.seenTargets.isEmpty)
            Button("Copy as Terminal Command") { app.copyCommand() }
        }
        CommandGroup(after: .toolbar) {
            if app.offersAssistant {
                Button("Assistant") { AssistantModel.shared.toggle(app) }
                    .keyboardShortcut("k")
                    .disabled(app.cropping != nil)
            }
            // The panel of every setting, shown or hidden. By its character, never its key code: the same letter
            // on an AZERTY keyboard. Free in the menus.
            Button(LineModel.shared.detached ? "Hide Settings" : "All Settings") {
                app.componentsAway = false
                LineModel.shared.detached.toggle()
            }
                .keyboardShortcut("r", modifiers: [.command, .option])
            Divider()
            // On a series' grid, the cells' size; otherwise the image's zoom (`AppState+Zoom.swift`, also `silicontrol zoom`).
            Button("Zoom In") { app.zoom(.zoomIn) }
                .keyboardShortcut("+")
                .disabled(!app.canZoomIn)
            Button("Zoom Out") { app.zoom(.zoomOut) }
                .keyboardShortcut("-")
                .disabled(!app.canZoomOut)
            // On a series' grid, the cells back to the size that fills the canvas, following the window again.
            Button("Zoom to Fit") { app.zoom(.fit) }
                .keyboardShortcut("0")
                .disabled(!app.canZoomToFit)
            Divider()
        }
        CommandMenu("Render") {
            // ⌘↩ is also a sheet's or a panel's own button: while another window is key the menu item steps
            // aside, so that the key reaches that window's button.
            // Something stops the render: ⌘↩ shows the line, which says the reason, instead of doing nothing.
            Button("Generate") { if app.canRender { LineModel.shared.close(); app.render() } else { LineModel.shared.show(app) } }
                .keyboardShortcut(.return)
                .disabled(!window.carrier.mainIsKey)
            // While an image renders: the two other places a launch can take (the menu beside the button).
            Button("Render Right After This Image") { if app.canRender { LineModel.shared.close(); app.render(.next) } else { LineModel.shared.show(app) } }
                .keyboardShortcut(.return, modifiers: [.command, .option])
                .disabled(!window.carrier.mainIsKey || !app.inProgress)
            Button("Stop This Image and Render") { if app.canRender { LineModel.shared.close(); app.render(.now) } else { LineModel.shared.show(app) } }
                .keyboardShortcut(.return, modifiers: [.command, .shift])
                .disabled(!window.carrier.mainIsKey || !app.inProgress)
            // The family's workaround (`FamilyTraits.workaround`), the button beside « Generate », where it is offered.
            if let w = app.workaround {
                Button("Generate — \(String(localized: w.label))") {
                    if app.canRender { LineModel.shared.close(); app.render(workaround: true) } else { LineModel.shared.show(app) }
                }
                .keyboardShortcut(.return, modifiers: [.command, .control])
                .disabled(!window.carrier.mainIsKey || !app.offersWorkaround)
            }
            Button("Render Again (Same Seed)") { if let e = app.chosenEntry { app.redo(e) } }
                .keyboardShortcut("r")
                .disabled(app.chosenUnseen || app.chosenEntry.map { app.noRecipe($0) != nil } ?? true)
            Divider()
            // The assistant at work, it is what ⌘. stops: a render asked meanwhile waits for it.
            Button(AssistantModel.shared.works ? "Stop the Assistant" : "Stop Render") {
                if AssistantModel.shared.works { AssistantModel.shared.stop() } else { app.cancel() }
            }
                // The character as it is: macOS otherwise moves it to the key it has on a US keyboard, ⌘; on an AZERTY one.
                .keyboardShortcut(".", modifiers: .command, localization: .custom)
                .disabled(!app.inProgress && !AssistantModel.shared.works)
            Button("Stop All") { app.stopAll() }
                .keyboardShortcut(".", modifiers: [.command, .option], localization: .custom)
                .disabled(!app.busy && app.awaitingLicense.isEmpty)
            Divider()
            // **Where it computes** (`OtherMacs.swift`): this Mac, or one paired that lends itself.
            // Never both at once; the menu in the line says which (`ComputeOnMenu`).
            Menu("Compute On") {
                Toggle("This Mac", isOn: Binding(get: { window.carrier.mirror == nil }, set: { if $0 { window.compute(on: nil) } }))
                // As the line's `ComputeOnMenu`: a Mac not on the network is said, and cannot be chosen.
                ForEach(window.otherMacs.pairings?.borrowed ?? [], id: \.id) { b in
                    let reachable = window.otherMacs.found[b.id] != nil || window.carrier.showing == b.id
                    Toggle(isOn: Binding(get: { window.carrier.showing == b.id }, set: { if $0 { window.compute(on: b) } })) {
                        if reachable { Text(verbatim: b.name) } else { Text("\(b.name) — not on the network") }
                    }
                    .disabled(!reachable)
                }
                if window.otherMacs.pairings == nil {
                    Button("Other Macs…") { SettingsWindow.shared.show(.macs) }
                }
            }
        }
        CommandMenu("Image") {
            Button("New Image") { app.newImage(); LineModel.shared.write(app) }
                .keyboardShortcut("n")
            Divider()
            Button(app.componentsAway ? "Show the Controls" : "Image Alone") {
                withAnimation(MainView.away) { app.componentsAway.toggle() }
            }
                // ⌥⌘F, not ⌃⌘F: that one is macOS's Full Screen. By its character, as every shortcut here.
                .keyboardShortcut("f", modifiers: [.command, .option])
                .disabled(app.cropping != nil)
            // « C » itself is read by its character in `MainWindow.key`, when nothing is being typed.
            Button("Crop…") { app.beginCropOfShownImage() }
                .disabled(app.chosenEntry.flatMap(app.cropRefusal) != nil || app.chosenEntry == nil || app.chosenUnseen || app.cropping != nil)
            // ← → Home End Space ⌫ ⌘A work without ⌘ when the prompt is not being typed in
            // (`MainWindow.key`); the menu keeps forms that work from anywhere.
            Button("Previous Image") { app.chooseAdjacent(-1) }
                .keyboardShortcut(.leftArrow, modifiers: [.command, .option])
            Button("Next Image") { app.chooseAdjacent(1) }
                .keyboardShortcut(.rightArrow, modifiers: [.command, .option])
            Button("Select All Images") { app.markAll() }
                .keyboardShortcut("a", modifiers: [.command, .option])
                .disabled(app.history.count < 2 || app.cropping != nil)
            Divider()
            if let entry = app.chosenEntry { EditButtons(app: app, entry: entry) } else { Button("Edit by an Instruction…") {}.disabled(true) }
            if let entry = app.chosenEntry { EnlargeMenu(app: app, entry: entry) } else { Menu("Enlarge") {}.disabled(true) }
            OriginalToggle(app: app)
                .disabled(!(app.chosenEntry.map(app.offersOriginal) ?? false))
            Divider()
            // « . » alone does it too, as in Photos (`MainWindow.key`).
            StarButton(app: app, entries: app.seenTargets)
            Toggle("Starred Images Only", isOn: Binding(get: { app.filtersStars }, set: { app.filterStars($0); app.zoom(.gallery) }))
                .disabled(!app.hasStars)
            Divider()
            // No ⌘⌫: it deletes the line in the prompt field. ⌫ alone, outside the field, does it.
            Button(app.targets.count > 1 ? "Remove \(app.targets.count) Images from Gallery" : "Remove from Gallery") {
                app.delete(app.seenTargets)
            }
            .disabled(app.seenTargets.isEmpty)
            Button("Clear Gallery…") { app.clearHistory() }
                .disabled(app.unstarred.isEmpty)
        }
        CommandGroup(after: .windowList) {
            Button("Show Siliconed") { window.show() }
            Button(app.showsInformation ? "Back to the Image" : "Information") { app.show(information: !app.showsInformation) }
                .keyboardShortcut("i")
                .disabled(!app.hasInformation)
            // U, the usage of the Mac: ⌥⌘M is the Window menu's Minimize All.
            Button("Machine") { window.toggleMachine() }
                .keyboardShortcut("u", modifiers: [.command, .option])
            Button(app.galleryOpen ? "Back to the Image" : "Gallery") {
                if app.galleryOpen { app.galleryOpen = false } else { app.zoom(.gallery) }
            }
                .keyboardShortcut("g", modifiers: [.command, .option])
                .disabled(!app.canOpenGallery && !app.galleryOpen || app.cropping != nil)
        }
    }
}

@MainActor
final class Delegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        // Launched by `swift run` (no .app bundle), a SwiftUI executable remains a background
        // process: no Dock, no foreground window. `tools/app.sh` makes the bundle.
        NSApp.setActivationPolicy(.regular)
        // What older engines left, and another installation's compilations, erased before the engine's first work.
        MainWindow.shared.local.compiledAtLaunch()
        // Then what renders compile, compiled ahead: every model after an update, the form's key as it changes.
        MainWindow.shared.local.prepareAtLaunch()
        // **Incognito**: nothing of the user's survives the session. The render cache (prompts'
        // conditionings) lives in the engine's process (`EngineWorker`), in memory only, and ends with it: the worker
        // exits when the app closes its standard input, at exit or at a crash alike.
        MainWindow.shared.show()
        DockTile.follow(MainWindow.shared)
        // An AppleScript `quit` and the session's end come as an Apple event: decided as ⌘Q is (`MainWindow.quit`), not by
        // AppKit's handler, which refuses silently while a sheet is open. Set after launch: AppKit installs its own then.
        NSAppleEventManager.shared().setEventHandler(self, andSelector: #selector(quitEvent(_:reply:)),
                                                     forEventClass: AEEventClass(kCoreEventClass), andEventID: AEEventID(kAEQuitApplication))
        // The remote control (`silicontrol …`): the same queue, the same history.
        MainWindow.shared.remote.boot()
        MainWindow.shared.otherMacs.boot()
        Updates.shared.launch()
    }

    /// **Incognito has a price**: the history lives only in this process. Quitting with images never
    /// saved, or with a render under way, asks first — and offers to export them.
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        MainWindow.shared.mayQuit()
    }

    /// Kept open by the alert's Cancel, the event answers « user canceled », as AppKit's handler does: the logout or the
    /// shutdown that sent it stops at once rather than waiting for the app to end.
    @objc func quitEvent(_ event: NSAppleEventDescriptor, reply: NSAppleEventDescriptor) {
        if !MainWindow.shared.quit() {
            reply.setParam(NSAppleEventDescriptor(int32: Int32(userCanceledErr)), forKeyword: AEKeyword(keyErrorNumber))
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        MainWindow.shared.remote.stop()
        MainWindow.shared.otherMacs.stop()
        EngineWorker.shared.stop()
        MainWindow.shared.local.stopWatchingVolumes()
        MainWindow.shared.local.flushKept()
    }

    /// `siliconed://hf?…` — « Use this model » on Hugging Face, through the site's relay page; at launch too.
    /// Anything else the scheme receives is ignored.
    func application(_ application: NSApplication, open urls: [URL]) {
        for link in urls.compactMap(HubLink.init) {
            MainWindow.shared.show()
            MainWindow.shared.app.open(link)
        }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows: Bool) -> Bool {
        if !hasVisibleWindows { MainWindow.shared.show() }
        return true
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }
}

/// **The Dock follows the render**: a bar under the icon while it runs, and the number of renders
/// still waiting as a badge — a 2-minute render is followed from another app. The icon never bounces:
/// the bar is enough, and the app sends no notification of any kind.
///
/// It reads the state the window shows, so another Mac's render has its bar as one of this Mac's; that Mac with nothing to
/// do, the queue that goes on here.
///
/// The bar is drawn by the tile's own view, not an `NSProgressIndicator`: the Dock draws the tile's
/// view into an image on `display()`, and the indicator, drawn so, shows an earlier value than the one
/// it was just given (0.5 for 0.9, its own animation) — in the Dock the bar never moved.
@MainActor
enum DockTile {
    private final class Tile: NSView {
        var fraction = 0.0
        override func draw(_ dirtyRect: NSRect) {
            NSApp.applicationIconImage.draw(in: bounds)
            let track = NSRect(x: bounds.width * 0.1, y: bounds.height * 0.07, width: bounds.width * 0.8, height: bounds.height * 0.1)
            let radius = track.height / 2
            NSColor.black.withAlphaComponent(0.6).setFill()
            NSBezierPath(roundedRect: track, xRadius: radius, yRadius: radius).fill()
            let inner = track.insetBy(dx: 2, dy: 2)
            let done = NSRect(x: inner.minX, y: inner.minY, width: max(inner.height, inner.width * min(1, max(0, fraction))), height: inner.height)
            Palette.liveInk.setFill()
            NSBezierPath(roundedRect: done, xRadius: done.height / 2, yRadius: done.height / 2).fill()
        }
    }

    private static var tile: Tile?
    private static var said: DockProgress?

    /// Shows what `window` renders, now and at each change.
    static func follow(_ window: MainWindow) {
        let now = withObservationTracking { DockProgress.of(shown: window.app, local: window.local) } onChange: {
            // Called before the change: read after it, several changes at once.
            Task { @MainActor in follow(window) }
        }
        guard now != said else { return }
        said = now
        show(fraction: now.fraction, waiting: now.waiting)
    }

    private static func show(fraction: Double?, waiting: Int) {
        let dock = NSApp.dockTile
        dock.badgeLabel = waiting > 0 ? "\(waiting)" : nil
        if let fraction {
            if tile == nil {
                let view = Tile(frame: NSRect(origin: .zero, size: dock.size))
                dock.contentView = view
                tile = view
            }
            tile?.fraction = fraction
        } else if tile != nil {
            dock.contentView = nil
            tile = nil
        }
        dock.display()
    }
}

/// What the Dock says of a queue: the render under way, `nil` without one, and how many wait.
struct DockProgress: Equatable {
    var fraction: Double?
    var waiting = 0

    @MainActor static func of(shown: AppState, local: AppState) -> DockProgress {
        // The link down, what the other Mac last said no longer moves: no bar that stands still.
        let a = shown.linkBlocker == nil && (shown.inProgress || !shown.file.isEmpty) ? shown : local
        return DockProgress(fraction: a.inProgress ? a.fraction : nil, waiting: a.file.count)
    }
}

/// **A presentation mode, for captures** (`SILICONED_PRESENTATION`, which the private tool that drives a test space sets):
/// the window shows a neutral name for this Mac — the variable's value, « Mac mini » — and a neutral library,
/// `~/Pictures/Siliconed`, where it would show the machine's own name and the test space's folder. Only what is shown
/// changes: the library read, the name other Macs see and pair with stay this Mac's own.
enum Presentation {
    /// The name shown for this Mac, `nil` outside the mode.
    static let macName: String? = ProcessInfo.processInfo.environment["SILICONED_PRESENTATION"].flatMap { $0.isEmpty ? nil : $0 }
    /// The library's place as shown in the mode.
    static let libraryPath = "~/Pictures/Siliconed"
}

extension Library {
    /// The root as the window shows it (`displayPath`), or the neutral one of the presentation mode.
    var shownPath: String { Presentation.macName == nil ? displayPath : Presentation.libraryPath }
}
