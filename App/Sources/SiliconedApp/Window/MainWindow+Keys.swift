// `MainWindow`: the keys of the strip and of the crop frame.

import AppKit
import SiliconedKit
import SilicontrolHelp
import SwiftUI

extension MainWindow {
    /// The modifiers that make a shortcut: Caps Lock, the numeric pad and the function flag are states
    /// of the keyboard, not of the chord.
    private static func chord(_ event: NSEvent) -> NSEvent.ModifierFlags {
        event.modifierFlags.intersection(.deviceIndependentFlagsMask).subtracting([.capsLock, .numericPad, .function])
    }

    /// **A control has the keyboard** (a slider, a menu, a button reached by Tab). SwiftUI's are no `NSControl`: it gives the keyboard to
    /// a view of its own inside the content. With nothing to type in or to press, the window has it, or its content view as it opens;
    /// a click on a SwiftUI control leaves it there (observed on macOS 27.3).
    static func controlHasKeyboard(_ w: NSWindow) -> Bool {
        guard let view = w.firstResponder as? NSView, !(view is NSText) else { return false }
        return view !== w.contentView
    }

    /// **⌘↩ from a field**: what is typed counts — a field gives its figure only once it is left —, and so does a bubble open on a
    /// draft (`settlesBeforeRender`). `false`: the draft cannot be taken yet, nothing is to render.
    private func settleBeforeRender(in w: NSWindow) -> Bool {
        // The assistant's prompt gives its text as it is typed: it keeps the keyboard.
        let typesToAssistant = w === window && AssistantModel.shared.open
        if !typesToAssistant, (w.firstResponder as? NSTextView)?.isFieldEditor == true { w.makeFirstResponder(nil) }
        return SettledBeforeRender.shown?.settle() ?? true
    }

    func watchKeys() {
        guard keyMonitor == nil else { return }
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard let self, let w = window else { return event }
            // With ⌥, ⇧ or ⌃ too: the Render menu's other launches.
            if event.keyCode == 36, Self.chord(event).contains(.command), let typed = event.window, typed.sheetParent == nil, isMain(typed),
               !settleBeforeRender(in: typed) {
                NSSound.beep()
                return nil
            }
            guard event.window === w, w.attachedSheet == nil else { return event }
            // A character being composed (a dead key, an input method) has every key: Esc gives it up, ↑ walks its candidates.
            if (w.firstResponder as? any NSTextInputClient)?.hasMarkedText() == true { return event }
            // The assistant's prompt has Esc, wherever the keyboard is, and ↑ while its field is empty.
            let assistant = AssistantModel.shared
            if assistant.open, Self.chord(event).isEmpty {
                if event.keyCode == 53 {
                    assistant.close()
                    w.makeFirstResponder(nil)
                    return nil
                }
                if event.keyCode == 126, assistant.draft.isEmpty, w.firstResponder is NSText, !(w.firstResponder is PromptTextView) {
                    assistant.showThread()
                    return nil
                }
            }
            // Esc leaves the field being typed in: the keys go back to the strip, and nothing folds. The prompt's list of
            // subjects, shown, is closed first, by the field.
            if w.firstResponder is NSText {
                guard event.keyCode == 53, Self.chord(event).isEmpty else { return event }
                if (w.firstResponder as? PromptTextView)?.listShown?() == true { return event }
                let written = (w.firstResponder as? NSText)?.string.isEmpty == false
                w.makeFirstResponder(nil)
                // Nothing written in the prompt: nothing to leave, Esc goes on to the gallery it was opened from.
                guard !written, app.canOpenGallery, !app.galleryOpen else { return nil }
                return key(event) ? nil : event
            }
            let control = Self.controlHasKeyboard(w), escape = event.keyCode == 53 && Self.chord(event).isEmpty
            if app.cropping != nil { return control && !escape ? event : cropKey(event) ? nil : event }
            // ⌘V by its character (AZERTY): an image on the pasteboard goes to the Images box.
            if Self.chord(event) == .command,
               event.charactersIgnoringModifiers?.lowercased() == "v" {
                return app.pasteImage() ? nil : event
            }
            // A control that has the keyboard keeps its keys: ← → adjust it, Space presses it, ⌫ is not the history's. Esc leaves it,
            // as it leaves a field.
            if control {
                guard escape else { return event }
                w.makeFirstResponder(nil)
                return nil
            }
            guard !app.history.isEmpty else { return event }
            // C opens the crop, by its character: on an AZERTY keyboard the key code of C is another letter.
            if Self.chord(event).isEmpty,
               event.charactersIgnoringModifiers?.lowercased() == "c" {
                app.beginCropOfShownImage()
                return nil
            }
            // « . » stars, by its character: an AZERTY keyboard types it with ⇧.
            if Self.chord(event).subtracting(.shift).isEmpty, event.characters == "." {
                guard !app.seenTargets.isEmpty else { return event }
                app.toggleStar(app.seenTargets)
                return nil
            }
            return key(event) ? nil : event
        }
    }

    /// **The keys while the crop frame is up**: Return (or Enter) crops, Esc leaves; the arrows, which
    /// would walk the strip, and Space, Delete and Home/End stay out of it. ⌘-keys go on to the menu.
    private func cropKey(_ event: NSEvent) -> Bool {
        let mods = Self.chord(event)
        guard mods.isEmpty else { return false }
        switch Int(event.keyCode) {
        case 36, 76: app.commitCrop()                                   // Return, Enter
        case 53: app.cancelCrop()                                       // Esc
        case 123, 124, 125, 126, 115, 119, 49, 51, 117: break            // ← → ↓ ↑ Home End Space ⌫ ⌦
        default: return event.charactersIgnoringModifiers?.lowercased() == "c"
        }
        return true
    }

    private func key(_ event: NSEvent) -> Bool {
        let mods = Self.chord(event)
        let shift = mods == .shift
        switch Int(event.keyCode) {
        // The curtain shown, ← → move its line — the switch shown, show A or B (`Curtain.swift`); ⇧ still marks a run, Esc leaves.
        case 123 where mods.isEmpty && Curtain.shown(app): Curtain.shared.nudge(-1)
        case 124 where mods.isEmpty && Curtain.shown(app): Curtain.shared.nudge(1)
        case 123 where mods.isEmpty || shift: app.chooseAdjacent(-1, extending: shift)  // ←
        case 124 where mods.isEmpty || shift: app.chooseAdjacent(1, extending: shift)   // →
        case 126 where mods.isEmpty && app.galleryOpen: app.galleryRow(true)            // ↑
        case 125 where mods.isEmpty && app.galleryOpen: app.galleryRow(false)           // ↓
        case 115 where mods.isEmpty: app.chooseEnd(oldest: true)                        // Home
        case 119 where mods.isEmpty: app.chooseEnd(oldest: false)                       // End
        // In the gallery, Space and Return open the image chosen.
        case 49 where mods.isEmpty && app.galleryOpen, 36 where mods.isEmpty && app.galleryOpen:
            if app.targets.count == 1 { app.galleryOpen = false }
        case 36 where mods.isEmpty: LineModel.shared.write(app)                         // Return
        case 49 where mods.isEmpty:                                                     // Space
            withAnimation(MainView.away) { app.componentsAway.toggle() }
        case 51 where mods.isEmpty, 117 where mods.isEmpty:                             // ⌫, ⌦
            guard !app.chosenUnseen else { return false }
            app.delete(app.targets)
        // Esc: one step back, down to the gallery, where there is nowhere further to go.
        case 53 where mods.isEmpty:
            if app.galleryOpen {
                app.deselect()
                return true
            }
            if app.showsInformation { app.show(information: false); return true }
            if app.componentsAway { withAnimation(MainView.away) { app.componentsAway = false }; return true }
            if app.showsOriginal { app.comparesOriginal = false; return true }
            if app.marked.count > 1 { app.unmark(); return true }
            app.zoom(.gallery)
        // ⌘A by its character, not its key code: code 0 is A on a QWERTY keyboard but Q on an AZERTY
        // one — read as a position, it took ⌘Q from the menu.
        case _ where mods == .command && event.charactersIgnoringModifiers?.lowercased() == "a": app.markAll()
        default: return false
        }
        return true
    }
}

/// **A bubble holding a draft, taken as its button would by ⌘↩**: the render would leave without what is being looked at.
struct SettledBeforeRender: ViewModifier {
    static var shown: (id: UUID, settle: () -> Bool)?
    let settle: () -> Bool
    @State private var id = UUID()

    func body(content: Content) -> some View {
        content
            .onAppear { Self.shown = (id, settle) }
            // The next bubble may appear before this one is gone.
            .onDisappear { if Self.shown?.id == id { Self.shown = nil } }
    }
}

extension View {
    /// `settle` takes the draft, or says `false` and leaves it as it is.
    func settlesBeforeRender(_ settle: @escaping () -> Bool) -> some View { modifier(SettledBeforeRender(settle: settle)) }
}
