// **`gesture`: a hand's gesture, sent as the events a hand makes** — a click, a drag, a scroll, a pinch, a key — to one of the app's
// windows, through the same path as the mouse's (`NSApplication.sendEvent`): what the window does with it is what it does for the
// user. The pointer does not move, no permission is asked, and
// the app stays behind the one the user works in (`Foreground`).
//
// Every answer says how the window kept up: the main thread's longest turn while the gesture went and the second after it
// (`StallMeter`). A turn longer than a frame is a frame missed; seconds are the spinning wheel.

import AppKit
import Carbon.HIToolbox
import SiliconedKit

extension RemoteControl {
    /// The menu's item of that shortcut, chosen; false when there is none, or it is greyed.
    private static func choose(_ character: String, _ flags: NSEvent.ModifierFlags, in menu: NSMenu?) -> Bool {
        guard let menu else { return false }
        menu.delegate?.menuNeedsUpdate?(menu)
        menu.update()
        for (i, item) in menu.items.enumerated() {
            if item.keyEquivalent.lowercased() == character, item.keyEquivalentModifierMask == flags, item.isEnabled {
                menu.performActionForItem(at: i)
                return true
            }
            if choose(character, flags, in: item.submenu) { return true }
        }
        return false
    }

    func hand(_ gesture: HandGesture, held: HandGesture.Held, window word: String?, _ c: Connection) throws {
        let target = try shownWindow(word)
        let height = target.frame.height
        var flags: NSEvent.ModifierFlags = []
        if held.command { flags.insert(.command) }
        if held.shift { flags.insert(.shift) }
        if held.option { flags.insert(.option) }
        if held.control { flags.insert(.control) }
        /// Sent at once, as `run` would: posted, an event of an app in the background is swallowed. A control that tracks the mouse
        /// (a slider) reads the queue itself.
        func send(_ event: NSEvent) {
            if RunLoop.main.currentMode == .eventTracking { NSApp.postEvent(event, atStart: false) } else { NSApp.sendEvent(event) }
        }
        func place(_ p: HandGesture.Point) -> NSPoint { NSPoint(x: p.x, y: height - p.y) }
        func mouse(_ type: NSEvent.EventType, _ p: HandGesture.Point, _ count: Int = 1) {
            NSEvent.mouseEvent(with: type, location: place(p), modifierFlags: flags, timestamp: ProcessInfo.processInfo.systemUptime,
                               windowNumber: target.windowNumber, context: nil, eventNumber: 0, clickCount: count,
                               pressure: type == .leftMouseUp ? 0 : 1).map { send($0) }
        }
        func key(_ characters: String, _ code: UInt16) {
            // A menu's shortcut goes to its item: AppKit does not look for it in an app behind another.
            if held.command, Self.choose(characters, flags, in: NSApp.mainMenu) { return }
            for type in [NSEvent.EventType.keyDown, .keyUp] {
                NSEvent.keyEvent(with: type, location: .zero, modifierFlags: flags, timestamp: ProcessInfo.processInfo.systemUptime,
                                 windowNumber: target.windowNumber, context: nil, characters: characters, charactersIgnoringModifiers: characters,
                                 isARepeat: false, keyCode: code).map { send($0) }
            }
        }
        /// An event only the window server makes, given its place and its window.
        func placed(_ event: CGEvent, _ p: HandGesture.Point) {
            let screen = target.convertPoint(toScreen: place(p)), top = NSScreen.screens.first?.frame.maxY ?? 0
            event.location = CGPoint(x: screen.x, y: top - screen.y)
            for field in [51, 91, 92] as [UInt32] {
                CGEventField(rawValue: field).map { event.setIntegerValueField($0, value: Int64(target.windowNumber)) }
            }
            // Where in the window: no public function says it.
            if let set = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "CGEventSetWindowLocation") {
                unsafeBitCast(set, to: (@convention(c) (CGEvent, CGPoint) -> Void).self)(event, CGPoint(x: p.x, y: p.y))
            }
            event.flags = CGEventFlags(rawValue: UInt64(flags.rawValue))
            NSEvent(cgEvent: event).map { send($0) }
        }
        // One step a frame.
        var steps: [@MainActor @Sendable () -> Void] = []
        let frames = 24
        switch gesture {
        case .move(let p): steps = [{ mouse(.mouseMoved, p) }]
        case .click(let p, let count, let right):
            for n in 1...count {
                steps += [{ mouse(right ? .rightMouseDown : .leftMouseDown, p, n) }, { mouse(right ? .rightMouseUp : .leftMouseUp, p, n) }]
            }
        case .drag(let a, let b):
            steps = [{ mouse(.leftMouseDown, a) }]
            for i in 1...frames {
                let f = Double(i) / Double(frames), p = HandGesture.Point(a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f)
                steps.append { mouse(.leftMouseDragged, p) }
            }
            steps.append { mouse(.leftMouseUp, b) }
        case .scroll(let p, let dx, let dy):
            // Whole pixels, their sum exact.
            for i in 1...frames {
                func part(_ d: Double) -> Int32 { Int32((d * Double(i) / Double(frames)).rounded() - (d * Double(i - 1) / Double(frames)).rounded()) }
                steps.append {
                    CGEvent(scrollWheelEvent2Source: nil, units: .pixel, wheelCount: 2, wheel1: part(dy), wheel2: part(dx), wheel3: 0).map { placed($0, p) }
                }
            }
        case .pinch(_, let scale, let held):
            // SwiftUI takes no magnify event that is not the trackpad's own: the window's pinch is told directly.
            let from = app.pinched ?? 1
            steps = (1...frames).map { i in { self.app.pinch(from + (scale - from) * Double(i) / Double(frames)) } }
            if !held { steps.append { self.app.pinchEnded() } }
        case .key(let name):
            let characters: [String: String] = ["space": " ", "return": "\r", "escape": "\u{1b}", "tab": "\t", "delete": "\u{7f}",
                                                "left": "\u{f702}", "right": "\u{f703}", "up": "\u{f700}", "down": "\u{f701}",
                                                "home": "\u{f729}", "end": "\u{f72b}", "pageup": "\u{f72c}", "pagedown": "\u{f72d}"]
            steps = [{ key(characters[name] ?? name, HandGesture.keys[name] ?? Keyboard.code(of: name) ?? .max) }]
        case .type(let text): // Into the field that has the keyboard, as its input method does: a key's event alone is not taken from an app behind.
            steps = text.map { letter in { (target.firstResponder as? NSTextView)?.insertText(String(letter), replacementRange: NSRange(location: NSNotFound, length: 0)) } }
        case .watch: break
        }
        // Behind another app, a window swallows a click and a shortcut: for the gesture's time, this one answers as the front one does.
        Foreground.window = target
        let meter = StallMeter()
        // Timers, not a task: they go on under a control that tracks the mouse.
        func after(_ delay: Double, _ act: @escaping @MainActor @Sendable () -> Void) {
            RunLoop.main.add(Timer(timeInterval: delay, repeats: false) { _ in MainActor.assumeIsolated(act) }, forMode: .common)
        }
        for (n, step) in steps.enumerated() { after(Double(n) / 60, step) }
        // What follows a gesture is part of it: an animation, an image read.
        let tail = if case .watch(let seconds) = gesture { seconds } else { 1.0 }
        after(Double(steps.count) / 60 + tail) { [self] in
Foreground.window = nil
            finish(c, ["ok": true, "window": target.title, "size": [Int(target.frame.width), Int(height)], "main_thread": meter.stop(),
                       "shows": ["gallery": app.galleryOpen, "image": app.selectedEntry.map { "i\($0.ordinal)" } ?? NSNull(), "marked": app.marked.count,
                                 "thumbnail": Int(app.thumbnailSide), "scrolled": Int(app.galleryScrolled), "zoom": Response.number(Double(app.zoom)), "information": app.showsInformation] as [String: Any]])
        }
    }
}

/// Which key makes a character on this Mac's keyboard: a menu's shortcut is matched by the key's code, and the layouts differ (AZERTY).
private enum Keyboard {
    static func code(of character: String) -> UInt16? {
        guard let source = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue(),
              let raw = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData) else { return nil }
        let data = Unmanaged<CFData>.fromOpaque(raw).takeUnretainedValue() as Data
        return data.withUnsafeBytes { bytes in
            guard let layout = bytes.baseAddress?.assumingMemoryBound(to: UCKeyboardLayout.self) else { return nil }
            return (0..<127 as Range<UInt16>).first { code in
                var dead: UInt32 = 0, length = 0, made = [UniChar](repeating: 0, count: 4)
                UCKeyTranslate(layout, code, UInt16(kUCKeyActionDown), 0, UInt32(LMGetKbdType()), OptionBits(kUCKeyTranslateNoDeadKeysMask), &dead, 4, &length, &made)
                return String(utf16CodeUnits: made, count: length) == character
            }
        }
    }
}

/// **A window that answers as the front one** while a gesture is sent to it from another app: AppKit and SwiftUI drop a click, a drag and a
/// menu's shortcut when the app is not active or the window not key. Nothing else sees it: no gesture, no change.
@MainActor enum Foreground {
    static weak var window: NSWindow? { didSet { _ = exchanged } }
    private static let exchanged: Void = {
        for (type, own, ours): (AnyClass, Selector, Selector) in [(NSApplication.self, #selector(getter: NSApplication.isActive), #selector(getter: NSApplication.answersActive)),
                                  (NSApplication.self, #selector(getter: NSApplication.keyWindow), #selector(getter: NSApplication.answersKeyWindow)),
                                  (NSWindow.self, #selector(getter: NSWindow.isKeyWindow), #selector(getter: NSWindow.answersKey))] {
            guard let a = class_getInstanceMethod(type, own), let b = class_getInstanceMethod(type, ours) else { continue }
            method_exchangeImplementations(a, b)
        }
    }()
}
// Exchanged, each name is the other's: calling its own reads AppKit's.
extension NSApplication {
    @objc fileprivate dynamic var answersActive: Bool { Foreground.window != nil || self.answersActive }
    @objc fileprivate dynamic var answersKeyWindow: NSWindow? { Foreground.window ?? self.answersKeyWindow }
}
extension NSWindow {
    @objc fileprivate dynamic var answersKey: Bool { Foreground.window.map { $0 === self } ?? self.answersKey }
}

/// **How long the main thread was away**: each turn of its run loop, from its waking or its last turn to its next one or its wait —
/// nested loops (a slider's, a menu's) included. A turn ends where the next begins, asleep or not: a loop kept busy by an animation
/// answers events at every turn without ever announcing a wait, and was read as one stall as long as the animation (581 ms, where
/// Instruments saw 22).
@MainActor final class StallMeter {
    private var observer: CFRunLoopObserver?
    private var woke: CFAbsoluteTime?
    private var longest = 0.0, busy = 0.0, late = 0
    private let start = CFAbsoluteTimeGetCurrent()
    /// A frame at 60 a second.
    private static let frame = 1.0 / 60

    init() {
        let activities = CFRunLoopActivity.afterWaiting.rawValue | CFRunLoopActivity.beforeWaiting.rawValue | CFRunLoopActivity.beforeTimers.rawValue
        observer = CFRunLoopObserverCreateWithHandler(nil, activities, true, .max) { [weak self] _, activity in
            MainActor.assumeIsolated {
                guard let self else { return }
                switch activity {
                case .afterWaiting: self.woke = CFAbsoluteTimeGetCurrent()
                case .beforeTimers: self.turn(); self.woke = CFAbsoluteTimeGetCurrent()
                default: self.turn()
                }
            }
        }
        CFRunLoopAddObserver(CFRunLoopGetMain(), observer, .commonModes)
    }

    private func turn() {
        guard let woke else { return }
        let took = CFAbsoluteTimeGetCurrent() - woke
        longest = max(longest, took); busy += took
        if took > Self.frame { late += 1 }
        self.woke = nil
    }

    func stop() -> [String: Any] {
        turn()
        if let observer { CFRunLoopRemoveObserver(CFRunLoopGetMain(), observer, .commonModes) }
        func ms(_ s: Double) -> Int { Int((s * 1000).rounded()) }
        return ["longest_ms": ms(longest), "late_turns": late, "busy_ms": ms(busy), "watched_ms": ms(CFAbsoluteTimeGetCurrent() - start)]
    }
}
