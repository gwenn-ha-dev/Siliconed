// **A click on what opened a bubble closes it.** AppKit closes the bubble as the button goes down, wherever that is; the button's own
// action comes as it goes up, finds nothing open and opened it again.

import AppKit

@MainActor enum BubbleClick {
    /// The bubble last closed from outside its button, and when.
    private static var closed: (bubble: AnyHashable, at: TimeInterval)?
    /// When the mouse last went down, on the events' own clock (`ProcessInfo.systemUptime`).
    private static var pressed: TimeInterval = 0
    private static var monitor: Any?

    static func watch() {
        guard monitor == nil else { return }
        monitor = NSEvent.addLocalMonitorForEvents(matching: .leftMouseDown) { event in
            pressed = event.timestamp
            return event
        }
    }

    /// AppKit closed `bubble`.
    static func dismissed(_ bubble: AnyHashable, at time: TimeInterval = ProcessInfo.processInfo.systemUptime) { closed = (bubble, time) }

    /// The click now acting on `bubble`'s button is the one that closed it. A press by the keyboard or VoiceOver closes nothing beforehand.
    static func closed(_ bubble: AnyHashable) -> Bool {
        closed(bubble, pressed: NSApp?.currentEvent?.type == .leftMouseUp ? pressed : nil)
    }

    static func closed(_ bubble: AnyHashable, pressed: TimeInterval?) -> Bool {
        defer { closed = nil }
        guard let closed, let pressed else { return false }
        return closed.bubble == bubble && closed.at >= pressed
    }
}
