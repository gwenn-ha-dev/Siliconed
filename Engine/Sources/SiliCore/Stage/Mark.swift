import Foundation
import Synchronization
import os

/// **An interval of the engine's in a trace of Instruments** (a signpost, the category Points of Interest every template
/// with os_signpost records): a stage's opening, its run, a block's cycle, a group over a pass, a call, a stage's close,
/// one inside the other, each named by the keys its client gave (`label`).
///
/// What is put ahead of the GPU runs later than the code that puts it: a call's interval is the unit's time, not the
/// CPU's (`SerialStream.encode`: from the start of its encoding or the end of the call before, the later, to its end),
/// and what holds calls begins with the first of them and ends with the last, once told that nothing more comes in it
/// (`end`). A mark is held by nothing: what it holds tells it when it ends.
final class Mark: Sendable {
    enum Level {
        case opening, run, cycle, pass, call, closing
        var name: StaticString {
            switch self {
            case .opening: "opening"
            case .run: "run"
            case .cycle: "cycle"
            case .pass: "pass"
            case .call: "call"
            case .closing: "closing"
            }
        }
    }

    /// The signposts' subsystem, what a reader of a trace finds them by.
    static let subsystem = "silicore"
    private static let signposter = OSSignposter(subsystem: subsystem, category: .pointsOfInterest)

    private let level: Level, label: String, parent: Mark?
    private struct State {
        var interval: OSSignpostIntervalState?
        /// The marks inside it not ended yet; whether nothing more comes in it; whether it has ended.
        var inside = 0, last = false, ended = false
    }
    private let state = Mutex(State())

    /// A mark inside `parent`, which does not end before it. Nil, its label not even made, where nothing records signposts.
    init?(_ level: Level, in parent: Mark? = nil, _ label: @autoclosure () -> String) {
        guard Self.signposter.isEnabled else { return nil }
        (self.level, self.label, self.parent) = (level, label(), parent)
        parent?.state.withLock { $0.inside += 1 }
    }

    /// Where it stands: `ran`, whether it left an interval.
    enum Phase: Equatable { case waiting, running, ended(ran: Bool) }
    var phase: Phase { state.withLock { s in s.ended ? .ended(ran: s.interval != nil) : s.interval == nil ? .waiting : .running } }

    /// It begins, and what it lies in with it; begun already, nothing.
    func begin() {
        parent?.begin()
        state.withLock { s in
            guard s.interval == nil, !s.ended else { return }
            s.interval = Self.signposter.beginInterval(level.name, id: Self.signposter.makeSignpostID(), "\(self.label, privacy: .public)")
        }
    }

    /// Nothing more comes in it: it ends now, or with the last mark inside it. Never begun (nothing ran in it), it leaves no
    /// interval.
    func end() { settle { $0.last = true } }

    private func settle(_ change: (inout State) -> Void) {
        let ended = state.withLock { s in
            change(&s)
            guard s.last, s.inside == 0, !s.ended else { return false }
            s.ended = true
            if let i = s.interval { Self.signposter.endInterval(level.name, i) }
            return true
        }
        if ended { parent?.settle { $0.inside -= 1 } }
    }
}
