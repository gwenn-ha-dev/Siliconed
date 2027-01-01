// **Where it computes and where the models live, from the terminal**: `macs`, `compute`, `library`. Compute On is the menu's toggle
// (`MainWindow.compute(on:)`); `macs connect|disconnect` are Settings › Other Macs' buttons (`OtherMacs.connect`, `disconnect`); `library`
// is Settings › General's (`AppState.moveLibrary`, `moveLibraryHome`, `openLibrary`, `useLocalLibrary`). Never a pairing, a loan or a
// forgetting: those stay in the window, on purpose — a pairing is accepted by the person in front of both screens.

import AppKit
import Foundation
import SiliconedKit

extension RemoteControl {
    private var otherMacs: OtherMacs { MainWindow.shared.otherMacs }

    /// The paired Macs we compute on (`Pairings.borrowed`), as the Compute On menu lists them. Empty until the Keychain is read, which
    /// the app does at launch when a Mac was paired and otherwise never without the user (a read can ask for a password).
    private var borrowed: [Pairings.Borrowed] { otherMacs.pairings?.borrowed ?? [] }

    /// A link's state as a stable word.
    private func linkState(_ b: Pairings.Borrowed) -> String {
        switch otherMacs.links[b.id] {
        case nil, .off?: otherMacs.found[b.id] != nil ? "on_the_network" : "not_on_the_network"
        case .connecting?: "connecting"
        case .connected?: "connected"
        case .waiting?: "lost"
        case .refused(.forgotten)?: "refused_forgotten"
        case .refused(.mismatch)?: "refused_version"
        case .refused(.tooLong)?: "refused_too_large"
        }
    }

    private func json(_ b: Pairings.Borrowed) -> [String: Any] {
        var o: [String: Any] = ["name": b.name, "id": b.id, "state": linkState(b),
                                "computing": MainWindow.shared.carrier.showing == b.id]
        if let machine = otherMacs.machines[b.id] { o["machine"] = machine.summary }
        return o
    }

    private func mac(named word: String) throws -> Pairings.Borrowed {
        guard let found = MacName.match(word, among: borrowed.map { ($0.id, $0.name) }), let b = borrowed.first(where: { $0.id == found.id }) else {
            let names = borrowed.map(\.name).joined(separator: ", ")
            throw Refusal("unknown_mac", String(localized: "no paired Mac called \"\(word)\""),
                          help: names.isEmpty ? String(localized: "pair a Mac in Settings › Macs, in the window") : String(localized: "paired: \(names)"))
        }
        return b
    }

    /// **`macs`**: the Macs paired to compute on and their state, the ones that borrow from this one, where the window computes.
    /// **`macs connect|disconnect NAME`**: Settings › Other Macs' buttons — the session kept or dropped.
    func macs(_ action: GestureOrder.MacsAction) throws -> [String: Any] {
        switch action {
        case .list:
            return ["ok": true, "computing_on": app.mirror?.macName ?? NSNull(),
                    "macs": borrowed.map { json($0) },
                    "lending": otherMacs.lending, "lent_to": (otherMacs.pairings?.lent ?? []).map { ["name": $0.name, "connected": otherMacs.connected[$0.identity] != nil] },
                    "pairings_read": otherMacs.pairings != nil]
        case .connect(let word):
            let b = try mac(named: word)
            // The button is « Connect » only when there is no session.
            if otherMacs.links[b.id] == nil { otherMacs.connect(b) }
            return ["ok": true, "mac": json(b)]
        case .disconnect(let word):
            let b = try mac(named: word)
            if otherMacs.links[b.id] != nil { otherMacs.disconnect(b.id) }
            return ["ok": true, "mac": json(b)]
        }
    }

    /// **`compute NAME|this`**: Render › Compute On. The window shows the other Mac's queue and history from then on, and every command follows it
    /// (the contract is in `REMOTE-CONTROL.md`). Answered once the session is up, lost, or refused — or after 15 s: the switch is made either way,
    /// as the menu makes it, and the window says it is connecting.
    func compute(_ target: GestureOrder.ComputeTarget, _ c: Connection) throws {
        let window = MainWindow.shared
        guard case .mac(let word) = target else {
            let was = app.mirror?.macName
            window.compute(on: nil)
            finish(c, ["ok": true, "computing_on": NSNull(), "changed": was != nil])
            return
        }
        let b = try mac(named: word)
        let already = window.carrier.showing == b.id
        window.compute(on: b)
        Task {
            if !already {
                await Self.until(.seconds(15)) { [otherMacs] in
                    switch otherMacs.links[b.id] { case .connected?, .refused?: true; default: false }
                }
            }
            let state = linkState(b)
            var o: [String: Any] = ["ok": true, "computing_on": b.name, "changed": !already, "link": state]
            if state != "connected" {
                o["message"] = String(localized: "the window computes on “\(b.name)” and is still joining it: see macs")
            }
            if state.hasPrefix("refused") {
                finish(c, Response.failure("link", String(localized: "“\(b.name)” refused the session"), help: "silicontrol macs"))
                return
            }
            finish(c, o)
        }
    }

    /// **Until `done` holds**, read again at each change of what it reads (`Observations`), or until `limit`.
    private static func until(_ limit: Duration, _ done: @escaping @MainActor @Sendable () -> Bool) async {
        let watch = Task { @MainActor in
            for await d in Observations({ @MainActor in done() }) { if d { break } }
        }
        let timer = Task { try? await Task.sleep(for: limit); watch.cancel() }
        await watch.value
        timer.cancel()
    }

    // MARK: - The library

    /// Where this Mac's library is — never the mirror's copy of it, which does not follow a change — and what it holds, then
    /// `extra`: answered once its disk is read, off the main thread — a walk of its store, as long as that disk takes.
    private func answerLibrary(_ c: Connection, _ extra: [String: Any] = [:]) {
        let l = local.library, reachable = local.libraryReachable
        Task {
            let (volume, free, used) = await Task.detached(priority: .userInitiated) {
                (l.volumeName, l.freeSpace(), reachable ? l.occupancy().total : nil)
            }.value
            var o: [String: Any] = ["path": l.root.path, "elsewhere": l.isElsewhere, "reachable": reachable, "this_mac": l.local.path]
            if let volume { o["volume"] = volume }
            if let free { o["free_bytes"] = free }
            if let used { o["used_bytes"] = used }
            finish(c, ["ok": true, "library": o].merging(extra) { a, _ in a })
        }
    }

    /// **`library`**: where it is. **`library move DIR [--yes]`** is « Move Library… », **`home [--yes]`** « Move Back to This Mac »: the files copied
    /// and verified one by one, the old place emptied last. Without `--yes`, the answer says what would be copied and the room there is.
    /// **`open DIR`** is « Open Library… » (nothing moved), **`local`** « Use This Mac’s Library ». Refused as Settings greys them out — a render,
    /// an installation or the measure running (`busy`), the disk absent (`library_absent`) — and on a Mac followed (`remote`): the library
    /// is the lender’s there.
    func library(_ action: GestureOrder.LibraryAction, confirmed: Bool, cwd: String, _ c: Connection) throws {
        func blocked(moving: Bool) throws {
            if let mirror = app.mirror, moving {
                throw Refusal("remote", String(localized: "the library shown is that of “\(mirror.macName)”"), help: String(localized: "Render › Compute On › This Mac, then retry"))
            }
            if moving, let reason = app.libraryBlocker { throw Refusal("library_absent", reason, help: String(localized: "connect the disk, then retry")) }
            // Opened as Settings opens it: this Mac's, whatever the window shows.
            let free = moving ? app.managementPossible : local.libraryBusy == nil
            guard free else {
                throw Refusal("busy", String(localized: "a render or an installation is running"), help: "silicontrol wait, then retry")
            }
        }
        switch action {
        case .status:
            answerLibrary(c)
        case .open(let path):
            try blocked(moving: false)
            let url = URL(fileURLWithPath: absolute(path, cwd), isDirectory: true)
            if let p = local.openLibrary(at: url) { throw Refusal(p.code ?? "library", p.text) }
            answerLibrary(c)
        case .local:
            try blocked(moving: false)
            if let p = local.useLocalLibrary() { throw Refusal(p.code ?? "library", p.text) }
            answerLibrary(c)
        case .home, .move:
            try blocked(moving: true)
            let destination: URL
            if case .move(let path) = action {
                destination = LibraryMove.destination(in: URL(fileURLWithPath: absolute(path, cwd), isDirectory: true))
            } else {
                guard app.libraryIsElsewhere else { throw Refusal("library", String(localized: "the library is already on this Mac")) }
                destination = app.library.local
            }
            let plan: LibraryMove.Plan
            do { plan = try LibraryMove.plan(app.library, to: destination) } catch {
                let p = Problem(error)
                throw Refusal(p.code ?? "library", p.text)
            }
            var summary: [String: Any] = ["destination": destination.path, "files": plan.pending.count, "bytes": plan.bytes]
            if let room = plan.room { summary["free_bytes"] = room }
            guard confirmed else {
                summary["ok"] = true
                summary["dry_run"] = true
                summary["message"] = String(localized: "nothing was moved: add --yes to move it")
                finish(c, summary)
                return
            }
            let before = app.library.root.path
            app.problem = nil
            app.moveLibrary(to: destination)
            emit(c, ["type": "started", "destination": destination.path, "files": plan.pending.count, "bytes": plan.bytes])
            Task {
                var said = -1
                // Read again at each change of the move's journal (`Observations`), not on a clock.
                for await (moving, row) in Observations({ [app] in (app.libraryJob != nil, app.libraryJobJournal.last { $0.hasPrefix("⇢ ") }) }) {
                    guard moving, !c.broken else { break }
                    if let percent = row?.dropFirst(2).split(separator: " ").first.flatMap({ Int($0) }), percent != said {
                        said = percent
                        emit(c, ["type": "progress", "percent": percent])
                    }
                }
                if app.library.root.path == before {
                    // Stopped, or refused along the way: the library stays where it was.
                    let p = app.problem
                    finish(c, Response.failure(p?.code ?? "stopped", p?.text ?? String(localized: "the move was stopped: the library stays where it was")))
                    return
                }
                answerLibrary(c, ["moved": ["files": plan.pending.count, "bytes": plan.bytes]])
            }
        }
    }
}
