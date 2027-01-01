// `AppState` as a mirror: a removal undone, and what the other Mac still holds after a cut.

import AppKit
import Foundation
import ImageIO
import SiliconedKit

extension UndoManager.UserInfoKey {
    /// A step the other Mac takes: it needs the link.
    static let otherMac = UndoManager.UserInfoKey(rawValue: "otherMac")
}

extension AppState {
    /// A removal in a mirror, asked of the other Mac, which keeps the images in its session trash; « Undo »
    /// asks them back and « Redo » removes them again. After the switch back to this Mac the undo is vain. Lost with the
    /// link (`tell`), it is said and registers nothing.
    func removeRemotely(_ ordinals: [Int]) {
        guard !ordinals.isEmpty, tell(.deleteImages(ordinals)) else { return }
        registerOtherMacs(Self.removalName(ordinals)) { $0.restoreRemotely(ordinals) }
    }

    /// The link down (`tell` says it), the step undone has left the stack with nothing brought back: put back on it, for when
    /// the link returns.
    private func restoreRemotely(_ ordinals: [Int]) {
        guard tell(.restoreImages(ordinals)) else {
            Task { @MainActor in
                undoManager?.beginUndoGrouping()
                registerOtherMacs(Self.removalName(ordinals)) { $0.restoreRemotely(ordinals) }
                undoManager?.endUndoGrouping()
            }
            return
        }
        registerOtherMacs(Self.removalName(ordinals)) { $0.removeRemotely(ordinals) }
    }

    private static func removalName(_ ordinals: [Int]) -> String {
        ordinals.count == 1 ? String(localized: "Remove Image") : String(localized: "Remove \(ordinals.count) Images")
    }

    private func registerOtherMacs(_ name: String, _ step: @escaping @MainActor (AppState) -> Void) {
        undoManager?.registerUndo(withTarget: self) { app in MainActor.assumeIsolated { step(app) } }
        undoManager?.setActionName(name)
        undoManager?.setActionUserInfoValue(true, forKey: .otherMac)
    }

    /// An image the other Mac made from a crop asked here: undone by removing it, like any removal.
    func registerRemoteUndo(of ordinal: Int, name: String) {
        registerOtherMacs(name) { $0.removeRemotely([ordinal]) }
    }

    /// The link was cut: what is in flight is noted, for `settle`.
    func noteCut() {
        guard let link = mirror else { return }
        let held = Set(link.endings.map(\.ordinal))
        let jobs = Set(link.jobs.keys.filter { completed[$0] == nil && !held.contains($0) })
        let requests = Set(link.waiters.keys).union(link.requested.keys)
        // Lost again before the join's `synced` came: what the first cut noted is still in flight, and what
        // was asked in between too.
        if let before = link.cut { link.cut = (before.jobs.union(jobs), before.requests.union(requests)) }
        else { link.cut = (jobs, requests) }
    }

    /// **The other Mac was started again**: its history is gone and it numbers from 1. The images here are the last copies:
    /// they stay, out of its numbers — 0 for the newest, then down, so that whatever it makes next stands before them — and
    /// what named its images by number names them no more. A removal to undo was in its trash, gone too.
    func keepImages() {
        guard let link = mirror else { return }
        undoManager?.removeAllActions(withTarget: self)
        forgetRemovals()
        for i in history.indices { history[i].leaveItsMac() }
        numberKept()
        for i in inputs.indices { inputs[i].shown.forgetTheOtherMac() }
        link.entries = [:]
        link.restarts += 1
        link.cropsAsked = 0
        lastImage = 0
        loadCompared()
    }

    /// An image that was being decoded as its Mac was started again: the newest of those kept.
    func keep(_ entry: Entry) {
        var entry = entry
        entry.leaveItsMac()
        history.insert(entry, at: history.firstIndex { $0.isHereAlone } ?? history.count)
        numberKept()
        saveIfAsked(entry)
    }

    /// **Images another Mac no longer has, taken into this Mac's history** as the window leaves it: numbered here, the
    /// newest of the history, none shown. What of them was saved stays said saved.
    func adopt(_ entries: [Entry], saved known: Set<Entry.ID>) {
        saved.formUnion(known.intersection(entries.map(\.id)))
        for var entry in entries.reversed() {
            lastImage += 1
            entry.ordinal = lastImage
            history.insert(entry, at: 0)
        }
    }

    /// Why the other Mac cannot enlarge or crop an image this window alone still holds; `nil` for any other.
    func hereAloneRefusal(_ entry: Entry) -> String? {
        guard let mirror, entry.isHereAlone else { return nil }
        return String(localized: "“\(mirror.macName)” no longer has this image: it was started again")
    }

    private func numberKept() {
        var n = 0
        for i in history.indices where history[i].isHereAlone { history[i].ordinal = n; n -= 1 }
    }

    /// **The other Mac's word on what it still holds of ours**, at each join: the history and the jobs are
    /// exactly those, but for the images it lost by being started again (`keepImages`). An image or an end it does not list is dropped; a render or a job from before the
    /// cut that it does not know is over — said, so that no `wait` hangs.
    func settle(_ s: RemoteSync) {
        guard let link = mirror else { return }
        let keep = Set(s.entries)
        let stale = Set(history.lazy.filter { !$0.isHereAlone }.map(\.ordinal)).union(link.entries.keys).subtracting(keep).sorted()
        if !stale.isEmpty {
            receive(.removed(stale))
            for o in stale { link.entries[o] = nil }
        }
        // Ends waiting for an image that is gone would wait for ever.
        link.endings = link.endings.map { var e = $0; e.images = e.images.filter(keep.contains); return e }
        let known = Set(s.jobs)
        var lostRender: String?
        if let cut = link.cut {
            let lost = Problem(String(localized: "“\(link.macName)” no longer knows this render."))
            let held = Set(link.endings.map(\.ordinal))
            for o in cut.jobs.sorted() where !known.contains(o) && completed[o] == nil && !held.contains(o) {
                guard let job = link.jobs[o] else { continue }
                problem = lost; lostRender = lost.text
                complete(job, .failed(lost))
            }
            for r in cut.requests.sorted() {
                link.requested[r] = nil
                link.waiters.removeValue(forKey: r)?(.refused(.text(lost.text)))
            }
        }
        link.cut = nil
        // The lender restarted: it numbers from 1 again, so the jobs and ends kept under the old numbers
        // would be taken for the new ones (a job shown with another's prompt, an end swallowed).
        if link.restarted {
            link.restarted = false
            link.jobs = [:]; link.grids = [:]; link.endings = []; link.unreadable = []
            series = [:]; gridCells = [:]; shownSeries = nil
            forgetCompletedJobs()
            if !history.isEmpty {
                problem = Problem(String(localized: "“\(link.macName)” was started again: the images it had made are only in this window now. Save those you want to keep."),
                                  suggestion: lostRender)
            }
        }
        endHeld()
    }
}
