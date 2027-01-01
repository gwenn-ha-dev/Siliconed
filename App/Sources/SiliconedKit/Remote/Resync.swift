import Foundation

/// **What a lending Mac still holds for a client, said once at each join** — the history and the jobs
/// as the client must have them. A joined Mac is sent what it does not hold (its `Seen` starts from what
/// it said it holds, `RemoteResume`); this is the half that removal needs: an image deleted, or a job forgotten, while the
/// link was cut is not in these lists, and the client drops it.
package struct RemoteSync: Codable, Equatable, Sendable {
    /// The `i` ordinals of the client's images in the history.
    package var entries: [Int]
    /// The `t` ordinals of the client's jobs the lender knows: running, waiting, or ended in its session.
    /// Their ends are sent again after the images; a job of the client's that is in none of them is lost.
    package var jobs: [Int]
    package init(entries: [Int], jobs: [Int]) { self.entries = entries; self.jobs = jobs }
}

/// **The images a borrower holds, readable from the link's queue** (`RemoteLink.resume`): the owner keeps
/// it up to date from the main actor, the link reads it when it joins. A lock between the two.
package final class HeldImages: @unchecked Sendable {
    private let lock = NSLock()
    private var ordinals: Set<Int> = []
    package init() {}
    package func set(_ new: Set<Int>) { lock.withLock { ordinals = new } }
    package var sorted: [Int] { lock.withLock { ordinals.sorted() } }
}

/// **What a lender sends again at a join**, given what the borrower says it holds. Pure, so that it is tested:
/// the ordinals the borrower names are trusted only if they were numbered by this very launch, and only
/// those the lender still has (the others are removed by the join's `synced`).
package enum RemoteResume {
    package static func alreadyHeld(by theirs: Hello, launch: UInt64?, lenderHas ordinals: Set<Int>) -> Set<Int> {
        guard let held = theirs.held, let launch, held.launch == launch else { return [] }
        return Set(held.entries).intersection(ordinals)
    }
}

/// **The images a client removed, kept until it leaves** — in the lending Mac's memory only, never on
/// disk (the session is incognito): « Undo » asks them back by ordinal. Bounded by whole removals, the oldest forgotten
/// first: a removal comes back entire or not at all, and the last one always does, whatever it weighs — it was in the
/// history a moment before.
package struct SessionTrash<Item> {
    /// How many removals are kept, and the bytes past which the older ones go.
    package let removals: Int, bytes: Int
    /// The oldest first.
    private var kept: [[Int: (item: Item, bytes: Int)]] = []

    package init(removals: Int = 64, bytes: Int = 1 << 30) { self.removals = removals; self.bytes = bytes }

    /// One removal: its items by ordinal, `weight` the bytes each holds.
    package mutating func put(_ items: [Int: Item], weight: (Item) -> Int) {
        guard !items.isEmpty else { return }
        _ = take(Array(items.keys))
        kept.append(items.mapValues { ($0, weight($0)) })
        var held = kept.reduce(0) { $0 + $1.values.reduce(0) { $0 + $1.bytes } }
        while kept.count > 1, kept.count > removals || held > bytes {
            held -= kept.removeFirst().values.reduce(0) { $0 + $1.bytes }
        }
    }

    /// The items still held among `ordinals`, taken out of the trash.
    package mutating func take(_ ordinals: [Int]) -> [Int: Item] {
        var out: [Int: Item] = [:]
        for k in kept.indices {
            for o in ordinals { if let i = kept[k].removeValue(forKey: o) { out[o] = i.item } }
        }
        kept.removeAll(where: \.isEmpty)
        return out
    }
}
