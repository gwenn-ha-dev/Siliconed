/// **The worker's preparations queued, and the keys they left ready** (`WorkerServer`): what the form's last
/// preparation left to run, then the others', each piece with its key (`RenderOrder.preparationKey`) and its place
/// among the key's. A key is ready when its last piece ends with every piece of it run since the last erasure: a piece
/// that failed, a form's preparation that took the place of the one before (its pieces left dropped, its places never
/// reach the last), an erasure since it was queued, each leaves the key to the render, which prepares it itself.
/// `Piece` is the engine's `Preparation`; `ordered` its order (`Preparation.ordered`).
package struct PreparationQueue<Piece> {
    /// **A piece queued, and what it is for**: its key's model and size, its place among the key's (from 1), the
    /// erasures before it was queued.
    package struct Queued {
        package let piece: Piece
        package let model, version: String
        package let width, height, at, of: Int
        package let key: String
        let erasures: Int
    }

    private var pending: [Queued] = [], background: [Queued] = []
    private var ready: Set<String> = [], failed: Set<String> = [], erasures = 0
    /// The models whose background preparation ran a piece that failed, or one queued before an erasure: not whole.
    private var spoiled: Set<String> = []
    private let ordered: ([Piece]) -> [Piece]

    package init(ordered: @escaping ([Piece]) -> [Piece]) { self.ordered = ordered }

    package var isEmpty: Bool { pending.isEmpty && background.isEmpty }

    /// **A key to prepare**: its pieces, its key, its model and size.
    package struct Planned {
        package let pieces: [Piece]
        package let key: String
        package let model, version: String
        package let width, height: Int
        package init(pieces: [Piece], key: String, model: String, version: String, width: Int, height: Int) {
            (self.pieces, self.key, self.model, self.version, self.width, self.height) = (pieces, key, model, version, width, height)
        }
    }

    /// **Keys' pieces queued, key after key**: the form's in place of what its last left, the others after theirs.
    package mutating func plan(_ keys: [Planned], background later: Bool) {
        let all = keys.flatMap { k in
            k.pieces.enumerated().map {
                Queued(piece: $1, model: k.model, version: k.version, width: k.width, height: k.height, at: $0 + 1, of: k.pieces.count, key: k.key,
                       erasures: erasures)
            }
        }
        for k in keys { failed.remove(k.key) }
        if later { background += all } else { pending = all }
    }

    /// **The next piece**, the form's first; the models queued after it (each once, a model met again for another key
    /// named again); whether it is the form's.
    package mutating func take() -> (next: Queued, after: [String], form: Bool)? {
        let form = !pending.isEmpty
        guard let next = form ? pending.removeFirst() : background.isEmpty ? nil : background.removeFirst() else { return nil }
        var after: [String] = []
        for q in pending + background where q.model != next.model || q.at == 1 { if after.last != q.model { after.append(q.model) } }
        return (next, after, form)
    }

    /// **A piece ended**: what it gave to run after it (a format measured: its block's preparation in that format) put
    /// among what is left of its key, in the order a preparation runs, the key's places counted again; its key ready if
    /// it was the last of them all run. **Whether the background's preparation of its model ended whole**: a piece of the
    /// background, the last of its model, none of them failed nor queued before an erasure (`CoreAI.markPrepared` on
    /// it): a model marked with a function missing never prepared again until the next update, its first render
    /// compiling it (05/12/2026, an erasure during a preparation: `failedToSpecialize`, the model marked).
    @discardableResult
    package mutating func ended(_ done: Queued, form: Bool, more: [Piece], failed failure: Bool) -> Bool {
        if failure { failed.insert(done.key) }
        if !form, failure || done.erasures != erasures { spoiled.insert(done.model) }
        if !more.isEmpty {
            func following(_ queue: [Queued]) -> [Queued] {
                let same = queue.prefix { $0.key == done.key && $0.of == done.of }
                let pieces = ordered(more + same.map(\.piece)), of = done.of + more.count
                return pieces.enumerated().map {
                    Queued(piece: $1, model: done.model, version: done.version, width: done.width, height: done.height, at: done.at + 1 + $0, of: of,
                           key: done.key, erasures: done.erasures)
                } + queue.dropFirst(same.count)
            }
            if form { pending = following(pending) } else { background = following(background) }
        } else if done.at == done.of, done.erasures == erasures, !failed.contains(done.key) {
            ready.insert(done.key)
        }
        guard !form, !background.contains(where: { $0.model == done.model }) else { return false }
        return spoiled.remove(done.model) == nil
    }

    package func isReady(_ key: String) -> Bool { ready.contains(key) }

    /// A key a render prepared itself, every piece run.
    package mutating func readied(_ key: String) { ready.insert(key) }

    /// **The compilations erased**: no key is ready, and the pieces queued before prepare none.
    package mutating func erase() {
        ready.removeAll()
        failed.removeAll()
        erasures += 1
    }
}
