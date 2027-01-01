/// **The worker's preparations queued, and the keys they left ready** (`WorkerServer`): what the form's last
/// preparation left to run, then the others', each piece with its key (`RenderOrder.preparationKey`) and its place
/// among the key's. A key is ready when its last piece ends with every piece of it run since the last erasure: a piece
/// that failed, a form's preparation that took the place of the one before (its pieces left dropped, its places never
/// reach the last), an erasure since it was queued, each leaves the key to the render, which prepares it itself.
/// `Piece` is the engine's `Preparation`; `ordered` its order (`Preparation.ordered`), `together` how many of a key's
/// next pieces run side by side (`Preparation.front`).
package struct PreparationQueue<Piece> {
    /// **A piece queued, and what it is for**: its key's model and size, its place among the key's (from 1), the
    /// erasures before it was queued.
    package struct Queued {
        package let piece: Piece
        package let model, version: String
        package let width, height, at, of: Int
        package let key: String
        let erasures: Int
        /// The same at another place of its key.
        func at(_ place: Int) -> Queued {
            Queued(piece: piece, model: model, version: version, width: width, height: height, at: place, of: of, key: key, erasures: erasures)
        }
    }

    private var pending: [Queued] = [], background: [Queued] = []
    private var ready: Set<String> = [], failed: Set<String> = [], erasures = 0
    /// The models whose background preparation ran a piece that failed, or one queued before an erasure: not whole.
    private var spoiled: Set<String> = []
    private var plans = 0
    private let ordered: ([Piece]) -> [Piece], together: ([Piece]) -> Int

    package init(ordered: @escaping ([Piece]) -> [Piece], together: @escaping ([Piece]) -> Int) { (self.ordered, self.together) = (ordered, together) }

    package var isEmpty: Bool { pending.isEmpty && background.isEmpty }
    /// Every piece queued, the form's first.
    package var waiting: [Piece] { (pending + background).map(\.piece) }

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
        if later { background += all } else { (pending, plans) = (all, plans + 1) }
    }

    /// **What runs next, side by side** (`Preparation.front`): the first piece and those of its key that may run beside
    /// it; the models queued after it; whether it is the form's.
    package struct Front {
        package let queued: [Queued]
        package let after: [String]
        package let form: Bool
        /// The form's preparations planned before it was taken: one planned since drops what is left of it.
        let plans: Int
        package var pieces: [Piece] { queued.map(\.piece) }
    }

    /// What a piece of a front gave: what is to run after it (a format measured), or that it failed.
    package enum Outcome {
        case gave([Piece])
        case failed
    }

    /// **The next front**, the form's first; the models queued after it (each once, a model met again for another key
    /// named again).
    package mutating func take() -> Front? {
        let form = !pending.isEmpty, queue = form ? pending : background
        guard let first = queue.first else { return nil }
        let same = queue.prefix { $0.key == first.key && $0.of == first.of }.map(\.piece)
        let front = Array(queue.prefix(max(1, min(together(same), same.count))))
        if form { pending.removeFirst(front.count) } else { background.removeFirst(front.count) }
        var after: [String] = []
        for q in pending + background where q.model != first.model || q.at == 1 { if after.last != q.model { after.append(q.model) } }
        return Front(queued: front, after: after, form: form, plans: plans)
    }

    /// **A front ended**: `ran`, what each piece that began gave, by its place in it. Those that did not (a call came)
    /// go back before what is left of their key, counted after those that ran — unless the form was planned again since.
    /// What a piece gave to run after it (a format measured: its block's preparation in that format) is put among what is
    /// left of its key, in the order a preparation runs, the key's places counted again; its key ready if its last place
    /// ended, every piece of it run. **Whether the background's preparation of its model ended whole**: the last of its
    /// model, none of its pieces failed nor queued before an erasure (`CoreAI.markPrepared` on
    /// it): a model marked with a function missing never prepared again until the next update, its first render
    /// compiling it (an erasure during a preparation: `failedToSpecialize`, the model marked).
    @discardableResult
    package mutating func ended(_ front: Front, _ ran: [Int: Outcome]) -> Bool {
        let begun = front.queued.indices.filter { ran[$0] != nil }, left = front.queued.indices.filter { ran[$0] == nil }
        let base = front.queued[0].at
        let back = left.enumerated().map { front.queued[$1].at(base + begun.count + $0) }
        if !front.form { background = back + background } else if front.plans == plans { pending = back + pending }
        guard !begun.isEmpty else { return false }
        for (n, i) in begun.enumerated() { ended(front.queued[i].at(base + n), form: front.form, ran[i]!) }
        let model = front.queued[0].model
        guard !front.form, !background.contains(where: { $0.model == model }) else { return false }
        return spoiled.remove(model) == nil
    }

    private mutating func ended(_ done: Queued, form: Bool, _ outcome: Outcome) {
        var more: [Piece] = [], failure = false
        switch outcome {
        case .gave(let pieces): more = pieces
        case .failed: failure = true
        }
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
