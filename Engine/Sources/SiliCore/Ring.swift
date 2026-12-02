import Foundation

/// **The weights B does not keep, read ahead into a ring of slots**: a task of its own reads
/// the n-th use of the ring into slot n mod `depth` as soon as use n − depth is released, while the loop computes on the
/// others; the loop takes a use only once it is read. What is read in what order is the loop's own (`order`), known
/// before it starts: the ring knows no model, and what is acquired must be what was read.
///
/// A slot is released when the last call that read it has completed (`Block.settled`, `Layers` a layer done): the reader never writes
/// a buffer the GPU may still read, and nothing but the arena holds what it reads (its staging is the arena's).
///
/// **What it costs is the conversion, not the disk** (measured 17/11 on the M1 Pro, a transformer block in W8A16, 172.8 MiB, over
/// 171 to 270 reads; the codes transposed on one core then, by NEON tiles on every core since 18/11, `Weights.read`):
/// the file 36 ms past the system's cache (5.0 GB/s), the codes transposed to `[in, out]` and the scales rounded 280 ms on one core, for ~540 ms of the GPU's on the block. Where a GPU computes a block in less than
/// the conversion takes, the ring falls behind: hence the conversion on every core; the file's codes written once
/// transposed would be the next answer — not measured.
///
/// **The weights kept go through the same reader**: read once into a place of their own, in the loop's order among the
/// ring's uses, while the loop computes on those already read — the arena is not filled before the first call.
///
/// **Two phases** (the ring's plan changes on the way): every use of the loop is resolved by the reader, kept or a slot.
/// Until the loop's `signal`, a group not kept from the start goes through the slots; past it, each use of a group that
/// may be kept (`keeps`: the cycle's) is asked of `keep` as it comes, and a group kept is read once more into a place
/// of its own (`place`), then read never again. A reader that waits for a slot decides again when the signal comes, or
/// when a slot is released. The loop waits for nothing new: `signal` is given, never waited for. Every wait — the
/// reader's for a slot, the loop's for a use, a peek's — suspends its task (`waiters`): none holds a thread.
public final class Ring: @unchecked Sendable {
    public let depth: Int
    private let slots: [[String: Placed]]
    private let once: [String], cycle: [String]
    /// The state's lock; every task that waits on the state, suspended (`waiters`).
    private let lock = NSLock()
    private let waiters: Waiters
    /// The ring's uses read and released; the slots never written yet.
    private var ringUses = 0, released = 0, unwritten: Int
    private var stopped = false, finished = false, signalled = false, peeking = true
    /// The loop's uses the ring holds, by their index in the loop's order: the ring use each is, and its group — until
    /// released (a use acquired stays, for `peek`).
    private var resolved: [Int: (use: Int, group: String)] = [:]
    /// The groups kept (from the start, or past the signal), their places; those read, in the order read.
    private var places: [String: [String: Placed]]
    private var read: Set<String> = []
    private var kept: [String] = []
    /// The groups kept past the signal so far (`kept` counts those from the start too).
    private var inFlight = 0
    private var failure: (any Error)?

    /// The reader's work, let go by the reader once it has finished (past its last use, or stopped): what it captures (the arena) is then held by nothing here.
    private var work: Work?
    private struct Work {
        let keeps: Set<String>
        let place: @Sendable (String) throws -> [String: Placed]
        let keep: @Sendable (String, Int) -> Bool
        let kept: @Sendable (Int) -> Void
        let fill: @Sendable (String, [String: Placed]) async throws -> Void
    }

    /// The loop's uses: each of `once` in turn, then `cycle` over and over — the order it acquires them in. `bound`:
    /// groups kept from the start, their places taken (read once, at their first use). `keeps`: the groups the reader may
    /// keep past the signal; `place(g)`, a kept group's own place, taken when kept; `keep(g, unwritten)`, whether to keep
    /// g now, the slots never written yet counted. `fill(g, place)`: g's weights read into place
    /// (`Weights.read`).
    public init(slots: [[String: Placed]], once: [String], cycle: [String], bound: [String: [String: Placed]] = [:], keeps: Set<String> = [],
                place: @escaping @Sendable (String) throws -> [String: Placed] = { g in preconditionFailure("\(g): no place") },
                keep: @escaping @Sendable (String, Int) -> Bool = { _, _ in false },
                kept onKeep: @escaping @Sendable (Int) -> Void = { _ in },
                fill: @escaping @Sendable (String, [String: Placed]) async throws -> Void) {
        depth = slots.count
        waiters = Waiters(lock)
        self.slots = slots
        (self.once, self.cycle) = (once, cycle)
        unwritten = slots.count
        places = bound
        let work = Work(keeps: keeps, place: place, keep: keep, kept: onKeep, fill: fill)
        self.work = work
        Task.detached(priority: .userInitiated) { [self] in await run(work) }
    }

    /// The group of the loop's use m, nil past the last.
    public func group(_ m: Int) -> String? {
        m < once.count ? once[m] : cycle.isEmpty ? nil : cycle[(m - once.count) % cycle.count]
    }

    private enum Decision { case skip, bound([String: Placed]), keep, ring(Int), stop }

    private func run(_ w: Work) async {
        defer { lock.withLock { finished = true; work = nil; changed() } }
        var m = 0
        while let g = group(m) {
            // Decided under the lock, the task suspended until there is a decision (a slot released, the signal).
            let decision: Decision = await waiters.until { [self] () -> Decision? in
                if stopped { return .stop }
                if read.contains(g) {
                    // A group read into its place: the loop finds it there (`acquire`). Past `once`, with every group of
                    // the cycle kept, nothing is left to read.
                    return m >= once.count && Set(cycle).isSubset(of: read) ? .stop : .skip
                }
                if let p = places[g] { return .bound(p) }
                if signalled && w.keeps.contains(g) && w.keep(g, unwritten) { return .keep }
                if ringUses - released < depth { return .ring(ringUses) }
                return nil
            }
            do {
                switch decision {
                case .stop: return
                case .skip: break
                case .bound(let p):
                    try await w.fill(g, p)
                    record { read.insert(g); kept.append(g) }
                case .keep:
                    let p = try w.place(g)
                    try await w.fill(g, p)
                    record { places[g] = p; read.insert(g); kept.append(g); inFlight += 1 }
                    w.kept(inFlight)
                case .ring(let n):
                    try await w.fill(g, slots[n % depth])
                    record {
                        if n < depth { unwritten -= 1 }
                        ringUses = n + 1
                        resolved[m] = (n, g)
                    }
                }
            } catch {
                lock.withLock { failure = error; changed() }
                return
            }
            m += 1
        }
    }

    /// A read's `then` done, under the lock, the waiters woken.
    private func record(then: () -> Void) {
        lock.withLock { then(); changed() }
    }

    /// The state changed, under the lock: the tasks that wait (the reader, the loop, a peek) woken.
    private func changed() { waiters.wake() }

    /// **The loop's use m, `group`'s, once read** (suspended until then): a slot the reader read it into (its ring use,
    /// to `release`), or the group's own place.
    public func acquire(_ m: Int, _ group: String) async throws -> (weights: [String: Placed], use: Int?) {
        // Checked as it is asked, not once read: a use out of the loop's order matches no read whether its group rides the
        // ring or was read into its own place, and the loop would wait for it with nothing running.
        precondition(self.group(m) == group, "the loop's use \(m) is \(self.group(m) ?? "past its end")'s, not \(group)'s")
        return try await waiters.until { [self] () throws -> (weights: [String: Placed], use: Int?)? in
            if let failure { throw failure }
            if let r = resolved[m] { return (slots[r.use % depth], r.use) }
            if read.contains(group) { return (places[group]!, nil) }
            precondition(!finished, "\(group): the loop's use \(m), past what the reader read")
            return nil
        }
    }

    /// **The loop's use m's weights, once read, left for the loop to acquire** (waits for them): the slot the reader read
    /// it into — not written again before the loop releases use m —, or the group's own place. Nil past the loop's last
    /// use, or once the ring stops or `stopPeeking` is called: a peek never outlives the arena.
    public func peek(_ m: Int) async -> [String: Placed]? {
        enum Peeked { case weights([String: Placed]), none }
        let peeked: Peeked = await waiters.until { [self] () -> Peeked? in
            if failure != nil || stopped || !peeking { return Peeked.none }
            // Acquired and released already: its slot may hold another use's weights.
            if let r = resolved[m] { return r.use >= released ? .weights(slots[r.use % depth]) : Peeked.none }
            guard let g = group(m) else { return Peeked.none }
            if read.contains(g) { return .weights(places[g]!) }
            return finished ? Peeked.none : nil
        }
        if case .weights(let w) = peeked { return w }
        return nil
    }

    /// Every peek under way returns nil, and none waits again.
    public func stopPeeking() {
        lock.withLock { peeking = false; changed() }
    }

    /// **The signal**: what Core AI holds has been read (`Stage.signal`); from now on the reader may keep. Given, never
    /// waited for.
    public func signal() {
        lock.withLock { signalled = true; changed() }
    }

    /// The policy may say otherwise now (a reading changed): a reader waiting for a slot decides again.
    public func wake() {
        lock.withLock { changed() }
    }

    /// Ring use n done: its slot may take the use `depth` after it.
    public func release(_ n: Int) {
        lock.withLock {
            released = max(released, n + 1)
            resolved = resolved.filter { $0.value.use >= released }
            changed()
        }
    }

    /// **The reader stopped, unwaited**: a read under way finishes first, then the reader lets go of what it holds (the
    /// arena its `fill` writes into).
    public func halt() {
        lock.withLock { stopped = true; changed() }
    }

    /// **The reader stopped, and waited for** (suspended): past it, nothing the reader holds is held by it.
    public func stop() async {
        halt()
        await waiters.until { [self] in finished }
    }

    /// **Whether the reader may still keep a group in flight**: one it may keep (`keeps`) never read into a place of its
    /// own, while it reads.
    public var deciding: Bool {
        lock.withLock {
            guard let w = work, !finished, !stopped else { return false }
            return !w.keeps.isSubset(of: read)
        }
    }

    /// The groups kept so far, in the order read.
    public var keptGroups: [String] {
        lock.withLock { kept }
    }
}
