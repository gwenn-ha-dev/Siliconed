import Synchronization

/// **What a client would like back later and can do without**: values kept in the process past the run that made them, the
/// first thing let go where a stage needs their room. Never counted against an admission (`Stage.restingFloor`), never the
/// reason a stage keeps a weight less, takes a lower form or opens later (`Stage.makeRoom`).
///
/// Kept, taken back or let go while stages are open, its bytes come into their floors or leave them (`Stage.shift`): in a
/// stage's share, they would be read as Core AI's and kept as its reading on this Mac.
public enum Spare {
    private struct Item: Sendable { let key: String, bytes: Int, value: any Sendable }
    /// The last kept first.
    private static let items = Mutex<[Item]>([])

    /// **Whether the stages opened here are those what is spare was kept for**: it goes only where one of them would be refused
    /// beside it, not where it costs a weight kept. A model run twice under two instructions let the first go to keep one more
    /// group of its weights, and read it again whole at the next run (the M5 Pro under B = 6 GiB).
    @TaskLocal public static var serves = false

    /// The bytes it holds.
    public static var bytes: Int { items.withLock { $0.reduce(0) { $0 + $1.bytes } } }

    public static func holds(_ key: String) -> Bool { items.withLock { $0.contains { $0.key == key } } }

    /// **`make`'s value, of `bytes`, kept under `key`**, the last `most` kept.
    public static func keep(_ key: String, bytes: Int, most: Int, _ make: () -> some Sendable) {
        letGo { $0.key == key }
        Stage.shift(by: bytes)
        let item = Item(key: key, bytes: bytes, value: make())
        items.withLock { $0.insert(item, at: 0) }
        let last = items.withLock { Set($0.prefix(most).map(\.key)) }
        letGo { !last.contains($0.key) }
    }

    /// **The value under `key`, its caller's from now on**: no longer spare, its bytes in the floors that hold them until the
    /// caller says it let them go (`Stage.shift`).
    public static func take<Value: Sendable>(_ key: String, as: Value.Type = Value.self) -> Value? {
        items.withLock { all in
            guard let i = all.firstIndex(where: { $0.key == key }), let value = all[i].value as? Value else { return nil }
            all.remove(at: i)
            return value
        }
    }

    /// **All of it let go**, its memory back before it returns.
    public static func letGo() { letGo { _ in true } }

    private static func letGo(where gone: (Item) -> Bool) {
        // Out of the lock, then freed: the last reference is this one.
        var left = items.withLock { all -> [Item] in
            let left = all.filter(gone)
            all.removeAll(where: gone)
            return left
        }
        guard !left.isEmpty else { return }
        let bytes = left.reduce(0) { $0 + $1.bytes }
        left = []
        Memory.returnFreed()
        Stage.shift(by: -bytes)
    }
}

extension Stage {
    /// **Bytes the client took or gave back that no stage holds**: in the floors of the stages open now and the rest the
    /// process comes back to, `bytes` more (or less).
    public static func shift(by bytes: Int) {
        for w in livesLock.withLock({ Array(lives.values) }) { w.stage?.shifted.add(bytes, ordering: .relaxed) }
        shiftRest(by: bytes)
    }

    /// **Whether a stage leaves what is spare where it is** (`held` its plan on a floor that holds it, `clear` on one that
    /// does not): the same functions, and every group of its cycle kept beside what
    /// they hold and what kept groups leave clear (`keeps`'s rule at its end). Never read on this Mac, or a part timed that
    /// keeps no reading (`Declaration.keepsReadings`), they are counted at `unread`; stopped by the fuse, it is let go.
    static func leaves(held: Plan, clear: Plan, measured: ThisMac) -> Bool {
        let key = Self.key(held.declaration)
        guard key == Self.key(clear.declaration), held.kept == clear.kept, held.depth == clear.depth,
              case let share = held.declaration.functions.isEmpty ? 0 : measured.reading(key, budget: held.budget) ?? unread, share >= 0 else { return false }
        let kept = Set(held.kept)
        let riding = held.depth == 0 ? 0 : Set(held.declaration.cycle).subtracting(kept).filter(held.sizes.rides)
            .reduce(0) { $0 + Arena.allocation(bytes: held.sizes.groups[$1]!) }
        return held.p + riding + share + max(keepClear, share / 20) <= held.budget
    }

    /// **What functions never read are counted at beside what is spare**: more than any reading so far, 1.3 GiB at most over
    /// the M5 Pro's.
    static let unread = 2 << 30

    /// **What is spare let go where the stage `plan` chooses needs its room** (`leaves`; `Spare.serves`: where
    /// it is refused beside it), or macOS is short of memory;
    /// `floor`, where the process is once the stages before gave back what they took, holds it.
    static func makeRoom<T>(on floor: Int, measured: ThisMac, _ plan: (_ floor: Int) throws -> (T, Plan)) {
        let spare = Spare.bytes
        guard spare > 0 else { return }
        if !Memory.pressed, let held = try? plan(floor), let clear = try? plan(floor - spare),
           Spare.serves || leaves(held: held.1, clear: clear.1, measured: measured) { return }
        Spare.letGo()
    }
}
