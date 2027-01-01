import Foundation

/// **What the stages let go leave behind, waited for only where it changes something.** A stage let go gives its heap
/// back within 0.05 to 0.5 s, then 100 to 160 MiB of Core AI's or Metal's 1 to 2 s after (the M1 Pro); a
/// wait for it at each close, 2 s at most, before the next stage is planned costs 0.6 to 2.0 s at each close of a chain
/// of stages, 2.0 at a transformer's (the M1 Pro, the trace). So `close` waits for nothing and says where the
/// process comes back to (`rested`); the next stage is planned on the footprint now, what trails included — its P the
/// higher by it, never the lower: what trails only leaves — and waits only where that changes its plan (another form,
/// or a refusal, than on the rest), or where its functions were never read on this Mac: a stage's reading is the
/// footprint past its floor, short by what leaves meanwhile, and a reading is kept at its largest (`ThisMac.keep`), so
/// a short one does no harm only where one was kept before it. A stage planned on what trails keeps no first reading
/// nor first reserve (`Opening.trailing`, `keep`): a function met in flight is read at a later run.
extension Stage {
    /// Under `restLock`: the footprint the process comes back to once what the last stage let go has left — the
    /// process's before it allocated (not the least of every stage's: a floor grown since, a stage still open, would make
    /// every opening wait its 2 s); nil, nothing let go is awaited.
    nonisolated(unsafe) private static var resting: Int?
    private static let restLock = NSLock()

    /// Under `restLock`: **the closes of blocks let go unclosed** (`Block.deinit`: a client's work cancelled or failed past
    /// the block's opening, a client that drops a block behind its next stage), still running, by their number.
    nonisolated(unsafe) private static var lettingGo: [Int: Task<Void, Never>] = [:]
    nonisolated(unsafe) private static var letGo = 0

    /// **A stage let go unclosed, closed by a task of its own that the next plan waits for** (`planned`): a `deinit`
    /// cannot wait, and a stage planned while that close is under way would read the footprint with the whole of the
    /// other's arena and ring in it — a refusal, or a sober height, under a small B (a client's second block
    /// opened on a floor of 13.8 GiB, the first one's, at the mini).
    static func close(letGo close: @escaping @Sendable () async -> Void) {
        restLock.withLock {
            letGo += 1
            let n = letGo
            lettingGo[n] = Task {
                await close()
                _ = restLock.withLock { lettingGo.removeValue(forKey: n) }
            }
        }
    }

    /// **The wait for the closes of the stages let go unclosed** (`close(letGo:)`), those that began before it; its
    /// seconds.
    static func awaitLetGo() async -> Double {
        let t = DispatchTime.now().uptimeNanoseconds
        for task in restLock.withLock({ Array(lettingGo.values) }) { await task.value }
        return Functions.seconds(since: t)
    }

    /// A stage let go, opened over `before`: the process comes back there.
    static func rested(on before: Int) { restLock.withLock { resting = before } }

    static func shiftRest(by bytes: Int) { restLock.withLock { resting = resting.map { $0 + bytes } } }

    /// **The floor a judgment of what comes later takes** (an admission before the computation whose result the stage
    /// reads, a preparation): the footprint the process comes back to, or the footprint now,
    /// less what is let go where a stage needs its room (`Spare`).
    public static func restingFloor() -> Int {
        let now = Memory.floor()
        return min(now, restLock.withLock { resting } ?? now) - Spare.bytes
    }

    /// **The wait for what the stages let go**: until the footprint is back within `margin` of the rest, 2 s at most;
    /// past them, what is left lies in the floors that follow. What it left, against the rest.
    @discardableResult
    public static func settle() async -> Settled {
        let t = DispatchTime.now().uptimeNanoseconds
        var f = Memory.footprint()
        let rest = restLock.withLock { resting } ?? f
        while f > rest + margin && Functions.seconds(since: t) < 2 {
            try? await Task.sleep(for: .milliseconds(2))
            f = Memory.footprint()
        }
        restLock.withLock { resting = nil }
        return Settled(footprint: f, before: rest, seconds: Functions.seconds(since: t), alive: Arena.alive, held: Arena.lingering)
    }

    /// **How a stage was opened** (`planned`): when its planning began, the seconds it waited for what the stages
    /// before it let go, whether its floor holds what trails of them.
    public struct Opening: Sendable {
        public var start: UInt64?
        public var waited = 0.0
        public var trailing = false
        /// Opened beside a stage that runs (`beside`); the seconds it waited for that stage to open (`Ahead`), and for the
        /// close of the one it could not go beside.
        public var beside: Pairing?
        public var ahead = 0.0, after = 0.0
        /// **The path `planned` took to its plan, said by the trace**: no rest kept, the footprint back within the margin
        /// of the rest, planned on what trails, or the wait — with the footprint and the rest it judged.
        public var path: String?
        /// **Planned on what trails, the rest it was judged against** (`planned`): where the process comes back to once
        /// what trails has left, which the stage hands on at its close (`Stage.rest`) — not its footprint at its opening,
        /// which holds what trails.
        public var rested: Int?
        public init() {}
    }

    /// **The plan a stage opens on, and the wait only where it changes something**: `plan` chooses on a floor (the
    /// client's forms judged there, `Plan.on`, `choose`); called on the footprint now, and where what the stages before
    /// let go still trails, on the rest too: the same choice and functions read on this Mac, the plan on now, no wait;
    /// else the wait (`settle`), then the plan on the footprint it leaves.
    public static func planned<T>(measured: ThisMac = .current, _ plan: (_ floor: Int) throws -> (T, Plan)) async throws -> (value: T, plan: Plan, opening: Opening) {
        var opening = Opening()
        opening.start = DispatchTime.now().uptimeNanoseconds
        // Opened ahead (`Ahead`): beside the stage the client said, where B holds them both (`beside`); else after it.
        if let ahead = Self.ahead {
            let t = DispatchTime.now().uptimeNanoseconds
            let said = try await ahead.wait()
            opening.ahead = Functions.seconds(since: t)
            switch said {
            case .stage(let w):
                if let running = w.stage { makeRoom(on: running.before, measured: measured, plan) }
                if let running = w.stage, let b = running.besideSparing(measured: measured, plan) {
                    opening.beside = Pairing(running)
                    opening.trailing = true
                    return (b.value, b.plan, opening)
                }
                opening.after = await awaitClose([w])
            case .after(let all):
                opening.after = await awaitClose(all)
            case .alone:
                break
            }
        }
        // A block let go unclosed is closed first: its footprint is no floor of this stage.
        opening.waited = await awaitLetGo()
        makeRoom(on: restingFloor() + Spare.bytes, measured: measured, plan)
        let now = Memory.floor()
        func path(_ what: String, rest: Int?) -> String {
            String(format: "%@ (footprint %.2f GiB, rest %@)", what, Double(now) / 1_073_741_824,
                   rest.map { String(format: "%.2f GiB", Double($0) / 1_073_741_824) } ?? "none")
        }
        let resting = restLock.withLock { Self.resting }
        guard let rest = resting, now > rest + margin else {
            opening.path = path(resting == nil ? "no rest kept" : "back within the margin", rest: resting)
            restLock.withLock { Self.resting = nil }
            let (v, p) = try plan(now)
            return (v, p, opening)
        }
        if let a = try? plan(now), let b = try? plan(rest), !waits(now: a.1, rested: b.1, measured: measured) {
            opening.trailing = true
            opening.rested = rest
            opening.path = path("on what trails", rest: rest)
            return (a.0, a.1, opening)
        }
        opening.path = path("waited", rest: rest)
        opening.waited += await settle().seconds
        let (v, p) = try plan(Memory.floor())
        return (v, p, opening)
    }

    /// **Whether a stage planned on what trails waits for it**: where on the rest it would take other functions (a
    /// taller form), or where these were never read on this Mac (their first reading taken clear).
    static func waits(now: Plan, rested: Plan, measured: ThisMac) -> Bool {
        let key = Self.key(now.declaration)
        guard key == Self.key(rested.declaration), let r = measured.reading(key, budget: now.budget) else { return true }
        return r < 0
    }
}
