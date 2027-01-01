import Foundation
import Metal
@testable import SiliCore
import SQLite3
import Testing

/// **A stage's plan, on declarations written by hand**: a file of five groups that lay out alike (one used once, four in
/// the cycle), a resident, tensors in the heap, apart and on a surface, two functions (P counts no share of theirs).
/// Every number below is counted by hand from the pages each tensor takes (16 KiB on Apple silicon).
@Suite struct StagePlans {
    static let page = 16384
    static let floor = 100 << 20
    /// A group: one f32 `[1024, 16]` read as f16 (32 KiB in the arena, 64 KiB of staging); the resident f32 `[4096]`.
    static let file: SafeTensors = {
        let group = [UInt8](repeating: 0, count: 1024 * 16 * 4)
        var tensors: [(String, String, [Int], [UInt8])] = ["first", "g0", "g1", "g2", "g3"].map { ("\($0).w", "F32", [1024, 16], group) }
        tensors.append(("r", "F32", [4096], [UInt8](repeating: 0, count: 4096 * 4)))
        tensors.append(("odd.w", "F32", [512, 16], [UInt8](repeating: 0, count: 512 * 16 * 4)))
        return try! SafeTensors(try! safetensors("stage.safetensors", tensors))
    }()
    static func declaration(_ name: String = "test", tensor: Int = 100_000) -> Stage.Declaration {
        var d = Stage.Declaration(name)
        d.tensors = [Stage.Tensor("x", bytes: tensor), Stage.Tensor("out", bytes: 1000, .apart), Stage.Tensor("s", surface: [8, 64], element: 2)]
        d.residents = [("r", "r", .float)]
        for g in ["first", "g0", "g1", "g2", "g3"] { d.groups[g] = [("w", "\(g).w", .half)] }
        d.slot = "g0"
        d.once = ["first"]
        d.cycle = ["g0", "g1", "g2", "g3"]
        d.functions = ["f": Stage.Function("test-f") { throw Failure("not built") },
                       "g": Stage.Function("test-g", unit: .neuralEngine) { throw Failure("not built") }]
        return d
    }

    /// The heap and apart, counted by hand: x 100 000 B in 7 pages, the resident 1, each group 2, the staging 4; apart,
    /// the exit's page and the surface's.
    static let tensors = 7 * page, resident = page, group = 2 * page, staging = 4 * page, apart = 2 * page

    static func plan(_ budget: Int, _ d: Stage.Declaration = declaration()) throws -> Stage.Plan {
        try Stage.plan(d, files: [file], budget: budget, floor: floor, depth: 2)
    }

    /// P with `kept` groups and a ring of `depth`, by hand.
    static func p(kept: Int, depth: Int) -> Int {
        floor + Arena.allocation(bytes: tensors + resident + (kept + depth) * group + staging) + apart
    }

    /// **The socle alone, whatever B**: the groups that ride ride the ring from the start (what of the cycle is kept is
    /// decided in flight, `Stage.signal`).
    @Test func theRingIsThereWhateverB() throws {
        for budget in [1 << 40, Self.p(kept: 0, depth: 2) + Stage.margin] {
            let plan = try Self.plan(budget)
            #expect(plan.kept.isEmpty && plan.depth == 2)
        }
    }

    /// P is the exact sum of its terms: the floor, the heap as Metal allocates it, what is apart.
    @Test func pIsTheSumOfItsTerms() throws {
        let plan = try Self.plan(1 << 30)
        #expect(plan.heap == Self.tensors + Self.resident + 2 * Self.group + Self.staging)
        #expect(plan.apart == Self.apart)
        #expect(plan.p == Self.floor + Arena.allocation(bytes: plan.heap) + plan.apart)
        #expect(plan.p == Self.p(kept: 0, depth: 2))
    }

    /// No group rides (no slots' group): every group kept, no ring.
    @Test func whereNoGroupRidesEveryGroupIsKept() throws {
        var d = Self.declaration()
        d.slot = nil
        let plan = try Self.plan(1 << 30, d)
        #expect(plan.kept == ["first", "g0", "g1", "g2", "g3"] && plan.depth == 0)
        #expect(plan.p == Self.p(kept: 5, depth: 0))
    }

    /// B under the finest cut: refused, with the number.
    @Test func aBudgetUnderTheFinestCutIsRefusedWithTheNumber() throws {
        let finest = Self.p(kept: 0, depth: 2)
        #expect(try Self.plan(finest + Stage.margin).kept.isEmpty)
        do {
            _ = try Self.plan(finest + Stage.margin - (1 << 20))
            Issue.record("planned under the finest cut")
        } catch let f as OverBudget {
            #expect(f.description.contains("by 1.0 MiB"), Comment(rawValue: f.description))
            #expect(f.description.contains(Memory.mib(finest)), Comment(rawValue: f.description))
            #expect(f.needed == finest + Stage.margin && f.budget == finest + Stage.margin - (1 << 20))
        }
    }

    /// A group that does not lay out as the slots' is kept whatever B: the ring cannot hold it.
    @Test func aGroupTheRingCannotHoldIsKept() throws {
        var d = Self.declaration()
        d.groups["odd"] = [("w", "odd.w", .half)]
        d.cycle.append("odd")
        let odd = Self.page  // [512, 16] in f16: 16 KiB
        let finest = Self.floor + Arena.allocation(bytes: Self.tensors + Self.resident + odd + 2 * Self.group + Self.staging) + Self.apart
        let plan = try Self.plan(finest + Stage.margin, d)
        #expect(plan.kept == ["odd"])
        #expect(plan.p == finest)
    }

    /// **An empty tensor takes a page** in the heap as apart, as the arena gives it one (`Arena.take`): rows that may be
    /// absent (a block's references) are a buffer all the same. Counted as nothing, the heap came a page short of its
    /// last tensor (H3-Image without references).
    @Test func anEmptyTensorTakesAPage() throws {
        var d = Self.declaration()
        d.tensors += [Stage.Tensor("none", bytes: 0), Stage.Tensor("nothing", bytes: 0, .apart)]
        let plan = try Self.plan(1 << 30, d)
        #expect(plan.heap == Self.tensors + Self.page + Self.resident + 2 * Self.group + Self.staging)
        #expect(plan.apart == Self.apart + Self.page)
    }

    /// The weights as surfaces: apart from the heap.
    @Test func weightsOnSurfacesLieApart() throws {
        var d = Self.declaration()
        d.surfaces = true
        let plan = try Self.plan(1 << 30, d)
        #expect(plan.heap == Self.tensors + Self.staging)
        #expect(plan.apart == Self.apart + Self.resident + 2 * Self.group)
    }
}

/// **The signal on a live stage** (the arena on this Mac's GPU, nothing called): the socle's plan, a ring of 2; a footprint
/// simulated — a base the test sets, and the arena's heaps — that leaves room under B for two groups beside what kept groups
/// leave clear (`Stage.keepClear`).
/// The bars, counted by hand: past the signal, two groups kept, the others the ring's; a reserve of a group, one; a
/// reserve never read, nothing kept before the cycle's third turn, then two; past a climb that expects a group's growth,
/// nothing kept before two turns past it, then one.
@Suite struct StageSignals {
    /// The simulated footprint: `base` + what the arena allocated past what it had at the start.
    final class Footprint: @unchecked Sendable {
        let lock = NSLock()
        var base = 0, arena: Arena?, start = 0
        var bytes: Int { lock.withLock { base + (arena.map { $0.allocated - start } ?? 0) } }
    }

    /// **Between two passes the footprint is its client's** (`pause`, `resume`): what grows while paused is no reading;
    /// a new pass reads again from its own start.
    @Test func aPausedStageReadsNothingOfItsClient() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        var d = StagePlans.declaration()
        d.functions = [:]
        let plan = try Stage.plan(d, files: [StagePlans.file], budget: 1 << 40, floor: StagePlans.floor, depth: 2)
        let footprint = Footprint()
        let stage = try await Stage(device, plan: plan, files: [StagePlans.file], measured: ThisMac()) { footprint.bytes }
        defer { await stage.close() }
        footprint.lock.withLock { (footprint.arena, footprint.start, footprint.base) = (stage.arena, stage.arena.allocated, StagePlans.floor + stage.arena.allocated) }
        stage.resume()
        footprint.lock.withLock { footprint.base += 10 << 20 }
        #expect(stage.observe() == 10 << 20)
        stage.pause()
        footprint.lock.withLock { footprint.base += 500 << 20 }
        try await Task.sleep(for: .milliseconds(5))
        #expect(stage.observe() == 10 << 20, "paused: the client's")
        footprint.lock.withLock { footprint.base -= 500 << 20 }
        stage.resume()
        footprint.lock.withLock { footprint.base += 20 << 20 }
        #expect(stage.observe() == 30 << 20, "a new pass reads again")
    }

    /// Room for `room` groups beside what kept groups leave clear, the cycle run four turns, the signal after the uses in `signals`, a climb
    /// after use `climb.use` expecting `climb.expects`: the groups kept, and the first use that was no slot's.
    static func run(reserve: Int?, reading: Int? = nil, room: Int, signals: Set<Int>, climb: (use: Int, expects: Int)? = nil) async throws -> (kept: [String], firstKept: Int?)? {
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        var d = StagePlans.declaration()
        d.functions = [:]
        let socle = Arena.allocation(bytes: StagePlans.tensors + StagePlans.resident + 2 * StagePlans.group + StagePlans.staging) + StagePlans.apart
        let budget = StagePlans.floor + socle + Stage.keepClear
        let plan = try Stage.plan(d, files: [StagePlans.file], budget: budget, floor: StagePlans.floor, depth: 2)
        #expect(plan.kept.isEmpty && plan.depth == 2)
        var measured = ThisMac()
        if let reserve { measured.keep(reserve: reserve, under: Stage.key(d)) }
        if let reading { measured.keep(reading: reading, under: Stage.key(d)) }
        let footprint = Footprint()
        let stage = try await Stage(device, plan: plan, files: [StagePlans.file], measured: measured) { footprint.bytes }
        defer { await stage.close() }
        footprint.lock.withLock { (footprint.arena, footprint.start) = (stage.arena, stage.arena.allocated) }
        footprint.lock.withLock { footprint.base = budget - Stage.keepClear - room * Arena.allocation(bytes: StagePlans.group) }
        var firstKept: Int?
        for (m, g) in (["first"] + Array(repeating: d.cycle, count: 4).flatMap { $0 }).enumerated() {
            let held = try await stage.acquire(g)
            if held.use == nil && firstKept == nil { firstKept = m }
            stage.release(held)
            if let climb, climb.use == m { #expect(stage.rekey("stage climbed", expects: climb.expects, beside: 0)) }
            if signals.contains(m) { stage.signal() }
        }
        return (stage.kept, firstKept)
    }

    @Test func aSignalKeepsWhatHoldsUnderB() async throws {
        guard let (kept, first) = try await Self.run(reserve: 0, room: 2, signals: [2]) else { return }
        #expect(kept.count == 2, "\(kept)")
        // The reader two uses ahead of the loop at the signal: the first it may keep is the fifth's.
        #expect(first.map { $0 >= 3 } ?? false, "\(String(describing: first))")
    }

    @Test func aReserveOfAGroupKeepsOneLess() async throws {
        guard let (kept, _) = try await Self.run(reserve: Arena.allocation(bytes: StagePlans.group), room: 2, signals: [2]) else { return }
        #expect(kept.count == 1, "\(kept)")
    }

    /// **A share this Mac read is counted until it is reached**: two groups under it at the signal, the room for them is its
    /// own, whatever its reserve says (a transformer read at 22.4 GiB, its reserve 0, kept groups on its first turn's share
    /// and the fuse stopped its next run).
    @Test func aShareReadHereIsCountedBeforeItIsReached() async throws {
        guard let (kept, _) = try await Self.run(reserve: 0, reading: 0, room: 2, signals: [2, 6, 10]) else { return }
        #expect(kept.isEmpty, "\(kept)")
    }

    /// The reserve never read: the signals of the first two turns keep nothing; the third turn's, as the reserve 0.
    @Test func aReserveNeverReadWaitsForTheThirdTurn() async throws {
        guard let (none, _) = try await Self.run(reserve: nil, room: 2, signals: [2, 6]) else { return }
        #expect(none.isEmpty, "\(none)")
        guard let (kept, first) = try await Self.run(reserve: nil, room: 2, signals: [2, 6, 10]) else { return }
        #expect(kept.count == 2, "\(kept)")
        #expect(first.map { $0 >= 11 } ?? false, "\(String(describing: first))")
    }

    /// A climb in the first turn, its new functions never read, expecting a group's growth: the next turn's signal keeps
    /// nothing; the one after keeps one group, the growth counted as still to come.
    @Test func aClimbWaitsTwoTurnsAndCountsWhatItExpects() async throws {
        let group = Arena.allocation(bytes: StagePlans.group)
        guard let (none, _) = try await Self.run(reserve: 0, room: 2, signals: [6], climb: (1, group)) else { return }
        #expect(none.isEmpty, "\(none)")
        guard let (kept, _) = try await Self.run(reserve: 0, room: 2, signals: [6, 10], climb: (1, group)) else { return }
        #expect(kept.count == 1, "\(kept)")
    }
}

/// **What this Mac measured, in its file** (`ThisMac`): two writers at once, the system a measure is kept under.
@Suite(.serialized) struct ThisMacFile {
    init() {
        ThisMac.file = scratch.appendingPathComponent("this-mac-\(UUID().uuidString).sqlite")
    }

    /// **A stage of bands never read on this Mac is read ahead** (`BandStage.prepare`, `read`): every candidate unknown,
    /// what its opening takes the soberest for; once the soberest was read, none is.
    @Test func aStageNeverReadIsReadAhead() throws {
        let c = try BandStage.candidates("t", prefix: "bands-read", candidates: [1 << 12, 1 << 11], files: [], residents: [],
                                         budget: 1 << 40) { BandPlans.plan(rows: 100, positions: $0).0 }
        #expect(BandStage.unread(c))
        let soberest = c.socles.last!.declaration
        try ThisMac.update { $0.keep(reading: 1 << 20, under: Stage.key(soberest), extent: soberest.extent!) }
        #expect(!BandStage.unread(c))
    }

    /// **A stage of bands never read at its size opens at a band its kin bounds, not at the finest**: the same functions
    /// read at another size (what an app's renders left on this Mac) bound each candidate, `open` and `admit` take the
    /// tallest that holds; nothing of its kin read, the soberest.
    @Test func aStageNeverReadOpensAtABandItsKinBounds() throws {
        func stage(_ rows: Int) throws -> BandStage.Candidates {
            try BandStage.candidates("t", prefix: "bands-kin", candidates: [1 << 12, 1 << 11], files: [], residents: [],
                                     budget: 1 << 40) { BandPlans.plan(rows: rows, positions: $0).0 }
        }
        let (read, other) = (try stage(100), try stage(140))
        let alone = try BandStage.admit(other)
        #expect(BandStage.unread(other) && alone == 1, "nothing read: the soberest")
        try ThisMac.update { m in
            for s in read.socles { m.keep(reading: 100 << 20, under: Stage.key(s.declaration), extent: s.declaration.extent!) }
        }
        let bounded = try BandStage.admit(other)
        #expect(!BandStage.unread(other), "its kin read: not unknown")
        #expect(bounded == 0, "the tallest, bounded from the kin's readings")
    }

    /// Two writers at once, each its own opening of the file as two processes have: every measure of both is kept
    /// (each reads, changes and writes under the file's lock).
    @Test func twoWritersAtOnceLoseNothing() throws {
        DispatchQueue.concurrentPerform(iterations: 2) { w in
            for i in 0..<50 { try! ThisMac.update { $0.keep(reading: i, under: "writer \(w) \(i)") } }
        }
        let m = ThisMac.current
        let lost = (0..<100).filter { m.reading("writer \($0 / 50) \($0 % 50)") != $0 % 50 }
        #expect(lost.isEmpty, "\(lost.count) of 100 lost")
    }

    /// **The rows are in memory, the others' rows read at the next write**: what `update` posted is read back as posted; a
    /// row another process posted (another opening of the file) is seen once this process writes or flushes.
    @Test func whatAnotherProcessPostedIsReadAtTheNextFlush() throws {
        func rows() -> [String: [Int]] { ThisMac.current.curves.mapValues { $0.map(\.rows) } }
        try ThisMac.update { $0.keep(curve: curve(1024, cut: 2048), under: "block") }
        #expect(rows() == ["block": [1024]] && ThisMac.current.curves["block"]?.last?.cut == 2048)
        // Another process: its own opening of the file posts another curve.
        let other = try Observations(at: ThisMac.url)
        let detail = String(decoding: try JSONEncoder().encode(curve(512)), as: UTF8.self)
        other.note("curve block", kind: "curve", observed: 512, detail: detail, context: .init(system: ThisMac.system, power: Observations.Context.powerSource(), engine: "any"))
        try other.flush()
        #expect(rows() == ["block": [1024]], "nothing is read from the disk between writes")
        ThisMac.flush()
        #expect(rows() == ["block": [1024, 512]])
        try ThisMac.update { $0.keep(curve: curve(256), under: "other") }
        #expect(rows() == ["block": [1024, 512], "other": [256]])
    }

    /// **A write that changes nothing posts nothing; a read writes nothing.**
    @Test func nothingChangedNothingPosted() throws {
        try ThisMac.update { $0.keep(reading: 1 << 20, under: "stage a") }
        let rows = try Observations(at: ThisMac.url).records(system: ThisMac.system).count
        try ThisMac.update { _ in }
        #expect(ThisMac.current.reading("stage a") == 1 << 20)
        ThisMac.flush()
        #expect(try Observations(at: ThisMac.url).records(system: ThisMac.system).count == rows)
        try ThisMac.update { $0.keep(reading: 1 << 20, under: "stage a") }
        #expect(try Observations(at: ThisMac.url).records(system: ThisMac.system).count == rows, "a reading kept at its largest, no larger")
    }

    /// **A row carries what the engine predicted beside what was observed** (a stage's reading, a block's opening share),
    /// read back from the file; a kind with no prediction (a ratio, a reserve) posts none.
    @Test func aRowCarriesItsPrediction() throws {
        let kept = curve(512, cut: 1024, opened: 768)
        try ThisMac.update {
            $0.keep(reading: 6 << 20, under: "stage p", predicted: 5 << 20)
            $0.keep(curve: kept, under: "block p")
            $0.keep(alone: 1.25, under: "block p")
            $0.keep(ratio: 1.2, under: "form p")
            $0.keep(reserve: 1 << 20, under: "stage p")
        }
        let rows = try Observations(at: ThisMac.url).records(system: ThisMac.system)
        func predicted(_ key: String) -> Double?? { rows.first { $0.key == key }.map(\.predicted) }
        #expect(predicted("reading stage p") == .some(Double(5 << 20)))
        #expect(predicted("curve block p") == .some(768))
        #expect(predicted("ratio form p") == .some(nil))
        #expect(predicted("reserve stage p") == .some(nil))
        ThisMac.flush()
        #expect(ThisMac.current.curves["block p"] == [kept])
        #expect(ThisMac.current.alones["block p"] == 1.25)
        #expect(ThisMac.current.stages["stage p"]?.predicted == 5 << 20)
    }

    /// **What waits for the next write** (`ThisMac.later`: a climb's reading, a block's measures): seen in the process at
    /// once, on disk at the next write.
    @Test func whatWaitsIsSeenAndWrittenNext() throws {
        ThisMac.later { $0.keep(reading: 5 << 20, under: "stage later") }
        #expect(ThisMac.current.reading("stage later") == 5 << 20)
        #expect(!(try Observations(at: ThisMac.url)).keys.contains("reading stage later"), "on disk only at the next write")
        try ThisMac.update { $0.keep(reading: 6 << 20, under: "stage now") }
        let kept = ThisMac.current
        #expect(kept.reading("stage later") == 5 << 20 && kept.reading("stage now") == 6 << 20)
        let reopened = ThisMac.replayed(try Observations(at: ThisMac.url).records(system: ThisMac.system), power: Observations.Context.powerSource())
        #expect(reopened.reading("stage later") == 5 << 20 && reopened.reading("stage now") == 6 << 20)
    }

    /// **A stage closed with no call keeps no reading** (a render cancelled while its functions load, a refusal past
    /// the opening): its key never read stays so, rekeyed or closed — what nothing called holds is no reading.
    @Test func aStageNeverCalledKeepsNoReading() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        var d = StagePlans.declaration("never called")
        d.functions = [:]
        d.inFlight = 3
        let plan = try Stage.plan(d, files: [StagePlans.file], budget: 1 << 40, floor: StagePlans.floor, depth: 2)
        let footprint = StageSignals.Footprint()
        let stage = try await Stage(device, plan: plan, files: [StagePlans.file], measured: ThisMac()) { footprint.bytes }
        // Core AI's share read 10 MiB: the footprint past the floor and the arena.
        let allocated = stage.arena.allocated
        footprint.lock.withLock { (footprint.arena, footprint.start, footprint.base) = (stage.arena, allocated, StagePlans.floor + allocated + (10 << 20)) }
        #expect(stage.rekey("never called, climbed", expects: 0, beside: 0))
        await stage.close()
        #expect(ThisMac.current.reading(Stage.key(d)) == nil && ThisMac.current.reading("never called, climbed") == nil)
        #expect(ThisMac.current.reserve(Stage.key(d)) == nil)
    }

    /// **A move counts the functions it lets go beside the ones it takes** (`rekey`'s `held`): Core AI keeps the old
    /// share until past the new functions' first calls. A growth that holds under B alone is refused beside the share in
    /// place; a share that shrinks, taken.
    @Test func aMoveCountsTheShareItLetsGo() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        var d = StagePlans.declaration("moving")
        d.functions = [:]
        d.inFlight = 3
        let plan = try Stage.plan(d, files: [StagePlans.file], budget: StagePlans.floor + (4 << 30), floor: StagePlans.floor, depth: 2)
        let footprint = StageSignals.Footprint()
        let stage = try await Stage(device, plan: plan, files: [StagePlans.file], measured: ThisMac()) { footprint.bytes }
        // 640 MiB under B, Core AI's share all the rest past the floor and the arena.
        let allocated = stage.arena.allocated
        footprint.lock.withLock { (footprint.arena, footprint.start, footprint.base) = (stage.arena, allocated, plan.budget - (640 << 20)) }
        let share = plan.budget - (640 << 20) - StagePlans.floor - allocated
        #expect(stage.holds(expects: 256 << 20, beside: 0))
        #expect(!stage.holds(expects: 256 << 20, beside: share))
        #expect(!stage.rekey("moving, taller", expects: 256 << 20, beside: share))
        #expect(stage.rekey("moving, lower", expects: -share + (256 << 20), beside: share))
        await stage.close()
    }

    /// **A stage called keeps its reading**, its key's from its opening to a climb; the climb's key, its functions never
    /// called, none.
    @Test func aStageCalledKeepsItsReading() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        var d = StagePlans.declaration("called")
        d.functions = [:]
        d.inFlight = 4
        let plan = try Stage.plan(d, files: [StagePlans.file], budget: 1 << 40, floor: StagePlans.floor, depth: 2)
        let footprint = StageSignals.Footprint()
        let stage = try await Stage(device, plan: plan, files: [StagePlans.file], measured: ThisMac()) { footprint.bytes }
        // Core AI's share read 10 MiB: the footprint past the floor and the arena.
        let allocated = stage.arena.allocated
        footprint.lock.withLock { (footprint.arena, footprint.start, footprint.base) = (stage.arena, allocated, StagePlans.floor + allocated + (10 << 20)) }
        Stage.call(on: stage.stream)
        #expect(stage.rekey("called, climbed", expects: 0, beside: 0))
        await stage.close()
        #expect(ThisMac.current.reading(Stage.key(d)) == 10 << 20)
        #expect(ThisMac.current.reading("called, climbed") == nil)
    }

    /// A stage of `d` run `uses` groups of its loop, its first signal after the second, 10 MiB more of Core AI's share past
    /// it, then closed.
    private static func closed(_ d: Stage.Declaration, after uses: Int) async throws -> Bool {
        guard let device = MTLCreateSystemDefaultDevice() else { return false }
        let plan = try Stage.plan(d, files: [StagePlans.file], budget: 1 << 40, floor: StagePlans.floor, depth: 2)
        let footprint = StageSignals.Footprint()
        let stage = try await Stage(device, plan: plan, files: [StagePlans.file], measured: ThisMac()) { footprint.bytes }
        let allocated = stage.arena.allocated
        footprint.lock.withLock { (footprint.arena, footprint.start, footprint.base) = (stage.arena, allocated, StagePlans.floor + allocated + (10 << 20)) }
        Stage.call(on: stage.stream)
        for (m, g) in (d.once + Array(repeating: d.cycle, count: 4).flatMap { $0 }).prefix(uses).enumerated() {
            let held = try await stage.acquire(g)
            stage.release(held)
            if m == 2 { stage.signal(); footprint.lock.withLock { footprint.base += 10 << 20 } }
        }
        await stage.close()
        return true
    }

    /// **A loop stopped before its second turn ended keeps no first reserve**: a function called once a turn takes its
    /// memory at its second call. Two whole turns, it is kept.
    @Test func aStageClosedAfterOneTurnKeepsNoReserve() async throws {
        for (name, uses, kept) in [("stopped", 1 + 5, false), ("whole", 1 + 8, true)] {
            var d = StagePlans.declaration(name)
            d.functions = [:]
            d.inFlight = 5 + uses
            guard try await Self.closed(d, after: uses) else { return }
            #expect((ThisMac.current.reserve(Stage.key(d)) != nil) == kept, "\(name)")
            #expect(ThisMac.current.reading(Stage.key(d)) != nil, "\(name): its reading, a bound from below, kept")
        }
    }

    /// **A reserve is what the share's peak grew by past the first signal**, not what is left of it once the calls are done:
    /// 30 MiB at the signal's peak, 50 past it, 10 at the close.
    @Test func aReserveIsCountedFromPeakToPeak() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        var d = StagePlans.declaration("peaks")
        d.functions = [:]
        d.inFlight = 31
        let plan = try Stage.plan(d, files: [StagePlans.file], budget: 1 << 40, floor: StagePlans.floor, depth: 2)
        let footprint = StageSignals.Footprint()
        let stage = try await Stage(device, plan: plan, files: [StagePlans.file], measured: ThisMac()) { footprint.bytes }
        let allocated = stage.arena.allocated
        func share(_ mib: Int) {
            footprint.lock.withLock { (footprint.arena, footprint.start, footprint.base) = (stage.arena, allocated, StagePlans.floor + allocated + mib << 20) }
        }
        share(10)
        Stage.call(on: stage.stream)
        for (m, g) in (d.once + Array(repeating: d.cycle, count: 2).flatMap { $0 }).enumerated() {
            stage.release(try await stage.acquire(g))
            guard m == 2 || m == 4 else { continue }
            share(m == 2 ? 30 : 50)
            _ = stage.observe()
            share(10)
            if m == 2 { stage.signal() }
        }
        await stage.close()
        #expect(ThisMac.current.reserve(Stage.key(d)) == 20 << 20)
    }

    /// **A part of a block run to time a format keeps nothing of what it read** (`Declaration.keepsReadings`): its key is
    /// the whole block's, whose edges and other passes it never called.
    @Test func aFormatsMeasureKeepsNoReading() async throws {
        var d = StagePlans.declaration("timed")
        d.functions = [:]
        (d.inFlight, d.keepsReadings) = (20, false)
        guard try await Self.closed(d, after: 1 + 8) else { return }
        #expect(ThisMac.current.reading(Stage.key(d)) == nil && ThisMac.current.reserve(Stage.key(d)) == nil)
    }

    /// **A file that is no database is put aside and a new one begun**, what is measured next kept in it.
    @Test func aFileThatIsNoDatabaseIsPutAside() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("this-mac-damaged-\(UUID()).sqlite"), before = ThisMac.file
        try Data(repeating: 0x5A, count: 8192).write(to: url)
        ThisMac.file = url
        defer {
            ThisMac.file = before
            for end in ["", "-wal", "-shm", ".damaged"] { try? FileManager.default.removeItem(atPath: url.path + end) }
        }
        try ThisMac.update { $0.keep(reading: 5, under: "s") }
        #expect(ThisMac.current.reading("s") == 5)
        #expect(try Data(contentsOf: URL(fileURLWithPath: url.path + ".damaged")).count == 8192)
        #expect(try Observations(at: url).keys.isEmpty == false)
    }

    /// **A file that does not open is tried again**: at a write, whatever was read before; at a read, once `retry` has
    /// passed, never at each.
    @Test func aFileThatDoesNotOpenIsTriedAgain() throws {
        let fm = FileManager.default, before = ThisMac.file
        func shut(_ name: String) throws -> URL {
            let folder = scratch.appendingPathComponent("\(name)-\(UUID().uuidString)")
            try fm.createDirectory(at: folder, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o500])
            return folder
        }
        func open(_ folder: URL) throws { try fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: folder.path) }
        defer { ThisMac.file = before }

        let written = try shut("shut-written")
        ThisMac.file = written.appendingPathComponent("this-mac.sqlite")
        #expect(throws: Failure.self) { try ThisMac.update { $0.keep(reading: 5, under: "s") } }
        #expect(ThisMac.current == ThisMac())
        try open(written)
        try ThisMac.update { $0.keep(reading: 6, under: "s") }
        #expect(ThisMac.current.reading("s") == 6)
        #expect(try Observations(at: ThisMac.url).keys == ["reading s"])

        let read = try shut("shut-read")
        ThisMac.file = read.appendingPathComponent("this-mac.sqlite")
        #expect(throws: Failure.self) { try ThisMac.update { _ in } }
        #expect(ThisMac.current == ThisMac())
        try open(read)
        let other = try Observations(at: ThisMac.url)
        other.note("reading s", kind: "reading", observed: 7, context: .init(system: ThisMac.system, power: "any", engine: "any"))
        try other.flush()
        #expect(ThisMac.current == ThisMac(), "not at each read")
        Thread.sleep(forTimeInterval: 3.1)
        #expect(ThisMac.current.reading("s") == 7)
    }

    /// **A write the file refuses applies what waited once**: kept in the rows for the next, no longer waiting. What it
    /// wrote itself is kept with it.
    @Test func aRefusedWriteAppliesWhatWaitedOnce() throws {
        try ThisMac.update { $0.keep(alone: 2, under: "b") }
        var db: OpaquePointer?
        #expect(sqlite3_open(ThisMac.url.path, &db) == SQLITE_OK)
        defer { sqlite3_close(db) }
        func run(_ sql: String) { #expect(sqlite3_exec(db, sql, nil, nil, nil) == SQLITE_OK) }
        run("CREATE TRIGGER refused BEFORE INSERT ON observation BEGIN SELECT RAISE(ABORT, 'refused'); END")
        ThisMac.later { $0.keep(alone: 1, under: "b") }
        #expect(throws: Observations.Failure.self) { try ThisMac.update { $0.keep(reading: 5, under: "s") } }
        let once = Block.smoothing(2, 1)
        #expect(ThisMac.current.alones["b"] == once)
        run("DROP TRIGGER refused")
        ThisMac.flush()
        #expect(ThisMac.current.alones["b"] == once && ThisMac.current.reading("s") == 5)
        #expect(try Observations(at: ThisMac.url).records(system: ThisMac.system).filter { $0.kind == "alone" }.map(\.observed) == [2, once])
    }

    /// **The fuse stops the process whoever holds the file** (`FootprintWatch`), its sentence said first; the file free, the
    /// mark is written. A process still running 3 s past the fuse ends with another status.
    @Test(arguments: [false, true]) func theFuseStopsWhoeverHoldsTheFile(held: Bool) async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        // Its own files, given by their paths: `scratch` is emptied by the process that asks for it.
        let file = ThisMac.url.path, weights = StagePlans.file.path
        let ended = try await #require(processExitsWith: .exitCode(3), observing: [\.standardErrorContent]) { [file = file as String, weights = weights as String, held = held as Bool] in
            ThisMac.file = URL(fileURLWithPath: file)
            try ThisMac.update { $0.keep(reading: 1, under: "before") }
            var d = StagePlans.declaration("blown")
            d.functions = [:]
            let files = [try SafeTensors(weights)]
            let plan = try Stage.plan(d, files: files, budget: 1 << 40, floor: StagePlans.floor, depth: 2)
            let stage = try await Stage(try #require(MTLCreateSystemDefaultDevice()), plan: plan, files: files, measured: ThisMac())
            var db: OpaquePointer?
            if held {
                #expect(sqlite3_open(file, &db) == SQLITE_OK && sqlite3_exec(db, "BEGIN IMMEDIATE", nil, nil, nil) == SQLITE_OK)
            }
            let fuse = FootprintWatch(stopPast: 1) { 2 }
            try await Task.sleep(for: .seconds(3))
            withExtendedLifetime((stage, fuse)) { _exit(9) }
        }
        let said = String(decoding: ended.standardErrorContent, as: UTF8.self)
        #expect(said.contains("SiliCore: the footprint 0.0 MiB past 0.0 MiB: stopped, under blown ("), "\(said)")
        let marks = try Observations(at: URL(fileURLWithPath: file)).keys.filter { $0.hasPrefix("fuse ") }
        #expect(marks.count == (held ? 0 : 1))
    }

    /// **A stage planned on what the stages before it let go keeps no first reading** (`Stage.Opening.trailing`): read
    /// while what trails leaves, it would come out short by as much; over a reading kept, at its largest.
    @Test func aStageOnWhatTrailsKeepsNoFirstReading() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        var d = StagePlans.declaration("on what trails")
        d.functions = [:]
        d.inFlight = 5
        let plan = try Stage.plan(d, files: [StagePlans.file], budget: 1 << 40, floor: StagePlans.floor, depth: 2)
        var opening = Stage.Opening()
        opening.trailing = true
        func run(share: Int) async throws {
            let footprint = StageSignals.Footprint()
            let stage = try await Stage(device, plan: plan, files: [StagePlans.file], measured: ThisMac(), opening: opening) { footprint.bytes }
            let allocated = stage.arena.allocated
            footprint.lock.withLock { (footprint.arena, footprint.start, footprint.base) = (stage.arena, allocated, StagePlans.floor + allocated + share) }
            Stage.call(on: stage.stream)
            await stage.close()
        }
        try await run(share: 10 << 20)
        #expect(ThisMac.current.reading(Stage.key(d)) == nil)
        try ThisMac.update { $0.keep(reading: 8 << 20, under: Stage.key(d)) }
        try await run(share: 10 << 20)
        #expect(ThisMac.current.reading(Stage.key(d)) == 10 << 20)
        try await run(share: 6 << 20)
        #expect(ThisMac.current.reading(Stage.key(d)) == 10 << 20)
    }

    /// **A stage planned on what trails hands on the rest it was planned against** (`Stage.Opening.rested`), not its
    /// footprint at its opening, which holds what trails: the next stage, never read, would find the process back where
    /// it is not, wait for nothing, and take its first reading on a floor that what trails leaves while it runs.
    @Test func aStageOnWhatTrailsHandsOnTheRestItWasPlannedAgainst() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        var d = StagePlans.declaration("rest handed on")
        d.functions = [:]
        let socle = try Stage.socle(d, files: [StagePlans.file], budget: 1 << 40)
        let read = ThisMac.written([Stage.key(d): 10 << 20])
        // What the stage before let go still trails: the rest it handed on lies well under the footprint now.
        let inherited = Memory.footprint() - (512 << 20)
        Stage.rested(on: inherited)
        let p = try await Stage.planned(measured: read) { floor in ((), try socle.on(floor: floor)) }
        #expect(p.opening.trailing)
        #expect(p.opening.rested == inherited)
        let stage = try await Stage(device, plan: p.plan, files: [StagePlans.file], measured: read, opening: p.opening)
        #expect(stage.rest == inherited)
        await stage.close()
        // No rest left past the footprint now for the tests after this one.
        Stage.rested(on: Memory.footprint())
    }

    /// **A block let go unclosed is closed before the next plan reads its floor** (`Stage.close(letGo:)`, `Block.deinit`):
    /// the plan waits for the close under way, so the floor it reads holds nothing of the block let go.
    @Test func aPlanWaitsForTheCloseOfABlockLetGo() async throws {
        final class Flag: @unchecked Sendable { let lock = NSLock(); var on = false }
        let closed = Flag()
        Stage.close {
            try? await Task.sleep(for: .milliseconds(200))
            closed.lock.withLock { closed.on = true }
        }
        var d = StagePlans.declaration("let go")
        d.functions = [:]
        let plan = try Stage.plan(d, files: [StagePlans.file], budget: 1 << 40, floor: StagePlans.floor, depth: 2)
        let planned = try await Stage.planned { _ in (closed.lock.withLock { closed.on }, plan) }
        #expect(planned.value, "planned before the block let go was closed")
        #expect(planned.opening.waited >= 0.15)
    }

    /// **What is spare stays where a stage holds whole beside it** (`Stage.leaves`): its functions read on this Mac, every group
    /// that rides kept, what kept groups leave clear; a page short, fused, or another form without it: let go. Never read, or a part that keeps no reading: counted at
    /// `Stage.unread`.
    @Test func whatIsSpareStaysOnlyWhereTheStageLosesNothing() throws {
        let d = StagePlans.declaration("spare"), reading = 10 << 20, spare = 280 << 20, floor = StagePlans.floor
        let riding = 4 * Arena.allocation(bytes: StagePlans.group)
        func plan(_ d: Stage.Declaration, on floor: Int, budget: Int) throws -> Stage.Plan {
            try Stage.plan(d, files: [StagePlans.file], budget: budget, floor: floor)
        }
        let whole = try plan(d, on: floor + spare, budget: 1 << 40).p + riding + reading + Stage.keepClear
        func leaves(_ budget: Int, clear: Stage.Declaration? = nil, _ measured: ThisMac) throws -> Bool {
            Stage.leaves(held: try plan(d, on: floor + spare, budget: budget), clear: try plan(clear ?? d, on: floor, budget: budget), measured: measured)
        }
        let read = ThisMac.written([Stage.key(d): reading])
        #expect(try leaves(whole, read))
        #expect(try !leaves(whole - 1, read))
        #expect(try !leaves(whole, ThisMac()))
        let unread = whole - reading + Stage.unread + max(Stage.unread / 20 - Stage.keepClear, 0)
        #expect(try leaves(unread, ThisMac()))
        #expect(try !leaves(unread - 1, ThisMac()))
        #expect(try !leaves(whole, ThisMac.written([Stage.key(d): -1])))
        var taller = d
        taller.functions = ["f": Stage.Function("test-taller") { throw Failure("not built") }]
        #expect(try !leaves(whole, clear: taller, read))
    }

    /// **What a stage planned on what trails waits for** (`Stage.waits`): nothing where it takes the same functions as
    /// on the rest and these were read on this Mac; else the wait — another form on the rest, never read, fused.
    @Test func aStageOnWhatTrailsWaitsOnlyWhereItChangesSomething() throws {
        var d = StagePlans.declaration("waits")
        d.functions = [:]
        let socle = try Stage.socle(d, files: [StagePlans.file], budget: 1 << 40)
        let (now, rested) = (try socle.on(floor: StagePlans.floor + (300 << 20)), try socle.on(floor: StagePlans.floor))
        let other = try Stage.plan(StagePlans.declaration("taller"), files: [StagePlans.file], budget: 1 << 40, floor: StagePlans.floor)
        let (read, fused) = (ThisMac.written([Stage.key(d): 10 << 20]), ThisMac.written([Stage.key(d): -1]))
        #expect(!Stage.waits(now: now, rested: rested, measured: read))
        #expect(Stage.waits(now: now, rested: other, measured: read))
        #expect(Stage.waits(now: now, rested: rested, measured: ThisMac()))
        #expect(Stage.waits(now: now, rested: rested, measured: fused))
    }

    /// **One system**: the rows say the system they were observed under; another system's are no measure, and a fuse's mark
    /// is its engine's, a block's share the power source's.
    @Test func whatThisMacMeasuredIsKeptUnderOneSystem() throws {
        try ThisMac.update { $0.capacities = ["codes": .init(ratio: 0.37)]; $0.keep(reading: 42, under: "stage f"); $0.fuse("stage m", budget: 9) }
        #expect(ThisMac.current.capacities["codes"] == ThisMac.Capacity(ratio: 0.37))
        #expect(ThisMac.current.reading("stage f") == 42 && ThisMac.current.reading("stage m") == -1)
        let rows = try Observations(at: ThisMac.url)
        rows.note("reading stage f", kind: "reading", observed: 99, context: .init(system: "another Mac", power: "any", engine: "any"))
        rows.note("capacity ratio codes", kind: "capacity ratio", observed: 0.9,
                  context: .init(system: ThisMac.system, power: "no such power", engine: "any"))
        try rows.flush()
        ThisMac.flush()
        #expect(ThisMac.current.reading("stage f") == 42 && ThisMac.current.capacities["codes"]?.ratio == 0.37, "another system's or power's is no measure")
        // A fuse's mark of another engine is no reading, and a reading replaces it.
        rows.note("fuse stage x", kind: "fuse", observed: -1, context: .init(system: ThisMac.system, power: "any", engine: "another engine"))
        try rows.flush()
        ThisMac.flush()
        #expect(ThisMac.current.reading("stage x") == nil)
        try ThisMac.update { $0.keep(reading: 7, under: "stage x") }
        #expect(ThisMac.current.reading("stage x") == 7)
    }

    /// **A fresh file starts empty** (no import of the old file), and the rows say everything kept.
    @Test func aNewFileStartsEmpty() throws {
        #expect(try Observations(at: ThisMac.url).records(system: ThisMac.system).isEmpty)
        try ThisMac.update { $0.keep(reading: 5, under: "s"); $0.keep(ratio: 1.2, under: "form"); $0.keep(reserve: 3, under: "s") }
        let m = ThisMac.current
        #expect(m.reading("s") == 5 && m.reserve("s") == 3 && m.ratio("form") == 1.2)
    }
}

/// **A height chosen before its first call** (`Stage.estimates`, `Stage.choose`), on readings written by hand: three
/// forms, the tallest first, whose calls hold 4096, 2048 and 1024 rows' elements, of one kin, the same socle.
@Suite struct StageHeights {
    static func extent(_ rows: Int) -> Stage.Extent { Stage.Extent(lines: ["f"], elements: ["f results": rows * 64, "f largest": rows * 8]) }
    static let forms = [("tall", 4096), ("mid", 2048), ("low", 1024)].map { (key: $0.0, extent: Optional(extent($0.1))) }
    /// The readings, each −1 this engine's mark, each read beside its extent.
    static func measured(_ readings: [String: Int]) -> ThisMac {
        .written(readings, extents: Dictionary(uniqueKeysWithValues: forms.map { ($0.key, $0.extent!) }))
    }
    /// A reading times its ratio, by the swing, the margin beside.
    static func bound(_ bytes: Int) -> Int { StageExtents.bound(bytes) }
    static func plans(_ budget: Int) throws -> [Stage.Plan] {
        var d = StagePlans.declaration()
        d.functions = [:]
        let plan = try Stage.plan(d, files: [StagePlans.file], budget: budget, floor: StagePlans.floor, depth: 2)
        return [plan, plan, plan]
    }

    /// Never read: unknown, and the soberest taken.
    @Test func nothingReadTakesTheSoberest() throws {
        let e = Stage.estimates(extents: Self.forms, measured: ThisMac())
        #expect(e == [.unknown, .unknown, .unknown])
        #expect(try Stage.choose(try Self.plans(1 << 40), e) == 2)
    }

    /// One read: the taller bounded from it by their ratio, the swing and the margin; the tallest that holds taken.
    @Test func aReadingBoundsTheTaller() throws {
        let e = Stage.estimates(extents: Self.forms, measured: Self.measured(["low": 100 << 20]))
        #expect(e == [.scaled(Self.bound(400 << 20)), .scaled(Self.bound(200 << 20)), .read(100 << 20)])
        let socle = try Self.plans(1 << 40)[0].p
        #expect(try Stage.choose(try Self.plans(1 << 40), e) == 0)
        #expect(try Stage.choose(try Self.plans(socle + Stage.margin + Self.bound(300 << 20)), e) == 1)
    }

    /// **A reading kept beside an extent its form no longer says bounds the others all the same**: its key names the same
    /// functions, their extent the one said today. Bounded by nothing, the taller forms were passed over for the one read
    /// (the M5 Pro: a stage of bands opened at 2048 positions under 46 GiB).
    @Test func aReadingUnderAFormerExtentBoundsTheOthers() throws {
        var m = ThisMac()
        m.keep(reading: 100 << 20, under: "low", extent: Stage.Extent(lines: ["former"], elements: ["former results": 1, "former largest": 1]))
        let e = Stage.estimates(extents: Self.forms, measured: m)
        #expect(e == [.scaled(Self.bound(400 << 20)), .scaled(Self.bound(200 << 20)), .read(100 << 20)])
        #expect(try Stage.choose(try Self.plans(1 << 40), e) == 0, "the tallest that holds")
    }

    /// **A shorter form is never estimated below a taller one's reading** (the rows' scaling gave a DiT's
    /// calls of 2112 rows 987 MiB from 1943 read over a call a pass, and they held 1589): bounded by the reading itself.
    @Test func aShorterFormIsNeverBelowATallerReading() throws {
        let e = Stage.estimates(extents: Self.forms, measured: Self.measured(["tall": 400 << 20]))
        #expect(e == [.read(400 << 20), .capped(Self.bound(400 << 20)), .capped(Self.bound(400 << 20))])
        // The tallest read does not hold, nor the bound of the others: B lowered under every form read, the soberest
        // never read goes as on a Mac with no reading, not a refusal (decided).
        let socle = try Self.plans(1 << 40)[0].p, budget = socle + Stage.margin + (300 << 20)
        #expect(try Stage.choose(try Self.plans(budget), e) == 2)
    }

    /// **The soberest read does not hold**: a taller form never read holds more — refused, the soberest read its number.
    @Test func noFormPastTheSoberestReadIsRefused() throws {
        let e = Stage.estimates(extents: Self.forms, measured: Self.measured(["mid": 200 << 20, "low": 100 << 20]))
        #expect(e == [.scaled(Self.bound(400 << 20)), .read(200 << 20), .read(100 << 20)])
        let socle = try Self.plans(1 << 40)[0].p, budget = socle + Stage.margin + (50 << 20)
        let refusal = #expect(throws: OverBudget.self) { try Stage.choose(try Self.plans(budget), e) }
        #expect(refusal?.needed == socle + (100 << 20) + Stage.margin)
    }

    /// The readings of `forms` beside one of their kin at another size (`other`, calls of `rows` rows' elements).
    static func measured(_ readings: [String: Int], other: (bytes: Int, rows: Int)) -> ThisMac {
        var m = measured(readings)
        m.keep(reading: other.bytes, under: "other size", extent: extent(other.rows))
        return m
    }

    /// **A bound from a form that holds no more** (`scaled`, a reading at another size times the ratio): a prediction —
    /// past B, refused before the call, never taken on paper (the soberest's at a size larger than any read).
    @Test func anExtrapolatedBoundPastBIsRefused() throws {
        let e = Stage.estimates(extents: Self.forms, measured: Self.measured([:], other: (50 << 20, 512)))
        #expect(e == [.scaled(Self.bound(400 << 20)), .scaled(Self.bound(200 << 20)), .scaled(Self.bound(100 << 20))])
        let socle = try Self.plans(1 << 40)[0].p, budget = socle + Stage.margin + Self.bound(100 << 20) - (1 << 20)
        let refusal = #expect(throws: OverBudget.self) { try Stage.choose(try Self.plans(budget), e) }
        #expect(refusal?.needed == socle + Self.bound(100 << 20) + Stage.margin && refusal?.budget == budget)
    }

    /// **A sober form fused, the taller ones bounded from another size**: a form taller than one fused holds more than
    /// it, and is never taken on paper — refused, the soberest's P its number.
    @Test func aSoberFusedFormNeverTakesTheOneAbove() throws {
        let e = Stage.estimates(extents: Self.forms, measured: Self.measured(["low": -1], other: (50 << 20, 512)))
        #expect(e == [.scaled(Self.bound(400 << 20)), .scaled(Self.bound(200 << 20)), .fused])
        let socle = try Self.plans(1 << 40)[0].p, budget = socle + Stage.margin + (50 << 20)
        let refusal = #expect(throws: OverBudget.self) { try Stage.choose(try Self.plans(budget), e) }
        #expect(refusal?.needed == socle + Stage.margin && refusal?.budget == budget)
    }

    /// Several read: a form's own reading; the others from the least of the bounds their kin's readings give.
    @Test func itsOwnReadingFirstThenTheLeastBound() throws {
        let e = Stage.estimates(extents: Self.forms, measured: Self.measured(["mid": 300 << 20, "low": 100 << 20]))
        #expect(e == [.scaled(Self.bound(400 << 20)), .read(300 << 20), .read(100 << 20)])
    }

    /// A form with no extent (a stage of one form): its own reading, or unknown — no other reading bounds it.
    @Test func aFormWithNoExtentIsItsReadingOrUnknown() {
        let m = Self.measured(["low": 100 << 20])
        #expect(Stage.estimates(extents: [("low", nil), ("other", nil)], measured: m) == [.read(100 << 20), .unknown])
    }

    /// A form the fuse stopped is never taken, and no reading of its own bounds another.
    @Test func aFusedFormIsNeverTaken() throws {
        let e = Stage.estimates(extents: Self.forms, measured: Self.measured(["tall": -1, "low": 100 << 20]))
        #expect(e == [.fused, .scaled(Self.bound(200 << 20)), .read(100 << 20)])
        #expect(try Stage.choose(try Self.plans(1 << 40), e) == 1)
    }

    /// **A mark another engine took is no reading** (decided): the form tried once more, as never read. Fused again, the mark is this engine's, and holds;
    /// read, the reading replaces it.
    @Test func anotherEnginesMarkIsTriedOnceMore() throws {
        var m = Self.measured(["tall": -1, "mid": -1, "low": 100 << 20])
        m.fuse("tall", engine: "another engine")
        m.fuse("mid", engine: "another engine")
        let e = Stage.estimates(extents: Self.forms, measured: m)
        #expect(e == [.scaled(Self.bound(400 << 20)), .scaled(Self.bound(200 << 20)), .read(100 << 20)])
        #expect(try Stage.choose(try Self.plans(1 << 40), e) == 0)

        m.fuse("tall")
        #expect(Stage.estimates(extents: Self.forms, measured: m)[0] == .fused)
        m.keep(reading: 50 << 20, under: "tall")
        #expect(m.reading("tall") == -1, "this engine's mark outlives a reading")

        m.keep(reading: 300 << 20, under: "mid")
        #expect(m.reading("mid") == 300 << 20 && m.stages["mid"]?.engine == nil)
        m.fuse("tall", engine: "an older engine")
        m.keep(reading: 500 << 20, under: "tall")
        #expect(m.reading("tall") == 500 << 20 && m.stages["tall"]?.engine == nil)
    }

    /// **A mark holds under the B it was taken under, not a larger one** (decided): the one thing kept that
    /// depends on B. Under a larger B the form is tried once more, as never read; read there, the reading replaces the
    /// mark; under the same or a smaller B, the mark holds and a reading leaves it. A mark with no B (a file written
    /// before) holds under any.
    @Test func aMarkHoldsUnderTheBItWasTakenUnder() throws {
        var m = Self.measured(["low": 100 << 20])
        m.fuse("tall", budget: 8 << 30)
        #expect(m.stages["tall"]?.under == 8 << 30)
        #expect(Stage.estimates(extents: Self.forms, measured: m, budget: 8 << 30)[0] == .fused)
        #expect(Stage.estimates(extents: Self.forms, measured: m, budget: 6 << 30)[0] == .fused)
        #expect(Stage.estimates(extents: Self.forms, measured: m)[0] == .fused, "no B: the mark holds")
        #expect(Stage.estimates(extents: Self.forms, measured: m, budget: 12 << 30)[0] != .fused)

        m.keep(reading: 50 << 20, under: "tall", budget: 8 << 30)
        #expect(m.reading("tall") == -1, "under the same B, the mark outlives a reading")
        m.keep(reading: 500 << 20, under: "tall", budget: 12 << 30)
        #expect(m.reading("tall") == 500 << 20 && m.stages["tall"]?.engine == nil && m.stages["tall"]?.under == nil)

        m.fuse("mid")
        #expect(m.reading("mid", budget: 1 << 40) == -1, "a mark with no B holds under any")
    }

    /// The engine is named by its binary: a UUID of 32 hexadecimal digits, read once.
    @Test func theEngineIsNamedByItsBinary() {
        #expect(ThisMac.engine.count == 32 && ThisMac.engine.allSatisfy(\.isHexDigit))
    }

    /// **A reading holds for its functions launched as they were**: two calls in flight are another key (each holds
    /// its intermediates), one call the key it always was — a DiT's readings kept across the change.
    @Test func callsInFlightAreAnotherKey() {
        var d = Stage.Declaration("bands")
        d.functions["f-1"] = Stage.Function("f-1", unit: .gpu) { Aicode.Module(arguments: []) }
        let one = Stage.key(d)
        #expect(one == Stage.key([(asset: "f-1", unit: .gpu)]))
        #expect(one == "stage 788dd46466a4957e")  // sha256("gpu f-1"), the key of before
        d.inFlight = 2
        #expect(Stage.key(d) != one && Stage.key(d) == Stage.key([(asset: "f-1", unit: .gpu)], inFlight: 2))
    }

    /// **A reading taken while the calls waited for each other holds for nothing now** (`Stage.launch`): kept under the
    /// count alone, it is neither the stage's own nor a bound of its kin.
    @Test func aReadingOfCallsLaunchedOtherwiseIsNotRead() throws {
        var d = Stage.Declaration("bands")
        d.functions["f-1"] = Stage.Function("f-1", unit: .gpu) { Aicode.Module(arguments: []) }
        d.inFlight = 2
        let before = "stage " + Block.digest(Data((ThisMac.shareKey(asset: "f-1", unit: .gpu) + "\nin flight 2").utf8))
        #expect(Stage.key(d) != before)
        let now = Stage.Extent(["f"], inFlight: 2, elements: ["x": 1000])
        let then = Stage.Extent(lines: ["in flight 2", "f"].map { Block.digest(Data($0.utf8)) }, elements: ["x": 1000])
        #expect(now.ratio(over: then) == nil && now.ratio(over: now) == 1)
        // One call at a time has no order to name: every block's reading stays.
        #expect(Stage.launch(1) == "in flight 1")
    }

    /// None read and the soberest fused: the forms above it never tried hold more than it — refused, the soberest's P
    /// its number.
    @Test func noneReadAndTheSoberestFusedIsRefused() throws {
        let plans = try Self.plans(1 << 40)
        let e = Stage.estimates(extents: Self.forms, measured: Self.measured(["low": -1]))
        #expect(e == [.unknown, .unknown, .fused])
        let refusal = #expect(throws: OverBudget.self) { try Stage.choose(plans, e) }
        #expect(refusal?.needed == plans[2].p + Stage.margin && refusal?.budget == 1 << 40)
    }

    /// Every form fused: refused as a lack of memory, the soberest's P its number (the one a client says).
    @Test func everyFormFusedIsRefusedWithTheSoberestsP() throws {
        let plans = try Self.plans(1 << 40)
        let e = Stage.estimates(extents: Self.forms, measured: Self.measured(["tall": -1, "mid": -1, "low": -1]))
        let refusal = #expect(throws: OverBudget.self) { try Stage.choose(plans, e) }
        #expect(refusal?.needed == plans[2].p + Stage.margin && refusal?.budget == 1 << 40)
    }

    /// Known and none holding: refused, with the number.
    @Test func noFormThatHoldsIsRefused() throws {
        let socle = try Self.plans(1 << 40)[0].p
        let e = Stage.estimates(extents: Self.forms, measured: Self.measured(["low": 100 << 20]))
        let budget = socle + Stage.margin + (50 << 20)
        let refusal = #expect(throws: OverBudget.self) { try Stage.choose(try Self.plans(budget), e) }
        // The soberest form, its estimate and the margin counted: 100 MiB read, 50 short.
        #expect(refusal?.needed == socle + (100 << 20) + Stage.margin && refusal?.budget == budget)
    }
}

/// **A form never read, bounded from its kin read at other shapes** (`Stage.estimates(extents:)`), on readings and
/// extents written by hand: a function `f` reading `x` and writing `y`.
@Suite struct StageExtents {
    static func extent(_ x: Int, _ y: Int, lines: [String] = ["f"]) -> Stage.Extent { Stage.Extent(lines: lines, elements: ["f#0 x": x, "f#0 y y out": y]) }
    /// A reading times its ratio, by the swing, the margin beside.
    static func bound(_ bytes: Int) -> Int { Int((Double(bytes) * Stage.swing).rounded(.up)) + Stage.margin }
    static func measured(_ read: [String: (reading: Int, extent: Stage.Extent)]) -> ThisMac {
        .written(read.mapValues(\.reading), extents: read.mapValues(\.extent))
    }

    /// Its own reading first; never read, the reading of its kin times its largest ratio of elements, by the swing, the margin beside.
    @Test func aLargerFormIsTheReadingTimesItsLargestRatio() {
        let m = Self.measured(["1024": (100 << 20, Self.extent(1000, 2000))])
        #expect(Stage.estimates(extents: [("1024", Self.extent(1000, 2000))], measured: m) == [.read(100 << 20)])
        #expect(Stage.estimates(extents: [("2048", Self.extent(1500, 2200))], measured: m) == [.scaled(Self.bound(150 << 20))])
    }

    /// **A reading past `Stage.reach` times smaller predicts nothing**, one argument's growth enough: the form is one never
    /// read, and the reading of a nearer form bounds it still.
    @Test func aReadingTooFarBelowBoundsNothing() {
        let short = (reading: 100 << 20, extent: Self.extent(19, 2000)), long = Self.extent(4089, 2000)
        #expect(Stage.estimates(extents: [("edit", long)], measured: Self.measured(["image": short])) == [.unknown])
        #expect(Stage.estimates(extents: [("8 times", Self.extent(152, 2000))], measured: Self.measured(["image": short])) == [.scaled(Self.bound(800 << 20))])
        let nearer = Self.measured(["image": short, "edit of one": (110 << 20, Self.extent(4089, 1000))])
        #expect(Stage.estimates(extents: [("edit", long)], measured: nearer) == [.scaled(Self.bound(220 << 20))])
    }

    /// A form whose calls hold less is bounded by the reading itself: Core AI's share beside the calls' (their functions'
    /// code) does not shrink with them.
    @Test func aSmallerFormIsNeverBelowTheReading() {
        let m = Self.measured(["1024": (100 << 20, Self.extent(1000, 2000))])
        #expect(Stage.estimates(extents: [("512", Self.extent(500, 1000))], measured: m) == [.capped(Self.bound(100 << 20))])
    }

    /// **The least bound says its nature**: from a form that holds no more, a prediction (`scaled`); from one that holds
    /// more, at most (`capped`).
    @Test func theLeastBoundSaysItsNature() {
        let m = Self.measured(["1024": (100 << 20, Self.extent(1000, 2000)), "1536": (110 << 20, Self.extent(1500, 2400))])
        #expect(Stage.estimates(extents: [("1280", Self.extent(1250, 2000))], measured: m) == [.capped(Self.bound(110 << 20))])
        #expect(Stage.estimates(extents: [("1024 again", Self.extent(1000, 2000))], measured: m) == [.scaled(Self.bound(100 << 20))])
    }

    /// Several readings of its kin: the least of their bounds.
    @Test func theLeastOfTheBounds() {
        let m = Self.measured(["1024": (100 << 20, Self.extent(1000, 2000)), "1536": (110 << 20, Self.extent(1500, 2400))])
        #expect(Stage.estimates(extents: [("2048", Self.extent(1500, 3000))], measured: m) == [.scaled(Self.bound(110 << 20 + (110 << 20) / 4))])
        #expect(Stage.estimates(extents: [("1280", Self.extent(1200, 2400))], measured: m) == [.scaled(Self.bound(110 << 20))])
    }

    /// Another kin, other arguments, a reading the fuse marked: no bound; its own mark, never taken.
    @Test func whatIsNotItsKinBoundsNothing() {
        let m = Self.measured(["other": (100 << 20, Self.extent(1000, 2000, lines: ["g"])),
                               "fewer": (100 << 20, Stage.Extent(lines: ["f"], elements: ["f#0 x": 1000])),
                               "fused": (-1, Self.extent(1000, 2000))])
        #expect(Stage.estimates(extents: [("new", Self.extent(1000, 2000))], measured: m) == [.unknown])
        #expect(Stage.estimates(extents: [("fused", Self.extent(1000, 2000))], measured: m) == [.fused])
    }

    /// A kin names its functions apart from their order, with the calls in flight and the engine that wrote them.
    @Test func theKinNamesTheFunctionsTheirFlightAndTheEngine() {
        let a = Stage.Extent(["f#0 x f16", "f#0 y out f16"], inFlight: 2, elements: [:])
        #expect(a.lines == Stage.Extent(["f#0 y out f16", "f#0 x f16"], inFlight: 2, elements: [:]).lines)
        #expect(a.lines != Stage.Extent(["f#0 x f16", "f#0 y out f16"], inFlight: 1, elements: [:]).lines)
        #expect(a.lines != Stage.Extent(["f#0 x f32", "f#0 y out f16"], inFlight: 2, elements: [:]).lines)
    }

    /// **A form is bounded by a reading that holds every line of its kin**, never the reverse: a line more is a
    /// function more, its elements in the reading's. The calls in flight are a line: one more or one less, no bound.
    @Test func aReadingWithEveryLineBoundsTheForm() {
        let m = Self.measured(["both": (100 << 20, Self.extent(1000, 2000, lines: ["f", "g"]))])
        #expect(Stage.estimates(extents: [("f alone", Self.extent(1000, 2000, lines: ["f"]))], measured: m) == [.scaled(Self.bound(100 << 20))])
        let n = Self.measured(["f alone": (100 << 20, Self.extent(1000, 2000, lines: ["f"]))])
        #expect(Stage.estimates(extents: [("both", Self.extent(1000, 2000, lines: ["f", "g"]))], measured: n) == [.unknown])
        let flown = Stage.Extent(["f"], inFlight: 1, elements: ["f#0 x": 1000]), twice = Stage.Extent(["f"], inFlight: 2, elements: ["f#0 x": 1000])
        #expect(flown.ratio(over: twice) == nil && twice.ratio(over: flown) == nil)
    }

}

/// **A stage opened beside the one that runs** (`Stage.beside`, `Ahead`, `planned`), on a simulated footprint: the one
/// that runs, its share read at 10 MiB on this Mac and 2 MiB now; beside it, a stage of the same socle.
@Suite struct StageBesides {
    static let share = 2 << 20, reading = 10 << 20

    /// The one that runs (`inFlight` naming its key apart from every other test's), its footprint at its floor, then past
    /// its arena by `share`.
    static func running(_ device: MTLDevice, inFlight: Int, read: Bool = true) async throws -> (Stage, StageSignals.Footprint, ThisMac) {
        var d = StagePlans.declaration("running")
        d.functions = [:]
        d.inFlight = inFlight
        d.cycle = []
        d.once = ["first", "g0", "g1", "g2", "g3"]
        let plan = try Stage.plan(d, files: [StagePlans.file], budget: 1 << 40, floor: StagePlans.floor)
        var measured = ThisMac()
        if read { measured.keep(reading: reading, under: Stage.key(d)) }
        let footprint = StageSignals.Footprint()
        footprint.base = StagePlans.floor
        let stage = try await Stage(device, plan: plan, files: [StagePlans.file], measured: measured) { footprint.bytes }
        let allocated = stage.arena.allocated
        footprint.lock.withLock { (footprint.arena, footprint.start, footprint.base) = (stage.arena, allocated, StagePlans.floor + allocated + share) }
        return (stage, footprint, measured)
    }

    /// The one opened beside: its socle, its key read on this Mac or not.
    static func opened(inFlight: Int, read: Bool = true) throws -> (socle: Stage.Plan, measured: ThisMac) {
        var d = StagePlans.declaration("beside")
        d.functions = [:]
        d.inFlight = inFlight
        var measured = ThisMac()
        if read { measured.keep(reading: 4 << 20, under: Stage.key(d)) }
        return (try Stage.socle(d, files: [StagePlans.file], budget: 1 << 40), measured)
    }

    /// Beside it where B holds both: planned on its peak (its footprint now, its share grown to its reading), both
    /// frozen until it closes, the second thawed then.
    @Test func aStageOpensBesideTheOneThatRunsWhereBHoldsBoth() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let (running, footprint, _) = try await Self.running(device, inFlight: 71)
        let (socle, measured) = try Self.opened(inFlight: 73)
        let ahead = Stage.Ahead()
        ahead.resolve(.stage(Stage.WeakStage(running)))
        let p = try await Stage.$ahead.withValue(ahead) { try await Stage.planned(measured: measured) { floor in ((), try socle.on(floor: floor)) } }
        #expect(p.opening.beside != nil && p.opening.trailing)
        #expect(p.plan.floor == footprint.bytes + Self.reading - Self.share)
        #expect(running.lock.withLock { running.frozen && running.largest == Self.share })
        // Frozen, it keeps nothing in flight, and reads nothing of what the other takes.
        #expect(!running.holds(expects: 0, beside: 0))
        footprint.lock.withLock { footprint.base += 500 << 20 }
        _ = running.observe()
        #expect(running.lock.withLock { running.largest } == Self.share)
        let beside = try await Stage(device, plan: p.plan, files: [StagePlans.file], measured: measured, opening: p.opening) { footprint.bytes }
        #expect(beside.lock.withLock { beside.frozen })
        await running.close()
        #expect(!beside.lock.withLock { beside.frozen })
        await beside.close()
    }

    /// The fuse stopped with two stages open: the one that computes blamed, the one beside only while it loads or once it was
    /// called, and once the other is closed.
    @Test func theFuseBlamesTheStageThatComputes() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let (running, footprint, _) = try await Self.running(device, inFlight: 79)
        let (socle, measured) = try Self.opened(inFlight: 81)
        let ahead = Stage.Ahead()
        ahead.resolve(.stage(Stage.WeakStage(running)))
        let p = try await Stage.$ahead.withValue(ahead) { try await Stage.planned(measured: measured) { floor in ((), try socle.on(floor: floor)) } }
        let beside = try await Stage(device, plan: p.plan, files: [StagePlans.file], measured: measured, opening: p.opening) { footprint.bytes }
        // Other tests' stages may be open in the process: these two only.
        let two = Set([ObjectIdentifier(running), ObjectIdentifier(beside)])
        func open() -> [ObjectIdentifier: Stage.Open] { Stage.allOpen().filter { two.contains($0.key) } }
        Stage.call(on: running.stream)
        #expect(open().count == 2 && Stage.blamed(open())?.name == "running")
        var loading = open()
        loading[ObjectIdentifier(beside)]?.loading = true
        #expect(Stage.blamed(loading)?.name == "beside")
        Stage.call(on: beside.stream)
        #expect(Stage.blamed(open())?.name == "beside")
        await running.close()
        #expect(Stage.blamed(open())?.name == "beside")
        await beside.close()
        #expect(Stage.blamed(open()) == nil)
    }

    /// A stage opened after another, not beside it, is blamed called or not: the one before it only holds its place.
    @Test func theFuseBlamesTheLastStageOpenedAlone() {
        let (idle, last) = (NSObject(), NSObject())
        let open = [ObjectIdentifier(idle): Stage.Open(key: "a", name: "idle", order: 1, budget: 0, how: "opened", called: true),
                    ObjectIdentifier(last): Stage.Open(key: "b", name: "last", order: 2, budget: 0, how: "opened")]
        #expect(Stage.blamed(open)?.name == "last")
    }

    /// After it, as alone, where a set of functions was never read here, or where it may still keep a group in flight:
    /// the one that runs thawed, the opening waits for its close.
    @Test func aStageOpensAfterTheOneThatRunsWhereNothingWasRead() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        for (runningRead, besideRead) in [(false, true), (true, false)] {
            let (running, _, _) = try await Self.running(device, inFlight: 75, read: runningRead)
            let (socle, measured) = try Self.opened(inFlight: 77, read: besideRead)
            #expect(running.beside(measured: measured) { floor in ((), try socle.on(floor: floor)) } == nil)
            #expect(!running.lock.withLock { running.frozen })
            let ahead = Stage.Ahead()
            ahead.resolve(.stage(Stage.WeakStage(running)))
            let closing = Task { try await Task.sleep(nanoseconds: 50_000_000); await running.close() }
            let p = try await Stage.$ahead.withValue(ahead) { try await Stage.planned(measured: measured) { floor in ((), try socle.on(floor: floor)) } }
            try await closing.value
            #expect(p.opening.beside == nil && p.opening.after >= 0.04)
        }
    }

    /// No stage comes: alone; the render fails meanwhile: the opening throws.
    @Test func anOpeningAheadGoesAloneOrStops() async throws {
        let alone = Stage.Ahead()
        alone.end()
        guard case .alone = try await alone.wait() else { Issue.record("not alone"); return }
        let stopped = Stage.Ahead()
        stopped.end(cancelled: true)
        await #expect(throws: CancellationError.self) { try await stopped.wait() }
    }
}
