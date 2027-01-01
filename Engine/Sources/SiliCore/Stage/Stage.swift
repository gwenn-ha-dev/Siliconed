import CoreAI
import Foundation
import Synchronization
import Metal

/// **A stage: a loop of fixed functions over an arena, planned under B before anything is allocated.**
///
///     the client    declares its stage (`Declaration`): its tensors, its weights by groups, the order its loop uses
///                   them in, its functions
///     `plan`        P = the process's floor + the socle's arena (the heap to the byte, what is apart, the surfaces:
///                   the tensors, the residents, the groups the ring cannot hold, the ring's slots), refused where
///                   P + 64 MiB passes B. Core AI's share is not on paper: it is read in flight (`signal`)
///     `choose`      of a client's forms (taller calls or bands first), each planned, the first whose P and what Core
///                   AI will hold under its functions on this Mac (read, or bounded from their kin's readings) hold
///                   under B; none, the soberest on paper where nothing bounds it from below, else refused
///     `Stage`       the arena allocated, the residents read, the ring's reader started (the groups kept from the start
///                   read ahead in the loop's order, the others through the slots), the functions loaded; views by
///                   name, groups acquired and released in the loop's order; past the loop's signal (`signal`), the
///                   cycle's groups kept in flight while what Core AI is read to hold leaves room under B; `close` lets
///                   everything go and keeps what this stage's functions were read to hold, if called; the next stage
///                   waits for the footprint only where it changes its plan (`planned`)
///
/// The engine knows tensors, groups, functions and bytes; what they compute is the client's.
public final class Stage: @unchecked Sendable {
    public let plan: Plan
    public let device: MTLDevice
    /// The stage's own queue and stream: let go with it (`close`).
    public private(set) var queue: MTLCommandQueue!
    public private(set) var stream: SerialStream!
    public private(set) var arena: Arena!
    /// The functions loaded, by the declaration's names.
    public private(set) var functions: [String: InferenceFunction] = [:]
    /// **Whether its opening compiled**: a function Core AI's cache did not hold, specialized as it loaded (`prepare`
    /// specializes them before).
    public private(set) var compiled = false
    /// The residents, by their arguments' names.
    public private(set) var residents: [String: Placed] = [:]

    private var at: [String: Int] = [:]
    var ring: Ring?
    /// The buffers a call put ahead on the stream has read or written (`GraphTraced.run`): one Core AI sees for the first
    /// time is read out of the stream's order (`Block.encode`).
    var seen = Set<ObjectIdentifier>()
    /// **What this stage's functions hold, as read**: this Mac's key for them (`key`), what it last read past the first
    /// signal (`reserve`; nil, never), the footprint as the stage reads it (the process's, unless a test says otherwise).
    public let key: String
    public internal(set) var reserve: Int?
    let footprint: @Sendable () -> Int
    let measured: ThisMac
    /// Under `lock`: Core AI's share read so far at its largest — the footprint past the floor and the arena —, and at
    /// the first signal; whether the reader keeps (`signal`).
    var largest = Int.min, first: Int?, keeping = false
    /// Under `lock`, past a climb (`rekey`): the turn its functions are first called in, the share then, and the growth
    /// it expects.
    var climbed: (turn: Int, share: Int, expects: Int)?
    /// Under `lock`: the groups the reader decided to keep whose heap is not allocated yet (`keeps`, `Arena.grow`) —
    /// counted by every decision against B meanwhile, a climb's as the reader's.
    var promised = 0
    /// Under `lock`: the bytes of the groups kept past the signal, each counted as its place is taken (`Stages.Event.kept`).
    private var keptInFlight = 0
    /// Under `lock`: the stage opened whole (its functions loaded); a stage whose opening threw keeps no reading.
    private var ready = false
    /// What its client took or gave back since it opened that no stage holds (`Stage.shift`).
    let shifted = Atomic<Int>(0)
    /// Under `lock`: **its client between two passes** (`pause`, `resume`): what the footprint holds meanwhile is the
    /// client's, no reading of the stage's.
    var paused = false
    /// **The share at its peak, read every millisecond**: a call's working memory is taken and given back within the
    /// call, between two of the stage's readings (the share read at the uses 1 826 MiB at most, the fuse's
    /// footprint 156 MiB above it under the same arena, at B = 4). Under `lock`, the loads under way (`loading`): what a
    /// function's loading takes is the load's, not the calls', and none is read or kept meanwhile.
    var watch: FootprintWatch?
    var loads = 0
    /// Under `lock`: the key the stage's reading is kept under (its own, or the functions a client loaded in flight:
    /// `rekey`), what those functions hold (`Extent`, kept beside the reading), and the share at its largest since.
    public internal(set) var readingKey: String
    var readingExtent: Extent?
    var keyed = 0
    /// What the engine predicted the functions of its opening key would hold (`estimates`, read once as it opened): a
    /// reading of its own, or a bound scaled from its kin's — a bound that only caps is no prediction; nil, none, and
    /// from a rekey on, whose growth is another estimate. Posted beside the reading kept (`ThisMac.StageMeasure.predicted`).
    var predictedReading: Int?
    var use = 0
    /// What its close left, once closed (`Stages` told once): a stage may be closed again by its owner's `deinit`.
    private var settled: Settled?
    /// Its stream's identity, which a call on it marks (`called`).
    var streamID: ObjectIdentifier?
    let lock = NSLock()
    /// The footprint before the stage allocated (as its `footprint` reads it: a test's own).
    public var before: Int { atOpening.before + shifted.load(ordering: .relaxed) }
    private let atOpening: (before: Int, rest: Int)
    /// The floor its share is read over: its plan's, as its client moved it since.
    var floor: Int { plan.floor + shifted.load(ordering: .relaxed) }
    /// The process's before the stage allocated: where it comes back to once the stage is let go (`rested`) — opened
    /// beside another, where the process came back to before that one; planned on what trails, the rest it was judged
    /// against (`Opening.rested`). Its own footprint there, what trails in it, made the next stage find the process
    /// back and wait for nothing: never read, it took its first reading on a floor what trailed left while it ran
    /// (the M5 Pro: a stage of bands opened on 1.34 GiB under a rest of 4.08 GiB the block before it handed
    /// on, a reading of 0 kept).
    var rest: Int { atOpening.rest + shifted.load(ordering: .relaxed) }
    /// Under `lock`: **beside another stage** (`beside`): the stage that runs while another opens beside it, and the one
    /// opened beside it until the first is closed, read nothing and decide nothing in flight. The stages opened beside it, thawed at its close; whether
    /// its close began.
    var frozen = false
    var besides: [WeakStage] = []
    var closing = false
    /// Its close, as a wait for it reads it (`awaitClose`).
    let life = Life()
    /// **Its floor holds what the stages before it let go** (`Opening.trailing`): a reading short by what left meanwhile,
    /// it keeps no first one (`keep`).
    let trailing: Bool
    /// When it began allocating (`Stages`).
    private let began = DispatchTime.now().uptimeNanoseconds
    /// **Whether it records what it does** (`Stages.tracing`, read once here): its opening and close piece by piece, its
    /// calls as they ran (`Block`, `BandStage`).
    public let traced = Stages.tracing
    /// What the runs of a program that holds its state here executed (`GraphState.Session`, one run after another),
    /// told once, at the close.
    var ran = Stages.Ran()

    /// **The stage of `plan`**: the arena allocated (its tensors zeroed), the residents read, the groups kept from the
    /// start placed and read ahead in the loop's order by the ring's reader (which reads the others into its slots), the
    /// functions loaded while it reads. `files`: the plan's, opened again past the system's
    /// cache for the reader. `measured`: where the reserve is read (`ThisMac.reserves`). `opening`: how its plan was
    /// taken (`planned`).
    public init(_ device: MTLDevice, plan: Plan, files: [SafeTensors], measured: ThisMac = .current, opening: Opening = Opening(),
                footprint: @escaping @Sendable () -> Int = Memory.footprint) async throws {
        let mark = Mark(.opening, plan.declaration.name)
        mark?.begin()
        defer { mark?.end() }
        self.plan = plan
        self.device = device
        self.footprint = footprint
        self.measured = measured
        trailing = opening.trailing
        key = Self.key(plan.declaration)
        readingKey = key
        readingExtent = plan.declaration.extent
        predictedReading = switch Self.estimates(extents: [(key, plan.declaration.extent)], measured: measured, budget: plan.budget)[0] {
        case .read(let bytes), .scaled(let bytes): bytes
        default: nil
        }
        reserve = measured.reserve(key)
        atOpening = (footprint(), min(Memory.footprint(), opening.beside?.running.stage?.rest ?? .max, opening.rested ?? .max))
        frozen = opening.beside != nil
        loads = 1
        defer { lock.withLock { loads -= 1 } }
        opened(key, beside: opening.beside?.running.stage)
        live(true)
        // An opening ahead waits for the next stage the process opens (`Ahead.next`), one opened ahead never.
        if Self.ahead == nil { Ahead.fire(self) }
        Stages.tell(.opened(plan))
        let d = plan.declaration
        // The trace's pieces of the opening, each to its end; nothing read while it is off.
        var pieces: [(String, UInt64)] = []
        func piece(_ name: String) { if traced { pieces.append((name, DispatchTime.now().uptimeNanoseconds)) } }
        guard let queue = device.makeCommandQueue() else { throw Failure("no command queue") }
        self.queue = queue
        stream = SerialStream(commandQueue: queue)
        listen(stream)
        let arena = try Arena(device, bytes: plan.heap + plan.apart, apart: plan.apart)
        // Under the lock: a stage opening beside reads it (`peak`).
        lock.withLock { self.arena = arena }
        for t in d.tensors {
            let key = switch t.place {
            case .heap: arena.take(t.bytes)
            case .apart: arena.take(apart: t.bytes)
            case .surface(let shape, let element): arena.take(surface: shape, element: element)
            case .units(let width, let height, let element): arena.take(units: t.bytes, width: width, height: height, element: element)
            }
            at[t.name] = key
            memset(arena.pointer(key), 0, t.size)
        }
        piece("arena")
        // The functions loaded while the residents and the kept groups are read: Core AI loads them, and `aned` the ANE's,
        // while the reader converts on the cores — one after the other until then, 0.08 to 0.71 s of residents and 0.22
        // to 0.46 s of loading at a warm 30-block transformer's opening (the M1 Pro, the trace).
        let declared = d.functions.sorted(by: { $0.key < $1.key }), stage = d.name
        let loading = Task { () async throws -> Loaded in
            var l = Loaded()
            for (name, f) in declared {
                try Task.checkCancellation()
                let one = try await Functions.loaded(try Functions.asset(f.asset, f.build), unit: f.unit, stage: stage)
                l.functions[name] = one.function
                l.compiled = l.compiled || one.compiled
            }
            return l
        }
        do {
            let surfaces = d.surfaces, sizes = plan.sizes
            // The staging: one, the reader's, the residents read through it before the reader starts.
            let staging = sizes.staging
            let stagingKey = staging > 0 ? arena.take(staging) : nil
            for (file, entries) in try Self.byFile(d.residents, files) {
                let placed = Weights.place(try Weights.layout(entries, in: file), in: arena, surfaces: surfaces)
                try await Weights.read(entries, from: file, into: placed, arena: arena, staging: arena.pointer(stagingKey!))
                residents.merge(placed) { $1 }
            }
            piece("residents")
            // The kept groups' places, the ring's slots.
            var groupFile: [String: Int] = [:]
            for (g, entries) in d.groups {
                let f = try Self.file(of: entries, g, files)
                groupFile[g] = files.firstIndex { $0 === f }!
            }
            var layouts: [String: [Weights.Slot]] = [:]
            for (g, entries) in d.groups { layouts[g] = try Weights.layout(entries, in: files[groupFile[g]!]) }
            var bound: [String: [String: Placed]] = [:]
            for g in plan.kept { bound[g] = Weights.place(layouts[g]!, in: arena, surfaces: surfaces) }
            var slots: [[String: Placed]] = []
            if plan.depth > 0, let s = d.slot { slots = (0..<plan.depth).map { _ in Weights.place(layouts[s]!, in: arena, surfaces: surfaces) } }
            if !plan.kept.isEmpty || !slots.isEmpty {
                let uncached = try files.map { try $0.reopened(uncached: true) }
                let groups = d.groups, fileOf = groupFile, laid = layouts
                // Past the signal, a group of the cycle that rides the ring may be kept: in a heap of its own, or its own
                // surfaces (`Arena.grow`).
                let keeps = slots.isEmpty ? [] : Set(d.cycle.filter { !plan.kept.contains($0) && sizes.rides($0) })
                let slotBytes = slots.isEmpty ? 0 : sizes.slot
                ring = Ring(slots: slots, once: d.once, cycle: d.cycle, bound: bound, keeps: keeps, place: { [weak self] g in
                    defer { self?.delivered(sizes.groups[g]!) }
                    let heap = surfaces ? 0 : try arena.grow(bytes: sizes.groups[g]!)
                    self?.lock.withLock { self?.keptInFlight += sizes.groups[g]! }
                    return Weights.place(laid[g]!, in: arena, heap: heap, surfaces: surfaces)
                }, keep: { [weak self] g, unwritten in
                    self?.keeps(sizes.groups[g]!, pending: unwritten * slotBytes, allocated: arena.allocated) ?? false
                }, kept: { [weak self, fromStart = plan.kept.count, weights = plan.weights, name = plan.declaration.name] n in
                    Stages.tell(.kept(stage: name, fromStart + n, weights: weights + (self?.lock.withLock { self?.keptInFlight } ?? 0)))
                }, fill: { g, place in
                    try await Weights.read(groups[g]!, from: uncached[fileOf[g]!], into: place, arena: arena, staging: arena.pointer(stagingKey!))
                })
            }
        } catch {
            loading.cancel()
            _ = try? await loading.value
            throw error
        }
        piece("ring")
        watch = FootprintWatch { [weak arena, weak self, planned = plan.floor] in
            footprint() - (self?.floor ?? planned) - (arena?.allocated ?? 0)
        }
        // Its opener stopped (its client cancelled meanwhile): no function loaded after the one under way, which
        // may be a compilation of minutes the first time.
        let loaded = try await withTaskCancellationHandler { try await loading.value } onCancel: { loading.cancel() }
        functions = loaded.functions
        compiled = loaded.compiled
        self.loaded()
        watch?.reset()
        lock.withLock { ready = true }
        piece("functions")
        // Opened beside a stage that runs: thawed at its close, or now where it closed meanwhile.
        opening.beside?.adopt(self)
        if traced {
            // From its planning: the plan (its forms judged, twice where what trails was weighed), the waits for the
            // stage to open beside and for the one it could not go beside (`planned`), beside one or not, the wait for
            // what the stages before let go, then the pieces above.
            var from = began
            let waits = opening.ahead + opening.after + opening.waited
            let planning = opening.start.map { [Stages.Piece(name: "plan", seconds: Double(began &- $0) / 1e9 - waits)]
                + (opening.ahead > 0 ? [Stages.Piece(name: "ahead", seconds: opening.ahead)] : [])
                + (opening.after > 0 ? [Stages.Piece(name: "after", seconds: opening.after)] : [])
                + (opening.beside != nil ? [Stages.Piece(name: "beside", seconds: 0)] : [])
                + (opening.path.map { [Stages.Piece(name: $0, seconds: 0)] } ?? [])
                + (opening.waited > 0 ? [Stages.Piece(name: "footprint back", seconds: opening.waited)] : []) } ?? []
            Stages.tell(.traced(.opening(stage: d.name, start: opening.start ?? began, pieces: planning + pieces.map { name, end in
                defer { from = end }
                return Stages.Piece(name: name, seconds: Double(end &- from) / 1e9)
            })))
        }
    }

    /// A stage's functions as its opening loaded them, by the declaration's names, and whether any compiled.
    private struct Loaded: @unchecked Sendable {
        var functions: [String: InferenceFunction] = [:]
        var compiled = false
    }

    /// **Functions loaded in flight** (`body`: a client's taller calls, another share of the ANE): nothing read or kept
    /// meanwhile, the peak read from its end.
    public func loading<T>(_ body: () async throws -> T) async rethrows -> T {
        lock.withLock { loads += 1 }
        defer {
            watch?.reset()
            lock.withLock { loads -= 1 }
        }
        return try await body()
    }

    /// A stage let go by its owner without `close` (a stage of bands', with its pass) keeps its readings all the same.
    deinit {
        // Unwaited: a read under way ends first, then the reader lets the arena go — after the functions, where a
        // stage with a ring is let go unclosed.
        ring?.halt()
        watch?.stop()
        opened(nil)
        live(false)
        let closed = lock.withLock { settled != nil }
        if !closed && lock.withLock({ ready }) { keep() }
        if !closed { Self.rested(on: rest) }
        listen(nil)
        if !closed { ended() }
    }

    /// **What this stage read, kept on this Mac**, at its largest: the share read since its key, the reading of the
    /// functions it names (`ThisMac.StageMeasure.reading`); what Core AI's share grew past the first signal, the reserve
    /// of its functions (`ThisMac.StageMeasure.reserve`) — not past a climb: a reserve counts from a stage's first signal
    /// on its functions, where a stage opened on them gives it (read past a climb from a signal of the main pass,
    /// 31 MiB; opened on the same functions, the first signal in a pass of keys before it, the share grew 194 MiB past the
    /// margin and the fuse stopped a run at B = 10). At the close or the stage let go, and wherever its client knows every
    /// function was called (`Bands`, a pass done: a client may hold its stage until the process ends). One write, with
    /// what the process kept for it (`ThisMac.later`: the heights it climbed from, the block's measures) — a close wrote
    /// the whole file twice, and a run of a few stages ten times. A stage none of whose functions was called since its opening or its
    /// last climb keeps nothing of its own (`called`).
    public func keep() {
        guard plan.declaration.keepsReadings, called() else { ThisMac.flush(); return }
        // The share's peak, as the first signal marks it (`signal`): what is left of it once the calls are done is lower, and
        // a reserve counted to it came out 0. Frozen (`beside`), the peak before it froze (`read` takes none past it).
        read()
        let share = lock.withLock { largest }
        let (keyed, key, extent, first, climbed, predicted) = lock.withLock { (self.keyed, self.readingKey, self.readingExtent, self.first, self.climbed != nil, self.predictedReading) }
        let (budget, trailing) = (plan.budget, trailing)
        // A first reserve only once two whole turns ran, every function seen called twice (`signal`): a loop stopped after its
        // first step read less than its functions take, and the next would keep groups on it from its first signal.
        let whole = plan.declaration.cycle.isEmpty || lock.withLock { turn(next: true) } >= 2
        let reserve = climbed ? nil : first.map { max(share, $0) - $0 }
        try? ThisMac.update { m in
            Self.keep(&m, reading: keyed, under: key, extent: extent, budget: budget, first: !trailing, predicted: predicted)
            // A growth read while what trails left comes out short by it: over one kept, at its largest, it does nothing.
            if let reserve, !trailing && whole || m.reserve(key) != nil { m.keep(reserve: reserve, under: key) }
        }
    }

    /// Functions let go before the stage is: what their client no longer calls (Core AI's memory of a function goes
    /// with it).
    public func drop(_ names: [String]) { for n in names { functions[n] = nil } }

    /// The tensor `name` from byte `offset` as a function reads it: its surface (what the ANE reads) only whole, from
    /// its first byte; past it, the GPU's buffer over the same bytes. Part of the tensor from a page, a buffer of its own
    /// over its bytes, to its last element's end (`Arena.part`).
    public func view(_ name: String, _ shape: [Int], _ type: NDArray.ScalarType, strides: [Int] = [], bytes offset: Int = 0) -> View {
        guard let key = at[name] else { preconditionFailure("\(plan.declaration.name): no tensor \(name)") }
        let buffer = arena.buffer(key), steps = strides.isEmpty ? Layout.rowMajor(shape) : strides
        // A surface's rows lie packed (`Arena.take(surface:)`): a view of it reads them so or not at all.
        precondition(arena.surface(key) == nil || steps == Layout.rowMajor(shape), "\(name): a surface viewed with strides \(steps)")
        let extent = View.extent(shape, steps, type)
        // A surface's part (`Arena.part`) keeps the surface from its start: the GPU reads the part, the ANE the surface.
        if offset + extent < buffer.length || offset > 0, let part = arena.part(key, from: offset, bytes: extent) {
            return View(buffer: part, type: type, shape: shape, strides: strides, surface: offset == 0 ? arena.surface(key) : nil)
        }
        return View(buffer: buffer, offset: offset, type: type, shape: shape, strides: strides, surface: offset == 0 ? arena.surface(key) : nil)
    }

    /// The tensor `name` as the ANE reads it: its surface from byte `offset` (a unit of `Arena.take(units:)`, or a
    /// surface whole from 0).
    public func neuralView(_ name: String, _ shape: [Int], _ type: NDArray.ScalarType, bytes offset: Int = 0) -> View {
        guard let key = at[name], let s = arena.surface(key) else { preconditionFailure("\(plan.declaration.name): \(name) is no surface") }
        return View(buffer: arena.buffer(key), offset: offset, type: type, shape: shape, surface: s)
    }

    /// A weight placed (a resident, a group's) as a function reads it, at `shape` if given (the same bytes at another
    /// rank: `[k, n]` codes read as `[1, k, n]`).
    public func view(_ p: Placed, _ shape: [Int]? = nil) -> View {
        precondition(shape == nil || shape!.reduce(1, *) == p.shape.reduce(1, *), "a weight of \(p.shape) viewed as \(shape!)")
        return View(buffer: arena.buffer(p.offset), type: p.type, shape: shape ?? p.shape, surface: arena.surface(p.offset))
    }

    /// The bytes of the tensor `name`, for the CPU to write or read.
    public func pointer(_ name: String) -> UnsafeMutableRawPointer {
        guard let key = at[name] else { preconditionFailure("\(plan.declaration.name): no tensor \(name)") }
        return arena.pointer(key)
    }

    /// A group's weights while the loop holds them: kept (`use` nil) or a slot of the ring; `turn`, the loop's use.
    public struct Held: @unchecked Sendable {
        public let group: String
        public let weights: [String: Placed]
        public let use: Int?
        public let turn: Int
    }

    /// **The group's weights, once read**: kept, or the ring's next use, which must be the loop's next (the order
    /// declared: `once`, then `cycle` over and over). Released (`release`) once the last call that reads it is done.
    public func acquire(_ group: String) async throws -> Held {
        guard let ring else { preconditionFailure("\(plan.declaration.name): \(group) neither kept nor in a ring") }
        let m = lock.withLock { () -> Int in defer { use += 1 }; return use }
        read()
        let (weights, n) = try await ring.acquire(m, group)
        return Held(group: group, weights: weights, use: n, turn: m)
    }

    /// **The loop's use `turn`, ahead of its acquisition**: its group and its weights once read (`Ring.peek`), the loop's
    /// own order untouched — what the CPU prepares for a unit while the group before computes. Nil past the loop, or
    /// once `stopPeeking`.
    public func upcoming(_ turn: Int) async -> (group: String, weights: [String: Placed])? {
        guard let ring, let g = ring.group(turn), let w = await ring.peek(turn) else { return nil }
        return (g, w)
    }

    /// Every `upcoming` under way returns nil, and none waits again: what prepares ahead lets the stage close.
    public func stopPeeking() { ring?.stopPeeking() }

    /// The held group done: its slot may take the ring's next read (a kept group stays).
    public func release(_ held: Held) {
        if let n = held.use { ring?.release(n) }
    }

    /// The groups kept so far, from the start or past the signal, in the order read.
    public var kept: [String] { ring?.keptGroups ?? plan.kept }

    /// What a stage let go left (`close`, at once), or what the stages let go left once waited for (`settle`): the
    /// footprint against where the process comes back to, the seconds waited, the arenas still alive and their heaps
    /// still held.
    public struct Settled: Sendable {
        public let footprint, before: Int
        public let seconds: Double
        public let alive, held: Int
        public var line: String {
            (footprint >= before ? "+" : "") + Memory.mib(footprint - before) + String(format: " after %.2f s", seconds)
                + (alive + held == 0 ? "" : ", arenas alive \(Memory.mib(alive)), held \(Memory.mib(held))")
        }
    }

    /// **Everything let go** — the reader stopped, the arena, then the functions, the queue and the stream —, no wait:
    /// the process comes back to the footprint before the stage (`rested`), and the next stage waits for it only where
    /// that changes its plan or its reading (`planned`). A function holds its last call's buffers until it is let go
    /// (`Arena.take(apart:)`). **The arena before the functions that read it**: a heap let go after them stays billed to
    /// the process 12 to 36 s, before them 0.06 s (the M1 Pro, the graphics ledger; the int8 trial's arena
    /// likewise). On the M5 Pro either order leaves within 2 s.
    @discardableResult
    public func close() async -> Settled {
        // Closed again (its owner's `deinit`): what the first close left, nothing let go twice.
        let done = lock.withLock { settled }
        if let done { return done }
        let start = DispatchTime.now().uptimeNanoseconds
        let mark = Mark(.closing, plan.declaration.name)
        mark?.begin()
        defer { mark?.end() }
        let kept = self.kept.count
        lock.withLock { closing = true }
        await ring?.stop()
        lock.withLock { ring = nil }
        // A client an error stopped mid-pass leaves calls on the stream: the GPU reads and writes the arena until they are
        // done, and its surfaces are held by the arena alone.
        if let stream { await Run.finish(stream) }
        await ran.tell(plan.declaration.name, plan.declaration.functions)
        opened(nil)
        live(false)
        keep()
        listen(nil)
        watch?.stop()
        residents = [:]
        // Cleared under the lock (`read`, `peak`: another thread's), let go outside it: what it returns dies with the statement.
        _ = lock.withLock {
            defer { (arena, watch) = (nil, nil) }
            return (arena, watch)
        }
        functions = [:]
        stream = nil
        queue = nil
        let t = DispatchTime.now().uptimeNanoseconds
        Self.rested(on: rest)
        let settled = Settled(footprint: Memory.footprint(), before: before, seconds: 0, alive: Arena.alive, held: Arena.lingering)
        if traced {
            Stages.tell(.traced(.closing(stage: plan.declaration.name, start: start,
                                         pieces: [Stages.Piece(name: "let go", seconds: Double(t &- start) / 1e9)])))
        }
        Stages.tell(.closed(plan, seconds: Functions.seconds(since: began), kept: kept))
        lock.withLock { self.settled = settled }
        ended()
        return settled
    }
}
