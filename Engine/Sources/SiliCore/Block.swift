import CoreAI
import CryptoKit
import Foundation
import Metal

/// **A block: a transformer's loop as its client declares it, run by the engine.** The client writes its functions
/// (`Form.module`, the edges) and says what each argument is: rows of a per-row tensor (`Rows`, a stream two buffers in
/// turn), a tensor, a weight. The engine builds every function at the shapes its calls take, names each asset by its
/// bytes, plans the stage under B (`Stage.plan`), binds each argument of each call by its name and its signature, puts the
/// calls on the stream ahead of the GPU, and shares the passes with the ANE.
///
///     a group      weights a form computes with (a layer), kept or read through the ring (`Stage`)
///     a form       steps over rows (`either` unit, or the GPU's), grouped by the engine into the GPU's functions
///                  (`Fusion`), the ANE's a step each
///     a pass       the rows a group's steps cover, the part the ANE may take (`shareable`, from the pass's first row)
///     an edge      a function called once (an embedding, a head), its rows from a given one; the GPU's or the ANE's
///
/// **An argument is bound by its name, first match** (`resolve`): the call's binding, the step's, the pass's, the form's;
/// a step's `whole` (rows from 0); an input named as a weight of the group or a resident; a per-row tensor (the call's
/// rows; a stream's current buffer, its `next` name the other); the group's own per-row tensor or tensor (`<group>.<name>`);
/// a tensor.
///
/// **Tall calls** (`calls`): a function of the GPU's is one call over the pass, one of either unit one call over the rows
/// past the ANE's; a call's height is its rows rounded up to 64, the rows past the pass computed and never read, so that
/// no remainder takes a call of its own (measured 19/11 on the M5 Pro, a transformer of 6 billion bf16 weights on the
/// GPU alone at 4128 rows: the 64-row remainder +0.13 s a cycle, tiles of 1024 beside the ANE +5 to +8 % on the GPU
/// against one call). A height met first is built and specialized then, once a Mac. Every height is planned — one call
/// a pass, then equal calls of 4096 rows at most, 2048, 1024 — and the stage takes the tallest whose P and what Core AI
/// was read to hold under its functions on this Mac, or a bound from what it held under their kin at another height or
/// size (`extent`, `Stage.estimates`), hold under B (`Stage.choose`); nothing of their kin read, the soberest whose
/// socle holds.
///
/// **What Core AI holds is read in flight** (`Stage.signal`): no share counted in P; the block gives the stage its signal
/// once the second group of a pass is done, from which the ring's reader keeps the cycle's groups while B holds them.
///
/// **Calls put ahead**: each GPU call is encoded while the one before runs (the arena tracked: `Arena`), each waited for
/// only where its bytes are read: before a function is called again (one invocation in flight: Core AI allocates another
/// working memory for a second), before the ANE reads what the GPU wrote (the ANE's call waits for the GPU's calls
/// before it), before the CPU reads (`pointer`, `values`), before a slot of the ring is read again.
///
/// **The ANE's share** (`Share`) in units of `unit` rows of the shareable rows from their start, every unit one call of
/// one ANE function a step, from its byte offset in each per-row tensor's surface (`Arena.take(units:)`): none, a
/// control's (`told`), or followed in flight (`rebalance`) — each cycle's calls timed and smoothed, the share moved at
/// the next cycle to the one `predicted` to finish first (phase by phase, as `run` orders the calls) among those that
/// hold under B, where what it gains over the cycles left pays its move, its rows kept on this Mac with the height of
/// the calls it was judged at (`ThisMac.flights`). A key never run here starts at the share this Mac's ANE and GPU
/// balance at (`ThisMac.Capacity.ratio`). **The unit is
/// the engine's**, fixed by arithmetic (`neuralUnit`): a finer unit balances the two closer, each a call more of the
/// ANE's.
public final class Block: @unchecked Sendable {
    // MARK: - The block

    public let declaration: Declaration
    public let stage: Stage
    /// The tallest call now: nil, a call a step and a pass (`heights`, `climb`).
    public var cut: Int? { heights[height].cut }
    /// The heights the calls may take, the tallest first, and the one taken; the turns of the cycle begun at it.
    let heights: [Height]
    var height: Int
    var turns = 0
    /// The ANE's unit (rows: `neuralUnit`), the shareable units, the ANE's now (0: the GPU alone).
    public let unit: Int, total: Int
    public internal(set) var units: Int
    /// The shareable rows; the per-row tensors the ANE reads, on surfaces (`places`).
    let shareable: Int
    let neuralRows: Set<String>
    /// **The share of none, visited** (`probe`): two cycles at 0 rows — the GPU alone on the same weights, its steps grouped
    /// as at none (`Fusion.alone`) —, the first cold (its calls carry their first calls), the second against a warm cycle at
    /// the share; the faster kept. Visited from the share the curve predicts the best, where it predicts none the fastest
    /// (`rebalance`): a point of the curve like any other share, predicted from the cycles at a share and κ (`ThisMac.Capacity.alone`) — where κ is not known yet, at its bound, which the
    /// visit then measures —, not measured on each key. `cold`, `measured`: at 0 now, the share it left and that share's
    /// cycle seconds. Nil: none to run.
    var zero: Zero?
    enum Zero: Equatable { case cold(rows: Int, seconds: Double), measured(rows: Int, seconds: Double) }
    /// **κ for this block** (`ThisMac.Capacity.alone`): its arithmetic's on this Mac at the opening, then its own once it
    /// visited the share of none; nil, unknown.
    var alone: Double?
    /// Whether it visited the share of none: once a block, and once more past a climb (`climb`).
    var zeroVisited = false
    /// **The share of none to measure, whatever the curve predicts** (`rejudges`): the share it started at was judged at
    /// another height, or it visited none before its calls climbed. Calls of another height cost the GPU alone otherwise
    /// than a share: the curve and κ read at one height do not predict none at another.
    var rejudge = false
    /// The buffers a GPU call has read or written (`encode`).
    var seen = Set<ObjectIdentifier>()
    /// **The calls Metal leaves unordered** (`ordered`): those put on the stream and not known done that read or wrote a
    /// tensor outside the heaps, each its spans and the task done once it is.
    var unordered: [(spans: [Span], done: Task<UInt64, Never>)] = []
    /// The cycle under way, told once done (`Stages.Event.cycle`); the calls of the cycle before, summed once timed
    /// (`rebalance`).
    var begun: Begun?
    var lastCalls: Stages.Calls?
    /// **A cycle begun** (`run`, at its first group): its start and its calls' first — what its start did between them (a
    /// climb, the share judged, a move, the forms weighed: `climb`, `rebalance`, `weigh`) is the engine's work, not the
    /// share's —; the ANE's rows over it and their unit, whether it measures the share of none (`zero`), what its start
    /// loaded, whether it is the block's first, whether its start's move to the share of none was refused under B,
    /// whether a load at its start compiled (the first: the stage's opening).
    struct Begun {
        let at, calls: UInt64
        let rows, unit: Int
        let trying: Bool
        let moved, climbed: Double?
        let first, refused, compiled: Bool

        /// **The seconds the share is weighed by**, the next cycle starting at `end`: its calls' span. Counted from its
        /// start, less what a move or a climb loaded, the forms of every share built at a first warm cycle's start, both
        /// units idle, passed for the share's: 1.20 s of a cycle of 5.31 on the M1 Pro (04/12/2026, a transformer of 2
        /// billion weights on its codes, 4096 rows), the noise read 0.80 for ≈ 0.4, the share of none judged against 5.31
        /// for ≈ 4.1 and kept, its last two cycles 1.6 s slower each.
        func seconds(until end: UInt64) -> Double { Double(end &- calls) * 1e-9 }

        /// Its functions the ones the cycle before it called: nothing moved nor climbed at its start, not the first.
        var warm: Bool { moved == nil && climbed == nil && !first }

        /// The cycle as the flight observes it (`Observation`), the next starting at `end`.
        func observed(until end: UInt64) -> Observed { Observed(seconds: seconds(until: end), warm: warm, compiled: compiled) }
    }
    /// The share of none refused under B at this cycle's start (`probe`): told with the cycle, measured again at the next
    /// opening (its pace not kept).
    var zeroRefused = false
    /// **What the cycle under way executes**, by unit, added up as its calls are made (`Signature.flops`, counted once as
    /// each function was written): integers, no timing of their own; told with the cycle (`Stages.Cycle.flops`).
    var flops = Stages.Flops()
    /// **The share a move kept** (`move`), written with the stage's close (`keepMeasured`); nil, none since the
    /// opening or the last judgment of the share of none (`zeroMeasured`, written at once).
    var kept: ThisMac.Flight?
    /// No share was kept for its key when it opened, none judged since: the share it runs at is kept at its close.
    var keepsShare: Bool
    /// The mixed streams' first rows in the ANE's format (`convert`): beside a GPU in another format, what the last pass
    /// shared.
    var besideRows = 0
    /// **What the block executed since its opening, over its span** (`Stages.Work`, told at its close): its calls' FLOP,
    /// its first call put on the stream, its last one's end as a wait read it (`settled`, an ANE call's own end).
    var worked = Stages.Flops(), firstCall: UInt64?, lastEnd: UInt64 = 0
    /// **The trace** (`Stage.traced`, read at the opening): the calls recorded since the cycle under way began (before
    /// the first, since the opening), each GPU call's end and the one's before it as their waits write them; the groups
    /// run so far, an ordinal each, and the one running; the cycles told; the last GPU call's end on the stream; the
    /// copies of the ANE's weights the copier wrote.
    let traced: Bool
    let tracedCopies: Stages.Copies?
    var recorded: [Recorded] = []
    var traceGroup = 0, groupRunning: Int?, traceCycles = 0
    var streamEnd: Stages.End?
    var pendingTrace: PendingTrace?
    /// A run of calls recorded, its cycle's ordinal and span (`nil`: a run outside the cycles, to its last call's end).
    struct PendingTrace {
        let cycle: Int?
        let start, end: UInt64?
        let records: [Recorded]
    }
    struct Recorded {
        var call: Stages.Called
        var end: Stages.End? = nil, after: Stages.End? = nil
        var encoded: UInt64 = 0
    }
    /// What the loop waited for the ring's weights, in seconds; what building and naming the functions took at open.
    public internal(set) var waited = 0.0
    public let named: Double

    let share: Share
    /// The block's key on this Mac: its ANE's steps and its shareable rows (`ThisMac.flights`, `rates`); its
    /// arithmetic (`arithmetic`: `ThisMac.capacities`).
    let key: String, arithmetic: String
    /// **What the share follows** (`rebalance`): the shares of whole units that hold under B as estimated (`admit`; a
    /// move refused in flight takes its share out); each cycle's calls smoothed (`smoothed`); the noise between two warm
    /// cycles at one share and what a move costs, both measured on this block (`observation`); the cycles its client said
    /// are left (`expect`); the ANE's rate against the GPU's, smoothed; the loads in flight that compiled (`load`).
    var admitted: Set<Int>?
    /// The forms `admit` will weigh, built beside the cycles (`weigh`): the height and the functions they were built from.
    var weighing: (cut: Int?, base: Set<String>, forms: Task<[(key: String, extent: Stage.Extent)]?, Never>)?
    var smoothed: [[Timed]] = [], smoothedAt: Int?
    var observation = Observation(), left: Int?
    var ratio: Double?
    var compilations = 0
    var functions: [String: InferenceFunction]
    var signatures: [String: Signature]
    /// Each form's functions of the GPU's rows (`Fusion`).
    let fusions: [String: Fusion]
    let groups: [String: Group]
    let forms: [String: Form], passes: [String: Pass], perRow: [String: Rows]
    let resolver: Resolver
    var current: [String: Int] = [:]
    var held: (group: Group, weights: Stage.Held)?
    /// **The ANE's copies of the codes** (`copy`): the codes its functions read, by name, one copy each; the turn of the
    /// loop whose first codes are copied or under way, and which; what each run reads in each of its stretches of the
    /// ANE (`stretches`, by form, pass and last step); the jobs that make them, in order.
    let copies: Set<String>
    var ahead: (turn: Int, names: Set<String>)?
    var stretches: [String: [Set<String>]] = [:]
    let copier = SerialJobs()
    /// The last call of each function on the stream, and the last of all: each a task done when it is.
    var marks: [String: Task<UInt64, Never>] = [:], last: Task<UInt64, Never>?
    /// **Core AI's value of each view a chained call reads** (`chain`), made once and given again at every call: a view of
    /// the arena is the same bytes from call to call (a slot of the ring is rewritten in place, its call ordered as
    /// before). Made at every call, 36 chained calls of one row made some 400 a pass; made once, Core AI's CPU fell by
    /// 44 % and its `IOSurfaceCreate` from 384 to 42 ms over the same 3 s (23/11, the M5 Pro).
    var values: [ValueKey: InferenceFunction.AsyncValue] = [:]
    struct ValueKey: Hashable { let buffer: ObjectIdentifier, offset: Int, type: NDArray.ScalarType, shape: [Int], strides: [Int] }
    var cycleRecords: [[Timed]] = []
    /// The pass the last groups ran over, and how many in a row (`signal`).
    var pass: String?, inPass = 0

    /// A function's arguments and results: their shapes and types, as its module declares them.
    struct Signature {
        var inputs: [(String, [Int], NDArray.ScalarType)]
        var outputs: [(String, [Int], NDArray.ScalarType)]
        /// What one call executes (`Aicode.Module.flops`).
        var flops: Int
        init(_ m: Aicode.Module) {
            func t(_ e: Aicode.Entry) -> ([Int], NDArray.ScalarType) { let (s, el) = Aicode.shape(e); return (s, Block.scalar(el)) }
            inputs = zip(m.argumentNames, m.body.arguments).map { n, e in let (s, ty) = t(e); return (n, s, ty) }
            outputs = m.outputs.map { o in let (s, ty) = t(m.body.types[o.value]); return (o.name, s, ty) }
            flops = m.flops
        }
    }

    static func scalar(_ e: Aicode.Element) -> NDArray.ScalarType {
        switch e {
        case .f32: .float32
        case .f16: .float16
        case .bf16: .bfloat16
        case .si8: .int8
        case .si32: .int32
        default: preconditionFailure("no argument of \(e)")
        }
    }

    /// The names of the stage's functions: the GPU's of a form's steps (`Fusion`), joined, at a call's rows; the ANE's
    /// at its unit, an edge.
    static func gpu(_ form: String, _ steps: [String], _ rows: Int, tapped: Bool = false, beside: Build.Beside? = nil) -> String {
        let b = beside.map { "~ane\($0.rows).\($0.whole)" } ?? ""
        return "\(form).\(steps.joined(separator: "+"))\(tapped ? "+taps" : "")\(b)-\(rows)"
    }
    /// An ANE function at its unit.
    static func neural(_ form: String, _ step: String, _ unit: Int) -> String { "ane-\(form).\(step)@\(unit)" }
    static func edge(_ name: String) -> String { "edge-\(name)" }
    /// A function's name less its rows: a step's at every height one name (`gpu`) — beside the ANE in another format,
    /// one name at every share —, an ANE's or an edge's as it is.
    static func unsized(_ name: String) -> String {
        guard !name.hasPrefix("edge-") && !name.hasPrefix("ane-"), let dash = name.lastIndex(of: "-"),
              name[name.index(after: dash)...].allSatisfy(\.isNumber) else { return name }
        let base = name[..<dash]
        guard let mark = base.range(of: "~ane", options: .backwards) else { return String(base) }
        return String(base[..<mark.upperBound])
    }

    /// **The ANE's rows a GPU call holds beside it in another format** (`Declaration.beside`, `Build.Beside`): those of
    /// tile `t` under the pass's first `neural` rows, and the pass's (a step reading a tensor whole); nil where none — the
    /// GPU's either function past them, a block whose ANE computes in the GPU's format, the ANE at no share.
    static func beside(_ d: Declaration, _ f: Form, _ s: Range<Int>, _ p: Pass, neural: Int, tile t: Tile) -> Build.Beside? {
        guard d.beside, neural > 0, f.shared, p.shareable != nil else { return nil }
        let rows = min(max(p.rows.lowerBound + neural - t.start, 0), t.rows)
        guard rows > 0 || unit(f, s) == .gpu else { return nil }
        precondition(p.rows.lowerBound == 0, "\(p.name): the ANE's rows beside another format from the tensors' first")
        return Build.Beside(rows: rows, whole: neural)
    }

    // MARK: - The calls' rows

    /// **The rows a call covers** (`calls`): its first row and how many, each height a function's fixed shape.
    struct Tile: Equatable, Sendable {
        let start: Int
        let rows: Int
    }

    /// **The calls over `rows`**: one, its height the rows rounded up to 64; under `cut`, as few calls of equal height at
    /// most `cut` as cover them, each rounded up to 64. No call passes `limit` (the per-row tensors' rows): the last is
    /// shortened to it.
    static func calls(_ rows: Range<Int>, cut: Int?, limit: Int) -> [Tile] {
        guard !rows.isEmpty else { return [] }
        let k = cut.map { (rows.count + $0 - 1) / $0 } ?? 1
        let height = ((rows.count + k - 1) / k + 63) / 64 * 64
        return (0..<k).map { i in
            let start = rows.lowerBound + i * height
            return Tile(start: start, rows: min(height, limit - start))
        }.filter { $0.start < rows.upperBound }
    }

    /// The unit of a GPU function's steps: the GPU's where one of them is (alone, a function may hold both).
    static func unit(_ f: Form, _ steps: Range<Int>) -> Unit { f.steps[steps].contains { $0.unit == .gpu } ? .gpu : .either }

    /// **The GPU's calls of the function of steps `s` of form `f` over pass `p`, the ANE's first `neural` rows aside**:
    /// an `either` function's past them, a `gpu` function's over the pass — in two where the ANE's next step reads it
    /// (`first`): the ANE's first unit, then the rest.
    static func calls(_ d: Declaration, _ f: Form, _ s: Range<Int>, _ p: Pass, neural: Int, unit: Int, cut: Int?) -> [Tile] {
        let limit = p.limit ?? d.rows
        let from = Self.unit(f, s) == .either && f.shared && p.shareable != nil ? p.rows.lowerBound + neural : p.rows.lowerBound
        guard let first = first(d, f, s, p, neural: neural, unit: unit) else { return calls(from..<p.rows.upperBound, cut: cut, limit: limit) }
        return [Tile(start: from, rows: first)] + calls(from + first..<p.rows.upperBound, cut: cut, limit: limit)
    }

    /// **The rows of the first call of a `gpu` function that leads to a step the ANE shares**, the `gpu` functions between
    /// them included: its first unit's, so that the ANE runs its phase on that unit while the GPU computes the rest (`run`).
    /// The `gpu` functions in a row are called alike, as a cut calls every function alike: a row's value one writes and
    /// the next reads lies as the writer's call lays it (a transformer's queries heads first, `[1, heads, rows, hd]`: the
    /// attention in two calls on queries written in one read another unit's rows — its output wrong, 26/11 on the M1
    /// Pro). Nil where the function is one call: the GPU alone, a pass that is not cut (a function computing across the
    /// rows it writes), no shared step after the `gpu` ones. (Tried 19/11 on the mini, the ANE's rows first in one call
    /// and the rest in another, under the marks that covered the calls after theirs (`SerialStream`): the ANE's next step
    /// waited for both, 2.37 s a cycle at the best share against 2.31.)
    static func first(_ d: Declaration, _ f: Form, _ s: Range<Int>, _ p: Pass, neural: Int, unit: Int) -> Int? {
        guard neural > 0, d.cuts, f.shared, p.shareable != nil, Self.unit(f, s) == .gpu, p.rows.count > unit,
              f.steps[s.lowerBound...].first(where: { $0.unit != .gpu })?.unit == .either else { return nil }
        return unit
    }

    /// The phase of an `either` step beside the ANE: the steps between two `gpu` steps, counted by the `gpu` steps before
    /// it. A `gpu` step waits for both units.
    static func phase(_ f: Form, _ i: Int) -> Int { f.steps[..<i].filter { $0.unit == .gpu }.count }

    /// **A GPU call's function**: its form's steps `steps` at its rows, tapped or not; fused, its names (`Fusion`).
    struct Spec: @unchecked Sendable {
        let form: Form
        let steps: Range<Int>
        let rows: Int
        let tapped: Bool
        let fused: Fusion.Fused?
        let emission: Aicode.Flow.Emission?
        let beside: Build.Beside?
        var names: [String] { form.steps[steps].map(\.name) }
    }

    /// **The GPU's functions at `neural` rows of the ANE's** (units of `unit`): every function of every form used over
    /// every pass — its steps grouped alone, or beside the ANE where it shares that pass (`Fusion`) —, by name; a block
    /// declared tapped, in its tapped forms too (the GPU alone over every row).
    static func steps(_ d: Declaration, _ used: [Form], fusions: [String: Fusion], neural: Int, unit: Int, cut: Int?) -> [String: Spec] {
        var all: [String: Spec] = [:]
        for f in used {
            let fusion = fusions[f.name]!
            for p in d.passes where p.serves(f) {
                let beside = neural > 0 && f.shared && p.shareable != nil
                func add(_ s: Range<Int>, neural: Int, tapped: Bool) {
                    for t in calls(d, f, s, p, neural: neural, unit: unit, cut: cut) {
                        let b = Self.beside(d, f, s, p, neural: neural, tile: t)
                        let spec = Spec(form: f, steps: s, rows: t.rows, tapped: tapped, fused: fusion.fused[s], emission: fusion.emission, beside: b)
                        all[gpu(f.name, spec.names, t.rows, tapped: tapped, beside: b)] = spec
                    }
                }
                for s in fusion.segments(beside: beside) { add(s, neural: neural, tapped: false) }
                // A tapped run leaves the ANE: every row of the pass the GPU's, a function whose steps tap in its tapped form.
                if d.tapped {
                    for s in fusion.alone { add(s, neural: 0, tapped: f.steps[s].contains(where: \.taps)) }
                }
            }
        }
        return all
    }

    /// The module of a GPU call's function: its steps fused (a Flow form's), or its step's own (`Form.module`).
    static func module(_ spec: Spec) throws -> Aicode.Module {
        let build = Build(rows: spec.rows, tapped: spec.tapped, beside: spec.beside)
        if let fused = spec.fused { return try fusedModule(spec.form, spec.steps, fused, emission: spec.emission!, build: build) }
        precondition(spec.steps.count == 1, "\(spec.form.name): steps fused in a form a module a step")
        return try spec.form.module(spec.form.steps[spec.steps.lowerBound].name, build)
    }

    /// The names of per-row tensor `r`'s buffers: its own, or a stream's two.
    static func buffers(_ r: Rows) -> [String] { r.next == nil ? [r.name] : [r.name + "#0", r.name + "#1"] }

    /// **What a stage's functions hold, by names the same at any height and size** (`Stage.Extent`): each function by
    /// its name less its rows (a step's calls at every height one name), the elements of its ops' results — its
    /// intermediates and its outputs, the weights it reads aside; a result of sizes unknown, inside a composite
    /// (`Aicode.dynamic`), counts none — summed over the functions of that name, and of their largest results; their
    /// kin, each name with its unit and what it computes apart from its shapes (its ops and their results' elements).
    static func extent(_ functions: [String: Stage.Function], inFlight: Int) throws -> Stage.Extent {
        var lines = Set<String>(), elements: [String: Int] = [:]
        for (name, f) in functions {
            let walked = walk(try f.build().body)
            let base = unsized(name)
            lines.insert("\(base) \(f.unit == .neuralEngine ? "ane" : "gpu") \(walked.ops)")
            elements["\(base) results", default: 0] += walked.results
            elements["\(base) largest", default: 0] += walked.largest
        }
        return Stage.Extent(Array(lines), inFlight: inFlight, elements: elements)
    }

    /// **What a function computes apart from its shapes**: the digest of its ops and of their results' element types, in
    /// order, composites' insides included — what a kin names (`Stage.Extent`): under the same name, other ops or other
    /// element types are another kin; the same ops at other sizes — another height, another size, intermediates larger
    /// or smaller — the same kin, a reading of one bounding the other by the ratio of their results' elements
    /// (`Stage.Extent.ratio(over:)`) —; and its results' elements, summed and the largest. `kinds`: the digest of the
    /// same ops and element types each once, sorted — what a function of bands computes apart from how many bands it
    /// writes (`Bands.extent`).
    static func walk(_ body: Aicode.Block) -> (ops: String, kinds: String, results: Int, largest: Int) {
        var ops: [String] = [], results = 0, largest = 0
        func visit(_ b: Aicode.Block) {
            for op in b.ops {
                ops.append(op.name)
                for t in op.results where t.kind == 2 {
                    // A tensor type: its rank, its sizes, its element (`Aicode.tensor`); read here as it lies, since
                    // a composite's types may carry sizes unknown (`Aicode.dynamic`) and elements `shape` refuses.
                    let rank = if case .int(let r) = t.fields[0] { Int(r) } else { 0 }
                    let sizes = t.fields.dropFirst().prefix(rank).map { if case .signed(let d) = $0 { Int(d) } else { -1 } }
                    if case .type(let e)? = t.fields.dropFirst(rank + 1).first { ops.append("\(e.kind)") }
                    guard sizes.allSatisfy({ $0 >= 0 }) else { continue }
                    let n = sizes.reduce(1, *)
                    (results, largest) = (results + n, max(largest, n))
                }
                if let inner = op.body { visit(inner) }
            }
        }
        visit(body)
        return (digest(Data(ops.joined(separator: " ").utf8)), digest(Data(Set(ops).sorted().joined(separator: " ").utf8)), results, largest)
    }

    /// A hash's first 8 bytes in hexadecimal: what a key on this Mac names (`key`).
    static func digest(_ bytes: Data) -> String { Data(SHA256.hash(data: bytes)).prefix(8).map { String(format: "%02x", $0) }.joined() }

    init(_ d: Declaration, stage: Stage, heights: [Height], height: Int, unit: Int, total: Int, units: Int, share: Share, rejudge: Bool = false, keepsShare: Bool = false, key: String,
                 arithmetic: String, alone: Double?, shareable: Int, neuralRows: Set<String>, copies: Set<String>, named: Double,
                 signatures: [String: Signature], forms: [String: Form], fusions: [String: Fusion], groups: [String: Group], resolver: Resolver) {
        (declaration, self.stage, self.heights, self.height, self.unit, self.total, self.units, self.share) = (d, stage, heights, height, unit, total, units, share)
        (self.key, self.arithmetic, self.shareable, self.neuralRows) = (key, arithmetic, shareable, neuralRows)
        (self.alone, self.rejudge, self.keepsShare) = (alone, rejudge, keepsShare)
        (self.copies, self.named, self.signatures, self.forms, self.groups, self.resolver) = (copies, named, signatures, forms, groups, resolver)
        self.fusions = fusions
        functions = stage.functions
        traced = stage.traced
        tracedCopies = stage.traced ? Stages.Copies() : nil
        passes = Dictionary(uniqueKeysWithValues: d.passes.map { ($0.name, $0) })
        perRow = resolver.perRow
        for r in d.perRow where r.next != nil { current[r.name] = 0 }
    }

    /// **A block its owner lets go unclosed** (one a client drops behind its next stage, an error or a cancellation past
    /// its opening) is closed all the same, by a task of its own that the next stage's plan waits for
    /// (`Stage.close(letGo:)`) — a `deinit` does not wait: what it keeps and tells now, its stage closed once the copies
    /// put on its copier are done. One closed already lets nothing go twice (`Stage.close` gives what its first close
    /// left).
    deinit {
        stage.stopPeeking()
        finish()
        let (stage, copied) = (stage, copier.marker())
        Stage.close {
            await copied.value
            await stage.close()
        }
    }
}
