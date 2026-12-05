import CoreAI
import Foundation

/// **The ANE's share followed in flight**: the calls' height climbed, the share moved to the one predicted to finish
/// first where it pays its move, the share of none among them (visited from the best share where predicted the fastest,
/// or to measure κ).
extension Block {
    /// **The cycles its client says are left**, said before each, that one included (its loop's calls, and those it will
    /// run after): what a move at that cycle's start is weighed against (`pays`). Never said, a move must pay itself back
    /// within one cycle.
    public func expect(cycles n: Int) { left = max(n, 0) }

    /// **The calls climbed in flight**, at a turn's first group once a whole turn ran at this height: Core AI's share read
    /// now, the tallest height above whose estimate — its own reading, or a bound from its kin's, this one's share now
    /// among them (`estimated`) — holds under B beside what is kept (`Stage.rekey`) taken, its functions loaded (built and
    /// specialized where first met) and this one's let go, this height's reading kept and the stage's reading kept under
    /// the new one's from now on (`rekey`). A height the fuse stopped or with no bound is never taken. The share of none
    /// visited below it, visited again (`rejudge`). The seconds its loading took; nil, nothing climbed.
    func climb() async throws -> Double? {
        turns += 1
        guard turns == 2, height > 0 else { return nil }
        let share = max(stage.observe(), 0)
        // The forms at the share of the ANE now (a move since the opening changed the functions).
        let forms = try heights.map { try form(units: units, cut: $0.cut) }
        let known = estimated(forms, share: share, now: forms[height])
        for i in 0..<height {
            guard let estimate = known[i].bytes,
                  stage.rekey(forms[i].key, expects: estimate - share, beside: share, extent: forms[i].extent,
                              what: "a climb to \(heights[i].cut.map { "calls of \($0) rows" } ?? "a call a pass") (\(known[i]))") else { continue }
            (height, turns) = (i, 1)
            if zeroVisited, units > 0 { (rejudge, zeroVisited) = (true, false) }
            let t = DispatchTime.now().uptimeNanoseconds
            _ = try await stage.loading { try await load() }
            return Functions.seconds(since: t)
        }
        return nil
    }

    /// **A call of a pass beside the ANE, timed**: the ANE's (a unit); the GPU's past the ANE's rows, in a phase beside
    /// it (`phase`); the GPU's of a `gpu` step.
    struct Timed {
        enum Kind { case neural, past, fixed }
        var kind: Kind
        var step: String
        var phase: Int
        var rows: Int
        var seconds = 0.0
        var timing: Timing? = nil
        /// What the call executed (`Signature.flops`).
        var flops = 0
        /// The first call of a `gpu` step in two (`Block.first`): the rows of the ANE's first unit.
        var first = false

        /// A group's calls summed by step and unit, in their order: what `predicted` reads of them, whatever the count of
        /// calls a share makes. A step's first call apart.
        static func summed(_ record: [Timed]) -> [Timed] {
            var order: [String] = [], by: [String: Timed] = [:]
            for t in record {
                let k = "\(t.kind) \(t.step)\(t.first ? " first" : "")"
                if var s = by[k] { (s.rows, s.seconds, s.flops) = (s.rows + t.rows, s.seconds + t.seconds, s.flops + t.flops); by[k] = s }
                else { order.append(k); by[k] = Timed(kind: t.kind, step: t.step, phase: t.phase, rows: t.rows, seconds: t.seconds, flops: t.flops, first: t.first) }
            }
            return order.map { by[$0]! }
        }
    }

    /// **The share in flight moved**, at a cycle's first group: the cycle before's calls timed and smoothed into the
    /// block's (`smooth`); the share `predicted` to finish first among those admitted under B (`bestShare`, `admitted`)
    /// taken where it gains more than the noise between two warm cycles, and its gain over the cycles left more than its
    /// move costs and the noise (`pays`); its rows kept on this Mac, the GPU's functions at the new rows loaded (built and
    /// specialized where first met) and the others let go. A cold cycle moves no share: its calls carry the
    /// specialization. `cycle`: the cycle before, observed (`Begun.observed`).
    func rebalance(last cycle: Observed?) async throws -> Double? {
        defer { cycleRecords = [] }
        // Smoothed into the calls before only where they are the same functions: this cycle warm, the one before it too.
        let continues = cycle?.warm == true && observation.previous?.warm == true
        if let cycle { observation.observe(cycle) }
        let last = cycle?.seconds, warm = cycle?.warm ?? false
        // At 0 rows: the visit goes on (its cycles' calls are not timed).
        if let z = zero, let last { return try await probe(z, last: last) }
        var records: [[Timed]] = []
        for r in cycleRecords {
            var record = r
            for j in record.indices { if let t = record[j].timing { record[j].seconds = await t.seconds() } }
            records.append(record)
        }
        guard !records.isEmpty else { return nil }
        var sums = (ane: 0.0, beside: 0.0, alone: 0.0)
        for t in records.joined() {
            switch t.kind {
            case .neural: sums.ane += t.seconds
            case .past: sums.beside += t.seconds
            case .fixed: sums.alone += t.seconds
            }
        }
        var steps: [String: Stages.Calls.Step] = [:]
        for t in records.joined() {
            let unit = switch t.kind { case .neural: "ane"; case .past: "beside"; case .fixed: "alone" }
            steps["\(unit) \(t.step)", default: .init(name: t.step, unit: unit)].add(rows: t.rows, seconds: t.seconds, flops: t.flops)
        }
        lastCalls = Stages.Calls(ane: sums.ane, beside: sums.beside, alone: sums.alone,
                                 steps: steps.values.sorted { ($0.unit, $0.name) < ($1.unit, $1.name) })
        let a0 = units * unit
        // A cold cycle's calls carry their specialization: neither smoothed nor weighed.
        guard warm else { return nil }
        smooth(records, at: a0, continues: continues)
        try await admit()
        func predicted(_ u: Int) -> Double { Self.predicted(smoothed, measured: a0, rows: u * unit, unit: unit) }
        let best = Self.bestShare(smoothed, measured: a0, unit: unit, shareable: shareable, admitted: admitted ?? []).rows / unit
        if best != units && pays(predicted(units) - predicted(best)) { return try await move(units: best) }
        // The share of none, visited where the curve predicts it the fastest and the move pays — κ unknown, at its bound,
        // the visit measuring it —, once a block: its own κ is the visit's from then on. Only from the share the curve
        // predicts the best, so that none is weighed against a cycle measured there, not one predicted from afar: from a
        // share where the ANE runs well past the GPU, the curve predicts a lower one slow where the GPU's seconds a row
        // fall as its rows grow (a transformer of 13 billion weights in f16 on the M5 Pro, 25/11/2026: from 2048 rows,
        // 1024 predicted 5.43 s a cycle, run in 4.82; none, 5.40, won against the prediction and was kept).
        if let last, shouldVisitZero(last: last) { return try await visitZero(last: last) }
        return nil
    }

    /// **κ at most**, where this Mac's is not known yet for a block's arithmetic: the GPU at half its rate beside the
    /// ANE. Measured 1.00 on the M1 Pro, 1.24 to 1.33 on the M5 Pro (25/11/2026). At the share where both units finish
    /// together a cycle takes ≈ S·γ / (1 + ρ) + g, at none S·γ / κ + g: none wins only where κ > 1 + ρ, so a Mac whose
    /// ANE runs as fast as its GPU beside it (ρ ≥ 1: 1.69 on the M1 Pro's codes, ≈ 0.3 on the M5 Pro) never visits it,
    /// where visiting it to measure κ cost a transformer of 6 billion weights on its codes, at 4096 rows, its first run's
    /// two cycles of 16 s against 8.5 on the M1 Pro.
    static let aloneAtMost = 2.0

    /// **The share of none's cycle and the best share's**, predicted from a cycle's calls at `a0`: the share of none with
    /// κ (`alone`) — not known yet, at its bound (`aloneAtMost`): the share of none at the fastest it could be —, the best
    /// share as a cycle takes it, the cycle at `a0` taking `seconds` (`zeroTarget`): κ is read from a cycle at none, not
    /// from its calls.
    static func zeroAgainstBest(_ records: [[Timed]], measured a0: Int, seconds: Double, unit: Int, shareable: Int, admitted: Set<Int> = [],
                                alone: Double?) -> (zero: Double, best: Double) {
        (predicted(records, measured: a0, rows: 0, unit: unit, alone: alone ?? aloneAtMost),
         zeroTarget(records, measured: a0, seconds: seconds, unit: unit, shareable: shareable, admitted: admitted).seconds)
    }

    /// **Whether the share of none is predicted the fastest** (`zeroAgainstBest`), once a block: faster than the best
    /// share's, and the move there paying over the cycles left against the cycle now (`last`, at the share smoothed);
    /// or to be judged again at this height (`rejudge`), whatever predicted.
    private func shouldVisitZero(last: Double) -> Bool {
        guard !zeroVisited, let at = smoothedAt else { return false }
        if rejudge { return true }
        let (zero, best) = Self.zeroAgainstBest(smoothed, measured: at, seconds: last, unit: unit, shareable: shareable,
                                                admitted: admitted ?? [], alone: alone)
        return zero < best && pays(last - zero)
    }

    /// **κ, from a warm cycle at 0 rows** that took `zero` seconds and the smoothed calls at the share `a0` before it: the
    /// GPU's past the ANE's rows over every row at their seconds a row beside the ANE, against the cycle's own past its
    /// `gpu` steps (which run alone at any share). Nil where the cycle is no longer than those steps.
    static func aloneRate(_ records: [[Timed]], measured a0: Int, zero: Double) -> Double? {
        let fixed = records.joined().filter { $0.kind == .fixed }.reduce(0) { $0 + $1.seconds }
        let beside = predicted(records, measured: a0, rows: 0, unit: 0) - fixed
        guard zero > fixed, beside > 0 else { return nil }
        return beside / (zero - fixed)
    }

    /// **A cycle as the flight observes it** (`Observation`): its calls' seconds (`Begun.seconds`), whether warm — the
    /// functions the cycle before it called, so the same share and height (`Begun.warm`) —, whether a load at its start
    /// compiled (`Begun.compiled`).
    struct Observed {
        let seconds: Double
        let warm, compiled: Bool
    }

    /// **The cycles observed in turn**, each at the next one's start, a warm cycle against the one before it — the same
    /// functions: the noise, the difference between two warm cycles, smoothed; where no move measured what one costs
    /// (`move`), a cold cycle less the warm one after it — the functions of a share met first are called first as the cold
    /// cycle's were —, unless the cold one's loading compiled: what a compilation costs is not what a move costs (decided
    /// 24/11/2026, `prepare` specializes them before). Never the block's first cycle against a later one: a climb between
    /// them ran that one at another height (04/12/2026, the M1 Pro: 24.16 s at the opening's height, 22.47 past the climb,
    /// 21.96 warm: 2.2 s counted for 0.51, which no gain paid; the share stayed a unit short).
    struct Observation {
        var noise: Double?, cost: Double?
        var previous: Observed?

        mutating func observe(_ c: Observed) {
            defer { previous = c }
            guard let p = previous, c.warm else { return }
            if p.warm { noise = Block.smoothing(noise, abs(c.seconds - p.seconds)) }
            else if cost == nil, !p.compiled { cost = max(p.seconds - c.seconds, 0) }
        }
    }

    /// **Whether a move gaining `gain` seconds a cycle pays**: more than the noise, and over the cycles left (one where
    /// none was said) more than what it costs and the noise.
    func pays(_ gain: Double) -> Bool { Self.pays(gain, noise: observation.noise, cost: observation.cost, left: left) }

    static func pays(_ gain: Double, noise: Double?, cost: Double?, left: Int?) -> Bool {
        let n = noise ?? 0
        return gain > n && gain * Double(max(left ?? 1, 1)) > (cost ?? 0) + n
    }

    /// **The shares that hold under B**, once a block (`admitted`): each count of units
    /// estimated as `move` estimates it — its functions' reading on this Mac, or a bound from the share now (`shared`) —,
    /// against B beside what is kept (`Stage.holds`); a share the fuse stopped left out.
    /// Weighed before any move, so that the share followed is never one B refuses; a refusal in flight (an estimate
    /// short) takes its share out still.
    func admit() async throws {
        guard admitted == nil else { return }
        let share = max(stage.observe(), 0)
        let range = admissible
        let forms = try await weighed(range)
        let known = shared(Array(zip(range, forms)), share: share)
        admitted = Set(zip(range, known).compactMap { n, e in e.bytes.map { stage.holds(expects: $0 - share, beside: share) } == true ? n : nil })
    }

    /// The counts of units `admit` weighs.
    var admissible: [Int] { Array(1..<max(shareable / unit, 2)) }

    /// **The forms `admit` weighs, built beside the cycles before it** (`weigh`): the functions of every share built and
    /// named, a pure function of the declaration, the calls' height and the edges' and the ANE's functions loaded — taken
    /// where those are still the ones they were built from, built now otherwise. Built at the first warm cycle's start,
    /// they held both units idle 0.27 to 0.36 s (30/11/2026, the M5 Pro: two transformers of 4096 rows, seven shares of 512 rows).
    func weighed(_ range: [Int]) async throws -> [(key: String, extent: Stage.Extent)] {
        defer { weighing = nil }
        if let w = weighing, Self.upToDate((w.cut, w.base), cut: cut, base: Set(base(1).keys)), let forms = await w.forms.value { return forms }
        return try range.map { try form(units: $0, cut: cut) }
    }

    /// **Whether forms weighed beside the cycles are the block's still** (`weigh`, `weighed`): built at the calls' height
    /// now (`cut`), with the edges' and the ANE's functions loaded now (`base`).
    static func upToDate(_ weighed: (cut: Int?, base: Set<String>), cut: Int?, base: Set<String>) -> Bool {
        weighed.cut == cut && weighed.base == base
    }

    /// **The forms `admit` will weigh, begun beside the cycle** (`weighed`), once a block, from what they are a function
    /// of, copied: nothing of the block is read while it runs. Begun again past a climb, whose height makes those begun
    /// before it another block's: `admit` built them again at the first warm cycle's start, both units idle 1.20 s on the
    /// M1 Pro (04/12/2026, a transformer of 2 billion weights on its codes, seven shares, its calls climbed at the second
    /// cycle).
    func weigh() {
        guard admitted == nil else { return }
        if let w = weighing, Self.upToDate((w.cut, w.base), cut: cut, base: Set(base(1).keys)) { return }
        let (d, fusions, base, unit, cut, range) = (declaration, fusions, base(1), unit, cut, admissible)
        let inFlight = stage.plan.declaration.inFlight
        let forms = Task.detached(priority: .userInitiated) {
            try? range.map { try Self.form(d, fusions: fusions, base: base, units: $0, unit: unit, cut: cut, inFlight: inFlight) }
        }
        weighing = (cut, Set(base.keys), forms)
    }

    /// **A value smoothed**: the new one weighed so that a cycle's half-life is two (1 − 2^−½ ≈ 0.29), the heat and the
    /// battery followed within a few cycles, one cycle's noise damped.
    static func smoothing(_ old: Double?, _ new: Double) -> Double {
        guard let old else { return new }
        return old + 0.29 * (new - old)
    }

    /// **A warm cycle's calls smoothed into the block's** (`smoothed`), at the share they ran at `a0`; the ANE's rate
    /// against the GPU's beside, FLOP for FLOP. Each group's calls summed step by step first (`Timed.summed`: a share's
    /// count of calls changes, its steps do not). `continues`: the cycle before ran the same functions.
    func smooth(_ cycle: [[Timed]], at a0: Int, continues: Bool) {
        let records = cycle.map(Timed.summed)
        var ane = (flops: 0, seconds: 0.0), gpu = (flops: 0, seconds: 0.0)
        for t in records.joined() {
            switch t.kind {
            case .neural: ane = (ane.flops + t.flops, ane.seconds + t.seconds)
            case .past: gpu = (gpu.flops + t.flops, gpu.seconds + t.seconds)
            case .fixed: break
            }
        }
        if ane.seconds > 0, gpu.seconds > 0, gpu.flops > 0 {
            ratio = Self.smoothing(ratio, (Double(ane.flops) / ane.seconds) / (Double(gpu.flops) / gpu.seconds))
        }
        (smoothed, smoothedAt) = (Self.smoothed(smoothed, records, continues: continues), a0)
    }

    /// **A cycle's calls, summed by step, smoothed into those before** where the cycle before ran the same functions
    /// (`continues`) — the same share and height — and the same shape of steps; else taken as they are. A step's
    /// seconds a row depend on the share: carried from one share to the next, those of the share left weighed on the
    /// decisions at the new one (04/12/2026, the M1 Pro, a transformer on its codes at 2560 ANE rows: those of 1536 still
    /// 71, 50, 36 % of the smoothed calls at its three decisions, a share of 3072 predicted 0.05 to 0.27 s faster a
    /// cycle, 0.55 to 0.73 from one cycle's calls at 2560, measured ≈ 0.95; the share stayed at 2560).
    static func smoothed(_ before: [[Timed]], _ records: [[Timed]], continues: Bool) -> [[Timed]] {
        func shape(_ r: [[Timed]]) -> [[String]] { r.map { $0.map { "\($0.kind) \($0.step) \($0.phase) \($0.first)" } } }
        guard continues, shape(before) == shape(records) else { return records }
        return zip(before, records).map { zip($0, $1).map { old, new in
            var t = new
            t.seconds = smoothing(old.seconds, new.seconds)
            return t
        } }
    }

    /// **The best share predicted** from a cycle's calls (`predicted`, over every share of whole units of `unit`, the
    /// first of the fastest): its seconds and its ANE rows. `admitted`: the counts of units that hold under B (`admit`);
    /// none known, every share.
    static func bestShare(_ records: [[Timed]], measured a0: Int, unit: Int, shareable: Int, admitted: Set<Int> = []) -> (seconds: Double, rows: Int) {
        let all = Array(1..<max(shareable / unit, 2)), within = all.filter(admitted.contains)
        func t(_ k: Int) -> Double { predicted(records, measured: a0, rows: k * unit, unit: unit) }
        let k = (within.isEmpty ? all : within).min { (t($0), $0) < (t($1), $1) }!
        return (t(k), k * unit)
    }

    /// **The share of none, visited** at a cycle's first group, the cycle before warm at the share: its seconds noted, the
    /// block moved to 0 rows (not kept on this Mac yet; refused under B, weighed again at the next opening). The seconds
    /// the loading took; nil, nothing moved.
    private func visitZero(last: Double) async throws -> Double? {
        (zeroVisited, rejudge) = (true, false)
        let rows = units * unit
        // Refused under B: told with the cycle (`Stages.Cycle.refused`).
        guard let loaded = try await move(units: 0, keep: false) else { zeroRefused = true; return nil }
        zero = .cold(rows: rows, seconds: last)
        return loaded
    }

    /// **The share of none, measured** (`zero`), at a cycle's first group: `cold`, the cycle before was the first at 0 —
    /// dropped; `measured`, it was the second (`zeroMeasured`). The seconds the loading took; nil, nothing moved.
    private func probe(_ z: Zero, last: Double) async throws -> Double? {
        switch z {
        case .cold(let rows, let seconds):
            zero = .measured(rows: rows, seconds: seconds)
            return nil
        case .measured(let rows, let seconds):
            guard let back = zeroMeasured(at: last, share: rows, seconds) else { return nil }
            return try await move(units: back / unit)
        }
    }

    /// **A warm cycle at 0 rows taken `zero` seconds**, against `seconds` at `share` rows: κ measured from it and the
    /// smoothed calls at the share (`aloneRate`), this block's from now on and its arithmetic's on this Mac, smoothed from block
    /// to block (`ThisMac.Capacity.alone`: the next openings predict their share of none with it, not its bound). The share
    /// of none weighed against the best share the curve predicts (`bestShare`), the share left where it ran faster than
    /// that prediction: not against the share left alone — a first opening starts at half, far from where
    /// the units finish together, and its share of none won there and stayed, its cycles no longer timed (a transformer of
    /// 13 billion weights in f16 on the M5 Pro, 25/11/2026: 5.40 s at 0 against 7.63 at 2048, kept, where 1024 rows took
    /// 4.82). Kept for the next openings where it is the fastest (`ThisMac.blocks`), written at once: a judgment waits for
    /// no close. The rows to go to where that pays its move over the cycles left (`pays`); nil: it stays at 0.
    func zeroMeasured(at zero: Double, share rows: Int, _ seconds: Double) -> Int? {
        self.zero = nil
        let measured = smoothedAt.flatMap { Self.aloneRate(smoothed, measured: $0, zero: zero) }
        if let measured { alone = measured }
        let target = smoothedAt.map { Self.zeroTarget(smoothed, measured: $0, seconds: seconds, unit: unit, shareable: shareable,
                                                      admitted: admitted ?? []) } ?? (seconds: seconds, rows: rows)
        let (blockKey, arithmetic, wins) = (key, arithmetic, zero <= target.seconds)
        // Judged at this height, none or the share left: a move back from none keeps its own (`move`).
        let judged = ThisMac.Flight(rows: wins ? 0 : rows, cut: cut)
        (kept, keepsShare) = (nil, false)
        try? ThisMac.update {
            if let measured { $0.capacities[arithmetic, default: ThisMac.Capacity()].alone = Self.smoothing($0.capacities[arithmetic]?.alone, measured) }
            $0.keep(flight: judged, under: blockKey)
        }
        return wins || !pays(zero - target.seconds) ? nil : target.rows
    }

    /// **Whether a block opening at `units` units with calls of `cut` rows at most judges the share of none again**
    /// (`rejudge`): the share it starts at was kept at another height. A share of none kept is not: calls of another
    /// height cost the GPU alone more than a share where they are shorter (a transformer of 2 billion weights in bf16
    /// on the M5 Pro, 03/12/2026, calls of 1024 rows against a call a pass: none 27 % slower, 1024 rows 10 %), so none won at the shorter wins at
    /// the taller.
    static func rejudges(_ kept: ThisMac.Flight?, units: Int, cut: Int?) -> Bool {
        guard let kept, units > 0 else { return false }
        return kept.cut != cut
    }

    /// **What the share of none, measured, is weighed against** (`zeroMeasured`): the best share the curve predicts
    /// (`bestShare`) as a cycle takes it, where faster than the share measured at `a0` in `seconds`; else that share. The
    /// curve predicts the calls, a cycle takes more — the stream's conversions, each unit's waits for the other's rows —:
    /// so the best share's calls times the cycle's own seconds at `a0` over its calls predicted there, as the cycle at none
    /// it is weighed against is measured. Against the calls alone, a transformer of 2 billion weights on codes beside the GPU in the file's format on
    /// the M5 Pro (01/12/2026) ran 0.688 s a cycle at none, 0.705 at 512 rows, whose calls predicted 0.679: none lost, and
    /// every opening after ran at 512.
    static func zeroTarget(_ records: [[Timed]], measured a0: Int, seconds: Double, unit: Int, shareable: Int,
                           admitted: Set<Int> = []) -> (seconds: Double, rows: Int) {
        let best = bestShare(records, measured: a0, unit: unit, shareable: shareable, admitted: admitted)
        let calls = predicted(records, measured: a0, rows: a0, unit: unit)
        let cycle = calls > 0 ? best.seconds * seconds / calls : best.seconds
        return cycle < seconds ? (cycle, best.rows) : (seconds, a0)
    }

    /// **The ANE's share moved to `n` units**, if what the move loads holds under B: the functions it loads, their
    /// estimate — their reading on this Mac, or a bound from the share now (`shared`) —,
    /// holding under B beside what is kept (`Stage.rekey`); a set the fuse stopped or with no bound never taken. Its rows
    /// kept on this Mac at the block's close (`kept`). The seconds the loading took; nil, nothing moved.
    func move(units n: Int, keep: Bool = true) async throws -> Double? {
        let rows = n * unit, moving = try form(units: n, cut: cut), share = max(stage.observe(), 0)
        let judged = shared([(n, moving)], share: share)[0]
        guard let estimate = judged.bytes,
              stage.rekey(moving.key, expects: estimate - share, beside: share, extent: moving.extent, what: "a move to \(rows) rows of the ANE (\(judged))") else {
            admitted?.remove(n)
            return nil
        }
        units = n
        let t = DispatchTime.now().uptimeNanoseconds
        let compiled = try await stage.loading { try await load() }
        let loaded = Functions.seconds(since: t)
        // A load that compiled says what a compilation costs, not a move.
        if !compiled { observation.cost = Self.smoothing(observation.cost, loaded) }
        told()
        if keep { kept = ThisMac.Flight(rows: rows, cut: cut) }
        return loaded
    }

    /// **The cycle begun last, told done at `end`** (`Stages.Event.cycle`): at the next cycle's first group, or at the
    /// block's close.
    func cycled(until end: UInt64) {
        defer { lastCalls = nil; flops = Stages.Flops() }
        if traced { told(until: end) }
        guard let b = begun else { return }
        begun = nil
        let cycle = Stages.Cycle(block: declaration.name, stage: stage.plan.declaration.name, unit: b.unit, rows: b.rows, shareable: shareable / b.unit * b.unit,
                                 trying: b.trying, seconds: Double(end &- b.at) * 1e-9, end: end, moved: b.moved, climbed: b.climbed,
                                 calls: lastCalls, refused: b.refused, flops: flops)
        Stages.tell(.cycle(cycle))
    }

    /// **The trace's calls told** (`Stages.Trace.calls`): those recorded since the cycle under way began and the copies
    /// written meanwhile, the cycle's under its ordinal; before the first cycle — groups run once, edges — or in a block that runs none, a run of its
    /// own, to its last call's end. The stream runs ahead of the calls put on it: a run whose GPU calls are not all done
    /// waits for the next one's telling, or the close (`toldLast`), its ends read then, never waited for.
    func told(until end: UInt64) {
        let cycle: Int? = begun == nil ? nil : traceCycles
        if begun != nil { traceCycles += 1 }
        if let p = pendingTrace { pendingTrace = nil; tell(p) }
        // The copies the copier wrote since the last run told: steps of their own unit, the CPU's.
        for c in tracedCopies?.take() ?? [] {
            recorded.append(Recorded(call: Stages.Called(kind: .copy, step: "weights", group: 0, place: 0, start: c.start, end: c.end)))
        }
        guard !recorded.isEmpty else { return }
        let run = PendingTrace(cycle: cycle, start: begun?.at, end: begun == nil ? nil : end, records: recorded)
        recorded = []
        if run.records.contains(where: { $0.end?.value.load(ordering: .acquiring) == 0 }) { pendingTrace = run } else { tell(run) }
    }

    /// The run held for its ends, told at the block's close.
    func toldLast() {
        if let p = pendingTrace { pendingTrace = nil; tell(p) }
    }

    /// A run of calls told: a GPU call's start its encoding or the call before's end, the later (`Timing`); an end its
    /// wait has not written yet left unread.
    private func tell(_ run: PendingTrace) {
        let calls = run.records.map { r -> Stages.Called in
            var c = r.call
            if let e = r.end {
                c.end = e.value.load(ordering: .acquiring)
                c.start = max(r.encoded, r.after?.value.load(ordering: .acquiring) ?? 0)
            }
            return c
        }
        let first: UInt64 = calls.map(\.start).filter { $0 > 0 }.min() ?? 0
        let start: UInt64 = run.start ?? first
        let last: UInt64 = calls.map(\.end).max() ?? start
        let stop: UInt64 = run.end ?? max(last, start)
        // Told under the stage's name, as its opening and its close are (`Stage.Declaration.name`, not the block's).
        Stages.tell(.traced(.calls(stage: stage.plan.declaration.name, cycle: run.cycle, Stages.occupancy(calls, start: start, end: stop))))
    }

    /// **What the block measured, kept on this Mac** with its stage's close (`ThisMac.later`, `Stage.keep`), once a block:
    /// its arithmetic's ANE rate against the GPU's, smoothed from block to block as from cycle to cycle
    /// (`ThisMac.Capacity.ratio`); its share — the one a move kept (`kept`), or, where none was kept for its key when it
    /// opened (`keepsShare`), the one it ran at, at its calls' height (no share of none under way): a block that never
    /// moved kept nothing, and the next opening started from the ratio again (the M5 Pro's file, 04/12/2026, kept none).
    func keepMeasured() {
        let ran = keepsShare && zero == nil && !key.isEmpty ? ThisMac.Flight(rows: units * unit, cut: cut) : nil
        let (key, arithmetic, ratio, flight) = (key, arithmetic, ratio, kept ?? ran)
        // Kept once: a block closed by its owner is closed again by its `deinit`.
        (self.ratio, kept, keepsShare) = (nil, nil, false)
        guard flight != nil || ratio != nil else { return }
        ThisMac.later {
            if let ratio { $0.capacities[arithmetic, default: ThisMac.Capacity()].ratio = Self.smoothing($0.capacities[arithmetic]?.ratio, ratio) }
            if let flight { $0.keep(flight: flight, under: key) }
        }
    }

    /// **A cycle's shared passes with `a` rows the ANE's, predicted from their calls at `a0`**, as `run` orders them: each
    /// phase lasts the longer of its two units' calls — the GPU's past the ANE's rows at their seconds a row, the ANE's
    /// at theirs (`neural` times them: another unit's cost a row); the `gpu` steps' calls, in turn. (A balance of the
    /// pass's sums, f = 1 / (1 + r), overlaps the ANE with every `gpu` step: 7 units of 256 at 1024² predicted 1.99 s, run
    /// in 2.60; this, 2.57 — measured 19/11 on the mini.) A `gpu` step in two (`Block.first`) and the phase after it, as
    /// one: the GPU's step then its calls of the phase, against the step's first call, then the ANE's first unit (`unit`
    /// rows: the records summed by step tell the share's rows, not a call's) over the whole phase or the step's rest, the
    /// longer, then its other units. (The unit read from the summed records, the share's 2560 rows: the whole phase seen
    /// beside the step's rest, a share of 3072 predicted the faster, run 11.39 s a cycle against 10.13 at 2560 — 26/11/2026
    /// on the M1 Pro.)
    static func predicted(_ records: [[Timed]], measured a0: Int, rows a: Int, unit: Int, neural: Double = 1, alone: Double = 1) -> Double {
        // **The GPU's seconds a row past the ANE's, against those measured at `a0`**: at 0 rows it runs every row alone,
        // its steps grouped as at none (`Fusion.alone`), 1/κ of their seconds (`ThisMac.Capacity.alone`); at any other
        // share, as measured: the GPU beside the ANE runs no slower as the ANE takes more rows (a transformer of 2 billion
        // weights on codes on the M5 Pro, 01/12/2026: the same seconds a row at 512 ANE rows, the ANE done halfway through
        // each phase, and at 1024, beside the ANE throughout; a line from none to the share measured put 512 6 to 10 %
        // faster, and the share went there and back at every opening that compiled).
        let factor = a > 0 || a0 <= 0 ? 1 : 1 / alone + (1 - 1 / alone) * Double(a) / Double(a0)
        return records.reduce(0) { sum, r in
            var steps: [String: (kind: Timed.Kind, step: String, phase: Int, seconds: Double, rows: Int, first: Bool)] = [:]
            for c in r {
                let k = "\(c.kind) \(c.step)\(c.first ? " first" : "")"
                steps[k, default: (c.kind, c.step, c.phase, 0, 0, c.first)].seconds += c.seconds
                steps[k, default: (c.kind, c.step, c.phase, 0, 0, c.first)].rows += c.rows
            }
            // The `gpu` steps in two, by the phase they lead into: their first call's seconds, and all of theirs.
            let two = Set(r.filter(\.first).map(\.step))
            var gpu: [Int: Double] = [:], ane: [Int: Double] = [:], serial = 0.0, led: [Int: (first: Double, all: Double)] = [:]
            for s in steps.values {
                switch s.kind {
                case .neural: ane[s.phase, default: 0] += s.seconds * neural * Double(a) / Double(max(a0, 1))
                case .past: gpu[s.phase, default: 0] += s.seconds / Double(s.rows) * Double(max(s.rows - (a - a0), 0)) * factor
                case .fixed where two.contains(s.step):
                    led[s.phase + 1, default: (0, 0)].all += s.seconds
                    if s.first { led[s.phase + 1, default: (0, 0)].first += s.seconds }
                case .fixed: serial += s.seconds
                }
            }
            return sum + serial + Set(gpu.keys).union(ane.keys).union(led.keys).reduce(0) { total, k in
                let g = gpu[k] ?? 0, n = ane[k] ?? 0
                guard let step = led[k] else { return total + max(g, n) }
                // The ANE's first unit over the phase, at `a` rows.
                let lead = a > 0 ? n * Double(min(unit, a)) / Double(a) : 0
                return total + max(step.all + g, step.first + max(lead, step.all - step.first) + n - lead)
            }
        }
    }

    /// **The functions a share of `units` units and calls of `cut` rows at most load**: this Mac's key for them
    /// (`Stage.key`) and what they hold (`Block.extent`) — the edges' and the ANE's as the stage loaded them, the steps'
    /// built and named (not written).
    private func form(units: Int, cut: Int?) throws -> (key: String, extent: Stage.Extent) {
        try Self.form(declaration, fusions: fusions, base: base(units), units: units, unit: unit, cut: cut, inFlight: stage.plan.declaration.inFlight)
    }

    /// The edges' functions as the stage planned them, and the ANE's where it takes rows (`units`): what every form of
    /// that share holds beside the GPU's steps. At none the ANE's are let go (`load`).
    private func base(_ units: Int) -> [String: Stage.Function] {
        stage.plan.declaration.functions.filter { $0.key.hasPrefix("edge-") || units > 0 && $0.key.hasPrefix("ane-") }
    }

    private static func form(_ d: Declaration, fusions: [String: Fusion], base: [String: Stage.Function], units: Int, unit: Int, cut: Int?,
                             inFlight: Int) throws -> (key: String, extent: Stage.Extent) {
        var loaded = base
        for (name, spec) in steps(d, d.used, fusions: fusions, neural: units * unit, unit: unit, cut: cut) {
            nonisolated(unsafe) let m = try module(spec)
            loaded[name] = Stage.Function(Functions.name(m, prefix: "block"), unit: .gpu) { m }
        }
        return (Stage.key(loaded.values.map { ($0.asset, $0.unit) }), try extent(loaded, inFlight: inFlight))
    }

    /// **The estimates of `forms` at other heights** (`Stage.estimates`): this Mac's readings, and the share read now
    /// under the functions loaded now (`now`) as one more of their kin's — a form never read is bounded from it as from
    /// any reading, never scaled below it.
    private func estimated(_ forms: [(key: String, extent: Stage.Extent)], share: Int, now: (key: String, extent: Stage.Extent)) -> [Stage.Estimate] {
        var measured = ThisMac.current
        measured.keep(reading: share, under: now.key, extent: now.extent)
        return Stage.estimates(extents: forms.map { ($0.key, $0.extent) }, measured: measured, budget: stage.plan.budget)
    }

    /// **What another share's functions will hold** (`units`): their own reading on this Mac (a form the fuse stopped,
    /// never taken), else Core AI's share read now (`share`) times the GPU's rows of the shareable ones there over its rows
    /// now, never below 1, and `Stage.margin` beside — the ANE's functions let go counted as nothing (`load`), the heap,
    /// which gives nothing back, as it is; the steps the GPU takes alone hold every row at every share. The GPU taking the
    /// ANE's rows holds more than the ANE lets go, and by about as much whatever the share read: a block of 2048 rows
    /// beside a GPU in bf16, one unit of 512 the ANE's, held 7 to 10 MB more of Core AI's at none, steady from the first
    /// turn, from 62.5 MB read at one unit on the M5 Pro (01/12/2026) as from 3 to 17 MB on the M1 Pro (02/12/2026,
    /// `BesideRun`), where the rows' ratio alone fell 4 MB short: what the new functions hold of their own, not a fraction
    /// of the share read, which is mostly what the heap kept and moves with the process's history. The margin counts it,
    /// as it does in their kin's bound. Not their kin's bound itself (`Stage.estimates`), which bounds another height or
    /// size: the forms of two shares are seldom kin — at none the steps group otherwise, and beside a GPU in another format
    /// a call wholly the ANE's or wholly the GPU's computes otherwise than one across both —, and with it the block never
    /// left the share it opened at.
    private func shared(_ forms: [(units: Int, form: (key: String, extent: Stage.Extent))], share: Int) -> [Stage.Estimate] {
        forms.map { n, f in
            guard let r = ThisMac.current.reading(f.key, budget: stage.plan.budget) else {
                return .scaled(Self.sharedBound(share, from: units * unit, to: n * unit, shareable: shareable))
            }
            return r == -1 ? .fused : .read(r)
        }
    }

    /// Core AI's `share` read with the ANE on `from` of the `shareable` rows, bounded with it on `to` (`shared`).
    static func sharedBound(_ share: Int, from: Int, to: Int, shareable: Int) -> Int {
        let ratio = max(Double(shareable - to) / Double(max(shareable - from, 1)), 1)
        return Int((Double(share) * ratio).rounded(.up)) + Stage.margin
    }

    /// **The functions of the share now**: the GPU's steps', each built, named and loaded where it is not, and the ANE's
    /// as the stage planned them where it takes rows; the others let go once their calls are done — at none, the ANE's,
    /// so that no share holds more than the one read (`estimated`). Their shares are no larger than those P counts, at the
    /// tallest calls. Whether one compiled.
    private func load() async throws -> Bool {
        let need = Self.steps(declaration, declaration.used, fusions: fusions, neural: units * unit, unit: unit, cut: cut)
        var compiled = false
        for (name, f) in base(units).sorted(by: { $0.key < $1.key }) where functions[name] == nil {
            let l = try await Functions.loaded(try Functions.asset(f.asset) { try f.build() }, unit: f.unit, stage: stage.plan.declaration.name)
            functions[name] = l.function
            compiled = compiled || l.compiled
        }
        for (name, spec) in need.sorted(by: { $0.key < $1.key }) where functions[name] == nil {
            let m = try Self.module(spec)
            let asset = try Functions.named(m, prefix: "block")
            signatures[name] = Signature(m)
            let l = try await Functions.loaded(try Functions.asset(asset) { m }, unit: .gpu, stage: stage.plan.declaration.name)
            functions[name] = l.function
            compiled = compiled || l.compiled
        }
        if compiled { compilations += 1 }
        let kept = base(units)
        let gone = functions.keys.filter { kept[$0] == nil && need[$0] == nil }
        guard !gone.isEmpty else { return compiled }
        await settled()
        for n in gone { functions[n] = nil; marks[n] = nil }
        stage.drop(gone)
        return compiled
    }
}
