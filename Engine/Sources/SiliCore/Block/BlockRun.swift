import CoreAI
import Foundation
import Metal

/// **The calls**: each put on the stream ahead of the GPU (`encode`), an edge called, a group run over a pass, the
/// stage's signal.
extension Block {
    /// One GPU call put on the stream once the function's last is done: the task done when this one is, and its time;
    /// what it executes (`flops`) told at its end (`Stages.Throughput`); its `rows`, its mark's (nil: an edge's, which
    /// has none).
    func encode(_ f: String, _ io: (inputs: [String: View], outputs: [(String, View)]), rows: Int?, flops: Int) async throws -> Timing {
        if let m = marks[f] { _ = await m.value }
        // A buffer Core AI sees for the first time (a part of a surface made for this call, `Arena.part`) is read out of
        // the stream's order: the first pass of a block shared with the ANE read its GPU rows of a stream an edge had just
        // written as zeros, the second the right values; the stream waited for first, 1.5e-4 of the GPU alone's, f16's
        // rounding (on the mini, `aSharedBlockIsTheGPUAlones`). Once a buffer, a few at a block's opening.
        let buffers = (io.inputs.values.map { $0 } + io.outputs.map(\.1)).map { ObjectIdentifier($0.buffer) }
        if !buffers.allSatisfy(seen.contains) {
            await gate?.opened()
            await settled()
            seen.formUnion(buffers)
        }
        // An argument from off a page (a factor's rows, a value each) is copied by Core AI outside the stream's order: put
        // ahead, the call read it before the call before wrote it (measured on the M5 Pro, a transformer's f16
        // outputs apart; the same bits once such a call waits for the stream).
        if (io.inputs.values.map { $0 } + io.outputs.map(\.1)).contains(where: { $0.offset % Arena.page != 0 }) {
            await gate?.opened()
            await settled()
        }
        let spans = spans(io)
        await ordered(spans)
        let mark = mark("gpu", Self.unsized(f), rows: rows)
        let times = traced ? BufferTimes() : nil
        let left = try await Run.encode(functions[f]!, stage.stream, inputs: io.inputs, outputs: io.outputs, mark: mark, times: times)
        precondition(left.isEmpty, "\(f): outputs no view holds, \(left.keys.sorted())")
        let timing = counted(f, flops: flops, mark: mark, times: times)
        if !spans.isEmpty { unordered.append(spans) }
        // And its result from off a page is copied back the same way, after the call: the next call reads it once it is, or
        // reads what the call before wrote (measured on the mini, a shared form beside the ANE at 512², the rows past
        // the ANE's of a factor a row each, from byte 1024: the attention's gate and keys were the previous block's in
        // one run of two; with this wait, 6 in 6, the same bits and time on a transformer's).
        if io.outputs.contains(where: { $0.1.offset % Arena.page != 0 }) { await settled() }
        return timing
    }

    /// **A GPU call just put on the stream, counted** (`encode`, `chain`): its end told to the stream, the function's
    /// mark and the block's last call, the block's first call, `mark`'s end.
    func counted(_ f: String, flops: Int, mark: Mark?, times: BufferTimes?) -> Timing {
        let timing = Timing(before: last, encoded: DispatchTime.now().uptimeNanoseconds, done: stage.stream.done(flops: flops, mark: mark, gate: gate), times: times, gate: gate)
        gate = nil
        if firstCall == nil { began(timing.encoded) }
        (marks[f], last) = (timing.done, timing.done)
        return timing
    }

    /// **A call's mark in a trace of Instruments**, inside the pass, the cycle or the run under way: its unit, its function,
    /// its rows.
    func mark(_ unit: String, _ function: @autoclosure () -> String, rows: Int?) -> Mark? {
        Mark(.call, in: passing ?? cycling ?? running, "\(unit) \(function())\(rows.map { ", \($0) rows" } ?? "")")
    }

    /// A GPU call's time once done: from its encoding or the call before's end, the later, to its end; under the trace
    /// (`traced`), when the GPU computed it as Metal says it (`BufferTimes`).
    struct Timing {
        let before: Task<UInt64, Never>?
        let encoded: UInt64
        let done: Task<UInt64, Never>
        var times: BufferTimes? = nil
        /// What held the call back outside the stream, opened before the call ran.
        var gate: SerialStream.Gate? = nil
        func seconds() async -> Double {
            let end = await done.value, start = max(encoded, await before?.value ?? 0, gate?.at.load(ordering: .acquiring) ?? 0)
            return Double(end > start ? end - start : 0) / 1e9
        }
    }

    /// Every call put on the stream, done; the last one's end the block's work's (`Stages.Work`).
    public func settled() async {
        if let end = await last?.value { lastEnd = max(lastEnd, end) }
        unordered = []
    }

    /// **A call runs after what Metal does not order before it**: a barrier on the queue (`SerialStream.barrier`) where a
    /// call on the stream not known done reads or writes its bytes of a tensor outside the heaps through another view, one
    /// of the two writing (`Span`). The GPU waits, the loop does not: waited for here, the call was encoded with the GPU
    /// idle. Metal orders the calls on the arena's tracked heap whatever their views (`Arena.origin`). Over a surface or a
    /// tensor apart, two calls through the same view are ordered (every pass reads so what the call before wrote); two
    /// views that differ are not, even two offsets into one buffer. Found on the M1 Pro, a transformer's block of codes
    /// beside the file's format at 4096 rows, two units of the ANE's or more: the attention's last call wrote its output
    /// over rows [1024, 2304), the next call read it over [1024, 2560) before it was written, a band of the block's output
    /// wrong from the second turn on; behind a barrier, the values of a call waited for
    /// (`theANEBesideTheFilesFormatWaitsForWhatMetalLeavesUnordered`).
    func ordered(_ spans: [Span]) async {
        guard !spans.isEmpty, unordered.contains(where: { $0.contains { a in spans.contains(where: a.races) } }) else { return }
        await stage.stream.barrier()
        unordered = []
    }

    /// **What a call reads or writes of a tensor outside the heaps** (`Arena.origin`): the tensor, its bytes in it, the
    /// view it goes through, whether the call writes it.
    struct Span {
        let tensor: Int, bytes: Range<Int>, view: ViewKey, written: Bool
        /// Left unordered against `other` by Metal: the same bytes through another view, one of the two written.
        func races(_ other: Span) -> Bool { tensor == other.tensor && bytes.overlaps(other.bytes) && (written || other.written) && view != other.view }
    }

    /// A call's spans: what it reads (`inputs`) and writes (`outputs`) of the tensors outside the heaps.
    func spans(_ io: (inputs: [String: View], outputs: [(String, View)])) -> [Span] {
        func span(_ v: View, written: Bool) -> Span? {
            guard let (tensor, from) = stage.arena.origin(v.buffer) else { return nil }
            let start = from + v.offset
            let view = ViewKey(buffer: ObjectIdentifier(v.buffer), offset: v.offset, type: v.type, shape: v.shape, strides: v.strides)
            return Span(tensor: tensor, bytes: start..<start + v.extent, view: view, written: written)
        }
        return io.inputs.values.compactMap { span($0, written: false) } + io.outputs.compactMap { span($0.1, written: true) }
    }

    /// **What a call executes, counted** (`Signature.flops`): the cycle's (`flops`) and the block's since its opening
    /// (`worked`, `called`).
    func executed(_ f: String, neural: Bool, calls: Int = 1) {
        let n = calls * (signatures[f]?.flops ?? 0), (ane, gpu) = neural ? (n, 0) : (0, n)
        called[f, default: (neural, 0)].calls += calls
        (flops.ane, flops.gpu) = (flops.ane + ane, flops.gpu + gpu)
        (worked.ane, worked.gpu) = (worked.ane + ane, worked.gpu + gpu)
    }

    /// **A call, recorded for the trace** (`traced`): a GPU call by its times, read once told; an ANE
    /// call by its own. `group`: the group's ordinal (`traceGroup`); `place`: 2 × the `gpu` steps before its step, + 1
    /// a `gpu` step's (`Stages.Called`).
    func trace(_ kind: Stages.Called.Kind, _ step: String, group: Int, place: Int, rows: Int, flops: Int, _ t: Timing) {
        recorded.append(Stages.Called(kind: kind, step: step, group: group, place: place, rows: rows, flops: flops, times: t.times))
    }
    func trace(_ kind: Stages.Called.Kind, _ step: String, group: Int, place: Int, rows: Int, flops: Int, start: UInt64, end: UInt64,
               waited: UInt64 = 0) {
        recorded.append(Stages.Called(kind: kind, step: step, group: group, place: place, rows: rows, flops: flops,
                                      start: start, end: end, waited: waited))
    }

    /// **Edge `name`'s call** (`Declaration.edges`): its per-row arguments from row `row`, the group a run holds its
    /// weights' and its own tensors' (`run`'s `before`), or `group`'s held weights and its own tensors outside a run
    /// (its other weights are not held).
    public func call(_ name: String, group: String? = nil, from row: Int = 0, _ given: [String: Bind] = [:]) async throws {
        var written = Set<String>()
        // An edge written in Flow binds as its declaration says, as its module was made (`Edge.bind`).
        let bind = declaration.flowEdges.first { $0.name == name }.map { $0.bind.merging(given) { $1 } } ?? given
        // The group as the edge's form runs it.
        let edgeForm = declaration.flowEdges.first { $0.name == name }?.form
        let f = Self.edge(name), g = (group.map { groups[$0]! } ?? held?.group).map { g in edgeForm.map { g.forms.contains($0) ? g.narrowed(to: $0) : g } ?? g }
        let n = signatures[f]?.flops ?? 0, ordinal = groupRunning ?? traceGroup
        // The client's edges read and write a stream in the GPU's format.
        if touchesStream(f, group: g, call: bind) { try await convert(to: 0) }
        executed(f, neural: false)
        let timing = try await encode(f, views(f, start: row, group: g, pass: nil, step: nil, call: bind, neural: false, written: &written), rows: nil, flops: n)
        if traced { trace(.edge, name, group: ordinal, place: ordinal * Self.places - 1, rows: 0, flops: n, timing) }
    }

    /// The places of a group's calls (`Stages.Called.place`): far more than its form's steps take.
    static let places = 4096

    /// **Group `group` over passes `passes`, in turn, its weights acquired once** (kept, or the ring's next use): `before`
    /// (its edges: a modulation), then each pass (`over`); its weights released. Two passes of one group — a guided step's
    /// conditional rows and its unconditional ones, each bound to its own streams (`Pass.bind`) — read its weights once:
    /// the ring keeps its order, a slot is read once a group, and the ANE's copies of its codes are written by its first
    /// pass shared with the ANE alone, the next group's first stretch's ahead by its last (`copy(after:)`): nothing writes
    /// them between. `tapped`: every pass's.
    public func run(_ group: String, _ passes: String..., before: (() async throws -> Void)? = nil,
                    tapped: Bool = false) async throws {
        try await run(group, passes: passes, before: before, tapped: tapped)
    }

    /// The same, the passes given as a list.
    public func run(_ group: String, passes: [String], before: (() async throws -> Void)? = nil,
                    tapped: Bool = false) async throws {
        precondition(!tapped || declaration.tapped, "\(group): tapped, in a block not declared tapped")
        precondition(!passes.isEmpty, "\(group): no pass")
        // The form in play: the group's that every pass serves (a group of several forms runs each over its own passes).
        guard let declared = groups[group], let f = declared.forms.first(where: { f in passes.allSatisfy { self.passes[$0]?.serves(forms[f]!) ?? false } }),
              let form = forms[f] else { preconditionFailure("\(group) over \(passes)") }
        let g = declared.narrowed(to: f)
        let over = passes.map { name -> Pass in
            guard let p = self.passes[name], p.serves(form) else { preconditionFailure("\(group) over \(name)") }
            return p
        }
        if group == declaration.cycle.first {
            let at = DispatchTime.now().uptimeNanoseconds
            // The cycle before, as the flight observes it (`Begun.observed`).
            let last = begun?.observed(until: at)
            let first = begun == nil, compilations = compilations
            let climbed = try await climb()
            var moved: Double?
            if case .inFlight = share, course.follows { moved = try await rebalance(last: last) }
            if case .inFlight = share, units > 0 { weigh() }
            cycled(until: at)
            begun = Begun(at: at, calls: DispatchTime.now().uptimeNanoseconds, rows: units * unit, unit: unit, trying: zero != nil,
                          moved: moved, climbed: climbed, first: first, refused: zeroRefused,
                          compiled: first ? stage.compiled : self.compilations > compilations)
            zeroRefused = false
            cycling?.end()
            cycling = Mark(.cycle, in: running, declaration.name)
        }
        // The cycle's last group put on: what comes before the next cycle is its client's.
        defer { if group == declaration.cycle.last { cycling?.end(); cycling = nil } }
        let t0 = DispatchTime.now().uptimeNanoseconds
        let weights = try await stage.acquire(group)
        let t1 = DispatchTime.now().uptimeNanoseconds
        waited += Double(t1 - t0) / 1e9
        if traced { recorded.append(Stages.Called(kind: .ring, step: "weights", group: 0, place: 0, start: t0, end: t1)) }
        held = (g, weights)
        defer { held = nil }
        let sharing = over.map { !tapped && form.shared && $0.shareable != nil && units > 0 }
        do {
            try await before?()
            for (i, p) in over.enumerated() {
                try await self.pass(g, form, p, weights, tapped: tapped, copies: !sharing[..<i].contains(true),
                                    ahead: !sharing[(i + 1)...].contains(true))
            }
        } catch {
            // The group's weights given back as a run gives them, so that the ring's order of use holds for a caller that goes on.
            if weights.use != nil { await settled() }
            stage.release(weights)
            throw error
        }
        // A slot of the ring is read again once released: what reads it done first.
        if weights.use != nil { await settled() }
        stage.release(weights)
        await passed(group, passes[0])
    }

    /// **Group `g` over pass `p`, its weights held**: its form's functions in turn (`Fusion`, its steps grouped alone or
    /// beside the ANE) — a function of either unit the ANE's units of the shareable rows, a step a call (each call after
    /// the ANE's call before it, and after the GPU's calls before it when the function before was the GPU's), and one GPU
    /// call past them; a function of the GPU's one call over the pass, every ANE call before it done — two where the ANE's
    /// next step reads it (`first`): the ANE's first unit, whose whole phase it then runs first, and the rest —; the
    /// streams written swapped; a stream no step wrote is not swapped. `tapped` (the
    /// declaration's `tapped`): the ANE left, the GPU alone over every row, each function whose steps tap in its tapped
    /// form — a check listening inside the group. `copies`: the ANE's copies of the group's codes written by this pass (no
    /// pass of the run before it shared); `ahead`: the next turn's first stretch's copied by it (none after it shares).
    private func pass(_ g: Group, _ form: Form, _ p: Pass, _ weights: Stage.Held, tapped: Bool, copies fresh: Bool,
                      ahead next: Bool) async throws {
        let pass = p.name
        // The group's ordinal under the trace (`Stages.Called.group`).
        let ordinal = traceGroup
        if traced {
            (traceGroup, groupRunning) = (traceGroup + 1, ordinal)
            if !tapped { ranOver[Turned(form: form.name, pass: pass), default: 0] += 1 }
        }
        passing = Mark(.pass, in: cycling ?? running, "\(g.name) \(pass)")
        defer {
            groupRunning = nil
            passing?.end()
            passing = nil
        }
        let shared = !tapped && form.shared && p.shareable != nil && units > 0, neural = shared ? units * unit : 0
        let ane = unit
        // The share is sized on the block's largest shareable pass: a smaller pass would give the ANE rows it has not.
        precondition(!shared || neural <= p.shareable!.count, "\(pass): the ANE's \(neural) rows past its \(p.shareable!.count) shareable")
        let tiles = shared ? (0..<units).map { Tile(start: p.rows.lowerBound + $0 * ane, rows: ane) } : []
        let segments = fusions[form.name]!.segments(beside: shared)
        let run = Array(form.steps.enumerated())
        let copying = shared && !copies.isEmpty
        let reads = copying ? stretches(g, p, run) : []
        var copied = copying && fresh ? prepare(weights, reads[0]) : nil, stretch = 0
        var written = Set<String>()
        // The ANE's calls, made before the pass, for the steps it runs: a step's views name the tensors it writes, whose
        // two buffers turn once the pass is over (`current`). A call beside the GPU's reads nothing of the loop's state.
        let made = tiles.map { u in
            Dictionary(uniqueKeysWithValues: run.map(\.element).filter { $0.unit == .either }.map { s in
                let f = Self.neural(g.form, s.name, ane)
                return (s.name, (function: functions[f]!, io: views(f, start: u.start, group: g, pass: p, step: s, call: [:], neural: true, written: &written)))
            })
        }
        nonisolated(unsafe) let calls = made
        var record: [Timed] = []
        var launched: [(step: String, index: Int, task: Task<(start: UInt64, end: UInt64, waited: UInt64), Error>)] = []
        func drain() async throws {
            for l in launched {
                let (start, end, waited) = try await l.task.value
                let phase = Self.phase(form, l.index), n = signatures[Self.neural(g.form, l.step, ane)]?.flops ?? 0
                record.append(Timed(kind: .neural, step: l.step, phase: phase, rows: ane, seconds: Double(end &- start) / 1e9, flops: n))
                lastEnd = max(lastEnd, end)
                if traced {
                    trace(.neural, l.step, group: ordinal, place: ordinal * Self.places + 2 * phase, rows: ane, flops: n, start: start, end: end,
                          waited: waited)
                }
            }
            launched = []
        }
        /// The ANE's call of step `s` (the form's `index`) on unit `u`, after the ANE's call put before it and `gpu`.
        func launch(_ u: Int, _ s: Step, _ index: Int, after gpu: Task<UInt64, Never>?) {
            let previous = launched.last?.task, c = calls[u][s.name]!
            let function = c.function, ready = copied, n = signatures[Self.neural(g.form, s.name, ane)]?.flops ?? 0
            nonisolated(unsafe) let io = c.io
            let mark = mark("ane", "\(g.form).\(s.name)", rows: ane)
            let task = Task { () async throws -> (start: UInt64, end: UInt64, waited: UInt64) in
                defer { mark?.end() }
                _ = try await previous?.value
                _ = await gpu?.value
                // What the call waits for its copies past the rest: the trace's (`Occupancy.copyWait`).
                let r = DispatchTime.now().uptimeNanoseconds
                _ = await ready?.value
                let t = DispatchTime.now().uptimeNanoseconds
                mark?.begin()
                try await Run.neural(function, inputs: io.inputs, outputs: io.outputs)
                let end = DispatchTime.now().uptimeNanoseconds
                mark?.end()
                Stages.executed(n, neural: true, from: t, to: end)
                return (t, end, t - r)
            }
            launched.append((s.name, index, task))
        }
        do {
            // Beside a GPU in another format, the streams' rows as this pass shares them.
            try await convert(to: neural)
            var afterGPU = true
            // The first call of the `gpu` function just put on, where it is two (`first`): its rows the ANE's first unit's.
            var firstDone: Task<UInt64, Never>? = nil, led = false
            /// The ANE's calls in flight done, its copies past them written.
            func arrived() async throws {
                let idle = !launched.isEmpty
                try await drain()
                // The ANE has nothing in flight until the GPU's functions are done: the codes of its next stretch copied now.
                if copying && idle { copied = copy(after: stretch, weights, reads, fresh: fresh, ahead: next); stretch += 1 }
            }
            for seg in segments {
                let alone = Self.unit(form, seg) == .gpu, names = form.steps[seg].map(\.name), phase = Self.phase(form, seg.lowerBound)
                if !alone && shared {
                    for i in seg {
                        let s = form.steps[i]
                        // What the ANE reads of the GPU's: every GPU call before, when the function before was the GPU's.
                        let gpu = afterGPU && i == seg.lowerBound ? last : nil
                        executed(Self.neural(g.form, s.name, ane), neural: true, calls: tiles.count)
                        if gpu != nil, let first = firstDone {
                            // The phase on the ANE's first unit, every step of it, once the GPU's first call is done; its other
                            // units then, step by step, once the GPU's function is.
                            for (n, (j, t)) in run[i...].prefix(while: { $0.element.unit == .either }).enumerated() { launch(0, t, j, after: n == 0 ? first : nil) }
                            (firstDone, led) = (nil, true)
                        }
                        for u in tiles.indices where !(led && u == 0) { launch(u, s, i, after: gpu) }
                    }
                } else if alone {
                    // The GPU's call is put on the queue behind the ANE's, not after them: encoded once they were done, it left
                    // the GPU idle over its encoding, 1.5 to 13 ms a call on the M1 Pro.
                    if let ane = launched.last?.task { gate = await stage.stream.gate { _ = try? await ane.value } }
                    led = false
                }
                let split = Self.first(declaration, form, seg, p, neural: neural, unit: ane) != nil
                let taps = tapped && form.steps[seg].contains(where: \.taps), fused = fusions[form.name]!.fused[seg].map { ($0, form) }
                let step = seg.count == 1 ? form.steps[seg.lowerBound] : nil, label = names.joined(separator: "+")
                for (c, t) in Self.calls(declaration, form, seg, p, neural: neural, unit: ane, cut: cut).enumerated() {
                    let b = taps ? nil : Self.beside(declaration, form, seg, p, neural: neural, tile: t)
                    let f = Self.gpu(g.form, names, t.rows, tapped: taps, beside: b)
                    let n = signatures[f]?.flops ?? 0
                    executed(f, neural: false)
                    let io = views(f, start: t.start, group: g, pass: p, step: step, fused: fused, call: [:], neural: false, beside: b, beyond: t.beyond ? form : nil,
                                   written: &written)
                    let timing = try await encode(f, io, rows: t.rows, flops: n)
                    if split && c == 0 { firstDone = timing.done }
                    if shared, case .inFlight = share {
                        // A `gpu` function leads into the phase of the step after it (`predicted`): past every `gpu` step it fuses.
                        let leads = alone ? Self.phase(form, seg.upperBound) - 1 : phase
                        record.append(Timed(kind: alone ? .fixed : .past, step: label, phase: leads, rows: t.rows, timing: timing,
                                            flops: n, first: split && c == 0))
                    }
                    if traced {
                        trace(alone ? .fixed : .past, label, group: ordinal, place: ordinal * Self.places + 2 * phase + (alone ? 1 : 0),
                              rows: t.rows, flops: n, timing)
                    }
                }
                if alone { try await arrived() }
                afterGPU = alone
            }
            try await drain()
        } catch {
            // Nothing left running on the ANE's rows past the pass.
            for l in launched { _ = try? await l.task.value }
            gate = nil
            throw error
        }
        if shared, case .inFlight = share { cycleRecords.append(record) }
        for s in Self.turned(written, declaration) where current[s] != nil { current[s] = 1 - current[s]! }
    }

    /// **The stage's signal**, given once the second group in a row over a pass is done (a turn of the loop begins anew
    /// at its first group): each function of the pass called twice, every call done (`Stage.signal`).
    private func passed(_ group: String, _ name: String) async {
        if name != pass || group == declaration.cycle.first || group == declaration.once.first { (pass, inPass) = (name, 0) }
        inPass += 1
        if inPass == 2 { await signal() }
    }

    /// Every call done, the stage's signal given (`Stage.signal`).
    func signal() async {
        await settled()
        stage.signal()
    }

    // MARK: - The ANE's copies of the codes

    /// The name of the ANE's copy of the codes `w` (`places`).
    static func copy(_ w: String) -> String { "ane.\(w)" }
    /// What a copy is known by (`copies`, a stretch's): the codes `w`'s, or the float product `w`'s in f16 (`half`), its
    /// name another form may give codes.
    static func copied(_ w: String, half: Bool) -> String { half ? w + ".f16" : w }
    /// What the copy of low-rank factor `t` is known by: its name in the form (`<group>.` dropped), in f16.
    static func factorCopied(_ t: String, group: String) -> String {
        copied(t.hasPrefix(group + ".") ? String(t.dropFirst(group.count + 1)) : t, half: true)
    }

    /// **The ANE's copy of the codes, one each, written while the ANE is idle**: the ANE reads codes `[in, out]` only
    /// (`[out, in]` transposed at every call, a fixed cost, 0.54 to 0.87 × the rate on the M1 Pro), the GPU's int8 × int8
    /// `[out, in]` only; the codes lie the GPU's way, by pieces `[p, out, in / p]`, and the CPU writes the codes a stretch
    /// of the ANE's steps reads `[1, in, out]` into their copy (`Weights.transposedPieces`, on every core: a block of 434 MB
    /// of codes, the widest of today's, ≈ 7 ms on the M5 Pro, 10 to 35 ms on the M1 Pro). A stretch's codes are written at
    /// the GPU step before it, every ANE call before it done (the heads and the attention of every shared form today, the
    /// GPU alone); the first stretch's at the last such step of the turn before, its copies read already. Two copies a
    /// code, one read while the other was written, cost the ANE 30 %: on the M1 Pro, a block of 28 groups by 4096 rows, its
    /// 2560 rows 11.3 to 12.8 s a step whether the other copy was written beside its calls or beside the attention, 9.0
    /// to 9.3 with one copy written before its calls, the GPU beside 10.6 every time.
    ///
    /// This run's first stretch: its codes copied ahead, or copied now; a task done once they are.
    private func prepare(_ held: Stage.Held, _ first: Set<String>) -> Task<Void, Never> {
        let made = ahead?.turn == held.turn ? ahead!.names : []
        ahead = nil
        enqueue(held, first.subtracting(made))
        return marker()
    }

    /// **Past stretch `k`, the ANE idle**: stretch k + 1's codes copied (`fresh`: a later pass of the group finds them
    /// copied), a task done once they are; past the last but one, the next turn's first stretch's behind them (`ahead`:
    /// none in a pass of the group after it that reads them), read already by this run's first (`Stage.upcoming`,
    /// `Ring.peek`: a slot of the ring is not read again before its turn is released).
    private func copy(after k: Int, _ held: Stage.Held, _ reads: [Set<String>], fresh: Bool, ahead copiesAhead: Bool) -> Task<Void, Never> {
        precondition(k + 1 < reads.count, "the ANE idle past its \(reads.count) stretches")
        if fresh { enqueue(held, reads[k + 1]) }
        let done = marker()
        guard k + 2 == reads.count, copiesAhead else { return done }
        let names = reads[0].subtracting(reads.dropFirst().reduce(into: Set()) { $0.formUnion($1) })
        let next = held.turn + 1
        // Only into a group of the same form: another form's codes bear other names, and its run copies its own.
        guard !names.isEmpty, let up = stage.ring?.group(next), groups[up]?.forms.contains(self.held?.group.form ?? groups[held.group]!.form) == true else { return done }
        ahead = (next, names)
        let (stage, traced, factors) = (self.stage, tracedCopies, declaration.neuralFactors)
        copier.add {
            guard let up = await stage.upcoming(next) else { return }
            await Self.write(stage, up.group, up.weights, names, factors: factors, traced: traced)
        }
        return done
    }

    /// **The codes each stretch of a run's ANE steps reads**: a stretch ends at a GPU step past an ANE step, where the
    /// run waits for the ANE's calls (`drain`).
    private func stretches(_ g: Group, _ p: Pass, _ run: [(offset: Int, element: Step)]) -> [Set<String>] {
        let key = "\(g.form) \(p.name)"
        if let s = stretches[key] { return s }
        var all: [Set<String>] = [[]], ane = false
        for (_, s) in run {
            guard s.unit == .either else {
                if ane { all.append([]); ane = false }
                continue
            }
            ane = true
            let sig = signatures[Self.neural(g.form, s.name, unit)]!, outputs = Set(sig.outputs.map(\.0))
            // A weight read as codes (int8): a name may be codes in one form and f16 in another (a transformer whose file
            // leaves some blocks' products in bf16).
            for (n, _, type) in sig.inputs where type == .int8 || type == .float16 {
                switch resolver.resolve(n, input: true, shadowed: outputs.contains(n), group: g, pass: p, step: s, call: [:]) {
                case .weight(let w) where (type == .int8 || declaration.copied(g.form, w)) && copies.contains(Self.copied(w, half: type != .int8)):
                    all[all.count - 1].insert(Self.copied(w, half: type != .int8))
                case .tensor(let t, _) where declaration.neuralFactors.contains(t):
                    all[all.count - 1].insert(Self.factorCopied(t, group: g.name))
                default: break
                }
            }
        }
        stretches[key] = all
        return all
    }

    /// A task done once every copy put on the copier so far is.
    func marker() -> Task<Void, Never> { copier.marker() }

    /// The copy of `names` of `held`'s group, on the copier.
    private func enqueue(_ held: Stage.Held, _ names: Set<String>) {
        guard !names.isEmpty else { return }
        let (stage, traced, factors) = (self.stage, tracedCopies, declaration.neuralFactors)
        copier.add { await Self.write(stage, held.group, held.weights, names, factors: factors, traced: traced) }
    }

    /// Each code of `names`, `[p, out, in / p]`, written `[1, in, out]` into its copy; each float product, bf16 `[in, out]`,
    /// rounded to f16 into its (`Weights.halves`: ≈ 1.9 ms a block of 117 MB at the codes' copy's rate on the mini, on paper);
    /// each low-rank factor of `group` (`factors`: `<group>.<name>`, or the block's own), bf16 balanced, the same.
    /// Of the stage, never of the block: a copy on the copier would hold the block past its owner. The stage outlives every
    /// copy put on the copier: the block's `close` waits for them before it closes the stage. Its start and end kept for
    /// the trace (`traced`).
    private static func write(_ stage: Stage, _ group: String, _ weights: [String: Placed], _ names: Set<String>, factors: Set<String>,
                              traced: Stages.Copies?) async {
        let start = DispatchTime.now().uptimeNanoseconds
        defer { traced?.add(start, DispatchTime.now().uptimeNanoseconds) }
        for name in names.sorted() {
            let w = name.hasSuffix(".f16") ? String(name.dropLast(4)) : name
            if let t = [group + "." + w, w].first(where: factors.contains) {
                guard let bytes = stage.plan.declaration.tensors.first(where: { $0.name == t })?.bytes else { preconditionFailure("\(t): no factor") }
                await Weights.halves(UnsafePointer(stage.pointer(t).assumingMemoryBound(to: UInt16.self)), count: bytes / 2,
                                     into: stage.pointer(Self.copy(name)).assumingMemoryBound(to: UInt16.self))
                continue
            }
            guard let p = weights[w] ?? stage.residents[w] else { preconditionFailure("\(w): no codes to copy") }
            if p.type == .bfloat16 {
                precondition(p.shape.count == 2, "\(name): \(p.shape), not a product's [in, out]")
                await Weights.halves(UnsafePointer(stage.arena.pointer(p.offset).assumingMemoryBound(to: UInt16.self)), count: p.shape.reduce(1, *),
                                     into: stage.pointer(Self.copy(name)).assumingMemoryBound(to: UInt16.self))
                continue
            }
            precondition(p.type == .int8 && p.shape.count == 3, "\(name): \(p.shape) \(p.type), not codes by pieces")
            let from = UnsafePointer(stage.arena.pointer(p.offset).assumingMemoryBound(to: Int8.self))
            await Weights.transposedPieces(from, count: p.shape[0], out: p.shape[1], piece: p.shape[2],
                                     into: stage.pointer(Self.copy(name)).assumingMemoryBound(to: Int8.self))
        }
    }
}
