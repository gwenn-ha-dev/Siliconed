import Foundation
import os
import SiliCore

// **The render's facade**: what a process that renders calls — the app's engine (`WorkerServer`, whose events the app
// reads through `EngineWorker`), the command line, the checks and the tests.
//
// `render` and `renderBatch` suspend their caller — over four minutes at 1024² for Krea 2 — and run the render **in the
// engine's turn** (`Engine.inTurn`, one render at a time for the whole process). Raising the token stops the render at
// the next boundary, which throws `EngineError.cancelled`. Both go through `renderBatchInTurn`, the seam where a family's
// render runs.
//
// **Same parameters, in the same order**: `(request, [cells:], model:, [cancellation:], [onProgress:])`. A custom chain
// enters as a `Model(card:chain:)`. `onProgress` is called by the render's task, synchronously: it must return quickly.

extension Engine {
    /// **Renders an image, one render at a time in the process.** **Throws only `EngineError`**.
    package func render(_ request: Request, model: Model, cancellation: Cancellation? = nil,
                        onProgress: (@Sendable (Event) -> Void)? = nil) async throws(EngineError) -> Render {
        let image = OSAllocatedUnfairLock<Render?>(initialState: nil)
        try await renderBatch(request, cells: [request.cell], model: model, cancellation: cancellation) { event in
            if case .image(_, let render) = event { image.withLock { $0 = render } }
            onProgress?(event)
        }
        // A render that hands no image over throws.
        return image.withLock { $0! }
    }

    /// **A batch: the same request under several cells** (`Request.Cell`: a seed, a solver, a strength each), every stage
    /// opened once for them all. `request.seed`, `request.solver` and `request.strength` are ignored. **Each image is its
    /// event's** (`Event.image`), kept nowhere here.
    package func renderBatch(_ request: Request, cells: [Request.Cell], model: Model, cancellation: Cancellation? = nil,
                             onProgress: (@Sendable (Event) -> Void)? = nil) async throws(EngineError) {
        try await EngineError.boundary {
            try await Engine.inTurn {
                try await renderBatchInTurn(request, cells: cells, model: model, cancellation: cancellation, onProgress: onProgress)
            }
        }
    }

    /// **What a render of `request` on `model` would specialize**, its assets written (`FamilyTraits.prepare`): the
    /// request's own refusals first (`Admission`), its license and its format (`Preflight.check`), then the family's stages at the shapes its render opens them, nothing
    /// allocated, nothing computed; a DiT's format to measure first, then the ANE's functions, the longest to compile,
    /// each stage's order kept (`Preparation.ordered`). In the engine's turn, as a render: no asset is written while a
    /// render loads it.
    package func prepare(_ request: Request, model: Model) async throws(EngineError) -> [Preparation] {
        let all = try await EngineError.boundary {
            try await Engine.inTurn {
                let traits = model.card.traits
                var request = request
                if let short = traits.shortPrompt, request.references.isEmpty {
                    request.prompt = try short.atFloor(request.written ?? request.prompt) { try short.tokens($0, model) }
                }
                let admitted = try Admission.judge(request, chain: model.chain)
                // Before minutes of compilation, not after them: the license is asked for, then the model prepared.
                try Preflight.check(model, width: request.width, height: request.height)
                return try await CoreAI.under { [request] in try traits.prepare(request, admitted, model) }
            }
        }
        return Preparation.ordered(all)
    }

    /// **The render, in the engine's turn**, in this order: the request's own refusals (`Admission`, pure: a request the model
    /// cannot render is refused for what it is; each cell's, its solver and its strength), the preflights (`Preflight`: installed, license, format, no other render)
    /// — all before any computation; the render's own judgment under B and its shared files hashed once come with its
    /// loop (`RenderLoop.judged`). Then the family's render runs — one line here, the rest in the family's folder — and
    /// each image it hands over is stamped with what the request, not the family, says of it.
    func renderBatchInTurn(_ request: Request, cells: [Request.Cell], model: Model, cancellation: Cancellation?,
                           onProgress: (@Sendable (Event) -> Void)?) async throws {
        precondition(Engine.holding, "a render outside the engine's turn")
        guard !cells.isEmpty else { return }
        try cancellation.check()
        let admitted = try cells.map { try Admission.judge(request.rendering($0), chain: model.chain) }
        let lock = try Preflight.run(model, width: request.width, height: request.height) { onProgress?(.warning($0)) }
        defer { withExtendedLifetime(lock) {} }
        // What the render's stages held and what the Neural Engine computed of it: the engine's stages' own account,
        // stamped on each image as the family hands it over — the event is the only result a stream's reader gets.
        let stages = StageWatch()
        defer { stages.stop() }
        // A compilation is said as it begins and ends, not at the next step: the first render of a form waits on it.
        // The held ledger and the footprint's new buckets, told together; one thread at a time, so the buckets arrive in order.
        let telling = NSLock()
        @Sendable func tell(final: Bool = false) {
            telling.withLock {
                onProgress?(.held(stages.held().stages))
                if let series = stages.series(final: final) { onProgress?(.series(series)) }
            }
        }
        stages.changed = { tell() }
        try await CoreAI.under {
            let writingStart = Date()
            let (request, typed) = try await self.written(request, model: model, cancellation: cancellation) { event in
                if case .stage(let stage, _) = event { stages.begin(stage) }
                onProgress?(event)
                tell()
            }
            let writing = typed == nil ? 0 : Date().timeIntervalSince(writingStart)
            // The request's LoRAs are each image's: their files hashed once, before the render.
            var known: [String: Render.LoRAOrigin] = [:]
            for entry in request.loras where known[entry.path] == nil { known[entry.path] = await Render.LoRAOrigin(entry) }
            let origins = known
            @Sendable func stamped(_ render: Render, index: Int) -> Render {
                var render = render
                render.typed = typed
                // The writer ran once, before the batch's first image: its seconds are that image's, as the text's are.
                if writing > 0, index == 0 {
                    render.timings.writing = writing
                    render.timings.total += writing
                }
                render.strength = Render.strength(of: request.rendering(cells[index]), holdsStart: model.chain.denoising.holdsStartImage)
                render.workaround = model.card.traits.runsWorkaround(request)
                render.loraOrigins = render.loras.map { origins[$0.path] ?? Render.LoRAOrigin($0, sha256: nil) }
                render.weights = model.files
                (render.footprints.stages, render.footprints.neuralEngine) = stages.held()
                return render
            }
            try await model.card.traits.render(request, admitted, cells, model, cancellation) { event in
                switch event {
                case .image(let index, let render):
                    onProgress?(.image(index: index, stamped(render, index: index)))
                case .stage(let stage, _):
                    stages.begin(stage)
                    onProgress?(event)
                    tell()
                case .step, .text, .encoding, .decoding:
                    onProgress?(event)
                    tell()
                default:
                    onProgress?(event)
                }
            }
            // The open bucket and what the last result left: the series ends with the render.
            tell(final: true)
        }
    }

    /// **The request a render runs, its short prompt written out** (`Request.rewrite`, `FamilyTraits.shortPrompt`), and the
    /// prompt as typed when it was: the render's first stage, once a batch, before the plan. The writer's session is let go
    /// before the family's stages open: the two are never held together, each planned under B alone. **The text encoder is
    /// never handed fewer tokens than the family's floor**: a prompt under it that is not written out (the switch off, no
    /// writer installed, a text that comes back short) is refused before any computation of the family's. Between the
    /// floor and the threshold, a prompt the writer cannot write goes as typed, and the render says so. **An edit's
    /// instruction** (a request with references) is written under the same threshold, the writer seeing the references,
    /// as the publisher's own service does it; its pictures say the rest, so the floor does not apply: one the writer
    /// cannot write goes as typed, and the render says so.
    ///
    /// **A render taken again writes nothing twice** (`RenderLoop.keeping`): the latents kept are of the prompt the first pass read,
    /// the one it wrote (`Request.written`) or the one typed.
    func written(_ request: Request, model: Model, cancellation: Cancellation?,
                 emit: (Event) -> Void) async throws -> (Request, typed: String?) {
        if let text = request.written {
            var r = request
            r.prompt = text
            return (r, request.prompt)
        }
        if RenderLoop.taken != nil { return (request, nil) }
        // A check's text (`RenderCache.given`) is the reference's own: the encoder reads no prompt, the floor has nothing to guard.
        let family = model.card.family
        guard let short = family.traits.shortPrompt, RenderCache.given == nil else { return (request, nil) }
        let editing = !request.references.isEmpty
        let typed = try short.tokens(request.prompt, model)
        guard typed < short.below else { return (request, nil) }
        // The switch off says nothing more; a writer missing is said.
        func asTyped(_ why: String?) throws -> (Request, typed: String?) {
            guard editing || typed >= short.floor else { throw Request.Failure.promptTooShort(tokens: typed, min: short.floor) }
            if let why { emit(.warning(why)) }
            return (request, nil)
        }
        guard let instruction = request.rewrite else { return try asTyped(nil) }
        guard let writer = model.library.flatMap({ PromptWriter(library: $0, limits: editing ? .init() : .render) }) else {
            return try asTyped(editing ? "No writer is installed: the edit is rendered as typed."
                                       : "No writer is installed: the short prompt is rendered as typed.")
        }
        emit(.stage(.writing, image: 0))
        let cancellation = cancellation ?? Cancellation()
        let written = editing
            ? try await writer.edit(request.prompt, references: request.references, instruction: instruction,
                                    citation: family.traits.manifest.textFormat.citation, cancellation: cancellation)
            : try await writer.rewrite(request.prompt, instruction: instruction, cancellation: cancellation)
        let text = written.trimmingCharacters(in: .whitespacesAndNewlines)
        if editing {
            if text.isEmpty { return try asTyped("The writer wrote nothing: the edit is rendered as typed.") }
        } else {
            let tokens = try short.tokens(text, model)
            guard tokens >= short.floor else { throw Request.Failure.promptTooShort(tokens: tokens, min: short.floor) }
        }
        emit(.written(text))
        var r = request
        r.prompt = text
        return (r, request.prompt)
    }
}

/// **The engine's stages as they told them** (`SiliCore.Stages`), from the watch's start to its stop: each one's plan
/// (P, its floor, B, its ring), the footprint at its most while it lived, its seconds, the swap-outs meanwhile, and the
/// Neural Engine's share its client said. Each is the render's stage under way at its first call (`begin`,
/// `Stages.Event.calling`), and until then at its opening: the family announces a stage (`Event.stage`), then calls its
/// engine stages — opened before, beside the one that runs (`Stage.beside`: the DiT during the text, the decoder during
/// the DiT's last evaluation), or then — no family names its stages to the app (rule 2). What a stage tells is told
/// under its name: two may be open.
/// The footprint's peak is read on a thread of its own (`FootprintWatch`), from a stage's opening to its close (from
/// the first's, when they overlap).
package final class StageWatch: @unchecked Sendable {
    package struct Entry: Sendable, Equatable {
        package let name: String
        /// The render's stage under way at its first call, until then at its opening; `nil` outside a render.
        package var stage: Engine.Stage?
        /// Whether it made a call (`Stages.Event.calling`): its stage is the one under way then.
        package var called = false
        package let p, floor, budget, ring: Int
        /// The groups of weights its declaration has.
        package var groups = 0
        /// The process's footprint at its most while it lived (so far, while it lives).
        package var peak = 0
        /// What the Neural Engine held outside that footprint at its most meanwhile (`Memory.neural`).
        package var neuralMemory = 0
        package var seconds = 0.0
        /// Pages swapped out while it lived (system-wide: the Mac's, `Memory.swapouts`).
        package var swapouts: UInt64 = 0
        /// What Core AI compiled for its functions, in seconds, and its compilations under way: counted on it from their
        /// start to their end, said under the render's stage it is ranked in (`stage`).
        package var compilation = 0.0, compiling = 0
        package var neuralEngine: Double?
        /// The groups of weights it kept, from the start and in flight (those its plan kept, while it is open), and their
        /// bytes with the residents' and the ring's (`Stage.Plan.weights`, then `Stages.Event.kept`).
        package var kept = 0
        package var weights = 0
        package var open = true
        /// Its block's cycles as they ran (`SiliCore.Stages.Cycle`).
        package var cycles: [SiliCore.Stages.Cycle] = []
        /// The Neural Engine's share over all its cycles: the block tells the one it closed at, and a first render moves it.
        var share: Double? {
            let shareable = cycles.reduce(0) { $0 + $1.shareable }
            return neuralEngine.map { shareable > 0 ? Double(cycles.reduce(0) { $0 + $1.rows }) / Double(shareable) : $0 }
        }
        /// What its calls executed, over their spans (`SiliCore.Stages.Work`).
        package var works: [SiliCore.Stages.Work] = []
        /// What the trace recorded (`SiliCore.Stages.Trace`): its opening and close from their starts, piece by piece;
        /// each cycle's occupancy by its ordinal; its runs of calls outside the cycles.
        package var openingStart: UInt64?, closingStart: UInt64?
        package var opening: [SiliCore.Stages.Piece] = [], closing: [SiliCore.Stages.Piece] = []
        package var traced: [Int: SiliCore.Stages.Occupancy] = [:]
        package var runs: [SiliCore.Stages.Occupancy] = []
    }

    private let lock = NSLock()
    private let watch: FootprintWatch
    /// The Neural Engine's memory, which the footprint does not hold, read as it is.
    private let neural = FootprintWatch(reading: Memory.neural)
    private let recorder = SeriesRecorder()
    private var observation: SiliCore.Stages.Observation?
    private var entries: [Entry] = []
    private var swapsAtOpen: [Int: UInt64] = [:], openedAt: [Int: UInt64] = [:]
    private var order: [Engine.Stage] = []
    /// What Core AI compiled for no engine stage heard (`Stages.Event.compiling` naming none), under the render's stage
    /// under way, in seconds, and the compilations under way.
    private var compiled: [Engine.Stage: Double] = [:], compiling: [Engine.Stage: Int] = [:]
    /// Called when a compilation begins or ends, on the thread that loads the function: it must return at once.
    /// Under `lock`: set by the render's thread, read by the ticker and by the engine's observation.
    package var changed: (@Sendable () -> Void)? {
        get { lock.withLock { _changed } }
        set { lock.withLock { _changed = newValue } }
    }
    private var _changed: (@Sendable () -> Void)?
    /// Under `lock`: while a stage is open, `changed` is called four times a second (the chain's memory graph moves with
    /// the stage, not only at the render's events); none else is called more often.
    private var ticker: DispatchSourceTimer?

    private func tick(_ on: Bool) {
        if !on { ticker?.cancel(); ticker = nil; return }
        guard ticker == nil else { return }
        let t = DispatchSource.makeTimerSource(queue: .global(qos: .utility))
        t.schedule(deadline: .now() + .milliseconds(250), repeating: .milliseconds(250))
        t.setEventHandler { [weak self] in self?.changed?() }
        ticker = t
        t.resume()
    }

    /// The footprint is read by the process's one ticker, every millisecond; each reading is also the series' (`SeriesRecorder`).
    package init() {
        let recorder = self.recorder
        watch = FootprintWatch(reading: { let f = Memory.footprint(); recorder.record(f); return f })
        observation = SiliCore.Stages.observe { [weak self] in self?.hear($0) }
    }

    /// Stops hearing; what it heard stays readable. A stage still open (a decoder's, held until its client ends) is
    /// closed as it stands: its peak, its seconds and its swap-outs so far (closed with none, `memory` read the
    /// decoder at 0.00 GiB in 0.0 s).
    package func stop() {
        observation?.cancel()
        observation = nil
        changed = nil
        lock.withLock { tick(false) }
        let peak = watch.peak, beside = neural.peak, swaps = Memory.swapouts(), now = DispatchTime.now().uptimeNanoseconds
        watch.stop()
        neural.stop()
        lock.withLock {
            for i in entries.indices where entries[i].open {
                entries[i].open = false
                entries[i].peak = max(entries[i].peak, peak)
                entries[i].neuralMemory = max(entries[i].neuralMemory, beside)
                entries[i].seconds = Double(now &- (openedAt.removeValue(forKey: i) ?? now)) / 1e9
                entries[i].swapouts = swaps &- (swapsAtOpen.removeValue(forKey: i) ?? swaps)
            }
        }
    }

    deinit { if observation != nil { stop() } }

    /// Under `lock`: **what the open stages hold, told to the series** (`SeriesRecorder.level`) — the floor the first of
    /// them opened on, the weights of all; none open, the footprint is the process's.
    private func leveled() {
        let open = entries.filter(\.open)
        recorder.level(floor: open.first?.floor, weights: open.reduce(0) { $0 + $1.weights })
    }

    /// A stage of the render begins: what opens from now on is its own.
    package func begin(_ stage: Engine.Stage) {
        recorder.mark(stage)
        lock.withLock { if order.last != stage { order.removeAll { $0 == stage }; order.append(stage) } }
    }

    /// **The footprint's and the calls' buckets since the last call** (`SeriesRecorder.drain`); `final`: the render is
    /// over.
    package func series(final: Bool = false) -> Engine.MachineSeries? { recorder.drain(final: final) }

    /// The engine stages heard so far, in the order they opened; an open one's peak as it stands.
    package var heard: [Entry] {
        let peak = watch.peak, beside = neural.peak
        return lock.withLock {
            entries.map {
                var e = $0
                if e.open { (e.peak, e.neuralMemory) = (max(e.peak, peak), max(e.neuralMemory, beside)) }
                return e
            }
        }
    }

    private func hear(_ e: SiliCore.Stages.Event) {
        switch e {
        case .opened(let plan):
            let first = lock.withLock { () -> Bool in
                let first = !entries.contains(where: \.open)
                entries.append(Entry(name: plan.declaration.name, stage: order.last, p: plan.p, floor: plan.floor,
                                     budget: plan.budget, ring: plan.depth, groups: plan.declaration.groups.count,
                                     kept: plan.kept.count, weights: plan.weights))
                swapsAtOpen[entries.count - 1] = Memory.swapouts()
                openedAt[entries.count - 1] = DispatchTime.now().uptimeNanoseconds
                tick(true)
                leveled()
                return first
            }
            // A stage opens on the floor it was planned on: the peak is read from there, unless another is still open.
            if first { watch.reset(); neural.reset() }
        case .closed(let plan, let seconds, let kept):
            let peak = watch.peak, beside = neural.peak, swaps = Memory.swapouts()
            lock.withLock {
                guard let i = entries.lastIndex(where: { $0.open && $0.name == plan.declaration.name }) else { return }
                entries[i].open = false
                entries[i].peak = max(entries[i].peak, peak)
                entries[i].neuralMemory = max(entries[i].neuralMemory, beside)
                entries[i].seconds = seconds
                entries[i].kept = kept
                entries[i].swapouts = swaps &- (swapsAtOpen.removeValue(forKey: i) ?? swaps)
                openedAt[i] = nil
                if !entries.contains(where: \.open) { tick(false) }
                leveled()
            }
        case .kept(let stage, let n, let weights):
            lock.withLock {
                if let i = entry(stage) { entries[i].kept = max(entries[i].kept, n); entries[i].weights = weights }
                leveled()
            }
        case .neural(let stage, let share):
            lock.withLock { if let i = entry(stage) { entries[i].neuralEngine = share } }
        case .calling(let stage):
            lock.withLock {
                if let i = entry(stage), !entries[i].called { (entries[i].called, entries[i].stage) = (true, order.last ?? entries[i].stage) }
            }
        case .cycle(let c):
            lock.withLock { if let i = entry(c.stage) { entries[i].cycles.append(c) } }
        case .work(let w):
            lock.withLock { if let i = entry(w.stage) { entries[i].works.append(w) } }
        case .traced(let t):
            lock.withLock {
                switch t {
                case .opening(let stage, let start, let pieces):
                    if let i = entry(stage) { (entries[i].openingStart, entries[i].opening) = (start, pieces) }
                case .closing(let stage, let start, let pieces):
                    if let i = entry(stage) { (entries[i].closingStart, entries[i].closing) = (start, pieces) }
                case .calls(let stage, let cycle, let o):
                    guard let i = entry(stage) else { return }
                    if let cycle { entries[i].traced[cycle] = o } else { entries[i].runs.append(o) }
                }
            }
        // A compilation counted on the engine stage that loads: a DiT opening beside the text may end its compilation
        // after the text has closed, its end meeting its start. A format measured before a stage opens is told as a
        // compilation, its seconds apart: what this Mac learns once, not what loading costs.
        case .compiling(let name): compiling(name, 1)
        case .compiled(let name, let seconds): compiling(name, -1, seconds: seconds)
        case .measuring(let name): compiling(name, 1)
        case .measured(let name, _): compiling(name, -1)
        // Said on the standard error by the engine: the image is right, the ANE's share slow.
        case .refused: break
        }
    }

    /// A compilation begun (`by` 1) or ended (−1, in `seconds`), on the engine stage named `name` or the last one begun.
    private func compiling(_ name: String?, _ by: Int, seconds: Double = 0) {
        guard lock.withLock({ () -> Bool in
            if let name, let i = entry(name) {
                entries[i].compiling = max(0, entries[i].compiling + by)
                entries[i].compilation += seconds
                return true
            }
            guard let stage = order.last else { return false }
            compiling[stage] = max(0, compiling[stage, default: 0] + by)
            if seconds > 0 { compiled[stage, default: 0] += seconds }
            return true
        }) else { return }
        changed?()
    }

    /// Under `lock`: the engine stage named `name`, the last open one, else the last one.
    private func entry(_ name: String) -> Int? {
        entries.lastIndex { $0.open && $0.name == name } ?? entries.lastIndex { $0.name == name }
    }

    /// An occupancy as a render tells it (`Engine.Occupancy`): each step's TFLOP/s over its calls' seconds.
    static func occupancy(_ o: SiliCore.Stages.Occupancy) -> Engine.Occupancy {
        func idle(_ i: SiliCore.Stages.Occupancy.Idle) -> Engine.Occupancy.Idle {
            var x = Engine.Occupancy.Idle()
            (x.acrossAlone, x.atGroups, x.between, x.inside, x.outside) = (i.acrossAlone, i.atGroups, i.between, i.inside, i.outside)
            return x
        }
        var x = Engine.Occupancy(seconds: o.seconds, ane: o.ane, gpu: o.gpu)
        (x.aneIdle, x.gpuIdle, x.copyWait, x.ringWait, x.unread) = (idle(o.aneIdle), idle(o.gpuIdle), o.copyWait, o.ringWait, o.unread)
        x.steps = o.steps.map { s in
            Engine.Occupancy.Step(unit: s.unit, name: s.name, calls: s.calls, rows: s.rows, seconds: s.seconds,
                                  tflops: s.seconds > 0 ? Double(s.flops) / s.seconds / 1e12 : 0)
        }
        return x
    }

    /// **What each stage of the render held so far**, in their order (`Engine.Held`), and the render's Neural Engine
    /// share: each engine stage's, weighted by the seconds it lived.
    package func held() -> (stages: [Engine.Held], neuralEngine: Double?) {
        let all = heard, (stages, compiled, compiling) = lock.withLock { (order, compiled, compiling) }
        var lived = 0.0, shared = 0.0
        let held = stages.compactMap { stage -> Engine.Held? in
            let mine = all.filter { $0.stage == stage }
            guard !mine.isEmpty || compiled[stage] != nil || compiling[stage] != nil else { return nil }
            var h = Engine.Held(stage: stage)
            h.compilation = mine.reduce(compiled[stage] ?? 0) { $0 + $1.compilation }
            h.compiling = compiling[stage, default: 0] > 0 || mine.contains { $0.compiling > 0 }
            for e in mine {
                h.counted = max(h.counted, e.p - e.floor)
                h.held = max(h.held, e.peak - e.floor)
                h.budget = max(h.budget, e.budget)
                h.process = max(h.process, e.peak)
                h.neuralMemory = max(h.neuralMemory ?? 0, e.neuralMemory)
                h.ring = max(h.ring, e.ring)
                if let n = e.share { h.neuralEngine = n }
                if !e.open { lived += e.seconds; shared += e.seconds * (e.share ?? 0) }
                // Its block's cycles as they ran, each with its rates: the last block of the stage that ran one.
                if !e.cycles.isEmpty {
                    h.cycles = e.cycles.enumerated().map { n, c in
                        let r = c.rates
                        return Engine.Cycle(rows: c.rows, shareable: c.shareable, unit: c.unit, zero: c.trying, seconds: c.seconds,
                                            tflops: r.block, neuralEngine: r.ane, gpu: r.gpu, end: recorder.seconds(c.end),
                                            occupancy: e.traced[n].map(Self.occupancy))
                    }
                }
                h.work += e.works.map { w in
                    let total = w.flops.ane + w.flops.gpu
                    return Engine.Work(tflops: w.rate, seconds: w.seconds, end: recorder.seconds(w.end),
                                       aneFraction: total > 0 ? Double(w.flops.ane) / Double(total) : 0, split: w.split)
                }
                if !e.works.isEmpty {
                    h.operations = Engine.Executed.summed((h.operations ?? []) + e.works.flatMap { $0.operations.map { Engine.Executed($0, runs: $1) } })
                }
                if e.openingStart != nil || e.closingStart != nil || !e.runs.isEmpty {
                    var t = Engine.StageTrace(name: e.name)
                    (t.opened, t.closed) = (e.openingStart.map(recorder.seconds), e.closingStart.map(recorder.seconds))
                    t.opening = e.opening.map { Engine.StageTrace.Piece(name: $0.name, seconds: $0.seconds) }
                    t.closing = e.closing.map { Engine.StageTrace.Piece(name: $0.name, seconds: $0.seconds) }
                    t.runs = e.runs.map(Self.occupancy)
                    h.traces.append(t)
                }
            }
            if let largest = mine.max(by: { $0.groups < $1.groups }) { (h.groups, h.kept) = (largest.groups, largest.kept) }
            return h
        }
        return (held, lived > 0 && shared > 0 ? shared / lived : nil)
    }
}
