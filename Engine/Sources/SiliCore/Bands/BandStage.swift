import CoreAI
import Foundation
import Metal

/// **A stage of bands, its arena filled and its functions loaded**: the plan of the first candidate whose P holds under
/// B (bands of fewer positions, the shorter, the later), each distinct function once (the same module, the same asset:
/// two layers of one shape share it), every weight a resident; its calls on the stream in their order, two in flight
/// (`inFlight`).
public final class BandStage: @unchecked Sendable {
    public let plan: Bands
    public let stage: Stage
    /// The rank of the candidate taken (0: the preferred).
    public let candidate: Int
    /// **Whether B made the band shorter than the preferred**: a taller one's socle, or its estimate, over B. Not when no
    /// candidate was ever read on this Mac and the soberest is taken for want of a reading (`Stage.choose`): that is a
    /// first run at these shapes, not this Mac's limit (seen under B = 46 GiB: the shortest band at a stage's first
    /// run, the tallest at its second, and its client said B had cut it).
    public let narrowed: Bool
    /// **What Core AI was estimated to hold beside P when the stage was chosen** (`Stage.estimates`): with P, the memory
    /// the stage was judged on under B (`Stage.choose`) — P is the floor and the arena alone. Unknown at a stage's first
    /// run on this Mac: it goes on paper under the fuse.
    public let estimate: Stage.Estimate
    private let functions: [Bands.Shaped: InferenceFunction]
    private let signatures: [Bands.Shaped: Block.Signature]

    private init(_ plan: Bands, _ stage: Stage, candidate: Int, narrowed: Bool, estimate: Stage.Estimate,
                 signatures: [Bands.Shaped: Block.Signature], assets: [Bands.Shaped: String]) {
        (self.plan, self.stage, self.candidate, self.narrowed, self.estimate, self.signatures) = (plan, stage, candidate, narrowed, estimate, signatures)
        var loaded: [Bands.Shaped: InferenceFunction] = [:]
        for (key, asset) in assets { loaded[key] = stage.functions[asset] }
        functions = loaded
        for (name, m) in plan.masks {
            let p = stage.pointer(name).assumingMemoryBound(to: Float.self)
            for i in 0..<m.length { p[i] = m.inside.contains(i) ? 1 : 0 }
        }
    }

    /// **A stage of bands' candidates, built once** (`candidates`): the plan of each band's positions (the tallest first),
    /// its functions built at its shapes and named by their bytes (`prefix-<hash>`), its socle from the files' headers —
    /// what `admit` judges before the computation whose result the stage reads and `open` opens after it, judged on the
    /// floor each meets. Built once: built and named again after the transformer before it, a stage's four candidates
    /// took 0.34 to 0.40 s (the M1 Pro), the trace's gap before the stage.
    public struct Candidates: @unchecked Sendable {
        public let name: String
        fileprivate(set) var files: [SafeTensors]
        let plans: [Bands]
        let socles: [Stage.Plan]
        let named: [[Bands.Shaped: String]]
        let modules: [String: Aicode.Module]
        /// The same candidates on `files`, or on none: what a client keeps between two runs (`Kept`) holds no file open.
        public func on(_ files: [SafeTensors]) -> Candidates {
            var c = self
            c.files = files
            return c
        }
    }

    /// **The candidates of a stage of bands** (`plan` writes the plan of a band's positions), under `budget`, their
    /// residents read from `files`. A socle that cannot be planned for another reason than B (a tensor the file lacks)
    /// goes up as it is.
    public static func candidates(_ name: String, prefix: String, candidates: [Int], files: [SafeTensors], residents: [Weights.Entry],
                                  budget: Int, plan: (Int) -> Bands) throws -> Candidates {
        let plans = candidates.map(plan)
        var modules: [String: Aicode.Module] = [:]
        var socles: [Stage.Plan] = [], named: [[Bands.Shaped: String]] = []
        for p in plans {
            var d = Stage.Declaration("\(name), bands of \(p.positions) positions")
            d.tensors = p.slabs.enumerated().map { Stage.Tensor("slab\($0.offset)", bytes: $0.element) }
                + p.smalls.map { Stage.Tensor($0.name, bytes: $0.bytes, $0.apart ? .apart : .heap) }
            d.residents = residents
            d.inFlight = inFlight
            let built = try p.modules()
            d.extent = try p.extent(prefix, inFlight: inFlight, modules: built)
            var assets: [Bands.Shaped: String] = [:]
            for (key, module) in built {
                let asset = Functions.name(module, prefix: prefix)
                assets[key] = asset
                modules[asset] = module
                nonisolated(unsafe) let m = module
                d.functions[asset] = Stage.Function(asset, unit: .gpu) { m }
            }
            socles.append(try Stage.socle(d, files: files, budget: budget))
            named.append(assets)
        }
        return Candidates(name: name, files: files, plans: plans, socles: socles, named: named, modules: modules)
    }

    /// **The stage of the first of the candidates whose socle and estimate hold under B** on the footprint it opens on
    /// (`Stage.planned`), its residents read: what Core AI will hold under each estimated from this Mac's readings
    /// (`Stage.estimates(extents:)`: its own, or a bound from a reading of the same functions at another height or
    /// size); none holding, the soberest on paper where nothing of its kin was read or only bands that hold more bound
    /// it, refused where a reading of bands that hold no more predicts it past B — a size larger than any read, refused
    /// before the computation `admit` judges for (`Stage.choose`). A stage's reading is kept at its close, once its
    /// functions were called: the next stage of its kin climbs on it.
    public static func open(_ c: Candidates) async throws -> BandStage {
        guard let device = MTLCreateSystemDefaultDevice() else { throw Failure("no Metal device") }
        let began = DispatchTime.now().uptimeNanoseconds
        var p = try await Stage.planned { floor in
            let choice = try choice(c, floor: floor)
            return (choice, choice.plan)
        }
        // The trace's plan from the judgment on (the candidates were built before: `candidates`).
        p.opening.start = began
        let stage = try await Stage(device, plan: p.plan, files: c.files, measured: .current, opening: p.opening)
        let chosen = p.value
        return BandStage(chosen.bands, stage, candidate: chosen.rank, narrowed: chosen.narrowed, estimate: chosen.estimate,
                         signatures: chosen.assets.mapValues { Block.Signature(c.modules[$0]!) }, assets: chosen.assets)
    }

    /// **What `open` would specialize**, its assets written: every candidate that holds on the floor the process comes
    /// back to (`Stage.restingFloor`), nothing allocated or read (`Stage.specializations`). Every one that holds, not
    /// the one taken alone: with nothing of its kin read on this Mac `open` takes the finest (`Stage.choose`), once read a
    /// taller one; and it opens later on a higher floor — a candidate refused here is refused there (the M1
    /// Pro, a stage of 4 candidates: opened at the finest the first time, prepared, at the tallest the next, never
    /// prepared, and compiled it). Nothing of its kin read on this Mac, its reading after them (`read`).
    public static func prepare(_ c: Candidates) throws -> [Preparation] {
        // The candidates are planned under one B (`candidates`).
        let holding = try choice(c, floor: Stage.restingFloor()).holding
        return try Stage.specializations(holding.flatMap(\.declaration.functions.values), budget: holding.first?.budget ?? 0)
            + (unread(c) ? [.reading(c)] : [])
    }

    /// **The stage's reading taken ahead** (`Preparation.reading`), where nothing of its kin was read on this Mac yet:
    /// the candidate `open` takes on such a Mac (its soberest, `Stage.choose`), each of its functions called twice on
    /// what its arena holds — Core AI takes a function's working memory at its second call (`Stage.signal`), and two
    /// calls of one function in flight a second set (`inFlight`) —, its reading kept (`run`), the stage closed, nothing
    /// read back. Its next opening bounds the other candidates from that reading (`Stage.estimates`) and takes the first
    /// that holds. Read since it was asked for: nothing.
    public static func read(_ c: Candidates) async throws {
        guard unread(c) else { return }
        let stage = try await open(c)
        defer { _ = await stage.stage.close() }
        do { try await stage.run(each: 2) } catch {
            // Stopped before every function was called: what it read is short of what they hold, and kept would be the
            // stage's reading for good.
            _ = stage.stage.called(again: true)
            throw error
        }
    }

    /// **Whether nothing of the stage's kin was read on this Mac**: every candidate's estimate unknown, what `open` takes
    /// the soberest for (`Stage.choose`).
    static func unread(_ c: Candidates) -> Bool {
        Stage.estimates(extents: c.socles.map { (Stage.key($0.declaration), $0.declaration.extent) }, budget: c.socles.first?.budget)
            .allSatisfy { $0 == .unknown }
    }

    /// **Whether `open` would hold over `floor`**, nothing allocated: the candidate it would take, or `OverBudget` with
    /// the number — what a client judges before the computation whose result the stage reads (refused after it, that
    /// computation's minutes were paid for nothing). `floor`: the footprint the stage will open over — where the process
    /// comes back to once the stages before it gave back what they took (`Stage.restingFloor`).
    @discardableResult
    public static func admit(_ c: Candidates, floor: Int = Stage.restingFloor()) throws -> Int {
        try choice(c, floor: floor).rank
    }

    private struct Choice {
        let rank: Int, bands: Bands, plan: Stage.Plan, narrowed: Bool, estimate: Stage.Estimate
        let assets: [Bands.Shaped: String]
        /// The plan of every candidate that holds, the chosen among them.
        let holding: [Stage.Plan]
    }

    /// The candidate `open` takes and `admit` judges on `floor`, its plan and its functions.
    private static func choice(_ c: Candidates, floor: Int) throws -> Choice {
        // A socle over B leaves the shorter bands to try (`Plan.on` refuses with `OverBudget`); none holds, the finest's
        // number.
        var holding: [(rank: Int, plan: Stage.Plan)] = [], refusal: OverBudget?
        for (rank, socle) in c.socles.enumerated() {
            do { holding.append((rank, try socle.on(floor: floor))) }
            catch let o as OverBudget { refusal = o }
        }
        guard let budget = holding.first?.plan.budget else { throw refusal! }
        let estimates = Stage.estimates(extents: holding.map { (Stage.key($0.plan.declaration), $0.plan.declaration.extent!) }, budget: budget)
        // Every form fused: `OverBudget` too, the finest's P its number (`Stage.choose`).
        let taken = try Stage.choose(holding.map(\.plan), estimates), chosen = holding[taken].rank
        let unread = holding.count == c.socles.count && Self.unread(c)
        return Choice(rank: chosen, bands: c.plans[chosen], plan: holding[taken].plan, narrowed: chosen > 0 && !unread, estimate: estimates[taken],
                      assets: c.named[chosen], holding: holding.map(\.plan))
    }

    private func view(_ s: Bands.Spot) -> View {
        stage.view(s.tensor, s.shape, s.type, strides: Layout.padded(s.shape, s.type), bytes: s.offset)
    }

    /// **The calls a run keeps on the stream at once**: a call is encoded while the one before runs. Waited for one by
    /// one, the GPU stood idle while the CPU encoded each call (≈ 0.5 ms, a function of 40 to 90 ops) and while the end
    /// of each was signalled: measured on the M5 Pro, a network of 512 to 128 channels, 659 calls of bands of 2¹⁴
    /// positions, 1.25 s, of which 0.36 s encoding; two in flight 0.90 s, three 0.88; a network of 1152 to 144 channels
    /// 1.67 → 1.27 s, one of 384 to 96 0.77 → 0.47 s; the same outputs to the bit. The stream orders the calls by the
    /// buffers they read and write (each band on pages of its own, `Arena.part`): a call reads what the one before
    /// wrote. Two calls of one function in flight (a layer's bands follow each other) each have their intermediates:
    /// Core AI allocates a second set (+80 to +170 MiB at the peak on those three), read in flight like the rest of its
    /// share (`Stage.keep`).
    static let inFlight = 2

    /// The buffers outside the heaps a call has read or written (`run`).
    private var seen = Set<ObjectIdentifier>()

    /// Every call, in order, `inFlight` on the stream. What the run executed told at its end (`Stages.Work`); under the trace
    /// (`Stage.traced`), each call's start and end, from the ends its waits give (`Stages.Trace.calls`).
    public func run() async throws { try await run(each: nil) }

    /// The run, each function called `each` times at most (all, nil): the calls of a reading (`read`).
    private func run(each: Int?) async throws {
        var called: [Bands.Shaped: Int] = [:]
        stage.resume()
        let stream = stage.stream!
        var flight: [Task<UInt64, Never>] = []
        let traced = stage.traced
        var calls: [Stages.Called] = []
        var flops = 0, first: UInt64?, executed: [Bands.Shaped: Int] = [:]
        let running = Mark(.run, stage.plan.declaration.name)
        defer { running?.end() }
        for call in plan.calls {
            if let each {
                called[call.function, default: 0] += 1
                if called[call.function]! > each { continue }
                // A preparation gives way to a call between two of its own (`Preparation.stoppable`).
                if Task.isCancelled {
                    await Run.finish(stream)
                    throw CancellationError()
                }
            }
            let sig = signatures[call.function]!
            func bind(_ arg: String, _ shape: [Int], _ type: NDArray.ScalarType) -> View {
                if let s = call.spots[arg] { return view(s) }
                if let key = call.weights[arg] {
                    guard let p = stage.residents[key] else { preconditionFailure("\(call.function): no resident \(key) for \(arg)") }
                    return stage.view(p, shape)
                }
                preconditionFailure("\(call.function): nothing bound to \(arg)")
            }
            var inputs: [String: View] = [:]
            for (n, s, t) in sig.inputs { inputs[n] = bind(n, s, t) }
            let outputs = sig.outputs.map { n, s, t in (n, bind(n, s, t)) }
            // A buffer outside the heaps that Core AI sees for the first time (a part of a tensor apart, the stage's exit) is
            // read or written out of the stream's order (`Block.encode`): the calls in flight done first, once a buffer. A
            // band of the arena's tracked heap needs no wait, whatever its view: Metal orders its calls (`Arena.origin`).
            // Waited for at each band's first call, a stage run once kept no call ahead of another: the GPU idle 0.62 s of
            // a run of 1.25 (the M5 Pro, 1327 calls).
            let apart = (inputs.values.map { $0 } + outputs.map(\.1)).map(\.buffer).filter { stage.arena.origin($0) != nil }.map { ObjectIdentifier($0) }
            if !apart.allSatisfy(seen.contains) {
                await Run.finish(stream)
                seen.formUnion(apart)
            }
            if flight.count == Self.inFlight { _ = await flight.removeFirst().value }
            let mark = Mark(.call, in: running, "gpu \(call.function.key), \(call.geometry.rows) rows")
            let times = traced ? BufferTimes() : nil
            let left: [String: InferenceFunction.AsyncValue]
            do { left = try await Run.encode(functions[call.function]!, stream, inputs: inputs, outputs: outputs, mark: mark, times: times) } catch {
                // The calls before it read and write the arena its client may let go now.
                await Run.finish(stream)
                throw error
            }
            precondition(left.isEmpty, "\(call.function.key): outputs no view holds, \(left.keys.sorted())")
            let at = DispatchTime.now().uptimeNanoseconds
            if first == nil {
                first = at
                Stages.tell(.calling(stage: stage.plan.declaration.name))
            }
            flops += sig.flops
            executed[call.function, default: 0] += 1
            flight.append(stream.done(flops: sig.flops, mark: mark))
            if traced { calls.append(Stages.Called(kind: .fixed, step: call.function.key, group: 0, place: 1, flops: sig.flops, times: times)) }
        }
        await Run.finish(stream)
        // The last calls in flight, done with the stream: their ends read, no wait.
        var end = DispatchTime.now().uptimeNanoseconds
        for t in flight { end = await t.value }
        if let first {
            Stages.tell(.work(Stages.Work(stage: stage.plan.declaration.name, flops: Stages.Flops(gpu: flops),
                                          seconds: Double(max(end, first) - first) / 1e9, end: max(end, first),
                                          operations: Ceiling.counted(executed.map { (signatures[$0]!.work, false, $1) }))))
        }
        if traced, let first {
            await Stages.finished(calls)
            Stages.tell(.traced(.calls(stage: stage.plan.declaration.name, cycle: nil, Stages.occupancy(calls, start: first, end: max(end, first)))))
        }
        // Every function called: the reading kept now, and none past it (a client may hold its stage until its process
        // ends).
        stage.pause()
    }

    /// **A plane's values**, `[C, rows, W]` f32, its rows' factors multiplied out under the guard.
    public func values(_ t: Bands.Plane) -> [Float] {
        let base = UnsafeRawPointer(stage.pointer(t.slab.map { "slab\($0)" } ?? "t\(t.id)"))
        let factors = t.factors ? UnsafeRawPointer(stage.pointer("f\(t.id)")) : nil
        let row = Layout.padded([1, t.channels, t.rho, t.width], t.element)[2]
        var out = [Float](repeating: 0, count: t.channels * t.rows * t.width)
        out.withUnsafeMutableBufferPointer { o in
            for c in 0..<t.channels {
                for y in 0..<t.rows {
                    let (j, i) = (y / t.rho, y % t.rho), at = base + j * t.bandBytes + (c * t.rho + i) * row * Layout.element(t.element)
                    let f = factors.map { $0.advanced(by: j * Arena.page).assumingMemoryBound(to: Float.self)[i] } ?? 1
                    let to = o.baseAddress! + (c * t.rows + y) * t.width
                    switch t.element {
                    case .float16: let h = at.assumingMemoryBound(to: Float16.self); for x in 0..<t.width { to[x] = Float(h[x]) * f }
                    case .bfloat16: let h = at.assumingMemoryBound(to: UInt16.self); for x in 0..<t.width { to[x] = BFloat16Bits.widened(h[x]) * f }
                    default: let s = at.assumingMemoryBound(to: Float.self); for x in 0..<t.width { to[x] = s[x] * f }
                    }
                }
            }
        }
        return out
    }

    /// **`values` (`[C, rows, W]`) written into a plane**, under factors of 1. A plane that carries a value from band to
    /// band is a layer's to write, never the CPU's.
    public func write(_ t: Bands.Plane, _ values: [Float]) {
        precondition(t.carry.isEmpty, "a plane with a carry of \(t.carry), written by the CPU")
        precondition(values.count == t.channels * t.rows * t.width, "\(values.count) values for a plane of \(t.channels) × \(t.rows) × \(t.width)")
        let base = stage.pointer(t.slab.map { "slab\($0)" } ?? "t\(t.id)")
        let row = Layout.padded([1, t.channels, t.rho, t.width], t.element)[2]
        values.withUnsafeBufferPointer { v in
            for c in 0..<t.channels {
                for y in 0..<t.rows {
                    let (j, i) = (y / t.rho, y % t.rho), at = base + j * t.bandBytes + (c * t.rho + i) * row * Layout.element(t.element)
                    let from = v.baseAddress! + (c * t.rows + y) * t.width
                    switch t.element {
                    case .float16: let h = at.assumingMemoryBound(to: Float16.self); for x in 0..<t.width { h[x] = Float16(from[x]) }
                    case .bfloat16: let h = at.assumingMemoryBound(to: UInt16.self); for x in 0..<t.width { h[x] = BFloat16Bits.rounded(from[x]) }
                    default: let s = at.assumingMemoryBound(to: Float.self); for x in 0..<t.width { s[x] = from[x] }
                    }
                }
            }
        }
        if t.factors {
            let f = stage.pointer("f\(t.id)")
            for j in 0..<t.count { let p = (f + j * Arena.page).assumingMemoryBound(to: Float.self); for i in 0..<t.rho { p[i] = 1 } }
        }
    }
}
