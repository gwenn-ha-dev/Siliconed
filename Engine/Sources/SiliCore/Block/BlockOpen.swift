import CoreAI
import Foundation
import Metal

/// **A block opened**: its functions built at its calls' heights, its stage planned under B, its arguments placed; the
/// forms its key and its pace name.
extension Block {
    /// **The edges' functions**, the GPU's.
    static func edges(_ d: Declaration) throws -> [String: (module: Aicode.Module, unit: ComputeUnitKind)] {
        var modules: [String: (module: Aicode.Module, unit: ComputeUnitKind)] = [:]
        for (name, build) in d.edges { modules[edge(name)] = (try build(Build(rows: 0)), .gpu) }
        return modules
    }

    /// **The block of `d` under `budget`**: the ANE's unit (`unit`, its arithmetic's) and share (`Share`; in flight, this
    /// Mac's last), its functions built at the calls' rows and named by their bytes, the plan of the first cut whose socle
    /// holds, the stage made; the ANE's share said (`Stages.computed`). In flight, its share of none (the GPU alone, its
    /// steps grouped as at none) is a point of the same curve, legitimate wherever the ANE gains nothing: predicted from
    /// this Mac's κ, or its bound where it is not known yet, and visited where it is predicted the fastest (`zero`).
    /// `pending`: the bytes the caller will hold beside the stage that the footprint does not show yet, what grows once
    /// it runs (an encoder's buffers): counted on the floor the plan is judged on.
    public static func open(_ device: MTLDevice, _ d: Declaration, files: [SafeTensors], budget: Int, share: Share,
                            pending: Int = 0, measured: ThisMac = .current) async throws -> Block {
        let began = DispatchTime.now().uptimeNanoseconds
        let o = try opening(d, files: files, budget: budget, share: share, measured: measured)
        return try await open(device, Admitted(files: files, share: share, opening: o),
                              pending: pending, measured: measured, began: began)
    }

    /// **The block `admit` judged, opened**: its opening as `admit` built it — its functions built and named once —, its
    /// plan judged again on the floor now, `pending` on it. The trace's plan from this judgment on, as a stage of bands'
    /// (`BandStage.open`).
    public static func open(_ device: MTLDevice, _ admitted: Admitted, pending: Int = 0, measured: ThisMac = .current) async throws -> Block {
        try await open(device, admitted, pending: pending, measured: measured, began: DispatchTime.now().uptimeNanoseconds)
    }

    private static func open(_ device: MTLDevice, _ a: Admitted, pending: Int, measured: ThisMac, began: UInt64) async throws -> Block {
        let (files, share, o) = (a.files, a.share, a.opening), d = o.declaration
        var p = try await Stage.planned(measured: measured) { floor in
            let j = try o.judged(on: floor + pending, measured: measured)
            return (j, j.plans[j.height])
        }
        // The trace's plan from the functions built and named on.
        p.opening.start = began
        let (heights, height) = (p.value.heights, p.value.height)
        let stage = try await Stage(device, plan: p.plan, files: files, measured: measured, opening: p.opening)
        let rejudge = o.inFlight && Block.rejudges(measured.curves[o.key]?.last, units: o.units, cut: heights[height].cut)
        let block = Block(d, stage: stage, heights: heights, height: height, unit: o.unit, total: o.total, units: o.units, share: share, rejudge: rejudge,
                          key: o.key, arithmetic: o.arithmetic, alone: Block.alone(own: measured.alones[o.key], arithmetic: measured.capacities[o.arithmetic]?.alone),
                          shareable: d.shareable, copies: o.copies, signatures: o.signatures, forms: o.forms, fusions: o.fusions, groups: o.groups,
                          resolver: o.resolver)
        block.told()
        return block
    }

    /// **What `open` would specialize**, its assets written: the same unit and share, chosen by the same code from the
    /// files' headers, nothing allocated or read (`Stage.specializations`, the ANE's first). Every height planned, not the
    /// one taken alone: with nothing of its kin read `open` takes the soberest (`Stage.choose`) and a climb a taller one
    /// at its second turn (`climb`), once read the opening a taller one; and the block opens later on a floor higher than
    /// the preparation's, which may leave it a lower one — a height refused here is refused there (the M1 Pro:
    /// a block of 4096 rows, the ANE on, prepared at 2048 rows a call, climbed to a call a pass and compiled it, 1.06 s).
    /// In flight, at every height, the GPU's functions also at the shares a move takes first — the two beside the start
    /// and the share of none (`zero`). A share met later is specialized as it loads, as any function the cache does not
    /// hold. On the floor the process comes back to (`Stage.restingFloor`).
    public static func prepare(_ d: Declaration, files: [SafeTensors], budget: Int, share: Share,
                               measured: ThisMac = .current) throws -> [Preparation] {
        let o = try opening(d, files: files, budget: budget, share: share, measured: measured)
        let d = o.declaration, j = try o.judged(on: Stage.restingFloor(), measured: measured)
        var functions = j.plans.flatMap { Array($0.declaration.functions.values) }
        if o.inFlight && o.units > 0 {
            for cut in j.heights.map(\.cut) {
                for n in [0, o.units - 1, o.units + 1] where n == 0 || (n >= 1 && n < o.total) {
                    for (_, spec) in steps(d, d.used, fusions: o.fusions, neural: n * o.unit, unit: o.unit, cut: cut) {
                        nonisolated(unsafe) let m = try module(spec)
                        functions.append(Stage.Function(Functions.name(m, prefix: "block"), unit: .gpu) { m })
                    }
                }
            }
        }
        return try Stage.specializations(functions, budget: budget)
    }

    /// **Whether `open` would hold over `floor`**, nothing allocated nor any weight read — its functions' assets are written
    /// to disk where absent (`Functions.named`), as `open` would: a height whose plan holds under B, or the
    /// last refusal (`OverBudget`) — what a client judges before the computation whose result the block reads.
    /// `floor`: the footprint it will open over, where the process comes back to once the stages before it gave back
    /// what they took (`Stage.restingFloor`), as `BandStage.admit`'s. What it judged comes back (`Admitted`): what
    /// `open` opens without building its functions again.
    @discardableResult
    public static func admit(_ d: Declaration, files: [SafeTensors], budget: Int, share: Share, floor: Int = Stage.restingFloor(),
                             measured: ThisMac = .current) throws -> Admitted {
        let o = try opening(d, files: files, budget: budget, share: share, measured: measured)
        _ = try o.judged(on: floor, measured: measured)
        return Admitted(files: files, share: share, opening: o)
    }

    /// **A block judged, nothing allocated** (`admit`): its files, its share, and its opening — its declaration flowed,
    /// the unit, its functions built and named, every height's socle —, what `open` opens.
    public struct Admitted: @unchecked Sendable {
        let files: [SafeTensors]
        let share: Share
        let opening: Opening
    }

    /// **`open`'s choices, before anything is allocated**: the unit and the share, the functions built and named, every
    /// height's socle (the floor apart: `judged`); the edges' and the ANE's assets written.
    struct Opening: @unchecked Sendable {
        /// The declaration, its Flow forms' modules made (`flowing`).
        let declaration: Declaration
        let forms: [String: Form], groups: [String: Group]
        let key: String, arithmetic: String
        let unit: Int, units: Int, total: Int, inFlight: Bool
        /// Every height, the tallest first, and its socle — or why it has none (a tensor its files lack).
        let socles: [(height: Height, socle: Result<Stage.Plan, Error>)]
        let budget: Int
        let signatures: [String: Signature]
        let fusions: [String: Fusion]
        let copies: Set<String>
        let resolver: Resolver

        /// **The heights that hold on `floor`, their plans and the one taken** (`Stage.choose`): the first whose estimate
        /// — its reading, or a bound from its kin's at another height or size (`Stage.estimates`) — holds under B, the
        /// soberest where nothing of its kin was read on this Mac. None holds: the last refusal.
        func judged(on floor: Int, measured: ThisMac) throws -> (heights: [Height], plans: [Stage.Plan], height: Int) {
            var heights: [Height] = [], plans: [Stage.Plan] = [], refusal: Error? = nil
            for (height, socle) in socles {
                do {
                    plans.append(try socle.get().on(floor: floor))
                    heights.append(height)
                } catch {
                    refusal = error
                }
            }
            guard !plans.isEmpty else { throw refusal! }
            let estimates = Stage.estimates(extents: heights.map { ($0.key, $0.extent) }, measured: measured, budget: budget)
            return (heights, plans, try Stage.choose(plans, estimates))
        }
    }

    /// The opening of `declared`, the last ones kept (`Kept`) for as long as this Mac says the same unit and units of it:
    /// a share moved in flight builds it again. Judged on each floor (`judged`), never kept judged.
    private static func opening(_ declared: Declaration, files: [SafeTensors], budget: Int, share: Share, measured: ThisMac) throws -> Opening {
        try openings.value(declared.identity.map { $0 + files.flatMap(\.identity) + ["\(budget)", "\(share)"] }, holds: { o in
            try Self.share(o.declaration, share, key: o.key, measured: measured) == (o.unit, o.units)
        }) { try built(declared, files: files, budget: budget, share: share, measured: measured) }
    }
    private static let openings = Kept<Opening>(most: 2)

    private static func built(_ declared: Declaration, files: [SafeTensors], budget: Int, share: Share, measured: ThisMac) throws -> Opening {
        let d = try flowing(declared, files: files)
        let forms = Dictionary(uniqueKeysWithValues: d.forms.map { ($0.name, $0) })
        let used = d.used, shareable = d.shareable
        let surfaces = used.contains(where: \.shared)

        // The unit and the share.
        let key = shareable > 0 ? try Self.key(d.neuralForms, shareable: shareable) : ""
        let arithmetic = Self.arithmetic(d)
        let inFlight = share == .inFlight && shareable > 0 && !d.tapped
        let (unit, units) = try Self.share(d, share, key: key, measured: measured)
        let total = shareable / unit

        let made = try Self.made(d, files: files, unit: unit, units: units)
        var modules = made.modules
        var assets: [String: String] = [:]
        for (name, m) in modules { assets[name] = try Functions.named(m.module, prefix: "block") }
        let groups = Dictionary(uniqueKeysWithValues: d.groups.map { ($0.name, $0) })
        let (layouts, resolver, fusions, dropped) = (made.layouts, made.resolver, made.fusions, made.dropped)
        var signatures = modules.mapValues { Signature($0.module) }
        let tensors = places(d, forms: forms, signatures: signatures, resolver: resolver, unit: units > 0 ? unit : nil, dropped: dropped)
        let copies = Set(tensors.compactMap { $0.name.hasPrefix(copy("")) ? String($0.name.dropFirst(copy("").count)) : nil })

        // Every height, the tallest first, its functions built and named (not written: the stage writes what it loads),
        // its socle, what its functions hold beside (`extent`); judged on a floor by `judged`.
        var socles: [(height: Height, socle: Result<Stage.Plan, Error>)] = []
        for cut in heights(d) {
            let now = steps(d, used, fusions: fusions, neural: units * unit, unit: unit, cut: cut)
            for (name, spec) in now where assets[name] == nil {
                let m = try module(spec)
                (modules[name], assets[name]) = ((m, .gpu), Functions.name(m, prefix: "block"))
            }
            var s = Stage.Declaration("\(d.name), \(cut.map { "calls of \($0) rows at most" } ?? "a call a pass")\(units > 0 ? ", the ANE by \(unit)" : "")")
            s.tensors = tensors
            s.residents = d.residents + d.groups.flatMap { g in g.held.map { e in held(e, of: g.name) } }
            for g in d.groups { s.groups[g.name] = g.weights }
            s.slot = d.slot ?? slot(layouts, order: d.cycle + d.once)
            (s.once, s.cycle, s.surfaces, s.keepsReadings) = (d.once, d.cycle, surfaces, d.keepsReadings)
            for (name, m) in modules where name.hasPrefix("edge-") || name.hasPrefix("ane-") || now[name] != nil {
                nonisolated(unsafe) let module = m.module
                s.functions[name] = Stage.Function(assets[name]!, unit: m.unit) { module }
            }
            s.extent = try extent(s.functions, inFlight: s.inFlight)
            let socle = Result { try Stage.socle(s, files: files, budget: budget) }
            socles.append((Height(cut: cut, key: Stage.key(s), extent: s.extent!), socle))
        }
        signatures = modules.mapValues { Signature($0.module) }
        return Opening(declaration: d, forms: forms, groups: groups, key: key, arithmetic: arithmetic, unit: unit, units: units, total: total,
                       inFlight: inFlight, socles: socles, budget: budget, signatures: signatures, fusions: fusions,
                       copies: copies, resolver: resolver)
    }

    /// **The ANE's unit and its units at `share`** (`opening`): a control's rows in whole units (the unit halved down to
    /// 64 until they are); in flight, the fastest on the curves this Mac kept, none among them (`openingUnits`), else where its
    /// ANE and GPU would finish together (`startRows`); the GPU alone, none.
    static func share(_ d: Declaration, _ share: Share, key: String, measured: ThisMac) throws -> (unit: Int, units: Int) {
        let shareable = d.shareable, arithmetic = Self.arithmetic(d)
        var unit = Self.neuralUnit(arithmetic, shareable: shareable), units = 0
        switch share {
        case .gpu: break
        case .told(let rows):
            guard rows == 0 || rows < shareable else { throw Failure("\(d.name): the ANE's \(rows) rows leave the GPU none of the shareable \(shareable)") }
            if rows > 0 {
                while rows % unit != 0 && unit > 64 { unit /= 2 }
                guard rows % unit == 0 else { throw Failure("\(d.name): the ANE's \(rows) rows are not whole units of 64") }
                units = rows / unit
            }
        case .inFlight:
            let total = shareable / unit
            // At none the block runs on the GPU alone, its ANE neither built nor placed.
            if total > 1 {
                units = openingUnits(key: key, arithmetic: arithmetic, shareable: shareable, measured: measured)
                    ?? Self.count(rows: startRows(ratio: measured.capacities[arithmetic]?.ratio, shareable: shareable), of: unit, shareable: shareable)
            }
        }
        return (unit, units)
    }

    /// **What every height of a block builds on** (`made`): the ANE's functions at its unit, the edges', the streams'
    /// conversions; each group's weights as the functions read them — their layout's slots (a product's codes and its
    /// scales), the residents' under "" — and that layout as the ring's slots compare it; the names bound (`Resolver`);
    /// the steps grouped into the GPU's functions, and the per-row tensors no function binds (`fusing`).
    struct Made {
        let modules: [String: (module: Aicode.Module, unit: ComputeUnitKind)]
        let slots: [String: [Weights.Slot]], held: [String: [Weights.Slot]]
        let layouts: [String: [String]]
        let resolver: Resolver
        let fusions: [String: Fusion]
        let dropped: Set<String>
    }

    /// **`Made` of `d`, its Flow forms' modules made** (`flowing`), the ANE on `units` units of `unit` rows.
    static func made(_ d: Declaration, files: [SafeTensors], unit: Int, units: Int) throws -> Made {
        let used = d.used
        var modules: [String: (module: Aicode.Module, unit: ComputeUnitKind)] = [:]
        for f in d.neuralForms where units > 0 {
            for s in f.steps where s.unit == .either { modules[neural(f.name, s.name, unit)] = (try f.module(s.name, Build(rows: unit, neural: true)), .neuralEngine) }
        }
        modules.merge(try edges(d)) { $1 }
        if units > 0 { modules.merge(conversions(d, unit: unit)) { $1 } }
        func layout(_ entries: [Weights.Entry]) throws -> [Weights.Slot] {
            try Stage.byFile(entries, files).flatMap { f, e in try Weights.layout(e, in: f) }
        }
        var slots = ["": try layout(d.residents)], held: [String: [Weights.Slot]] = [:], layouts: [String: [String]] = [:]
        for g in d.groups {
            let l = try layout(g.weights)
            (slots[g.name], layouts[g.name]) = (l, l.map { "\($0.name) \($0.shape) \($0.type)" }.sorted())
            if !g.held.isEmpty { held[g.name] = try layout(g.held) }
        }
        let resolver = Resolver(d, forms: Dictionary(uniqueKeysWithValues: d.forms.map { ($0.name, $0) }),
                                weights: slots.mapValues { Set($0.map(\.name)) }, held: held.mapValues { Set($0.map(\.name)) })
        let edges = modules.filter { $0.key.hasPrefix("edge-") }.map { Signature($0.value.module) }
        let (fusions, dropped) = try fusing(d, used, resolver: resolver, edges: edges, ane: units > 0)
        return Made(modules: modules, slots: slots, held: held, layouts: layouts, resolver: resolver, fusions: fusions, dropped: dropped)
    }

    /// **A height of the calls**: the tallest a call may be (nil, a call a pass), the key of its functions on this Mac
    /// (`Stage.key`) and what they hold (`extent`).
    struct Height: Sendable { let cut: Int?, key: String, extent: Stage.Extent }

    /// **The calls' heights `d` plans at, the tallest first** (each the tallest a call may be, nil a call a pass): under
    /// `Declaration.calls` chosen, a call a pass and each cut below its longest pass where it may be cut; fixed, that one.
    public static func heights(_ d: Declaration) -> [Int?] {
        if case .fixed(let cut) = d.calls {
            precondition(cut == nil || d.cuts, "\(d.name): calls of \(cut!) rows fixed, in a block whose passes are not cut")
            return [cut]
        }
        let longest = d.passes.map { ($0.rows.count + 63) / 64 * 64 }.max() ?? 0
        return [nil] + [4096, 2048, 1024].filter { d.cuts && $0 < longest }
    }

    /// **A weight group `group` holds, among the stage's residents** (`Group.held`): under the group's name, a target
    /// naming its products so.
    static func held(_ e: Weights.Entry, of group: String) -> Weights.Entry {
        guard case .target(let products) = e.recipe else { return ("\(group).\(e.name)", e.key, e.recipe) }
        return ("\(group).\(e.name)", e.key, .target(products.map { "\(group).\($0)" }))
    }

    /// **The ring's slots' group**: the first in `order` of the layout most groups share — a group laid out otherwise is
    /// kept (`Stage`), so that a few groups of their own layout (float weights beside codes) never take the slots'.
    static func slot(_ layouts: [String: [String]], order: [String]) -> String? {
        let counts = Dictionary(grouping: layouts.values, by: { $0 }).mapValues(\.count)
        return order.filter { layouts[$0] != nil }.max { counts[layouts[$0]!]! < counts[layouts[$1]!]! }
    }

    /// **A block's arithmetic** (`ThisMac.capacities`): what the ANE reads — int8 codes, or f16 weights. One
    /// Mac's capacities hold for every block of one arithmetic, whatever its model or size.
    static func arithmetic(_ d: Declaration) -> String {
        let ane = d.groups.contains { $0.weights.contains { $0.recipe == .codes } } ? "codes" : "f16"
        // Beside a GPU in another format, its rate against that GPU's.
        guard d.beside, case .plain(let e)? = d.emission else { return ane }
        return ane + "/" + (e == .bf16 ? "bf16" : "\(e)")
    }

    /// **The ANE's unit, by arithmetic**: the rows of one call of an ANE function, the share counted in them — 512 on
    /// the codes, 1024 on f16, and 512 for both where the shareable rows hold fewer than two units of 1024 (a unit the
    /// share cannot split in two leaves the ANE none or all). A finer unit lets the share sit closer to where the two
    /// units finish together, for a call more a step, each call reading its weights again: on the codes the grid weighs,
    /// on f16 weights, twice their bytes, the call. Measured on the M1 Pro, 4096 shareable rows: the codes,
    /// shares told, one transformer 8.55 s a cycle at 2560 rows by 512, 9.15 at the best of 1024's grid (3072), another
    /// 4.054 at 2048 rows by 512 against 4.035 by 1024; f16, the share in flight, the latter 3.72 s by 512 against 3.55
    /// by 1024, both at 2048 rows. The M5 Pro's shares kept lay on 1024's grid (1024 rows). Fixed, not tried:
    /// one measured cycle a unit, in a block's first run on a Mac, would decide the unit of every block of its arithmetic
    /// after — tried so, the first to run left it at 1024, the other at 9.57 s.
    static func neuralUnit(_ arithmetic: String, shareable: Int) -> Int {
        arithmetic.hasPrefix("codes") || shareable < 2 * 1024 ? 512 : 1024
    }

    /// **The ANE's rows `rows`, counted in units of `unit`**: the nearest whole count, the ANE and the GPU each at least
    /// one unit of `shareable` rows.
    static func count(rows: Int, of unit: Int, shareable: Int) -> Int {
        min(max((rows + unit / 2) / unit, 1), max(shareable / unit - 1, 1))
    }

    /// **The ANE's rows a block never run on this Mac starts at**: where this Mac's ANE and GPU, beside it, finish
    /// together — S · ρ / (1 + ρ), ρ the ANE's rate against the GPU's for the block's arithmetic (`ThisMac.Capacity`) —;
    /// none measured yet, half. (Half cost a block's first two cycles on the M5 Pro its ANE at 6.5 s beside a GPU done in
    /// 2.8, 7.9 s a cycle against 4.8 at a quarter: a transformer of 13 billion weights at 4096 rows.)
    static func startRows(ratio: Double?, shareable: Int) -> Int {
        guard let r = ratio, r > 0 else { return shareable / 2 }
        return Int((Double(shareable) * r / (1 + r)).rounded())
    }

    /// **The block's key**: the hash of its ANE's steps at 64 rows — what they compute, not their unit — and the rows
    /// they share.
    static func key(_ used: [Form], shareable: Int) throws -> String {
        var bytes = Data()
        for f in used { for s in f.steps where s.unit == .either { bytes += try f.module(s.name, Build(rows: 64, neural: true)).trimmed().bytecode() } }
        return "block " + digest(bytes) + " of \(shareable) rows"
    }

    /// **The stage's tensors**: each per-row tensor (a stream's two buffers) on the heap, or — where an ANE's step reads
    /// or writes it, beside a `unit` — a surface the ANE takes a unit at a time, but those no function binds (`dropped`:
    /// passed within the GPU's functions, `fusing`); each tensor as declared, or a surface whole at the signature's shape
    /// where an ANE's step binds it.
    static func places(_ d: Declaration, forms: [String: Form], signatures: [String: Signature], resolver: Resolver, unit: Int?,
                       dropped: Set<String> = []) -> [Stage.Tensor] {
        var neuralRows = Set<String>(), neuralTensors: [String: ([Int], NDArray.ScalarType)] = [:], neuralCodes: [String: ([Int], Int)] = [:]
        if unit != nil {
            for g in d.groups.flatMap({ g in g.forms.map(g.narrowed) }) where forms[g.form]!.shared {
                for p in d.passes where p.shareable != nil && p.serves(forms[g.form]!) {
                    for s in forms[g.form]!.steps where s.unit == .either {
                        let sig = signatures[neural(g.form, s.name, unit!)]!, outputs = Set(sig.outputs.map(\.0))
                        for (input, (arg, shape, type)) in sig.inputs.map({ (true, $0) }) + sig.outputs.map({ (false, $0) }) {
                            switch resolver.resolve(arg, input: input, shadowed: input && outputs.contains(arg), group: g, pass: p, step: s, call: [:]) {
                            case .rows(let t, _, _): neuralRows.insert(t)
                            case .tensor(let t, let row):
                                precondition(row == nil, "\(s.name).\(arg): a row of \(t), which the ANE reads whole")
                                if d.neuralFactors.contains(t) { neuralCodes[factorCopied(t, group: g.name)] = (shape, Layout.element(type)) }
                                else { neuralTensors[t] = (shape, type) }
                            case .weight(let w):
                                if type == .int8 || d.copied(g.form, w) { neuralCodes[copied(w, half: type != .int8)] = (shape, Layout.element(type)) }
                            }
                        }
                    }
                }
            }
        }
        var tensors: [Stage.Tensor] = []
        for r in d.perRow where !dropped.contains(r.name) {
            let bytes = (r.rows ?? d.rows) * r.rowBytes
            func place(_ unit: Int?) -> Stage.Place {
                if let unit, neuralRows.contains(r.name) {
                    r.width == 1 ? .units(width: unit, height: 1, element: Layout.element(r.type)) : .units(width: r.width, height: unit, element: Layout.element(r.type))
                } else { r.apart ? .apart : .heap }
            }
            for name in Self.buffers(r) { tensors.append(Stage.Tensor(name, bytes: bytes, place(unit))) }
        }
        for t in d.tensors {
            guard let (shape, type) = neuralTensors[t.name] else { tensors.append(t); continue }
            tensors.append(Stage.Tensor(t.name, surface: shape, element: Layout.element(type)))
        }
        // The ANE's copy of the codes its functions read, `[1, in, out]`, and of the float products and low-rank factors
        // beside a GPU in another format, f16: one each, rewritten while the ANE is idle (`copy`).
        for (w, (shape, element)) in neuralCodes.sorted(by: { $0.key < $1.key }) {
            tensors.append(Stage.Tensor(copy(w), surface: shape, element: element))
        }
        return tensors
    }

    /// The ANE's share said, as the fraction of the shareable rows it computes.
    func told() {
        if total > 0 && (units > 0 || share == .inFlight) {
            Stages.computed(stage: stage.plan.declaration.name, neuralEngine: Double(units) / Double(total))
        }
    }
}
