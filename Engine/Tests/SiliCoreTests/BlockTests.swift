import Foundation
@testable import SiliCore
import Testing

/// **A block's binding and its tensors' places**, on a declaration written by hand: a stream `x` (its factors beside),
/// a per-row `q`, a tensor `g` and a mask, a group `L` of two weights (`w`, `qkv`) and its own factor `L.w_down`; a form
/// of three steps (`pre` either unit's, `heads` the GPU's, an attention across rows), a pass the ANE may share.
@Suite struct Blocks {
    static var declaration: Block.Declaration {
        var d = Block.Declaration("a block", rows: 16)
        d.perRow = [.init("x", width: 4, .float16, next: "y", factor: "x_factor"), .init("x_factor", width: 32, .float16, next: "y_factor"),
                    .init("q", width: 4, .float16), .init("t", width: 4, .float16, rows: 8)]
        d.tensors = [Stage.Tensor("g", bytes: 8), Stage.Tensor("mask-a", bytes: 32), Stage.Tensor("mask-b", bytes: 32), Stage.Tensor("L.w_down", bytes: 32)]
        d.groups = [Block.Group("L", form: "s", weights: [])]
        d.cycle = ["L"]
        d.forms = [Block.Form("s", steps: [.init("pre", body), .init("heads", on: .gpu, bind: ["qkv": .rows("q")], body), .init("attention", on: .gpu, whole: ["q"], body)],
                              bind: ["mask": .tensor("mask-a")])]
        d.passes = [Block.Pass("p", rows: 0..<16, shareable: 0..<16), Block.Pass("other", rows: 0..<16, bind: ["mask": .tensor("mask-b")])]
        return d
    }
    static var resolver: Block.Resolver {
        let d = declaration
        return Block.Resolver(d, forms: ["s": d.forms[0]], weights: ["L": ["w", "qkv"], "": ["emb"]])
    }

    /// The steps' body, never emitted: what these tests read is where a step's names lie, not what it computes.
    static let body: @Sendable (Aicode.Flow) throws -> Void = { $0.write("y", $0.rows("x")) }

    /// Each form cut at every step, none fused with the next.
    static func apart(_ forms: [Block.Form]) -> [String: Block.Fusion] {
        Dictionary(uniqueKeysWithValues: forms.map { f in
            let one = f.steps.indices.map { $0..<$0 + 1 }
            return (f.name, Block.Fusion(alone: one, beside: one, fused: [:], emission: nil))
        })
    }

    /// The ANE's step: the stream and its factors in, the next out; `g` and the weight `w` read.
    static func module(rows: Int) -> Aicode.Module {
        var m = Aicode.Module(arguments: [("x", Aicode.tensor([1, rows, 4], .f16)), ("x_factor", Aicode.tensor([1, rows, 1], .f16)),
                                          ("g", Aicode.tensor([1, 1, 4], .f16)), ("w", Aicode.tensor([4, 4], .si8)), ("w_down", Aicode.tensor([4, 2], .f16))])
        let b = m.body
        m.outputs = [("y", b.binary(.mul, m.argument("x"), b.scalar(2, .f16))), ("y_factor", b.binary(.mul, m.argument("x_factor"), b.scalar(1, .f16)))]
        return m
    }

    /// **The GPU's format for a render** (`Block.Format`): f16 under the guard where this Mac's GPU runs it faster than the
    /// file's format, the file's elsewhere and where nothing was measured; a ratio by the file's format. In the file's
    /// format the ANE shares no row, whatever the switch; in f16, the pass's.
    @Test func aFormatIsTheFasterOnThisMac() {
        #expect(Block.Format.chosen(ratio: nil) == .file)
        #expect(Block.Format.chosen(ratio: 0.95) == .file && Block.Format.chosen(ratio: 1) == .file)
        #expect(Block.Format.chosen(ratio: 1.8) == .f16)
        // A transformer of 13 billion weights in floats on the M5 Pro, the ANE beside: one form's two readings, one format. Nothing measured, or f16 slower: the file's.
        for ratio in [0.997, 1.063] { #expect(Block.Format.chosen(ratio: ratio, neural: true) == .f16) }
        #expect(Block.Format.chosen(ratio: 0.95, neural: true) == .file && Block.Format.chosen(ratio: nil, neural: true) == .file)
        var d = Self.declaration
        d.emission = Block.Format.file.emission
        #expect(d.shareable == 0)
        d.emission = Block.Format.f16.emission
        #expect(d.shareable == 16)
    }

    /// **A block's arithmetic** (`ThisMac.capacities`): the codes where a group reads them, f16 otherwise.
    @Test func anArithmeticIsWhatTheANEReads() {
        var d = Self.declaration
        #expect(Block.arithmetic(d) == "f16")
        d.groups[0].weights = [("w", "w.weight", .halfTransposed)]
        #expect(Block.arithmetic(d) == "f16")
        d.groups[0].weights = [("w", "w", .codes)]
        #expect(Block.arithmetic(d) == "codes")
    }

    /// **A function's FLOP, counted by hand** (`Aicode.Module.flops`): `linear` x [1, 64, 128] · wᵀ, w [256, 128] —
    /// 2·64·256·128; a batched product [2, 64, 32] · [2, 32, 48] — 2·2·64·48·32; a convolution x [1, 8, 16, 16] by a kernel
    /// [4, 2, 3, 3] in 4 groups, padded to the same size — 2·(4·16·16)·(2·3·3); the elementwise op between them, none.
    @Test func aFunctionCountsItsProductsFLOP() {
        var m = Aicode.Module(arguments: [("x", Aicode.tensor([1, 64, 128], .f16)), ("w", Aicode.tensor([256, 128], .f16)),
                                          ("a", Aicode.tensor([2, 64, 32], .f16)), ("b", Aicode.tensor([2, 32, 48], .f16)),
                                          ("i", Aicode.tensor([1, 8, 16, 16], .f16)), ("k", Aicode.tensor([4, 2, 3, 3], .f16))])
        let body = m.body
        let y = body.linear(m.argument("x"), m.argument("w"))
        let z = body.matmul(m.argument("a"), m.argument("b"), result: Aicode.tensor([2, 64, 48], .f16))
        let c = body.convolution(m.argument("i"), m.argument("k"), stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 4,
                                 result: Aicode.tensor([1, 4, 16, 16], .f16))
        m.outputs = [("y", body.binary(.mul, y, y)), ("z", z), ("c", c)]
        #expect(m.flops == 2 * 64 * 256 * 128 + 2 * 2 * 64 * 48 * 32 + 2 * (4 * 16 * 16) * (2 * 3 * 3))
        #expect(m.trimmed().flops == m.flops)
    }

    /// **What a function computes, op by op** (`Aicode.Module.work`): a product on codes, its rotation, its low-rank path,
    /// an attention under a mask — each its elements, its shape, what the arithmetic added —, their FLOP the function's.
    @Test func aFunctionTellsItsWork() {
        var m = Aicode.Module(arguments: [("x", Aicode.tensor([1, 64, 512], .bf16)), ("w", Aicode.tensor([1, 128, 512], .si8)), ("s", Aicode.tensor([128], .f16)),
                                          ("f", Aicode.tensor([64, 512], .bf16)), ("down", Aicode.tensor([512, 32], .bf16)), ("up", Aicode.tensor([32, 128], .bf16)),
                                          ("q", Aicode.tensor([1, 4, 64, 32], .bf16)), ("k", Aicode.tensor([1, 4, 80, 32], .bf16)),
                                          ("v", Aicode.tensor([1, 4, 80, 32], .bf16)), ("m", Aicode.tensor([64, 80], .bf16))])
        let b = m.body
        var constants = Aicode.ScalingConstants()
        let y = b.w8a8(b.rotation(m.argument("x")), codes: m.argument("w"), scale: m.argument("s"), constants: &constants)
        let l = b.lowRankChange(m.argument("f"), down: m.argument("down"), up: m.argument("up"))
        let a = b.attention(["q", "k", "v", "m"].map(m.argument), scale: 0.5, symbol: "attention")
        m.outputs = [("y", y), ("l", l), ("a", a)]
        let work = m.work
        #expect(work.map(\.kind) == [.product, .product, .product, .product, .attention])
        #expect(work.map(\.added) == [.rotation, nil, .lowRank, .lowRank, nil])
        #expect(work.map(\.elements) == [[.bf16, .bf16], [.si8, .si8], [.bf16, .bf16], [.bf16, .bf16], [.bf16, .bf16, .bf16]])
        #expect(work.map(\.shape) == [[64, 2, 256, 256], [1, 64, 512, 128], [1, 64, 512, 32], [1, 64, 32, 128], [1, 4, 64, 32, 1, 4, 80, 32, 32]])
        #expect(work.map(\.masked) == [false, false, false, false, true])
        #expect(work.map(\.flops) == [2 * 64 * 512 * 256, 2 * 64 * 512 * 128, 2 * 64 * 512 * 32, 2 * 64 * 32 * 128, 2 * 2 * 4 * 64 * 80 * 32])
        #expect(m.trimmed().work == work && m.flops == work.reduce(0) { $0 + $1.flops })
    }

    /// **The ANE's unit, by arithmetic**: 512 on the codes, 1024 on f16, 512 for both under two units of 1024.
    @Test func theUnitIsTheArithmetics() {
        #expect(Block.neuralUnit("codes", shareable: 4096) == 512 && Block.neuralUnit("f16", shareable: 4096) == 1024)
        #expect(Block.neuralUnit("f16", shareable: 2048) == 1024 && Block.neuralUnit("f16", shareable: 2047) == 512)
        #expect(Block.neuralUnit("codes", shareable: 1024) == 512)
    }

    @Test func anArgumentIsBoundByItsNameFirstMatch() {
        let r = Self.resolver, d = Self.declaration
        let (g, p, other) = (d.groups[0], d.passes[0], d.passes[1])
        let (pre, heads, attention) = (d.forms[0].steps[0], d.forms[0].steps[1], d.forms[0].steps[2])
        func at(_ a: String, input: Bool = true, pass: Block.Pass? = p, step: Block.Step? = pre, call: [String: Block.Bind] = [:]) -> Block.Target {
            r.resolve(a, input: input, group: g, pass: pass, step: step, call: call)
        }
        #expect(at("x") == .rows("x", next: false, whole: false))
        #expect(at("y", input: false) == .rows("x", next: true, whole: false))
        #expect(at("y_factor", input: false) == .rows("x_factor", next: true, whole: false))
        // A weight's name for an input; the step's binding before it.
        #expect(at("qkv") == .weight("qkv"))
        #expect(at("qkv", step: heads) == .rows("q", next: false, whole: false))
        #expect(at("emb") == .weight("emb"))
        #expect(at("q", step: attention) == .rows("q", next: false, whole: true))
        // The group's own tensor before a tensor of the same name.
        #expect(at("w_down") == .tensor("L.w_down", row: nil))
        // The call's binding, then the step's, the pass's, the form's.
        #expect(at("mask") == .tensor("mask-a", row: nil))
        #expect(at("mask", pass: other) == .tensor("mask-b", row: nil))
        #expect(at("mask", pass: other, call: ["mask": .row("g", 2)]) == .tensor("g", row: 2))
    }

    /// A group's held weights bound by their own names, under the group's prefix, after its other weights: in a run's
    /// calls and in an edge's outside one (`call(_:group:)`); another group's never.
    @Test func aGroupsHeldWeightIsBoundUnderItsName() {
        let d = Self.declaration, r = Block.Resolver(d, forms: ["s": d.forms[0]], weights: ["L": ["w", "qkv"], "": ["emb"]], held: ["L": ["ck", "w"]])
        let other = Block.Group("M", form: "s", weights: [])
        #expect(r.resolve("ck", input: true, group: d.groups[0], pass: nil, step: nil, call: [:]) == .weight("L.ck"))
        #expect(r.resolve("w", input: true, group: d.groups[0], pass: nil, step: nil, call: [:]) == .weight("w"))
        #expect(r.resolve("emb", input: true, group: d.groups[0], pass: nil, step: nil, call: [:]) == .weight("emb"))
        #expect(r.resolve("emb", input: true, group: other, pass: nil, step: nil, call: [:]) == .weight("emb"))
    }

    /// **A factor follows its rows** where a pass binds them elsewhere: a form's functions, made on the first pass, read
    /// `m` and its factor `m_factor`; the other pass binds `m` to `m2`, and with it `m2_factor`. Where nothing moves the
    /// rows, the factor is its own; one bound by its own name stays so bound.
    @Test func aFactorFollowsItsRowsWhereAPassBindsThem() {
        var d = Self.declaration
        d.perRow += [.init("m", width: 4, .float16, factor: "m_factor"), .init("m_factor", width: 32, .float16),
                     .init("m2", width: 4, .float16, factor: "m2_factor"), .init("m2_factor", width: 32, .float16)]
        d.passes[1].bind["m"] = .rows("m2")
        let r = Block.Resolver(d, forms: ["s": d.forms[0]], weights: ["L": ["w", "qkv"], "": ["emb"]])
        func factor(_ pass: Block.Pass, call: [String: Block.Bind] = [:]) -> Block.Target {
            r.resolve("m_factor", input: true, group: d.groups[0], pass: pass, step: d.forms[0].steps[2], call: call)
        }
        #expect(factor(d.passes[0]) == .rows("m_factor", next: false, whole: false))
        #expect(factor(d.passes[1]) == .rows("m2_factor", next: false, whole: false))
        #expect(factor(d.passes[1], call: ["m_factor": .rows("m_factor")]) == .rows("m_factor", next: false, whole: false))
        #expect(r.resolve("x_factor", input: true, group: d.groups[0], pass: d.passes[1], step: nil, call: [:]) == .rows("x_factor", next: false, whole: false))
    }

    /// The ring's slots lay out as most groups do, the first such in the loop's order: two groups of float weights
    /// before twenty of codes keep the slots the codes'.
    @Test func theSlotsAreTheCommonestLayout() {
        let floats = ["w [4, 4] float16"], codes = ["w [4, 4] int8", "w_scale [4] float16"]
        var layouts = ["b0": floats, "b1": floats]
        for i in 2..<22 { layouts["b\(i)"] = codes }
        let order = (0..<22).map { "b\($0)" }
        #expect(Block.slot(layouts, order: order) == "b2")
        #expect(Block.slot(layouts.mapValues { _ in floats }, order: order) == "b0")
        #expect(Block.slot([:], order: []) == nil)
    }

    @Test func whatTheANEReadsIsASurface() {
        let d = Self.declaration, forms = ["s": d.forms[0]]
        let signatures = [Block.neural("s", "pre", 8): Block.Signature(Self.module(rows: 8))]
        let beside = Dictionary(uniqueKeysWithValues: Block.places(d, forms: forms, signatures: signatures, resolver: Self.resolver, unit: 8).map { ($0.name, $0) })
        #expect(beside["x#0"]?.place == .units(width: 4, height: 8, element: 2) && beside["x#1"]?.place == .units(width: 4, height: 8, element: 2))
        #expect(beside["x_factor#1"]?.place == .units(width: 32, height: 8, element: 2))
        #expect(beside["x#0"]?.bytes == 16 * 4 * 2)
        #expect(beside["x_factor#0"]?.bytes == 16 * 32 * 2)
        #expect(beside["q"]?.place == .heap && beside["mask-a"]?.place == .heap)
        #expect(beside["t"]?.bytes == 8 * 4 * 2)
        #expect(beside["g"]?.place == .surface(shape: [1, 1, 4], element: 2))
        #expect(beside["L.w_down"]?.place == .surface(shape: [4, 2], element: 2))
        let alone = Block.places(d, forms: forms, signatures: signatures, resolver: Self.resolver, unit: nil)
        #expect(alone.allSatisfy { $0.place == .heap })
        #expect(Set(alone.map(\.name)) == ["x#0", "x#1", "x_factor#0", "x_factor#1", "q", "t", "g", "mask-a", "mask-b", "L.w_down"])
    }

    /// Every unit the ANE takes begins a page of every factor: no call beside it, nor one of the GPU's over the rows it
    /// leaves, reads a factor from inside a page.
    @Test func aUnitOfAFactorIsWholePages() {
        for unit in [256, 512, 1024] {
            #expect(unit * Aicode.Flow.factorColumns * 2 % Arena.page == 0, "\(unit) rows")
        }
    }

    /// A copy reads and writes rows of one width and type, within each tensor's rows (a short one's, the block's).
    @Test func aCopyIsRowsOfOneWidthWithinBoth() {
        let d = Self.declaration
        let (x, q, t) = (d.perRow[0], d.perRow[2], d.perRow[3])
        let a = Block.copied(t, rows: 0..<6, to: q, at: 10, block: d.rows)
        #expect(a.from == 0..<48 && a.into == 80..<128)
        let b = Block.copied(x, rows: 14..<16, to: t, at: 6, block: d.rows)
        #expect(b.from == 112..<128 && b.into == 48..<64)
    }

    /// A call's height: its rows rounded up to 64, never past the per-row tensors' rows; under a cut, equal calls.
    @Test func aCallIsItsRowsRoundedTo64() {
        typealias T = Block.Tile
        #expect(Block.calls(0..<4144, cut: nil, limit: 4608) == [T(start: 0, rows: 4160)])
        #expect(Block.calls(2048..<4144, cut: nil, limit: 4608) == [T(start: 2048, rows: 2112)])
        #expect(Block.calls(4096..<4144, cut: nil, limit: 4608) == [T(start: 4096, rows: 64)])
        #expect(Block.calls(0..<4096, cut: 4096, limit: 4608) == [T(start: 0, rows: 4096)])
        #expect(Block.calls(0..<4144, cut: 2048, limit: 4608) == [T(start: 0, rows: 1408), T(start: 1408, rows: 1408), T(start: 2816, rows: 1408)])
        #expect(Block.calls(0..<1056, cut: nil, limit: 1056) == [T(start: 0, rows: 1056)])
        #expect(Block.calls(0..<1100, cut: 1024, limit: 1120) == [T(start: 0, rows: 576), T(start: 576, rows: 544)])
        #expect(Block.calls(64..<64, cut: nil, limit: 128).isEmpty)
    }

    /// The heights a block plans at: chosen, a call a pass and each cut below its longest pass (none where its passes are
    /// not cut); fixed, that one alone.
    @Test func aBlockPlansAtEveryHeightOrTheOneFixed() {
        var d = Block.Declaration("heights", rows: 4608)
        d.passes = [Block.Pass("short", rows: 0..<1000), Block.Pass("long", rows: 0..<4144)]
        #expect(Block.heights(d) == [nil, 4096, 2048, 1024])
        d.passes = [Block.Pass("short", rows: 0..<2048)]
        #expect(Block.heights(d) == [nil, 1024])
        d.calls = .fixed(1024)
        #expect(Block.heights(d) == [1024])
        d.calls = .fixed(nil)
        #expect(Block.heights(d) == [nil])
        d.calls = .chosen
        d.cuts = false
        #expect(Block.heights(d) == [nil])
    }

    /// A form is built at the calls of the passes that serve it alone.
    @Test func aFormIsBuiltForThePassesItRunsOver() {
        var d = Block.Declaration("two passes", rows: 256)
        d.forms = Self.declaration.forms
        d.passes = [Block.Pass("long", rows: 0..<256), Block.Pass("short", rows: 0..<64, forms: ["another"])]
        #expect(Set(Block.steps(d, d.forms, fusions: Self.apart(d.forms), neural: 0, unit: 64, cut: nil).keys) == Set(["pre", "heads", "attention"].map { Block.gpu("s", [$0], 256) }))
        d.passes[1].forms = nil
        #expect(Block.steps(d, d.forms, fusions: Self.apart(d.forms), neural: 0, unit: 64, cut: nil).count == 6)
    }

    /// **The best share is on its unit's grid**: the cycle ran at 3072 rows; 1024's grid has 3.0 s at best, 512's 2.5 s
    /// at 2560 rows — a share the taller unit cannot take (measured on the M1 Pro: 8.55 s a step at 2560
    /// against 9.15 at 3072).
    @Test func theBestShareIsOnItsUnitsGrid() {
        typealias C = Block.Timed
        let cycle: [[C]] = [[C(kind: .neural, step: "pre", phase: 0, rows: 3072, seconds: 3.0), C(kind: .past, step: "pre", phase: 0, rows: 1024, seconds: 1.5)]]
        let tall = Block.bestShare(cycle, measured: 3072, unit: 1024, shareable: 4096)
        let fine = Block.bestShare(cycle, measured: 3072, unit: 512, shareable: 4096)
        #expect(abs(tall.seconds - 3.0) < 1e-9 && tall.rows % 1024 == 0)
        #expect(abs(fine.seconds - 2.5) < 1e-9 && fine.rows == 2560)
    }

    /// The share kept crosses into units in rows, rounded, the GPU keeping a unit.
    @Test func aShareIsCountedInUnits() {
        #expect(Block.count(rows: 2048, of: 512, shareable: 4096) == 4)
        #expect(Block.count(rows: 1536, of: 1024, shareable: 4096) == 2)
        #expect(Block.count(rows: 3584, of: 1024, shareable: 4096) == 3)
        #expect(Block.count(rows: 100, of: 1024, shareable: 4096) == 1)
        #expect(Block.count(rows: 4096, of: 512, shareable: 4096) == 7)
    }


    /// **A share kept at another height is judged again**, the share of none measured whatever predicted; a block
    /// opened at none is not (calls of another height cost the GPU alone more where they are shorter), nor a share kept at
    /// the height the block opens at, nor a block the ANE is not part of.
    @Test func aShareKeptAtAnotherHeightIsJudgedAgain() {
        #expect(Block.rejudges(curve(1024, cut: 1024), units: 1, cut: nil))
        #expect(Block.rejudges(curve(2048), units: 2, cut: 2048))
        #expect(!Block.rejudges(curve(1024), units: 1, cut: nil))
        #expect(!Block.rejudges(curve(1024, cut: 1024), units: 0, cut: nil))
        #expect(!Block.rejudges(nil, units: 2, cut: nil))
    }

    /// **A move pays** where its gain a cycle passes the noise, and over the cycles left its cost and the noise; never
    /// said, over one cycle.
    @Test func aMovePaysOverTheCyclesLeft() {
        func pays(_ gain: Double, left: Int?) -> Bool { Block.pays(gain, noise: 0.02, cost: 0.3, left: left) }
        #expect(!pays(0.01, left: 9))       // under the noise
        #expect(!pays(0.1, left: nil))      // one cycle: 0.1 < 0.32
        #expect(pays(0.4, left: nil))
        #expect(pays(0.1, left: 5))         // 0.5 > 0.32
        #expect(!pays(0.1, left: 0))        // the last: one cycle at most
    }

    /// **A cycle is weighed by its calls' span** (`Begun.seconds`): what its start did — the forms of every share built,
    /// the share judged — left out, whether or not it moved or climbed.
    @Test func aCycleIsWeighedByItsCalls() {
        // The M1 Pro's fourth cycle: 1.20 s of its start building forms, 4.11 of calls.
        let b = Block.Begun(at: 1_000_000_000, calls: 2_200_000_000, rows: 2048, unit: 512, trying: false, moved: nil, climbed: nil,
                            first: false, refused: false, compiled: false)
        #expect(abs(b.seconds(until: 6_310_000_000) - 4.11) < 1e-9)
        #expect(b.warm)
        let climbed = Block.Begun(at: 0, calls: 960_000_000, rows: 2048, unit: 512, trying: false, moved: nil, climbed: 0.4,
                                  first: false, refused: false, compiled: false)
        #expect(abs(climbed.seconds(until: 6_240_000_000) - 5.28) < 1e-9 && !climbed.warm)
    }

    /// **What a move costs, before one was measured**: a cold cycle less the warm one after it, the same functions —
    /// never the block's first against a cycle at another height —; a cold cycle whose loading compiled tells nothing.
    @Test func theColdCostIsReadAtTheSameFunctions() {
        func cost(_ cycles: [Block.Observed]) -> Double? {
            var o = Block.Observation()
            for c in cycles { o.observe(c) }
            return o.cost
        }
        typealias O = Block.Observed
        // The M1 Pro: a first cycle at the opening's height, the calls climbed at the second, the third warm.
        let climbed = cost([O(seconds: 24.16, warm: false, compiled: false), O(seconds: 22.47, warm: false, compiled: false),
                            O(seconds: 21.96, warm: true, compiled: false)])
        #expect(abs((climbed ?? 0) - 0.51) < 1e-9)
        // No climb: the first cycle against the second.
        #expect(abs((cost([O(seconds: 5.0, warm: false, compiled: false), O(seconds: 4.2, warm: true, compiled: false)]) ?? 0) - 0.8) < 1e-9)
        #expect(cost([O(seconds: 9.0, warm: false, compiled: true), O(seconds: 4.2, warm: true, compiled: false)]) == nil)
        // A climb that compiled.
        #expect(cost([O(seconds: 5.0, warm: false, compiled: false), O(seconds: 9.0, warm: false, compiled: true),
                      O(seconds: 4.2, warm: true, compiled: false)]) == nil)
    }

    /// **Forms weighed beside the cycles at another height are not the block's** (`weigh`): a climb begins them again,
    /// so that `admit` never builds them while both units wait.
    @Test func formsWeighedBeforeAClimbAreWeighedAgain() {
        let base: Set<String> = ["edge-embed", "ane-f.s@512"]
        #expect(Block.upToDate((1024, base), cut: 1024, base: base))
        #expect(!Block.upToDate((1024, base), cut: nil, base: base))     // climbed to a call a pass
        #expect(!Block.upToDate((nil, ["edge-embed"]), cut: nil, base: base))
    }

    /// **A value smoothed** at a half-life of two cycles: the first taken as it is.
    @Test func aValueIsSmoothedOverTwoCycles() {
        #expect(Block.smoothing(nil, 1) == 1)
        let twice = Block.smoothing(Block.smoothing(1, 0), 0)
        #expect(abs(twice - 0.5) < 0.01)
    }

    /// **Calls are smoothed only at the same functions**: a cycle after a warm one at the same share smoothed into it; the
    /// first warm cycle past a move or a climb taken as it is, nothing of the share left carried.
    @Test func theSmoothingStartsOverAtEachMove() {
        typealias T = Block.Timed
        func cycle(_ ane: Double, _ beside: Double, rows: Int) -> [[T]] {
            [[T(kind: .neural, step: "s", phase: 0, rows: rows, seconds: ane), T(kind: .past, step: "s", phase: 0, rows: 4096 - rows, seconds: beside)]]
        }
        let at1536 = cycle(6.0, 14.0, rows: 1536), at2560 = cycle(9.0, 6.0, rows: 2560)
        #expect(Block.smoothed(at1536, at2560, continues: false)[0].map(\.seconds) == [9.0, 6.0])
        let next = Block.smoothed(at2560, cycle(10.0, 7.0, rows: 2560), continues: true)
        #expect(abs(next[0][0].seconds - 9.29) < 1e-9 && abs(next[0][1].seconds - 6.29) < 1e-9)
    }

    /// **The best share among those admitted**: one B refuses is never predicted, even the fastest.
    @Test func theBestShareIsOneBAdmits() {
        typealias T = Block.Timed
        let cycle = [[T(kind: .neural, step: "s", phase: 0, rows: 1024, seconds: 1.0),
                      T(kind: .past, step: "s", phase: 0, rows: 3072, seconds: 3.0)]]
        // A row 1 ms on both: the balance at half.
        #expect(Block.bestShare(cycle, measured: 1024, unit: 1024, shareable: 4096).rows == 2048)
        #expect(Block.bestShare(cycle, measured: 1024, unit: 1024, shareable: 4096, admitted: [1, 3]).rows == 1024)
    }

    /// **A group's calls summed by step**: what a share's count of calls changes, its steps do not.
    @Test func callsAreSummedByStep() {
        typealias T = Block.Timed
        let s = T.summed([T(kind: .neural, step: "a", phase: 0, rows: 512, seconds: 1, flops: 10),
                          T(kind: .neural, step: "a", phase: 0, rows: 512, seconds: 2, flops: 10),
                          T(kind: .past, step: "a", phase: 0, rows: 3072, seconds: 4)])
        #expect(s.count == 2 && s[0].rows == 1024 && s[0].seconds == 3 && s[0].flops == 20 && s[1].kind == .past)
    }

    /// A phase lasts the longer of its units; a `gpu` step what it did. The GPU's past rows shrink as the ANE's grow.
    @Test func aShareIsPredictedByPhase() {
        typealias C = Block.Timed
        let pass: [C] = [C(kind: .neural, step: "pre", phase: 0, rows: 256, seconds: 1), C(kind: .past, step: "pre", phase: 0, rows: 768, seconds: 1.5),
                         C(kind: .fixed, step: "heads", phase: 1, rows: 1024, seconds: 0.5),
                         C(kind: .neural, step: "out", phase: 1, rows: 256, seconds: 0.25), C(kind: .past, step: "out", phase: 1, rows: 768, seconds: 0.75)]
        #expect(Block.predicted([pass], measured: 256, rows: 256, unit: 256) == 0.5 + 1.5 + 0.75)
        #expect(Block.predicted([pass], measured: 256, rows: 512, unit: 256) == 0.5 + 2 + max(0.5, 0.5))
        #expect(Block.predicted([pass, pass], measured: 256, rows: 256, unit: 256, neural: 2) == 2 * (0.5 + 2 + 0.75))
        let f = Self.declaration.forms[0]
        #expect(f.steps.indices.map { Block.phase(f, $0) } == [0, 0, 1])
    }

    /// **The `gpu` steps that lead to one the ANE shares, in two** (`Block.first`): the ANE's first unit, then the rest,
    /// where the pass is cut and the ANE shares; the phase after it predicted from the first call's end on the ANE's side.
    @Test func aStepInTwoLeadsThePhaseAfter() {
        typealias C = Block.Timed
        typealias T = Block.Tile
        var d = Self.declaration
        d.forms[0].steps.append(.init("out", Self.body))
        let f = d.forms[0], p = d.passes[0]
        #expect(Block.calls(d, f, 2..<3, p, neural: 8, unit: 8, cut: nil) == [T(start: 0, rows: 8), T(start: 8, rows: 8)])
        // The `gpu` steps in a row called alike: a row's value lies as its writer's call lays it.
        #expect(Block.calls(d, f, 1..<2, p, neural: 8, unit: 8, cut: nil) == [T(start: 0, rows: 8), T(start: 8, rows: 8)])
        #expect(Block.calls(d, f, 0..<1, p, neural: 8, unit: 8, cut: nil) == [T(start: 8, rows: 8)])
        #expect(Block.calls(d, f, 2..<3, p, neural: 0, unit: 8, cut: nil) == [T(start: 0, rows: 16)])
        #expect(Block.calls(d, f, 3..<4, p, neural: 8, unit: 8, cut: nil) == [T(start: 8, rows: 8)])
        d.cuts = false
        #expect(Block.first(d, f, 2..<3, p, neural: 8, unit: 8) == nil)
        // Two units of 256: the GPU's step 0.1 s on the first unit's rows, 0.4 on the rest; the GPU 0.5 + 0.3, the ANE
        // 0.1, then its first unit (0.25) beside the rest (0.4), then its second (0.25).
        let pass: [C] = [C(kind: .fixed, step: "attention", phase: 0, rows: 256, seconds: 0.1, first: true),
                         C(kind: .fixed, step: "attention", phase: 0, rows: 768, seconds: 0.4),
                         C(kind: .neural, step: "out", phase: 1, rows: 256, seconds: 0.25), C(kind: .neural, step: "out", phase: 1, rows: 256, seconds: 0.25),
                         C(kind: .past, step: "out", phase: 1, rows: 512, seconds: 0.3)]
        #expect(abs(Block.predicted([pass], measured: 512, rows: 512, unit: 256) - 0.8) < 1e-9)
        #expect(abs(Block.predicted([pass], measured: 512, rows: 768, unit: 256) - 1.0) < 1e-9)
        #expect(abs(Block.predicted([pass], measured: 512, rows: 0, unit: 256) - 1.1) < 1e-9)
        #expect(C.summed(pass).map(\.first) == [true, false, false, false])
        // As the flight reads them, summed by step: the unit told, not the share's rows.
        #expect(abs(Block.predicted([C.summed(pass)], measured: 512, rows: 512, unit: 256) - 0.8) < 1e-9)
        #expect(abs(Block.predicted([C.summed(pass)], measured: 512, rows: 768, unit: 256) - 1.0) < 1e-9)
    }

    /// **The share of none, predicted from a cycle at a share and κ** (`ThisMac.Capacity.alone`): the GPU's past rows over
    /// every row, κ times faster alone, its `gpu` steps as they were; and κ read back from the cycle at 0 it predicts.
    /// A block on int8 codes, 4156 rows, on the M1 Pro: the GPU beside the ANE at 2048 rows 6.60 s for 2108 rows a layer,
    /// its `gpu` steps 3.15 s; at 0, 16.14 s: κ 1.00.
    @Test func theShareOfNoneIsPredictedByKappa() {
        typealias C = Block.Timed
        let cycle: [[C]] = [[C(kind: .neural, step: "ffn", phase: 0, rows: 2048, seconds: 3.84),
                             C(kind: .past, step: "ffn", phase: 0, rows: 2108, seconds: 6.60),
                             C(kind: .fixed, step: "heads", phase: 1, rows: 4156, seconds: 3.15)]]
        let beside = 6.60 / 2108 * 4156
        #expect(abs(Block.predicted(cycle, measured: 2048, rows: 0, unit: 512) - (beside + 3.15)) < 1e-9)
        #expect(abs(Block.predicted(cycle, measured: 2048, rows: 0, unit: 512, alone: 1.24) - (beside / 1.24 + 3.15)) < 1e-9)
        // κ leaves every other share as measured, below the share measured as past it.
        #expect(Block.predicted(cycle, measured: 2048, rows: 1024, unit: 512, alone: 1.24) == Block.predicted(cycle, measured: 2048, rows: 1024, unit: 512))
        #expect(Block.predicted(cycle, measured: 2048, rows: 2048, unit: 512, alone: 1.24) == Block.predicted(cycle, measured: 2048, rows: 2048, unit: 512))
        #expect(Block.predicted(cycle, measured: 2048, rows: 3072, unit: 512, alone: 1.24) == Block.predicted(cycle, measured: 2048, rows: 3072, unit: 512))
        #expect(Block.aloneRate(cycle, measured: 2048, zero: beside / 1.24 + 3.15).map { abs($0 - 1.24) < 1e-9 } == true)
        #expect(abs(Block.aloneRate(cycle, measured: 2048, zero: 16.14)! - 1.0) < 0.01)
        // A cycle at 0 no longer than the `gpu` steps tells nothing.
        #expect(Block.aloneRate(cycle, measured: 2048, zero: 3.0) == nil)
    }

    /// **The GPU beside the ANE at its seconds a row measured, at every share but none**: κ predicts none alone, where the
    /// GPU's steps are grouped otherwise. A block on codes on the M5 Pro, its cycle's calls summed by step at
    /// 1024 ANE rows of 4096, the ANE past the GPU in every phase: 512 rows ran 5.9 % slower a cycle, its GPU at the same
    /// seconds a row; a line from none to 1024 put 512 faster from κ 1.2 on, and the share went there and back.
    @Test func theGPUBesideRunsAsMeasuredAtEveryShareButNone() {
        typealias C = Block.Timed
        let cycle: [[C]] = [[C(kind: .neural, step: "pre", phase: 0, rows: 1024, seconds: 0.09354),
                             C(kind: .past, step: "pre", phase: 0, rows: 3072, seconds: 0.06778),
                             C(kind: .fixed, step: "heads", phase: 1, rows: 4096, seconds: 0.06906),
                             C(kind: .fixed, step: "attention", phase: 1, rows: 512, seconds: 0.18255 / 8, first: true),
                             C(kind: .fixed, step: "attention", phase: 1, rows: 3584, seconds: 0.18255 * 7 / 8),
                             C(kind: .neural, step: "out", phase: 2, rows: 1024, seconds: 0.10952),
                             C(kind: .past, step: "out", phase: 2, rows: 3072, seconds: 0.07812),
                             C(kind: .fixed, step: "cross", phase: 2, rows: 512, seconds: 0.04649 / 8, first: true),
                             C(kind: .fixed, step: "cross", phase: 2, rows: 3584, seconds: 0.04649 * 7 / 8),
                             C(kind: .neural, step: "ffn", phase: 3, rows: 1024, seconds: 0.06199 + 0.22132),
                             C(kind: .past, step: "ffn", phase: 3, rows: 3072, seconds: 0.04306 + 0.21044)]]
        func t(_ a: Int, _ kappa: Double = 1) -> Double { Block.predicted(cycle, measured: 1024, rows: a, unit: 512, alone: kappa) }
        #expect(abs(t(1024) - 0.72326) < 1e-5 && abs(t(512) - 0.76407) < 1e-5)
        #expect(abs(t(512, 1.24) - t(512)) < 1e-12 && abs(t(1536, 1.24) - t(1536)) < 1e-12)
        #expect(t(512, 1.24) > t(1024, 1.24) * 1.05)
        #expect(abs(t(0, 1.24) - 0.72756) < 1e-5 && t(0, 1.24) < t(0))
        #expect(Block.bestShare(cycle, measured: 1024, unit: 512, shareable: 4096).rows == 1024)
    }

    /// **κ not known yet, at its bound** (`Block.aloneAtMost`): the share of none visited only where it could win with it.
    /// The block on codes on the M1 Pro (ρ 1.69): none 9.66 s at best against 8.15 at 2560 rows, never visited (the
    /// visit cost its first run 16 s); the f16 block on the M5 Pro (ρ ≈ 0.3) at the share it went to from
    /// 2048 rows, 1024, the GPU beside at 1.20 ms a row: none 3.46 at best against 4.69, visited, and once κ is measured
    /// (1.12, none 5.40) left.
    @Test func theShareOfNoneIsVisitedWhereItCouldWin() {
        typealias C = Block.Timed
        let codes: [[C]] = [[C(kind: .neural, step: "ffn", phase: 0, rows: 2048, seconds: 3.84),
                         C(kind: .past, step: "ffn", phase: 0, rows: 2108, seconds: 6.60),
                         C(kind: .fixed, step: "heads", phase: 1, rows: 4156, seconds: 3.15)]]
        func cycle(_ r: [[C]]) -> Double { Block.predicted(r, measured: 2048, rows: 2048, unit: 512) }
        let m1 = Block.zeroAgainstBest(codes, measured: 2048, seconds: cycle(codes), unit: 512, shareable: 4096, alone: nil)
        #expect(abs(m1.zero - 9.656) < 0.001 && abs(m1.best - 8.147) < 0.001)
        let f16: [[C]] = [[C(kind: .neural, step: "ffn", phase: 0, rows: 1024, seconds: 3.275),
                           C(kind: .past, step: "ffn", phase: 0, rows: 3072, seconds: 3.686),
                           C(kind: .fixed, step: "heads", phase: 1, rows: 4096, seconds: 1.00)]]
        let at1024 = Block.predicted(f16, measured: 1024, rows: 1024, unit: 1024)
        let m5 = Block.zeroAgainstBest(f16, measured: 1024, seconds: at1024, unit: 1024, shareable: 4096, alone: nil)
        #expect(abs(m5.zero - 3.457) < 0.001 && abs(m5.best - 4.686) < 0.001)
        let kappa = Block.aloneRate(f16, measured: 1024, zero: 5.40)!
        #expect(abs(kappa - 1.117) < 0.001)
        let known = Block.zeroAgainstBest(f16, measured: 1024, seconds: at1024, unit: 1024, shareable: 4096, alone: kappa)
        #expect(known.zero > known.best)
    }

    /// **A share never read, bounded from the one read** (`Block.sharedBound`): Core AI's share times the GPU's shareable
    /// rows there over its rows now, never below it, and the margin beside — none from one unit of 512 of 2048 rows a
    /// third more; one unit back from none, or two from one, the share read; each with the margin.
    @Test func aShareNeverReadIsBoundedByTheGPUsRows() {
        #expect(Block.sharedBound(62_455_952, from: 512, to: 0, shareable: 2048) == 83_274_603 + Stage.margin)
        #expect(Block.sharedBound(70_000_000, from: 0, to: 512, shareable: 2048) == 70_000_000 + Stage.margin)
        #expect(Block.sharedBound(70_000_000, from: 512, to: 1024, shareable: 2048) == 70_000_000 + Stage.margin)
    }

    /// **The share of none, measured, against the best share as a cycle takes it** (`Block.zeroTarget`): the curve's calls
    /// scaled by the cycle measured over its calls predicted at the share measured. The f16 block on the M5 Pro, its cycle
    /// at 2048 rows 7.80 s where its calls predict 7.55: 1024 rows predicted 5.395 s in calls, 5.573 as a cycle; none at
    /// 5.50 wins, which the calls alone would have lost. A best share no faster than the one measured: that one.
    @Test func theShareOfNoneIsWeighedAsACycle() {
        typealias C = Block.Timed
        let bf16: [[C]] = [[C(kind: .neural, step: "ffn", phase: 0, rows: 2048, seconds: 6.55),
                            C(kind: .past, step: "ffn", phase: 0, rows: 2048, seconds: 2.93),
                            C(kind: .fixed, step: "heads", phase: 1, rows: 4096, seconds: 1.00)]]
        #expect(abs(Block.predicted(bf16, measured: 2048, rows: 2048, unit: 1024) - 7.55) < 1e-9)
        let t = Block.zeroTarget(bf16, measured: 2048, seconds: 7.80, unit: 1024, shareable: 4096)
        #expect(t.rows == 1024 && abs(t.seconds - 5.395 * 7.80 / 7.55) < 0.001)
        #expect(5.50 <= t.seconds && 5.50 > Block.bestShare(bf16, measured: 2048, unit: 1024, shareable: 4096).seconds)
        let measured = Block.zeroTarget(bf16, measured: 2048, seconds: 7.80, unit: 1024, shareable: 4096, admitted: [2])
        #expect(measured.rows == 2048 && measured.seconds == 7.80)
    }

    /// A tapped run is the GPU's alone over every row: a block declared tapped has the GPU's functions of the whole pass
    /// beside those past the ANE's, a step that taps (`Step.taps`) in its tapped form under a name of its own.
    @Test func aTappedRunHasItsOwnFunctions() {
        var d = Self.declaration
        d.forms[0].steps[1].taps = true
        d.passes = [d.passes[0]]
        let used = [d.forms[0]]
        let plain = Block.steps(d, used, fusions: Self.apart(used), neural: 8, unit: 8, cut: nil)
        #expect(plain.keys.sorted() == ["s.attention-16", "s.heads-16", "s.pre-8"] && plain.values.allSatisfy { !$0.tapped })
        d.tapped = true
        let tapped = Block.steps(d, used, fusions: Self.apart(used), neural: 8, unit: 8, cut: nil)
        #expect(tapped.keys.sorted() == ["s.attention-16", "s.heads+taps-16", "s.heads-16", "s.pre-16", "s.pre-8"])
        #expect(tapped["s.heads+taps-16"]?.tapped == true && tapped["s.heads-16"]?.tapped == false && tapped["s.pre-16"]?.tapped == false)
        #expect(Block.gpu("s", ["heads"], 16, tapped: true) == "s.heads+taps-16" && Block.gpu("s", ["heads"], 16) == "s.heads-16")
        #expect(Block.Build(rows: 16).tapped == false)
    }

    @Test func aSignatureIsTheModulesShapes() {
        let s = Block.Signature(Self.module(rows: 8))
        #expect(s.inputs.map(\.0) == ["x", "x_factor", "g", "w", "w_down"])
        #expect(s.inputs[0].1 == [1, 8, 4] && s.inputs[0].2 == .float16 && s.inputs[3].2 == .int8)
        #expect(s.outputs.map(\.0) == ["y", "y_factor"] && s.outputs[1].1 == [1, 8, 1])
    }

    /// A per-row tensor of each group, of its own rows: `<group>.<name>`, named or bound by its name, off the ANE's surfaces; a pass's calls stop at its
    /// limit.
    @Test func aTensorOfEachGroupAndAPassOfItsOwnLimit() {
        var d = Self.declaration
        d.groups.append(Block.Group("M", form: "s", weights: []))
        d.perRow += ["L", "M"].map { .init("\($0).kp", width: 4, .float16, rows: 6) }
        d.tensors.append(Stage.Tensor("M.w_down", bytes: 32))
        d.passes[1].limit = 12
        let forms = ["s": d.forms[0]]
        let signatures = [Block.neural("s", "pre", 8): Block.Signature(Self.module(rows: 8))]
        let r = Block.Resolver(d, forms: forms, weights: ["L": ["w", "qkv"], "M": ["w", "qkv"], "": ["emb"]])
        let placed = Dictionary(uniqueKeysWithValues: Block.places(d, forms: forms, signatures: signatures, resolver: r, unit: 8).map { ($0.name, $0) })
        #expect(placed["L.kp"]?.bytes == 6 * 4 * 2 && placed["M.kp"]?.place == .heap && placed["kp"] == nil)
        #expect(r.resolve("kp", input: true, group: d.groups[1], pass: d.passes[1], step: d.forms[0].steps[2], call: [:]) == .rows("M.kp", next: false, whole: false))
        #expect(r.resolve("k", input: true, group: d.groups[1], pass: d.passes[1], step: nil, call: ["k": .rows("kp")]) == .rows("M.kp", next: false, whole: false))
        let called = Block.steps(d, [d.forms[0]], fusions: Self.apart([d.forms[0]]), neural: 0, unit: 64, cut: nil)
        #expect(called[Block.gpu("s", ["heads"], 16)] != nil && called[Block.gpu("s", ["heads"], 12)] != nil)
        #expect(Block.calls(0..<10, cut: nil, limit: 12) == [Block.Tile(start: 0, rows: 12)] && Block.calls(0..<10, cut: nil, limit: 10) == [Block.Tile(start: 0, rows: 10)])
    }
}

/// **What a block's functions hold** (`Block.extent`): a step's functions named apart from their rows, their results'
/// elements summed by name; the same kin at any height, another for other ops.
@Suite struct BlockExtents {
    /// A step over `rows` rows of 8: `x · w`, then its SiLU — results of `[rows, 16]` each.
    static func step(_ rows: Int, silu: Bool = true) -> Stage.Function {
        let T = Aicode.tensor
        var m = Aicode.Module(arguments: [("x", T([rows, 8], .f16)), ("w", T([8, 16], .f16))])
        let product = m.body.matmul(0, 1, result: T([rows, 16], .f16))
        m.outputs = [("y", silu ? m.body.silu(product) : product)]
        nonisolated(unsafe) let module = m
        return Stage.Function("asset-\(rows)") { module }
    }

    @Test func aStepIsNamedApartFromItsRows() {
        #expect(Block.unsized("layer.ffn-4160") == "layer.ffn" && Block.unsized("layer.ffn+taps-64") == "layer.ffn+taps")
        #expect(Block.unsized("edge-embed-2") == "edge-embed-2" && Block.unsized("ane-layer.ffn@512") == "ane-layer.ffn@512")
    }

    /// Two calls' heights over one pass (2048, the last 1024 rows shorter): their elements summed — twice the functions
    /// hold more than one of 2048 rows, and the kin is the same.
    @Test func theCallsOfAHeightAreSummedByName() throws {
        let one = try Block.extent(["f.s-2048": Self.step(2048)], inFlight: 1)
        let two = try Block.extent(["f.s-2048": Self.step(2048), "f.s-1024": Self.step(1024)], inFlight: 1)
        let pass = try Block.extent(["f.s-4096": Self.step(4096)], inFlight: 1)
        #expect(one.lines == two.lines && two.lines == pass.lines)
        // The largest of the ratios: the products' results are as tall as their rows; a second function brings its
        // own constants (the SiLU's), a few elements more.
        #expect(two.ratio(over: one)! >= 1.5 && two.ratio(over: one)! < 1.001 * 1.5 && pass.ratio(over: one) == 2)
        #expect(one.ratio(over: pass)! > 0.5 && one.ratio(over: pass)! < 1)
        // In the names' order: "f.s largest", then "f.s results".
        #expect(one.values.count == 2 && one.values[1] > 2048 * 16 && one.values[0] == 2048 * 16)
    }

    /// Other ops are another kin: no reading of one bounds the other.
    @Test func otherOpsAreAnotherKin() throws {
        let a = try Block.extent(["f.s-64": Self.step(64)], inFlight: 1), b = try Block.extent(["f.s-64": Self.step(64, silu: false)], inFlight: 1)
        #expect(a.lines != b.lines && a.ratio(over: b) == nil && b.ratio(over: a) == nil)
    }

    /// **Beside the ANE in another format, a call a pass is bounded by calls of 2048 rows** (`part-bloquee-a-2048`): the
    /// call past the ANE's rows, built at none of them, computes other ops under the same name; a call a pass, which has
    /// none past them, holds no line the shorter calls lack. The reverse has a line more: no bound.
    @Test func tallerCallsBesideTheANEAreBoundedByShorter() throws {
        let short = try Block.extent(["f.s~ane1024.4096-2048": Self.step(2048), "f.s~ane0.4096-2048": Self.step(2048, silu: false)], inFlight: 1)
        let pass = try Block.extent(["f.s~ane1024.4096-4096": Self.step(4096)], inFlight: 1)
        #expect(pass.kin == short.kin && pass.lines != short.lines)
        #expect(pass.ratio(over: short) != nil && short.ratio(over: pass) == nil)
        var m = ThisMac()
        m.keep(reading: 100 << 20, under: "short", extent: short)
        guard case .scaled = Stage.estimates(extents: [("pass", pass)], measured: m)[0] else { Issue.record("a call a pass unbounded"); return }
    }
}

/// **A block never run on this Mac starts where its ANE and GPU finish together** (`Block.startRows`): S · ρ / (1 + ρ);
/// half where no ratio was measured.
@Test func aNewBlockStartsWhereBothUnitsFinishTogether() {
    #expect(Block.startRows(ratio: nil, shareable: 4096) == 2048)
    #expect(Block.startRows(ratio: 1.0 / 3, shareable: 4096) == 1024)
    #expect(Block.startRows(ratio: 0.37, shareable: 4096) == 1106)
}

/// A pass swaps a stream's buffers, so the two hold what two passes left: a pass sharing 512 rows, one sharing 1024, a
/// pass sharing none (the CPU's or an edge's). Each buffer is converted from what it holds, not from what the other does;
/// a conversion tracked on the current buffer alone left the other in f16 over rows the next pass read as the GPU's.
@Test func eachBufferOfAStreamHoldsWhatItsLastPassLeft() {
    var held = Block.Held()
    #expect(!held.any)
    // First pass, 512 shared: both buffers converted (the one read, the one the pass writes over rows it may leave).
    #expect(held.plan(to: 512, streams: ["x"]).map { [$0.buffer, $0.from, $0.to] } == [[0, 0, 512], [1, 0, 512]])
    #expect(held.any)
    // The same share again: nothing to convert.
    #expect(held.plan(to: 512, streams: ["x"]).isEmpty)
    // A pass on other rows, 1024 shared: each buffer from 512.
    #expect(held.plan(to: 1024, streams: ["x"]).map { [$0.buffer, $0.from, $0.to] } == [[0, 512, 1024], [1, 512, 1024]])
    // One buffer held apart (a pass wrote only it): the other still converts from its own count.
    held.rows["x"] = [1024, 512]
    #expect(held.plan(to: 0, streams: ["x"]).map { [$0.buffer, $0.from, $0.to] } == [[0, 1024, 0], [1, 512, 0]])
    #expect(!held.any)
    // Streams apart.
    #expect(held.plan(to: 512, streams: ["x", "x2"]).count == 4)
}
