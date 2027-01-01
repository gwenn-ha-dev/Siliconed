import CoreAI
import Foundation
@testable import SiliCore
import Testing

/// **The ANE beside a GPU in the file's format** (`Block.Declaration.beside`): a block of two groups, as an int8 file mixes them —
/// one's product int8 codes, the other's of the same name bf16, two forms of the same steps —, its Flow steps plain in
/// bf16 on the GPU (int8 × int8 under bf16 activations; bf16), under the guard on the ANE's rows: the ANE's product on
/// its copy of the codes, or on its copy of the bf16 weight in f16 (`Block.copy`). Three steps: n = RMS(x) · γ · s (γ a
/// gain of the file, bf16, which the ANE reads in f16 under a name of its own, `Declaration.neuralNames`) and
/// y = x + g ⊙ (a · W) of either unit (a rotated before the codes, ConvRot), a = n / 2 the GPU's alone between them — it
/// reads the ANE's rows of n in f16 under the guard and writes its rows of a so, the others in bf16
/// (`Aicode.Flow.Beside`). Against the CPU in f64 from the same inputs, and the GPU alone in the same format. The bar,
/// set before it ran: the int8 activations' and bf16's rounding through four products, 2 · 10⁻² of the CPU's, beside the
/// ANE as alone.
///
/// `lowRank`: each group's product with a low-rank path of rank 12 (`<group>.w_down`, `_up`), bf16 on the GPU, which the
/// ANE reads from its copy in f16 (`Declaration.neuralFactors`), its change of the product's size; the CPU's adds it.
///
/// `attending`: the step of the GPU's alone an attention, a = softmax(n · kᵀ / 16) · k over the pass (k = n, read whole),
/// as long as a transformer's; each group its own gain, so that what one group's pass writes of a is not the other's.
/// Judged against the GPU alone (no CPU's at its size).
///
/// `second`: a second pass over the same rows, its stream its own (`x2`, bound by the pass), the other per-row tensors
/// shared: a group run over both (`Block.run(_:_:)`) reads its weights once. Attending, the keys are then the norm's
/// output through a product of their own (`u`, each group's: codes, bf16), so that the ANE's first stretch reads a copy
/// too; and a third group `C` of L's form, its weights its own, so that a turn's first stretch is copied ahead (C to L).
private struct Beside {
    let rows: Int, d = 256, attending: Bool, lowRank: Bool, second: Bool
    let x: [Float], x2: [Float], gate: [Float], scale: [Float], codes: [Int8], scales: [Float], w: [Float], gain: [Float]
    /// Each group's factors as a file stores them, `[r, in]` and `[out, r]`.
    let factors: [String: (down: [Float], up: [Float])]
    static let rank = 12
    let file: SafeTensors
    var declaration: Block.Declaration

    init(rows: Int, attending: Bool = false, lowRank: Bool = false, second: Bool = false) throws {
        (self.rows, self.attending, self.lowRank, self.second) = (rows, attending, lowRank, second)
        var rng = Seeded(state: 53)
        let d = 256
        x = rng.uniform(rows * d, -2...2)
        gate = rng.uniform(d, -1...1)
        scale = rng.uniform(d, 0.5...1.5)
        codes = (0..<d * d).map { _ in Int8(Int(rng.next() * 255) - 127) }
        scales = rng.uniform(d, 1e-3...4e-3)
        w = rng.uniform(d * d, -0.1...0.1)
        gain = rng.uniform(d, 0.5...1.5)
        factors = lowRank ? Dictionary(uniqueKeysWithValues: ["L", "B"].map { ($0, (rng.uniform(Self.rank * d, -0.1...0.1), rng.uniform(d * Self.rank, -0.5...0.5))) }) : [:]
        func bf16(_ values: [Float]) -> [UInt8] { values.flatMap { v -> [UInt8] in let b = BFloat16Bits.rounded(v); return [UInt8(b & 0xFF), UInt8(b >> 8)] } }
        let gainBytes = bf16(gain), otherGain = attending ? bf16(rng.uniform(d, 0.5...1.5)) : gainBytes
        x2 = second ? rng.uniform(rows * d, -2...2) : []
        // Each group's own `u`, read by the norm's step when `second`: L's codes and scales, B's bf16.
        let u = second ? (codes: (0..<d * d).map { _ in Int8(Int(rng.next() * 255) - 127) }, scales: rng.uniform(d, 2e-3...6e-3),
                          w: rng.uniform(d * d, -0.15...0.15)) : nil
        func f32(_ values: [Float]) -> [UInt8] { values.flatMap { v in withUnsafeBytes(of: v.bitPattern.littleEndian) { Array($0) } } }
        func int8() -> [UInt8] { (0..<d * d).map { _ in UInt8(bitPattern: Int8(Int(rng.next() * 255) - 127)) } }
        let uEntries: [(String, String, [Int], [UInt8])] = u.map { u in [
            ("L.u.weight", "I8", [d, d], u.codes.map { UInt8(bitPattern: $0) }), ("L.u.weight_scale", "F32", [d], f32(u.scales)),
            ("B.u.weight", "BF16", [d, d], bf16(u.w)),
            ("C.w.weight", "I8", [d, d], int8()), ("C.w.weight_scale", "F32", [d], f32(rng.uniform(d, 1e-3...4e-3))),
            ("C.g", "BF16", [d], bf16(rng.uniform(d, 0.5...1.5))),
            ("C.u.weight", "I8", [d, d], int8()), ("C.u.weight_scale", "F32", [d], f32(rng.uniform(d, 2e-3...6e-3))),
        ] } ?? []
        file = try SafeTensors(try weightsFile("beside-block-\(rows)\(attending ? "-attending" : "")\(lowRank ? "-low-rank" : "")\(second ? "-second" : "").safetensors", [
            ("L.w.weight", "I8", [d, d], codes.map { UInt8(bitPattern: $0) }),
            ("L.w.weight_scale", "F32", [d], scales.flatMap { v in withUnsafeBytes(of: v.bitPattern.littleEndian) { Array($0) } }),
            ("B.w.weight", "BF16", [d, d], w.flatMap { v -> [UInt8] in let b = BFloat16Bits.rounded(v); return [UInt8(b & 0xFF), UInt8(b >> 8)] }),
            ("L.g", "BF16", [d], gainBytes), ("B.g", "BF16", [d], otherGain),
        ] + uEntries))
        var b = Block.Declaration("run-beside-block", rows: rows)
        b.emission = .plain(.bf16)
        b.perRow = [.values("x", width: d, next: "y"), .values("n", width: d), .values("a", width: d)] + (attending ? [.values("k", width: d)] : [])
            + (second ? [.values("x2", width: d, next: "y2")] : [])
        b.tensors = [Stage.Tensor("gate", bytes: d * 2), Stage.Tensor("scale", bytes: d * 2)]
        if lowRank {
            let bytes = LowRank.bytes(inn: d, out: d, LowRank.Layout(rank: LowRank.padded(Self.rank)), element: .bfloat16)
            b.tensors += ["L", "B"].flatMap { [Stage.Tensor("\($0).w_down", bytes: bytes.down), Stage.Tensor("\($0).w_up", bytes: bytes.up)] }
        }
        b.groups = (second ? ["L", "B", "C"] : ["L", "B"]).map { g in
            Block.Group(g, form: g == "B" ? "float" : "codes",
                        weights: [("w", "\(g).w.weight", .used), ("g", "\(g).g", .used)] + (second ? [("u", "\(g).u.weight", .used)] : []))
        }
        b.cycle = b.groups.map(\.name)
        b.passes = [Block.Pass("p", rows: 0..<rows, shareable: 0..<rows)]
            + (second ? [Block.Pass("q", rows: 0..<rows, shareable: 0..<rows, bind: ["x": .rows("x2"), "y": .next("x2")])] : [])
        let middle: Block.Step = attending
            ? .init("half", on: .gpu, whole: ["k"]) { f in
                let o = f.attention(f.rows("n", shape: [1, 1, f.rows, d]), f.rows("k", shape: [1, 1, rows, d]), f.rows("k", shape: [1, 1, rows, d]),
                                    scale: 1.0 / 16, symbol: "sdpa")
                f.write("a", f.reshape(o, [1, f.rows, d]))
            }
            : .init("half", on: .gpu) { f in f.write("a", f.scaled(f.rows("n"), by: 0.5)) }
        b.forms = ["codes", "float"].map { Block.Form($0, steps: [
            .init("norm") { f in
                let n = f.modulate(f.rmsNorm(f.rows("x"), eps: 1e-6, gain: .weight("g")), scale: f.tensor("scale", [1, 1, d]), shift: nil)
                f.write("n", n)
                if attending { f.write("k", second ? f.product(n, "u") : n) }
            },
            middle,
            .init("mix") { f in f.write("y", f.update(f.rows("x"), plus: f.product(f.rows("a"), "w"), gate: f.tensor("gate", [1, 1, d]))) },
        ]) }
        declaration = b
    }

    /// The block opened at `share`, its inputs written.
    func open(_ bench: Bench, _ share: Block.Share) async throws -> Block {
        let block = try await Block.open(bench.device, declaration, files: [file], budget: 1 << 40, share: share)
        for (name, values) in [("gate", gate), ("scale", scale)] {
            let t = await block.pointer(name)
            for c in 0..<d { t.assumingMemoryBound(to: UInt16.self)[c] = BFloat16Bits.rounded(values[c]) }
        }
        for (name, values) in [("x", x), ("x2", x2)] where !values.isEmpty {
            let p = await block.rows(name)
            for i in 0..<rows * d { p.assumingMemoryBound(to: UInt16.self)[i] = BFloat16Bits.rounded(values[i]) }
        }
        for (g, f) in factors {
            try LowRank.write(down: f.down, up: f.up, rank: Self.rank, inn: d, out: d, into: await block.pointer("\(g).w_down"),
                              await block.pointer("\(g).w_up"), rank: LowRank.padded(Self.rank), element: .bfloat16)
        }
        return block
    }

    /// The CPU's after `turns` turns of both groups, in f64 from the inputs rounded to bf16 (γ as the file holds it): W the codes times their
    /// scales, its input rotated (ConvRot); W the file's bf16; the low-rank change on the input as it came, its factors
    /// rounded to bf16 (as balanced, the same values times powers of two).
    func reference(turns: Int) -> [Float] {
        precondition(!attending, "no CPU's reference of the attending block")
        func bf16(_ v: Float) -> Double { Double(BFloat16Bits.widened(BFloat16Bits.rounded(v))) }
        var want = x.map(bf16)
        let (g, s, wb, gm) = (gate.map(bf16), scale.map(bf16), w.map(bf16), gain.map(bf16))
        let rounded = factors.mapValues { (down: $0.down.map(bf16), up: $0.up.map(bf16)) }, rank = Self.rank
        for turn in 0..<2 * turns {
            let f = rounded[turn % 2 == 0 ? "L" : "B"]
            var next = want
            for r in 0..<rows {
                let row = Array(want[(r * d)..<((r + 1) * d)])
                let rms = (row.reduce(0) { $0 + $1 * $1 } / Double(d) + 1e-6).squareRoot()
                let a = (0..<d).map { row[$0] / rms * gm[$0] * s[$0] / 2 }
                let rotated = Runs.rotated(a.map { Float($0) }, n: d).map(Double.init)
                let t = f.map { f in (0..<rank).map { j in (0..<d).reduce(0.0) { $0 + a[$1] * f.down[j * d + $1] } } }
                for o in 0..<d {
                    let p = turn % 2 == 0 ? (0..<d).reduce(0.0) { $0 + rotated[$1] * Double(codes[o * d + $1]) } * Double(scales[o])
                        : (0..<d).reduce(0.0) { $0 + a[$1] * wb[o * d + $1] }
                    let change = t.map { t in (0..<rank).reduce(0.0) { $0 + t[$1] * f!.up[o * rank + $1] } } ?? 0
                    next[r * d + o] = row[o] + g[o] * (p + change)
                }
            }
            want = next
        }
        return want.map { Float($0) }
    }
}

extension Runs {
    /// The block told one unit of 512 of 1024 rows, or two of 2048 — where a GPU call past the ANE's first unit holds
    /// the ANE's rows of the others (`Block.first`, `Block.beside`) —: two turns, the stream's ANE's rows converted where
    /// the pass begins, and back where the CPU reads it (`Block.convert`). Under a low-rank path (`lowRank`) the same bar:
    /// the ANE reads its factors from its copy in f16 (`Block.copy`), rounded from the GPU's bf16.
    @Test(.enabled(if: metalEnabled), arguments: [(1024, 512, false), (2048, 1024, false), (1024, 512, true)])
    func theANEBesideTheFilesFormatIsTheGPUAlones(rows: Int, told: Int, lowRank: Bool) async throws {
        let bench = try await Bench()
        let measured = FileManager.default.temporaryDirectory.appendingPathComponent("this-mac-beside-\(UUID().uuidString).sqlite")
        let before = ThisMac.file
        ThisMac.file = measured
        defer { ThisMac.file = before; removeDatabase(at: measured) }

        let fixture = try Beside(rows: rows, lowRank: lowRank)
        func run(_ share: Block.Share) async throws -> (values: [Float], beside: Bool) {
            let block = try await fixture.open(bench, share)
            defer { await block.close() }
            for _ in 0..<2 { for group in ["L", "B"] { try await block.run(group, "p") } }
            return (await block.values("x", rows: 0..<fixture.rows), block.declaration.beside)
        }
        let reference = fixture.reference(turns: 2)
        let alone = try await run(.gpu), beside = try await run(.told(told))
        let (e0, e1, e2) = (relative(alone.values, reference), relative(beside.values, reference), relative(beside.values, alone.values))
        print(String(format: "beside the file's format%@: the GPU alone %.2e, beside the ANE %.2e, one against the other %.2e",
                     lowRank ? " under a low-rank path" : "", e0, e1, e2))
        #expect(beside.beside, "the ANE's side told beside the GPU's plain emission")
        #expect(e0 < 2e-2 && e1 < 2e-2, "alone \(e0), beside \(e1)")
    }

    /// **Two passes of one group, its weights acquired once** (`Block.run(_:_:)`): the attending block, each group its own
    /// gain and its own product on the keys (`second`), told one unit of 512 of 1024 rows, its second pass over a stream
    /// of its own (`x2`). Two turns, each group run over both passes in one acquisition, against each pass run alone in a
    /// block of its own at the same share. The ANE's copies are the group's own through both passes: the next turn's
    /// first stretch (C to L, one form) is copied ahead by the last pass alone (`Block.copy(after:)`) — copied by the
    /// first, L's `u` would stand in C's in the second pass, other weights, tens of percent. The bar, set before it ran: 10⁻³ of each pass alone, on each stream. What the ANE's
    /// rows lie from the GPU alone is `theANEBesideTheFilesFormatIsTheGPUAlones`'s.
    @Test(.enabled(if: metalEnabled))
    func twoPassesOfAGroupAreEachPassAlone() async throws {
        let bench = try await Bench()
        let measured = FileManager.default.temporaryDirectory.appendingPathComponent("this-mac-two-passes-\(UUID().uuidString).sqlite")
        let before = ThisMac.file
        ThisMac.file = measured
        defer { ThisMac.file = before; removeDatabase(at: measured) }

        let fixture = try Beside(rows: 1024, attending: true, second: true)
        func run(_ passes: String...) async throws -> (x: [Float], x2: [Float]) {
            let block = try await fixture.open(bench, .told(512))
            defer { await block.close() }
            for _ in 0..<2 {
                for group in fixture.declaration.cycle {
                    if passes.count == 2 { try await block.run(group, passes[0], passes[1]) } else { try await block.run(group, passes[0]) }
                }
            }
            return (await block.values("x", rows: 0..<fixture.rows), await block.values("x2", rows: 0..<fixture.rows))
        }
        // The ring's order is a use a group: each pass alone, a block of its own.
        let first = try await run("p"), second = try await run("q"), together = try await run("p", "q")
        let (e, e2, apart) = (relative(together.x, first.x), relative(together.x2, second.x2), relative(second.x2, first.x))
        print(String(format: "two passes of a group beside the ANE: %.2e, %.2e of each pass alone; the streams %.2e apart", e, e2, apart))
        #expect(e < 1e-3 && e2 < 1e-3, "\(e), \(e2)")
        #expect(apart > 0.5, "the two streams alike: \(apart)")
    }

    /// **What Metal leaves unordered, waited for** (`Block.ordered`): the attending block told two units of 512 of 4096
    /// rows, its calls cut — the attention's past its first unit write a from row 512, the `mix` calls past the ANE's rows
    /// read it from row 1024, over other rows, each call through a buffer of its own over the surface of a (`Arena.part`),
    /// the attention long enough for the next call to start before it ends. Four turns: in the first, every call waits for
    /// the stream on the buffers it is the first to touch (`encode`). Against the GPU alone, under the bar set before it
    /// ran: 2 · 10⁻², where the two roundings lie 3 to 5 · 10⁻³ apart (above) and a band of rows read before the attention
    /// wrote them some 0.3 to 0.8. The calls fixed at 2048 rows at most (`Declaration.calls`), the height the race was
    /// found at: chosen, the block climbs in flight to whatever its readings bound, a call a pass from the second turn
    /// once a call a pass was bounded by the calls of 2048 rows (on the M1 Pro), and the race is left to the
    /// first turn.
    @Test(.enabled(if: metalEnabled))
    func theANEBesideTheFilesFormatWaitsForWhatMetalLeavesUnordered() async throws {
        let bench = try await Bench()
        let measured = FileManager.default.temporaryDirectory.appendingPathComponent("this-mac-unordered-\(UUID().uuidString).sqlite")
        let before = ThisMac.file
        ThisMac.file = measured
        defer { ThisMac.file = before; removeDatabase(at: measured) }

        var cut = try Beside(rows: 4096, attending: true)
        cut.declaration.calls = .fixed(2048)
        let fixture = cut
        func run(_ share: Block.Share) async throws -> (values: [Float], cut: Int?) {
            let block = try await fixture.open(bench, share)
            defer { await block.close() }
            for _ in 0..<4 { for group in ["L", "B"] { try await block.run(group, "p") } }
            return (await block.values("x", rows: 0..<fixture.rows), block.cut)
        }
        let beside = try await run(.told(1024)), alone = try await run(.gpu)
        let e = relative(beside.values, alone.values)
        print(String(format: "the attending block at 4096 rows, 1024 the ANE's, calls of %@ rows at most: beside the ANE against the GPU alone %.2e",
                     beside.cut.map(String.init) ?? "all", e))
        #expect(beside.cut != nil, "the calls cut, so that the attention's and mix's cover other rows")
        #expect(e < 2e-2, "beside the ANE against the GPU alone \(e)")
    }

    /// **Every share bounded from the one read** (`Block.shared`), beside a GPU in the file's format, where the forms of
    /// two shares are not kin (at none the steps group otherwise; a call wholly the ANE's or wholly the GPU's computes
    /// otherwise than one across both): the block told one unit of 512 of 2048 rows, a turn run, then every count of
    /// units admitted under an unbounded B — one left out is one with no estimate —, the share of none taken, its ANE's
    /// functions let go, a turn run, one unit taken back, the ANE's loaded again, a turn run. The values against the
    /// CPU's, under the same bar. After each move, Core AI's share read over the turn against the estimate it was taken on
    /// (no reading kept: the bound from the share read before the move, `Block.sharedBound`): the bar, set before it ran,
    /// no more.
    @Test(.enabled(if: metalEnabled))
    func everyShareBesideTheFilesFormatIsBoundedByTheShareRead() async throws {
        let bench = try await Bench()
        let measured = FileManager.default.temporaryDirectory.appendingPathComponent("this-mac-shares-\(UUID().uuidString).sqlite")
        let before = ThisMac.file
        ThisMac.file = measured
        defer { ThisMac.file = before; removeDatabase(at: measured) }

        let fixture = try Beside(rows: 2048)
        let block = try await fixture.open(bench, .told(512))
        func turn() async throws { for group in ["L", "B"] { try await block.run(group, "p") } }
        try await turn()
        try await block.admit()
        let (admitted, admissible) = (block.admitted, block.admissible)
        #expect(admissible == [1, 2, 3] && admitted == Set(admissible), "admitted \(String(describing: admitted)) of \(admissible)")

        let read1 = block.stage.observe()
        #expect(try await block.move(units: 0) != nil, "the share of none refused")
        let neural0 = block.functions.keys.filter { $0.hasPrefix("ane-") }
        #expect(block.units == 0 && neural0.isEmpty, "at none, the ANE's functions held: \(neural0)")
        try await turn()
        let read0 = block.stage.observe()

        #expect(try await block.move(units: 1) != nil, "one unit refused, back from none")
        let neural1 = block.functions.keys.filter { $0.hasPrefix("ane-") }
        #expect(block.units == 1 && !neural1.isEmpty, "back at one unit, the ANE's functions not loaded")
        try await turn()
        let back = block.stage.observe()
        print("Core AI's share: one unit \(read1) B, none \(read0) B, one unit again \(back) B")
        let (bound0, bound1) = (Block.sharedBound(read1, from: 512, to: 0, shareable: 2048), Block.sharedBound(read0, from: 0, to: 512, shareable: 2048))
        #expect(read0 <= bound0, "at none, \(read0) B past the \(bound0) B it was taken on")
        #expect(back <= bound1, "back at one unit, \(back) B past the \(bound1) B it was taken on")

        let values = await block.values("x", rows: 0..<fixture.rows)
        await block.close()
        let e = relative(values, fixture.reference(turns: 3))
        print(String(format: "beside the file's format, from one unit to none and back: %.2e", e))
        #expect(e < 2e-2, "\(e)")
    }

    /// **A share visited from none, in flight** (`Block.Course.rest`): the block at none, its unit to visit again two
    /// cycles later — the third cycle's start moves there, a cold cycle then a warm one run at it, the fifth's judges
    /// it, whichever unit is the faster here. The values against the CPU's, under the same bar.
    @Test(.enabled(if: metalEnabled))
    func aShareIsVisitedAgainFromNone() async throws {
        let bench = try await Bench()
        let measured = FileManager.default.temporaryDirectory.appendingPathComponent("this-mac-revisit-\(UUID().uuidString).sqlite")
        let before = ThisMac.file
        ThisMac.file = measured
        defer { ThisMac.file = before; removeDatabase(at: measured) }

        // The calls' height fixed: a climb at the second cycle's start makes it cold, and the visit waits for a warm one.
        var fixed = try Beside(rows: 2048)
        fixed.declaration.calls = .fixed(2048)
        let fixture = fixed
        let block = try await fixture.open(bench, .inFlight)
        #expect(try await block.move(units: 0) != nil, "the share of none refused")
        block.hold(none: .init(rows: 512, interval: 2))
        var units: [Int] = [], visiting: [Bool] = []
        for k in 0..<6 {
            block.expect(cycles: 40 - k)
            for group in ["L", "B"] { try await block.run(group, "p") }
            units.append(block.units)
            visiting.append(block.course.revisited != nil)
        }
        print("units by cycle \(units), a visit to judge \(visiting)")
        #expect(units.prefix(4) == [0, 0, 1, 1])
        #expect(visiting == [false, false, true, true, false, false])
        let values = await block.values("x", rows: 0..<fixture.rows)
        await block.close()
        let e = relative(values, fixture.reference(turns: 6))
        print(String(format: "beside the file's format, a share visited from none: %.2e", e))
        #expect(e < 2e-2, "\(e)")
    }
}

private extension Block {
    func hold(none: Course.None) { course.none = none }
}
