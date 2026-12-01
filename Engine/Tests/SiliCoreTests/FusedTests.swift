import Foundation
@testable import SiliCore
import Testing

/// **The steps of a form grouped into the GPU's functions by the engine** (`Block.fusing`), on a form of seven Flow
/// steps laid as a transformer block's: `pre` (either) writes `qh`, `kh`, `v`; `heads` (GPU) `k` from `kh`; `attention`
/// (GPU) reads `k` and `v` whole and writes `attended` from `qh`; `out` (either) writes the stream's update `mid` and
/// `cqh`; `cross` (GPU) `attended` again from `cqh`; `crossout` (either) `mid2`; `ffn` (either) the stream's other
/// buffer. Built without Metal: the cuts, what passes within, what loses its place.
@Suite struct FusedSteps {
    static let (rows, w) = (128, 64)

    static func declaration(groups: [String] = ["L"], passes: [Block.Pass]? = nil) -> Block.Declaration {
        var d = Block.Declaration("fused", rows: rows)
        d.emission = .plain(.bf16)
        d.perRow = [.init("x", width: w, .bfloat16, next: "y")]
            + ["qh", "kh", "v", "k", "attended", "mid", "mid2", "cqh", "other"].map { .init($0, width: w, .bfloat16) }
        d.tensors = [Stage.Tensor("gate", bytes: w * 2)]
        d.groups = groups.map { Block.Group($0, form: "block", weights: []) }
        d.cycle = groups
        d.passes = passes ?? [Block.Pass("p", rows: 0..<rows, shareable: 0..<rows)]
        d.forms = [Block.Form("block", steps: [
            .init("pre") { f in
                let n = f.rmsNorm(f.rows("x"), eps: 1e-6)
                f.write("qh", n); f.write("kh", f.gelu(n)); f.write("v", n)
            },
            .init("heads", on: .gpu) { f in f.write("k", f.gelu(f.rows("kh"))) },
            .init("attention", on: .gpu, whole: ["k", "v"], bind: ["o": .rows("attended")]) { f in
                _ = (f.rows("k"), f.rows("v"))
                f.write("o", f.gelu(f.rows("qh")))
            },
            .init("out", bind: ["y": .rows("mid")]) { f in
                let x1 = f.update(f.rows("x"), plus: f.rows("attended"), gate: f.tensor("gate", [1, 1, w]))
                f.write("y", x1); f.write("cqh", f.gelu(x1))
            },
            .init("cross", on: .gpu, bind: ["o": .rows("attended")]) { f in f.write("o", f.gelu(f.rows("cqh"))) },
            .init("crossout", bind: ["x": .rows("mid"), "y": .rows("mid2")]) { f in
                f.write("y", f.update(f.rows("x"), plus: f.rows("attended")))
            },
            .init("ffn", bind: ["x": .rows("mid2")]) { f in
                let x = f.rows("x")
                f.write("y", f.update(x, plus: f.gelu(x)))
            },
        ])]
        return d
    }

    /// An edge that reads `name` (a head reading the block's output).
    static func edge(reading name: String) -> Block.Signature {
        Block.Signature(Aicode.Module(arguments: [(name, Aicode.tensor([1, rows, w], .bf16))]))
    }

    static func fused(_ declared: Block.Declaration, ane: Bool, edges: [Block.Signature] = []) throws
        -> (d: Block.Declaration, fusion: Block.Fusion, dropped: Set<String>, resolver: Block.Resolver) {
        let d = try Block.flowing(declared, files: [])
        let forms = Dictionary(uniqueKeysWithValues: d.forms.map { ($0.name, $0) })
        let resolver = Block.Resolver(d, forms: forms, weights: [:])
        let (fusions, dropped) = try Block.fusing(d, d.used, resolver: resolver, edges: edges, ane: ane)
        return (d, fusions["block"]!, dropped, resolver)
    }

    /// **The cuts**: on the GPU alone, before the step that reads whole what the function wrote (`attention`, `k` and
    /// `v`), nowhere else — `pre` + `heads`, then `attention` to `ffn`; beside the ANE, where the unit changes too.
    @Test func sevenStepsCutWhereARowIsReadWholeAndWhereTheUnitChanges() throws {
        let alone = try Self.fused(Self.declaration(), ane: false).fusion
        #expect(alone.alone == [0..<2, 2..<7] && alone.beside.isEmpty)
        let beside = try Self.fused(Self.declaration(), ane: true).fusion
        #expect(beside.alone == [0..<2, 2..<7])
        #expect(beside.beside == [0..<1, 1..<2, 2..<3, 3..<4, 4..<5, 5..<7])
        // The rule alone, on the declarations: a read whole of what was not written within does not cut — beside the ANE,
        // `a` was written before the function that reads it.
        typealias R = Block.Reach
        let r = [R(inputs: [:], outputs: ["a": [.rows("a", next: false, whole: false)]]),
                 R(inputs: ["k": [.rows("k", next: false, whole: true)]], outputs: ["b": [.rows("b", next: false, whole: false)]]),
                 R(inputs: ["a": [.rows("a", next: false, whole: true)]], outputs: [:])]
        #expect(Block.segments([.either, .either, .either], r, beside: false) == [0..<2, 2..<3])
        #expect(Block.segments([.either, .gpu, .gpu], r, beside: true) == [0..<1, 1..<3])
    }

    /// **What passes within loses its place**: on the GPU alone, `kh`, `attended`, `mid`, `cqh`, `mid2` are written and
    /// read within one function and nowhere else — out of the arena, so of the plan —; `qh`, `v`, `k` cross the cut, the
    /// stream is the stream. Beside the ANE, its functions read and write them on its rows: every one placed.
    @Test func aTensorPassedWithinHasNoPlace() throws {
        let (d, f, dropped, resolver) = try Self.fused(Self.declaration(), ane: false)
        #expect(dropped == ["kh", "attended", "mid", "cqh", "mid2"])
        let forms = Dictionary(uniqueKeysWithValues: d.forms.map { ($0.name, $0) })
        let placed = Set(Block.places(d, forms: forms, signatures: [:], resolver: resolver, unit: nil, dropped: dropped).map(\.name))
        #expect(placed.isDisjoint(with: dropped) && placed.isSuperset(of: ["x#0", "x#1", "qh", "v", "k", "other", "gate"]))
        // The functions' outputs: what a function outside reads, the stream's other buffer.
        #expect(Set(f.fused[0..<2]!.outputs.keys) == ["qh", "v", "k"])
        #expect(Set(f.fused[2..<7]!.outputs.keys) == ["y"] && Set(f.fused[2..<7]!.inputs.keys) == ["x", "qh", "k", "v", "gate"])
        #expect(f.fused[2..<7]!.names[3]["attended"] == .init(argument: nil, identity: "attended"))
        #expect(try Self.fused(Self.declaration(), ane: true).dropped.isEmpty)
    }

    /// **Judged on every call of the form, the edges included**: a group's own `mid` (`M.mid`) passes within as `mid`
    /// does; an edge that reads `mid2` keeps it written; a pass that binds `attended` to another tensor for the steps that
    /// read it makes the value no longer the same in every call — the function cut where it would have been passed
    /// (before `crossout`), and where it would write what it read from the arena (`cross`, over the `attended` that `out`
    /// read).
    @Test func whatPassesIsJudgedOnEveryCall() throws {
        var d = Self.declaration(groups: ["L", "M"])
        d.perRow.append(.init("M.mid", width: Self.w, .bfloat16))
        let (_, f, dropped, _) = try Self.fused(d, ane: false, edges: [Self.edge(reading: "mid2")])
        #expect(f.alone == [0..<2, 2..<7])
        #expect(dropped == ["kh", "attended", "mid", "M.mid", "cqh"])
        #expect(Set(f.fused[2..<7]!.outputs.keys) == ["y", "y@6"])

        let passes = [Block.Pass("p", rows: 0..<Self.rows), Block.Pass("q", rows: 0..<Self.rows, bind: ["attended": .rows("other")])]
        let (_, g, kept, _) = try Self.fused(Self.declaration(passes: passes), ane: false)
        #expect(g.alone == [0..<2, 2..<3, 3..<4, 4..<5, 5..<7])
        #expect(!kept.contains("attended"))
    }
}
