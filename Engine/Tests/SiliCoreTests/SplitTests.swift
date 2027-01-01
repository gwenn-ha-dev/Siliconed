import Foundation
@testable import SiliCore
import Testing

/// **A block's work at every share** (`Stages.Split`), on a form of Flow steps built without Metal: `pre` (either unit's) a
/// product, `cross` the GPU's, `out` (either) two products, over 256 rows shared by units of 64.
@Suite struct Splits {
    static let (rows, w) = (256, 32)

    static func made() throws -> (d: Block.Declaration, fusions: [String: Block.Fusion]) {
        var d = Block.Declaration("split", rows: rows)
        d.emission = .guarded(neural: false)
        d.perRow = [.values("x", width: w, next: "y"), .values("q", width: w), .values("a", width: w)]
        d.tensors = [Stage.Tensor("m", bytes: w * w * 2), Stage.Tensor("n", bytes: w * 2 * w * 2), Stage.Tensor("o", bytes: w * 2 * w * 2)]
        d.groups = [Block.Group("L", form: "block", weights: [])]
        d.cycle = ["L"]
        d.passes = [Block.Pass("p", rows: 0..<rows, shareable: 0..<rows)]
        d.forms = [Block.Form("block", steps: [
            .init("pre") { f in f.write("q", f.gelu(f.rows("x"))) },
            .init("cross", on: .gpu, whole: ["q"]) { f in f.write("a", f.gelu(f.rows("q"))) },
            .init("out") { f in f.write("y", f.update(f.rows("x"), plus: f.rows("a"))) },
        ])]
        let flowed = try Block.flowing(d, files: [])
        let resolver = Block.Resolver(flowed, forms: Dictionary(uniqueKeysWithValues: flowed.forms.map { ($0.name, $0) }), weights: [:])
        return (flowed, try Block.fusing(flowed, flowed.used, resolver: resolver, edges: [], ane: true).fusions)
    }

    /// Every share of whole units that leaves the GPU rows, each in the calls `run` makes: at none, every line the GPU's
    /// own; at a share, the ANE's rows and the GPU's past them, in their phases.
    @Test func everyShareIsLaidAsTheBlockRunsIt() throws {
        let (d, fusions) = try Self.made()
        let s = try #require(Block.split(d, fusions: fusions, turns: [.init(form: "block", pass: "p"): 6], unit: 64, rows: 128, cut: nil, apart: [:]))
        #expect(s.shares.count == 4 && s.unit == 64 && s.rows == 128)
        #expect(s.shares.allSatisfy { $0.count == 1 && $0[0].runs == 6 })
        #expect(s.shares[0][0].lines.allSatisfy { $0.kind == .fixed && !$0.first && $0.rows == Self.rows })
        for n in 1..<4 {
            let lines = s.shares[n][0].lines
            #expect(lines.filter { $0.kind == .neural }.map { [$0.phase, $0.rows] } == [[0, n * 64], [1, n * 64]])
            #expect(lines.filter { $0.kind == .past }.map { [$0.phase, $0.rows] } == [[0, Self.rows - n * 64], [1, Self.rows - n * 64]])
            #expect(lines.filter { $0.kind == .fixed }.reduce(0) { $0 + $1.rows } == Self.rows)
        }
    }

    static func product(_ rows: Int, _ k: Int, _ n: Int, neural: Bool = false) -> Ceiling.Operation {
        .init(CeilingTests.work(.product, [1, rows, k, n], [.f16, .f16], flops: 2 * rows * k * n), neural: neural)
    }
    static func line(_ kind: Block.Timed.Kind, phase: Int, _ rows: Int, _ operations: [Ceiling.Operation], first: Bool = false) -> Stages.Split.Line {
        .init(kind: kind, step: "\(kind) \(phase)", phase: phase, rows: rows, first: first, operations: operations.map { .init(operation: $0, runs: 1) })
    }

    /// The same product shared is timed beside itself; one the other unit lacks, beside its heaviest of the phase; a step of
    /// the GPU's, and a phase of one unit, alone.
    @Test func anOperationIsTimedBesideItsOwnProduct() {
        let (a, b, turned) = (Self.product(192, 32, 64), Self.product(192, 64, 32), Self.product(192, 256, 256))
        let (na, nb) = (Self.product(64, 32, 64, neural: true), Self.product(64, 64, 32, neural: true)), step = Self.product(256, 8, 8)
        let lines = Stages.Split.paired([Self.line(.neural, phase: 0, 64, [na, nb]), Self.line(.past, phase: 0, 192, [a, b, turned]),
                                         Self.line(.fixed, phase: 0, 256, [step]), Self.line(.past, phase: 1, 192, [a])])
        #expect(lines[0].operations.map(\.operation.beside) == [a, b])
        #expect(Array(lines[1].operations.map(\.operation.beside).prefix(2)) == [na, nb] && lines[1].operations[2].operation.beside != nil)
        #expect(lines[2].operations[0].operation == step && lines[3].operations[0].operation == a)
        #expect(a.beside(na).key == "\(a.key) beside \(na.key)" && a.beside(na) != a && a.beside(na).alone.beside == na)
    }

    /// The seconds of a share, by hand: each phase the longer of its two units, the GPU's step between them; the share that
    /// ends first, and nothing told where an operation is not timed.
    @Test func theBestShareIsTheOneThatEndsFirst() throws {
        let whole = Self.product(256, 32, 64), edge = Self.product(1, 32, 32), step = Self.product(256, 8, 8)
        func share(_ n: Int) -> [Stages.Split.Turn] {
            guard n > 0 else { return [.init(runs: 10, lines: [Self.line(.fixed, phase: 0, 256, [whole, step])])] }
            return [.init(runs: 10, lines: Stages.Split.paired([
                .init(kind: .neural, step: "s", phase: 0, rows: n * 64, first: false, operations: [.init(operation: Self.product(64, 32, 64, neural: true), runs: n)]),
                Self.line(.past, phase: 0, 256 - n * 64, [Self.product(256 - n * 64, 32, 64)]), Self.line(.fixed, phase: 0, 256, [step]),
            ]))]
        }
        let s = Stages.Split(unit: 64, rows: 64, shares: (0..<4).map(share), apart: [.init(operation: edge, runs: 2)])
        var alone = [whole.key: 1.0, step.key: 0.25, edge.key: 0.5]
        for (n, gpu) in [(1, 0.8), (2, 0.55), (3, 0.3)] {
            let g = Self.product(256 - n * 64, 32, 64), a = Self.product(64, 32, 64, neural: true)
            (alone[g.beside(a).key], alone[a.beside(g).key]) = (gpu, 0.3)
        }
        let seconds = (0..<4).map { s.seconds(units: $0, alone: alone) }
        for (got, want) in zip(seconds, [1 + 12.5, 1 + 10.5, 1 + 8.5, 1 + 11.5]) { #expect(abs(try #require(got) - want) < 1e-9) }
        #expect(s.best(alone: alone).map { $0.rows } == 128)
        #expect(s.seconds(units: 4, alone: alone) == nil)
        #expect(Set(s.operations.map(\.key)) == Set(alone.keys))
        alone[step.key] = nil
        #expect(s.best(alone: alone) == nil)
        #expect(try JSONDecoder().decode(Stages.Split.self, from: JSONEncoder().encode(s)) == s)
    }
}
