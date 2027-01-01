import Foundation
import Testing
@testable import SiliCore

/// A curve measured at `rows` ANE rows of `shareable`: the GPU at 1 ms a row, the ANE at `ratio` times its rate.
func curve(_ rows: Int, unit: Int = 512, shareable: Int = 4096, cut: Int? = nil, ratio: Double = 1, admitted: Set<Int>? = nil,
           arithmetic: String = "codes", opened: Int? = nil, at: Double = 0) -> Block.Curve {
    var c = Block.Course(unit: unit, shareable: shareable, units: rows / unit)
    c.admitted = admitted
    c.smooth([[.init(kind: .neural, step: "m", phase: 0, rows: rows, seconds: Double(rows) * 1e-3 / ratio, flops: rows),
               .init(kind: .past, step: "m", phase: 0, rows: shareable - rows, seconds: Double(shareable - rows) * 1e-3, flops: shareable - rows)]],
             at: rows, continues: false)
    return Block.Curve(c, cut: cut, arithmetic: arithmetic, opened: opened ?? rows, at: at)!
}

/// **The share an opening takes from the curves kept** (`Block.openingUnits`).
@Suite struct CurveTests {
    static func units(_ curves: [Block.Curve], alone: Double? = 1.3, others: [Block.Curve] = []) -> Int? {
        var m = ThisMac()
        for c in curves { m.keep(curve: c, under: "block") }
        for c in others { m.keep(curve: c, under: "other") }
        if let alone { m.keep(alone: alone, under: "block") }
        return Block.openingUnits(key: "block", arithmetic: "codes", shareable: 4096, measured: m)
    }

    /// Never measured, nothing said; none only where κ is known.
    @Test func noneIsPredictedNotGuessed() {
        #expect(Self.units([]) == nil)
        #expect(Self.units([curve(2048)]) == 4)
        #expect(Self.units([curve(512, ratio: 0.05)]) == 0)
        #expect(Self.units([curve(512, ratio: 0.05)], alone: nil) == 1)
    }

    /// A share B refused is not opened at.
    @Test func aShareRefusedIsNotOpenedAt() { #expect(Self.units([curve(512, admitted: [1, 2])]) == 2) }

    /// At none, another block's ANE measured since counts against what that block measured before; not one of another
    /// arithmetic, nor one measured before.
    @Test func aBlockAtNoneIsToldByAnother() {
        let slow = [curve(512, ratio: 0.05, at: 10)]
        #expect(Self.units(slow, others: [curve(512, ratio: 0.05, at: 5), curve(512, ratio: 1, at: 11)]) == 4)
        #expect(Self.units(slow, others: [curve(512, ratio: 1, at: 5), curve(512, ratio: 1, at: 11)]) == 0)
        #expect(Self.units(slow, others: [curve(512, ratio: 1, at: 5)]) == 0)
        #expect(Self.units(slow, others: [curve(512, ratio: 1, arithmetic: "f16", at: 11)]) == 0)
    }

    /// The groups of the same steps are kept as one, and the cycle predicted from them is the one of all of them.
    @Test func alikeGroupsAreOne() {
        func group(_ s: Double, step: String = "m") -> [Block.Timed] {
            [.init(kind: .neural, step: step, phase: 0, rows: 1024, seconds: s, flops: 1024), .init(kind: .past, step: step, phase: 0, rows: 3072, seconds: 3 * s, flops: 3072)]
        }
        var c = Block.Course(unit: 512, shareable: 4096, units: 2)
        let records = [group(1), group(1.2), group(0.5, step: "n"), group(0.8)]
        c.smooth(records, at: 1024, continues: false)
        let kept = Block.Curve(c, cut: nil, arithmetic: "codes", opened: 1024)!
        #expect(kept.groups.map(\.count) == [3, 1])
        for a in [0, 512, 2048] { #expect(abs(kept.seconds(a, alone: 1.3) - Block.predicted(records, measured: 1024, rows: a, unit: 512, alone: 1.3)) < 1e-9) }
    }
}
