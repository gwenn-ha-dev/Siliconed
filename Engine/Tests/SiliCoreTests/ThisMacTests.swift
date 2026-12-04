import Foundation
@testable import SiliCore
import Testing

extension ThisMac {
    /// Readings written by hand, each −1 `engine`'s mark, each beside its extent where one is given.
    static func written(_ readings: [String: Int], extents: [String: Stage.Extent] = [:], engine: String = ThisMac.engine) -> ThisMac {
        var m = ThisMac()
        for (key, r) in readings {
            if r == -1 { m.fuse(key, engine: engine) }
            m.keep(reading: max(r, 0), under: key, extent: extents[key], engine: engine)
        }
        return m
    }
}

/// **The file within its bound** (`ThisMac.bounded`): what goes past it, in which order, and what never goes.
@Suite struct ThisMacBound {
    /// A stage read on `day` (nil: never since written), its extent of `values` elements.
    static func stage(_ m: inout ThisMac, _ key: String, read day: Int?, values: Int = 8) {
        m.keep(reading: 1 << 20, under: key, extent: Stage.Extent(lines: ["f"], elements: Dictionary(uniqueKeysWithValues: (0..<values).map { ("e\($0)", $0 + 1) })))
        if let day { _ = m.date([ThisMac.Noted(kind: .stage, key: key): day]) }
    }

    /// **Past the bound, the records go in order**: another engine's mark first, then what was never read since it was
    /// written, then the least recently read, a block's share and a form's ratio as a stage's; this engine's mark, and the
    /// capacities, never.
    @Test func theRecordsGoInOrder() throws {
        var m = ThisMac()
        Self.stage(&m, "stage read last", read: 20261203)
        Self.stage(&m, "stage read first", read: 20261201)
        Self.stage(&m, "stage never read", read: nil)
        m.fuse("stage another's mark", engine: "another engine")
        m.fuse("stage this mark")
        m.keep(flight: ThisMac.Flight(rows: 1024, cut: nil), under: "block b")
        _ = m.date([ThisMac.Noted(kind: .block, key: "block b"): 20261202])
        m.capacities = ["codes": ThisMac.Capacity(ratio: 0.37)]
        var gone: [String] = []
        for _ in 0..<6 {
            let before = Set(m.stages.keys).union(m.blocks.keys)
            _ = try m.bounded(cap: try ThisMac.encoded(m).count - 1)
            gone += before.subtracting(Set(m.stages.keys).union(m.blocks.keys)).sorted()
        }
        #expect(gone == ["stage another's mark", "stage never read", "stage read first", "block b", "stage read last"])
        #expect(Array(m.stages.keys) == ["stage this mark"] && m.capacities["codes"]?.ratio == 0.37)
    }

    /// **The bound holds**: a file grown past it keeps the most recently read, encoded within it, and reads back the
    /// same; within it, nothing goes.
    @Test func theBoundHolds() throws {
        var m = ThisMac()
        for i in 0..<3000 { Self.stage(&m, "stage \(i)", read: 20260101 + i % 300, values: 40) }
        let all = m
        #expect(try ThisMac.encoded(m).count > ThisMac.cap)
        let data = try m.bounded()
        let encoded = try ThisMac.encoded(m)
        #expect(data.count <= ThisMac.cap && data == encoded)
        #expect(try ThisMac.from(data) == m)
        let kept = m.stages.values.compactMap(\.read), gone = all.stages.filter { m.stages[$0.key] == nil }.values.compactMap(\.read)
        #expect(!gone.isEmpty && kept.min()! >= gone.max()!)
        var within = m
        _ = try within.bounded()
        #expect(within == m)
    }

    /// **A key read is dated by that day, never back**; a key never read stays undated; a key read before its record
    /// exists is not dated, and waits for it.
    @Test func aKeyReadIsDated() {
        var m = ThisMac()
        Self.stage(&m, "stage a", read: nil)
        Self.stage(&m, "stage b", read: nil)
        let read = [ThisMac.Noted(kind: .stage, key: "stage a"): 20261204, ThisMac.Noted(kind: .stage, key: "stage none"): 20261204]
        #expect(m.date(read) == [ThisMac.Noted(kind: .stage, key: "stage a")])
        #expect(m.stages["stage a"]?.read == 20261204 && m.stages["stage b"]?.read == nil)
        _ = m.date([ThisMac.Noted(kind: .stage, key: "stage a"): 20261130])
        #expect(m.stages["stage a"]?.read == 20261204)
    }

    /// **The day** as a record holds it: year, month, day as one number, in order.
    @Test func theDayIsOneNumber() {
        let c = DateComponents(calendar: Calendar(identifier: .gregorian), year: 2026, month: 12, day: 4, hour: 12)
        #expect(ThisMac.day(c.date!) == 20261204)
    }
}

/// **The estimates as they were before the extents lost their names** (`Stage.estimates`): every kept extent looked
/// at, the names compared; on the same readings, the same estimates.
@Suite struct ThisMacEstimates {
    /// A form as written before: its lines' digests and its elements by name.
    struct Before { let lines: [String], elements: [String: Int] }

    static func ratio(_ e: Before, over read: Before) -> Double? {
        guard Set(e.lines).isSubset(of: read.lines), Set(e.elements.keys) == Set(read.elements.keys),
              read.elements.values.allSatisfy({ $0 > 0 }) else { return nil }
        return e.elements.map { Double($0.value) / Double(read.elements[$0.key]!) }.max() ?? 1
    }

    static func estimates(_ forms: [(key: String, form: Before)], readings: [String: Int], kept: [String: Before]) -> [Stage.Estimate] {
        forms.map { f in
            if let r = readings[f.key] { return r == -1 ? .fused : .read(r) }
            let bounds = kept.compactMap { key, read -> (bytes: Int, capped: Int)? in
                guard let r = readings[key], r >= 0, let ratio = ratio(f.form, over: read) else { return nil }
                return (Int((Double(r) * max(ratio, 1) * Stage.swing).rounded(.up)) + Stage.margin, ratio < 1 ? 1 : 0)
            }
            guard let least = bounds.min(by: { ($0.bytes, $0.capped) < ($1.bytes, $1.capped) }) else { return .unknown }
            return least.capped == 1 ? .capped(least.bytes) : .scaled(least.bytes)
        }
    }

    /// Three kin by their names, lines among three, elements and readings drawn (a few −1, a few nothing), 40 draws.
    @Test func theEstimatesAreTheSameAsBefore() {
        var seed: UInt64 = 0x5EED
        func draw(_ n: Int) -> Int {
            seed = seed &* 6364136223846793005 &+ 1442695040888963407
            return Int((seed >> 33) % UInt64(n))
        }
        let kins = [["a results", "a largest"], ["b x", "b y", "b z"], ["c"]], lines = ["f", "g", "h"]
        var met = Set<String>()
        for _ in 0..<40 {
            var forms: [(key: String, form: Before)] = [], readings: [String: Int] = [:]
            for i in 0..<24 {
                let names = kins[draw(kins.count)]
                let own = (0..<(1 + draw(3))).map { _ in lines[draw(lines.count)] }
                let form = Before(lines: Array(Set(own.map { Block.digest(Data($0.utf8)) })).sorted(),
                                  elements: Dictionary(uniqueKeysWithValues: names.map { ($0, draw(5) * 1000 + draw(1000)) }))
                forms.append(("stage \(i)", form))
                switch draw(6) {
                case 0: readings["stage \(i)"] = -1
                case 1, 2: break
                default: readings["stage \(i)"] = (1 + draw(500)) << 20
                }
            }
            let kept = Dictionary(uniqueKeysWithValues: forms.filter { readings[$0.key] != nil }.map { ($0.key, $0.form) })
            let extents = forms.map { ($0.key, Stage.Extent(lines: $0.form.lines, elements: $0.form.elements)) }
            let m = ThisMac.written(readings, extents: Dictionary(uniqueKeysWithValues: extents.filter { readings[$0.0] != nil }.map { ($0.0, $0.1) }))
            let now = Stage.estimates(extents: extents.map { ($0.0, Optional($0.1)) }, measured: m)
            #expect(now == Self.estimates(forms, readings: readings, kept: kept))
            for e in now { met.insert(String("\(e)".prefix { $0 != "(" })) }
        }
        #expect(met == ["read", "scaled", "capped", "unknown", "fused"], "every estimate met")
    }
}
