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
                guard let r = readings[key], r >= 0, let ratio = ratio(f.form, over: read), ratio <= Stage.reach else { return nil }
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
