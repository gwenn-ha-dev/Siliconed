import Foundation

extension Block {
    /// **What a block's run measured of its share's curve** (`ThisMac.curves`): its calls' seconds at the share they were last
    /// smoothed at, each unit's by step — what `predicted` traces the cycle at every share from, none included with κ. The
    /// next opening takes its share from these, not from where the run before ended: a run whose ANE was held by something
    /// else is one curve among the others.
    struct Curve: Codable, Sendable, Equatable {
        /// A step's calls in a group, summed (`Timed.summed`).
        struct Call: Codable, Sendable, Equatable {
            var kind: Timed.Kind, step: String, phase: Int, rows: Int, seconds: Double, first: Bool
        }
        /// A group's calls, the mean of the `count` groups of the same steps.
        struct Group: Codable, Sendable, Equatable { var calls: [Call], count: Int }

        var groups: [Group]
        /// The ANE's rows the calls ran at, its unit, the tallest call (`Block.cut`; nil, a call a pass).
        var rows: Int, unit: Int, cut: Int?
        /// The counts of units that held under B (`Course.admitted`); nil, not weighed.
        var admitted: [Int]?
        /// The block's arithmetic, the ANE's rate against the GPU's beside it, when it was kept (seconds since 1970): what
        /// tells a block at none whether the ANE changed (`ThisMac.change`).
        var arithmetic: String, ratio: Double, at: Double
        /// The ANE's rows the run opened and ended at: posted, read by no plan.
        var opened: Int, ended: Int

        /// What `c` measured; nil, no warm cycle at a share.
        init?(_ c: Course, cut: Int?, arithmetic: String, opened: Int, at: Double = Date().timeIntervalSince1970) {
            guard let rows = c.smoothedAt, rows > 0, let ratio = c.ratio, ratio > 0, !c.smoothed.isEmpty else { return nil }
            var order: [[String]] = [], alike: [[String]: Group] = [:]
            for record in c.smoothed {
                let calls = Timed.summed(record).map { Call(kind: $0.kind, step: $0.step, phase: $0.phase, rows: $0.rows, seconds: $0.seconds, first: $0.first) }
                let shape = calls.map { "\($0.kind) \($0.step) \($0.phase) \($0.rows) \($0.first)" }
                if var g = alike[shape] {
                    for i in calls.indices { g.calls[i].seconds += calls[i].seconds }
                    g.count += 1
                    alike[shape] = g
                } else {
                    order.append(shape)
                    alike[shape] = Group(calls: calls, count: 1)
                }
            }
            groups = order.map { shape in
                var g = alike[shape]!
                for i in g.calls.indices { g.calls[i].seconds /= Double(g.count) }
                return g
            }
            (self.rows, unit, self.cut, admitted) = (rows, c.unit, cut, c.admitted?.sorted())
            (self.arithmetic, self.ratio, self.at, self.opened, ended) = (arithmetic, ratio, at, opened, c.units * c.unit)
        }

        /// **A cycle's seconds at `a` ANE rows** (`predicted`), the ANE's scaled by `neural`.
        func seconds(_ a: Int, alone: Double?, neural: Double = 1) -> Double {
            groups.reduce(0) { sum, g in
                let calls = g.calls.map { Timed(kind: $0.kind, step: $0.step, phase: $0.phase, rows: $0.rows, seconds: $0.seconds, first: $0.first) }
                return sum + Double(g.count) * Block.predicted([calls], measured: rows, rows: a, unit: unit, neural: neural, alone: alone ?? 1)
            }
        }

        /// **Two shares within this are one**: the one that gives the ANE less is taken, it keeps no copy of the weights
        /// at none and a smaller one below.
        static let tie = 0.02

        /// **The units a block opens at from the curves kept**: the middle curve's fastest share, none among them where κ is
        /// known — the curves ordered by what their best share gains over none, of two in the middle the one that gains
        /// more: a block left at none measures nothing more, so a doubt is the ANE's. Nil, nothing to say.
        static func fastest(_ curves: [Curve], shareable: Int, alone: Double?, neural: (Curve) -> Double = { _ in 1 }) -> Int? {
            guard let last = curves.last else { return nil }
            let unit = last.unit, held = last.admitted.map(Set.init)
            let some = (1..<max(shareable / unit, 2)).filter { held?.contains($0) ?? true }
            guard !some.isEmpty else { return nil }
            let traced = curves.filter { $0.unit == unit }.map { c in
                let n = neural(c), zero = c.seconds(0, alone: alone, neural: n), shares = some.map { ($0, c.seconds($0 * unit, alone: alone, neural: n)) }
                return (gain: 1 - shares.map(\.1).min()! / zero, seconds: (alone == nil ? [] : [(0, zero)]) + shares)
            }.sorted { $0.gain > $1.gain }
            let middle = traced[(traced.count - 1) / 2].seconds, least = middle.map(\.1).min()!
            return middle.first { $0.1 <= least * (1 + tie) }!.0
        }
    }

    /// **The units a block of `key` opens at on this Mac** (`share`): what its curves say (`Curve.fastest`); where they say
    /// none, once more with the ANE as another block of its arithmetic found it since (`ThisMac.change`) — a block at none
    /// measures no ANE itself, and one that recovered is not found by visiting it. Nil: never measured here.
    static func openingUnits(key: String, arithmetic: String, shareable: Int, measured: ThisMac) -> Int? {
        let curves = measured.curves[key] ?? []
        let alone = alone(own: measured.alones[key], arithmetic: measured.capacities[arithmetic]?.alone)
        let units = Curve.fastest(curves, shareable: shareable, alone: alone)
        guard units == 0, let change = measured.change(of: arithmetic, since: key) else { return units }
        return Curve.fastest(curves, shareable: shareable, alone: alone, neural: change)
    }
}
