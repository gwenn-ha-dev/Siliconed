import Foundation

extension Block {
    /// **What the share's following decides from, and nothing else**: the cycles' calls smoothed, the noise and the cost
    /// of a move, the share of none's visit, κ, the cycles left. No unit, no function, no clock — the block carries out
    /// what it answers (`Ask`) and tells it back —, so that a test plays the whole algorithm against simulated units
    /// (`CourseSimulationTests`) and what runs is that algorithm, not a copy of it.
    struct Course {
        let unit: Int, shareable: Int
        /// The ANE's units now (0: the GPU alone).
        var units: Int
        /// The cycles its client said are left (`Block.expect`).
        var left: Int?
        var observation = Observation()
        var smoothed: [[Timed]] = []
        var smoothedAt: Int?
        /// The ANE's rate against the GPU's, smoothed.
        var ratio: Double?
        /// The share of none under way (`Block.zero`).
        var zero: Zero?
        /// κ for this block (`Block.alone`).
        var alone: Double?
        var zeroVisited = false
        var rejudge: Bool
        /// **The share of none held** (`rest`): the ANE's rows to visit again, the cycles between two visits, those run at
        /// none since the last; read at none alone. Nil: none judged yet — a block opened at none has no share to visit.
        var none: None?
        struct None: Equatable { var rows: Int, interval: Int, waited = 0 }
        /// **A share visited from none** (`decide`): the seconds of the cycle at none it is weighed against.
        var revisited: (none: None, seconds: Double)?
        /// **The cycles at none before its share is visited again**, doubled at each visit lost. Against the simulated
        /// units (`CourseSimulationTests`), a visit lost costs a slow ANE two moves and two cycles, 1.56 cycles at none: 3.9 %
        /// of 40, where its bar leaves 4.2. By 8, the visits fall 8, then 16 cycles after the return: one in 40 cycles, a
        /// second only where 16 are left; by 6, two in 40.
        static let firstInterval = 8
        /// The counts of units that hold under B (`Block.admit`); nil, not weighed yet.
        var admitted: Set<Int>?

        init(unit: Int, shareable: Int, units: Int, alone: Double? = nil, rejudge: Bool = false, left: Int? = nil) {
            (self.unit, self.shareable, self.units, self.alone, self.rejudge, self.left) = (unit, shareable, units, alone, rejudge, left)
        }

        /// What the block is asked to do at a cycle's first group.
        enum Ask: Equatable {
            /// The share moved to `units` units.
            case move(units: Int)
            /// The share of none visited from `rows` rows, the cycle left having taken `seconds`: moved to 0 rows, not kept
            /// (`Block.visitZero`); once moved, `visiting` is told back.
            case visit(rows: Int, seconds: Double)
            /// The share visited from none: moved to `units` units, not kept; once moved, `revisiting` is told back, or
            /// `refused`.
            case revisit(units: Int, seconds: Double)
            /// The share visited from none won, and is the best: kept where it is.
            case keep
        }

        /// Whether a cycle's start has something to decide: a share, a visit of none, or none to leave.
        var follows: Bool { units > 0 || zero != nil || none != nil }

        /// **A cycle at none, held**: its share visited again once `interval` cycles ran there, where as many are left — a
        /// visit is looked for as long as it has to pay itself back, and a run about to end makes none.
        mutating func rest(last: Observed) -> Ask? {
            guard var n = none else { return nil }
            n.waited += 1
            none = n
            guard last.warm, n.waited >= n.interval, left ?? 1 >= n.interval else { return nil }
            return .revisit(units: n.rows / unit, seconds: last.seconds)
        }

        /// The share visited from none moved to, the cycle at none having taken `seconds`.
        mutating func revisiting(seconds: Double) {
            guard let n = none else { return }
            (none, revisited) = (nil, (n, seconds))
        }

        /// The visit refused under B: one lost.
        mutating func refused() { none = none.map { None(rows: $0.rows, interval: 2 * $0.interval) } }

        /// **A warm cycle at the share visited from none taken `seconds`**, its calls smoothed: weighed as the visit of none
        /// is (`weigh`), none against the best share the curve predicts. Won, the share moves to that best, and none is
        /// predicted again as from any share (`zeroVisited`): an ANE that slows again is left again. Lost, back to none
        /// where that pays, the next visit twice as far; where it does not, the share stays, none still what is kept.
        private mutating func judge(revisit r: (none: None, seconds: Double), seconds: Double) -> Ask? {
            (revisited, zeroVisited) = (nil, false)
            let (_, target) = weigh(zero: r.seconds, share: units * unit, seconds)
            if none(r.seconds, holdsAgainst: target.seconds) {
                none = None(rows: target.rows, interval: 2 * r.none.interval)
                return pays(seconds - r.seconds) ? .move(units: 0) : nil
            }
            if target.rows != units * unit, pays(seconds - target.seconds) { return .move(units: target.rows / unit) }
            return .keep
        }

        /// **A cycle observed**, at the next one's start: whether its calls ran the same functions as the cycle before's
        /// (`smooth`'s `continues`).
        mutating func observe(_ cycle: Observed?) -> Bool {
            let continues = cycle?.warm == true && observation.previous?.warm == true
            if let cycle { observation.observe(cycle) }
            return continues
        }

        /// **The cycle at 0 rows, followed** (`Block.probe`): the first is dropped, the second measured, a third where a loss has no noise to be read by — the share it
        /// goes back to, if any, is `judge`'s.
        mutating func probe(last: Double) -> Judgment? {
            switch zero {
            case .cold(let rows, let seconds)?:
                zero = .measured(rows: rows, seconds: seconds)
                return nil
            case .measured(let rows, let seconds)?:
                // Lost, with no noise measured yet to tell a tie by: one more cycle at none, warm after a warm one, gives it.
                if observation.noise == nil, left ?? 1 > 1, last > weigh(zero: last, share: rows, seconds).target.seconds { return nil }
                return judge(at: last, share: rows, seconds)
            case nil: return nil
            }
        }

        /// The cycle at 0 rows judged: κ measured, the share the block keeps for the next openings, the share to go back
        /// to where it pays.
        struct Judgment {
            var alone: Double?
            /// The ANE's rows kept (0: none won).
            var rows: Int
            var back: Int?
        }

        /// **A warm cycle at 0 rows taken `zero` seconds**, against `seconds` at `share` rows (`Block.zeroMeasured`).
        mutating func judge(at zero: Double, share rows: Int, _ seconds: Double) -> Judgment {
            self.zero = nil
            let (measured, target) = weigh(zero: zero, share: rows, seconds)
            let wins = none(zero, holdsAgainst: target.seconds)
            let back = wins || !pays(zero - target.seconds) ? nil : target.rows
            // Read at none alone: held too where a share is to go back to, whose move may be refused under B.
            none = None(rows: target.rows, interval: Self.firstInterval)
            return Judgment(alone: measured, rows: wins ? 0 : rows, back: back)
        }

        /// κ from a cycle at none that took `zero` seconds and the smoothed calls, this block's from now on; what none is
        /// weighed against (`Block.zeroTarget`), the cycle at `rows` rows having taken `seconds`.
        private mutating func weigh(zero: Double, share rows: Int, _ seconds: Double) -> (alone: Double?, target: (seconds: Double, rows: Int)) {
            let measured = smoothedAt.flatMap { Block.aloneRate(smoothed, measured: $0, zero: zero) }
            if let measured { alone = measured }
            return (measured, smoothedAt.map { Block.zeroTarget(smoothed, measured: $0, seconds: seconds, unit: unit, shareable: shareable,
                                                                admitted: admitted ?? []) } ?? (seconds: seconds, rows: rows))
        }

        /// **A warm cycle's calls smoothed into the block's** (`Block.smooth`), at the share they ran at.
        mutating func smooth(_ cycle: [[Timed]], at a0: Int, continues: Bool) {
            let records = cycle.map(Timed.summed)
            var ane = (flops: 0, seconds: 0.0), gpu = (flops: 0, seconds: 0.0)
            for t in records.joined() {
                switch t.kind {
                case .neural: ane = (ane.flops + t.flops, ane.seconds + t.seconds)
                case .past: gpu = (gpu.flops + t.flops, gpu.seconds + t.seconds)
                case .fixed: break
                }
            }
            if ane.seconds > 0, gpu.seconds > 0, gpu.flops > 0 {
                ratio = Block.smoothing(ratio, (Double(ane.flops) / ane.seconds) / (Double(gpu.flops) / gpu.seconds))
            }
            (smoothed, smoothedAt) = (Block.smoothed(smoothed, records, continues: continues), a0)
        }

        /// **Whether none, a cycle of `zero` seconds, holds against a share's of `seconds`**: a tie is none's. A share keeps a
        /// copy of its weights and writes it again at every cycle, the ANE beside the GPU: it stays where it gains more than the
        /// noise between two warm cycles.
        private func none(_ zero: Double, holdsAgainst seconds: Double) -> Bool { seconds - zero >= -(observation.noise ?? 0) }

        func pays(_ gain: Double) -> Bool { Block.pays(gain, noise: observation.noise, cost: observation.cost, left: left) }

        /// **The share to move to, or the share of none to visit**, from a warm cycle smoothed (`Block.rebalance`): the
        /// share predicted to finish first among those admitted, where it gains more than the noise and pays its move; else
        /// the share of none where predicted the fastest and the move pays. A share visited from none is judged first.
        /// `last`: the cycle before's seconds.
        mutating func decide(last: Double?) -> Ask? {
            if let r = revisited, let last { return judge(revisit: r, seconds: last) }
            let a0 = units * unit
            func predicted(_ u: Int) -> Double { Block.predicted(smoothed, measured: a0, rows: u * unit, unit: unit) }
            let top = Block.bestShare(smoothed, measured: a0, unit: unit, shareable: shareable, admitted: admitted ?? [])
            let best = top.rows / unit
            if best != units && pays(predicted(units) - predicted(best)) { return .move(units: best) }
            if let last, shouldVisitZero(last: last, best: top) {
                (zeroVisited, rejudge) = (true, false)
                return .visit(rows: units * unit, seconds: last)
            }
            return nil
        }

        /// **Whether the share of none is predicted the fastest** (`Block.zeroAgainstBest`), once a block, or to be
        /// judged again at this height (`rejudge`), where the two cycles at none and the start that judges them are left: a
        /// run too short would visit it every time and keep nothing.
        private func shouldVisitZero(last: Double, best top: (seconds: Double, rows: Int)) -> Bool {
            guard !zeroVisited, let at = smoothedAt, left ?? 3 >= 3 else { return false }
            if rejudge { return true }
            let (zero, best) = Block.zeroAgainstBest(smoothed, measured: at, seconds: last, unit: unit, shareable: shareable,
                                                     admitted: admitted ?? [], alone: alone, best: top)
            return zero < best && pays(last - zero)
        }
    }
}
