import Testing
@testable import SiliCore

/// **The share of the ANE followed against simulated units**: the block's own decisions (`Block.Course`) played cycle by
/// cycle against a world whose truth the algorithm only sees through its calls and its cycles' seconds — noisy, drifting,
/// each move costing a load and a cold cycle —, and its time compared with the best share known at every cycle, brute
/// forced. Pure: no GPU, no ANE, no clock. The bars were written before the first run (the card
/// `part-en-simulation`); what a world makes them fail becomes an element, not a bar moved.
@Suite struct CourseSimulationTests {
    typealias C = Block.Timed

    /// The units' truth. The ANE a row takes `rn`, the GPU beside it `rg` (more as the ANE takes rows, `contention`), the
    /// GPU alone `1 / kappa` of that; a cycle adds its `serial` steps and, with the ANE in it, `overhead`.
    struct World {
        var rows = 4096, unit = 512
        var serial = 0.2, overhead = 0.03
        var rg = 1.0e-3, rn: Double, kappa: Double
        init(rn: Double, kappa: Double) { (self.rn, self.kappa) = (rn, kappa) }
        var contention = 0.0
        /// Noise: each cycle's seconds scaled by 1 ± this, uniformly.
        var noise = 0.0
        /// From cycle `at`, the GPU's and the ANE's seconds a row scaled (heat, battery, another process).
        var drift: (at: Int, gpu: Double, ane: Double)?
        /// The cycle the drift ends at; nil, never.
        var driftEnds: Int?
        /// What a move loads, and what the cycle after it adds (its calls carry the specialization).
        var load = 0.3, cold = 0.4

        func scale(_ k: Int) -> (gpu: Double, ane: Double) {
            guard let d = drift, k >= d.at, k < driftEnds ?? .max else { return (1, 1) }
            return (d.gpu, d.ane)
        }

        /// The ANE's and the GPU's seconds at `a` ANE rows in cycle `k`.
        func units(_ a: Int, _ k: Int) -> (ane: Double, gpu: Double) {
            let s = scale(k)
            let ane = Double(a) * rn * s.ane
            let gpu = Double(rows - a) * rg * s.gpu * (1 + contention * Double(a) / Double(rows))
            return (ane, gpu)
        }

        /// The cycle's seconds at `a` rows, noiseless.
        func seconds(_ a: Int, _ k: Int) -> Double {
            if a == 0 { return serial + Double(rows) * rg * scale(k).gpu / kappa }
            let u = units(a, k)
            return serial + max(u.ane, u.gpu) + overhead
        }

        /// The calls of a cycle at `a > 0` rows, as the block times them.
        func calls(_ a: Int, _ k: Int, noise f: Double) -> [[C]] {
            let u = units(a, k), flop = 1000
            return [[C(kind: .neural, step: "m", phase: 0, rows: a, seconds: u.ane * f, flops: a * flop),
                     C(kind: .past, step: "m", phase: 0, rows: rows - a, seconds: u.gpu * f, flops: (rows - a) * flop),
                     C(kind: .fixed, step: "s", phase: 1, rows: rows, seconds: serial * f)]]
        }

        /// The best share at cycle `k`, none included, brute forced.
        func best(_ k: Int) -> (rows: Int, seconds: Double) {
            (stride(from: 0, to: rows, by: unit).map { ($0, seconds($0, k)) }).min { $0.1 < $1.1 }!
        }
    }

    struct Played {
        var total = 0.0, oracle = 0.0, stay = 0.0
        var shares: [Int] = [], gaps: [Double] = []
        var moves = 0, visits = 0
        /// The cycles that visited a share from none.
        var revisits: [Int] = []
        /// What the run knew at its end.
        var course: Block.Course?
        /// The mean of the last `n` cycles' noiseless seconds over the best's.
        func tail(_ n: Int) -> Double { gaps.suffix(n).reduce(0, +) / Double(min(n, gaps.count)) }
    }

    /// A deterministic generator of noise.
    struct Dice {
        var state: UInt64 = 0x9E3779B97F4A7C15
        mutating func next() -> Double {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Double(state >> 11) / Double(1 << 53) * 2 - 1
        }
    }

    /// **The algorithm played** over `n` cycles from `start` units, as `Block.rebalance` carries it out.
    static func play(_ w: World, start: Int, cycles n: Int, left: Bool = true, alone: Double? = nil, seed: UInt64 = 0) -> Played {
        var course = Block.Course(unit: w.unit, shareable: w.rows, units: start, alone: alone)
        course.admitted = Set(1..<(w.rows / w.unit))
        var dice = Dice(), out = Played()
        dice.state &+= seed
        var last: Block.Observed?, records: [[C]] = [], lastRows = start * w.unit
        var moved = false
        func apply(_ units: Int) {
            course.units = units
            course.observation.cost = Block.smoothing(course.observation.cost, w.load)
            out.total += w.load
            out.moves += 1
            moved = true
        }
        for k in 0..<n {
            moved = false
            if left { course.left = max(n - k, 0) }
            if k > 0, course.follows {
                let continues = course.observe(last)
                if course.zero != nil, let l = last {
                    if let j = course.probe(last: l.seconds), let back = j.back { apply(back / w.unit) }
                } else if course.units == 0 {
                    if let l = last, case .revisit(let u, let seconds)? = course.rest(last: l) {
                        apply(u)
                        out.revisits.append(k)
                        course.revisiting(seconds: seconds)
                    }
                } else if let l = last, l.warm, !records.isEmpty {
                    course.smooth(records, at: lastRows, continues: continues)
                    switch course.decide(last: l.seconds) {
                    case .move(let u)?: apply(u)
                    case .visit(let rows, let seconds)?:
                        apply(0)
                        out.visits += 1
                        course.zero = .cold(rows: rows, seconds: seconds)
                    case .keep?, .revisit?, nil: break
                    }
                }
            }
            let a = course.units * w.unit
            let factor = 1 + w.noise * dice.next()
            let seconds = w.seconds(a, k) * factor + (moved ? w.cold : 0)
            records = a > 0 ? w.calls(a, k, noise: factor) : []
            lastRows = a
            last = Block.Observed(seconds: seconds, warm: !moved && k > 0, compiled: false)
            // A cycle's own seconds, the cold penalty and the noise as it was run.
            out.total += seconds
            out.oracle += w.best(k).seconds
            out.stay += w.seconds(start * w.unit, k)
            out.shares.append(a)
            out.gaps.append(w.seconds(a, k) / w.best(k).seconds)
        }
        out.course = course
        return out
    }

    /// An ANE that runs 1.5× the GPU beside it, a GPU alone 1.3× faster: the best share is in the middle, none is not.
    static let balanced = World(rn: 1.0e-3 / 1.5, kappa: 1.3)
    /// A slow ANE and a GPU twice as fast alone: none is the best share.
    static let slowANE = World(rn: 2.5e-3, kappa: 2.0)

    @Test func theShareFoundFromBelowIsTheBestShare() {
        let p = Self.play(Self.balanced, start: 1, cycles: 40)
        #expect(p.total <= 1.10 * p.oracle)
        #expect(p.tail(10) <= 1.03)
        #expect(p.moves <= 4)
    }

    @Test func theShareOfNoneIsFoundWhereItIsTheBest() {
        let p = Self.play(Self.slowANE, start: 4, cycles: 40)
        #expect(p.shares.last == 0)
        #expect(p.total <= 1.15 * p.oracle)
    }

    /// **A tie is none's**: the ANE's share as fast as the GPU alone to less than the noise, none visited once and kept,
    /// over a run of 8 cycles (no visit back in one so short). The same units an ANE's gain past the noise apart: the share kept.
    @Test func aTieIsTheGPUAlones() {
        // At the best share, 3072 GPU rows of 1 ms beside; at none, 4096 rows at κ.
        var tie = World(rn: 1.0e-3 * 2.9, kappa: 4096 / 3072 * 0.995)
        (tie.overhead, tie.noise) = (0, 0.01)
        #expect(tie.best(0).rows == 1024)
        let p = Self.play(tie, start: 2, cycles: 8)
        #expect(p.shares.last == 0 && p.visits == 1, "\(p.shares) \(p.visits)")
        #expect(p.total <= 1.12 * p.oracle)
        // Too few cycles to judge it: never visited.
        #expect(Self.play(tie, start: 2, cycles: 4).visits == 0)
        var gain = tie
        gain.kappa = 1.15
        #expect(Self.play(gain, start: 2, cycles: 24).shares.last == 1024)
    }

    /// κ at the opening: the block's own; the arithmetic's where the GPU loses nothing beside the ANE; else not known.
    @Test func aloneIsTheBlocksOwn() {
        #expect(Block.alone(own: 1.27, arithmetic: 1.04) == 1.27)
        #expect(Block.alone(own: nil, arithmetic: 0.84) == 0.84)
        #expect(Block.alone(own: nil, arithmetic: 1.04) == nil)
        #expect(Block.alone(own: nil, arithmetic: nil) == nil)
    }

    @Test func aNoisyUnitIsNotChased() {
        var w = Self.balanced
        w.noise = 0.05
        let p = Self.play(w, start: 7, cycles: 60)
        #expect(p.total <= 1.12 * p.oracle)
        #expect(p.moves <= 6)
        #expect(p.tail(10) <= 1.05)
    }

    @Test func aDriftingUnitIsFollowed() {
        var w = Self.balanced
        w.drift = (at: 30, gpu: 1.5, ane: 1.0)
        let p = Self.play(w, start: 4, cycles: 60)
        #expect(p.total <= 1.12 * p.oracle)
        #expect(p.tail(10) <= 1.06)
    }

    @Test func aGPUThatSlowsBesideTheANEIsFollowed() {
        var w = Self.balanced
        w.contention = 0.3
        let p = Self.play(w, start: 1, cycles: 40)
        #expect(p.total <= 1.12 * p.oracle)
    }

    /// With few cycles left, a move that does not pay itself back is not made: never worse than staying.
    @Test func aShortRunDoesNotMoveAtALoss() {
        let p = Self.play(Self.balanced, start: 1, cycles: 4)
        #expect(p.total <= 1.02 * p.stay)
    }

    /// Bars written before the run: a very noisy unit (±15 %) from the best share is left where it is, ≤ 4 moves in 60
    /// cycles and ≤ 1.08 of the best.
    @Test func aVeryNoisyUnitStaysAtItsBestShare() {
        var w = Self.balanced
        w.noise = 0.15
        let p = Self.play(w, start: 5, cycles: 60)
        #expect(p.moves <= 4)
        #expect(p.total <= 1.08 * p.oracle)
    }

    /// Bars written before the run: an ANE four times the GPU beside it, from the first unit, ends at the share nearest
    /// the best (within 1.04 of it over its last 10 cycles).
    @Test func aFastANEIsGivenItsRows() {
        let w = World(rn: 1.0e-3 / 4, kappa: 1.1)
        let p = Self.play(w, start: 1, cycles: 40)
        #expect(p.tail(10) <= 1.04)
    }

    /// Bars written before the run: the share of none won, then the ANE gets four times faster at cycle 30 (another
    /// process leaves it): the share should follow it back within 1.10 of the best over the last 10 of 80 cycles.
    @Test func aShareOfNoneIsLeftWhereTheANERecovers() {
        var w = Self.slowANE
        w.drift = (at: 30, gpu: 1.0, ane: 0.25)
        let p = Self.play(w, start: 4, cycles: 80)
        #expect(p.tail(10) <= 1.10)
    }

    /// Bars written before the run: an ANE that stays slow is visited at an interval that doubles, each visit lost
    /// returned from, none in the last cycles; two visits in 80 cycles, within the bar of 40.
    @Test func aShareOfNoneIsHeldWhereTheANEStaysSlow() {
        let p = Self.play(Self.slowANE, start: 4, cycles: 80)
        #expect(p.revisits == [14, 32])
        #expect(p.tail(10) == 1)
        #expect(p.total <= 1.15 * p.oracle)
        // Too few cycles left for a visit to pay, or their count never said: none.
        #expect(Self.play(Self.slowANE, start: 4, cycles: 20).revisits.isEmpty)
        #expect(Self.play(Self.slowANE, start: 4, cycles: 80, left: false).revisits.isEmpty)
    }

    /// Bars written before the run: the same under ±5 % of noise.
    @Test func aNoisySlowANEIsNotTakenBack() {
        var w = Self.slowANE
        w.noise = 0.05
        let p = Self.play(w, start: 4, cycles: 80)
        #expect(p.tail(10) == 1)
        #expect(p.total <= 1.15 * p.oracle)
    }

    /// Bars written before the run: an ANE recovered at cycle 30, taken back, then slow again from cycle 60: none again
    /// over the last 10 of 120 cycles.
    @Test func anANETakenBackThatSlowsAgainIsLeftAgain() {
        var w = Self.slowANE
        (w.drift, w.driftEnds) = ((at: 30, gpu: 1.0, ane: 0.25), 60)
        let p = Self.play(w, start: 4, cycles: 120)
        #expect(p.shares[50] > 0)
        #expect(p.tail(10) <= 1.10)
    }

    /// A visit lost whose return does not pay stays at its share without keeping it for the next openings; one won is kept.
    @Test func aVisitLostIsNotKept() {
        func judged(_ seconds: Double) -> Block.Course.Ask? {
            var c = Block.Course(unit: 512, shareable: 4096, units: 2, left: 1)
            c.observation.cost = 10
            c.revisited = (.init(rows: 1024, interval: 8), 2)
            return c.decide(last: seconds)
        }
        #expect(judged(2.1) == nil)
        #expect(judged(1.9) == .keep)
    }

    /// None lost, its move back refused under B: the block stays at none, and visits its share again.
    @Test func noneLostWhoseReturnIsRefusedIsStillLeft() {
        var c = Block.Course(unit: 512, shareable: 4096, units: 0, left: 1000)
        #expect(c.judge(at: 3, share: 1024, 2).back == 1024)
        #expect(c.follows && c.none == .init(rows: 1024, interval: Block.Course.firstInterval))
    }

    /// A visit refused under B is one lost: the next twice as far.
    @Test func aVisitRefusedIsPutOff() {
        var c = Block.Course(unit: 512, shareable: 4096, units: 0, left: 1000)
        c.none = .init(rows: 1024, interval: 8)
        let cycle = Block.Observed(seconds: 2, warm: true, compiled: false)
        for _ in 0..<7 { #expect(c.rest(last: cycle) == nil) }
        #expect(c.rest(last: cycle) == .revisit(units: 2, seconds: 2))
        c.refused()
        #expect(c.none == .init(rows: 1024, interval: 16))
    }
}
