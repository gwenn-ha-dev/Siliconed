import Testing
@testable import SiliCore

/// **The share a block opens at, over a run of renders** (the card `part-zero-a-l-ouverture`): each render plays the share's
/// following (`CourseSimulationTests.play`) from the share its opening took, and leaves what it measured to the next. The bars
/// were written before the first run.
@Suite struct OpeningSimulationTests {
    typealias Simulation = CourseSimulationTests
    typealias World = CourseSimulationTests.World

    /// How an opening takes its share: the last render's, as kept today, or the fastest on the curves kept.
    enum Rule { case last, curves }

    struct Rendered { var opened: Int, played: Simulation.Played, best: Int }

    /// `worlds`, a render each of `cycles` cycles, over what this Mac keeps (`ThisMac`), each opened by the engine's own
    /// `Block.openingUnits`; `others`: the render another block of its arithmetic makes just before each, nil where none ran.
    static func renders(_ worlds: [World], cycles: Int = 24, rule: Rule, others: [World?] = []) -> [Rendered] {
        var last: Int?, mac = ThisMac(), clock = 0.0, out: [Rendered] = []
        /// A block's render, what it measured kept as `Block.keepMeasured` and `Block.keep` do.
        func render(_ w: World, _ key: String, seed: Int) -> Rendered {
            let half = w.rows / w.unit / 2
            let start = switch rule {
            case .last: last ?? half
            case .curves: Block.openingUnits(key: key, arithmetic: "codes", shareable: w.rows, measured: mac) ?? half
            }
            let alone = Block.alone(own: mac.alones[key], arithmetic: mac.capacities["codes"]?.alone)
            let p = Simulation.play(w, start: start, cycles: cycles, alone: alone, seed: UInt64(seed) &* 7919), c = p.course!
            clock += 1
            if p.visits > 0, let k = c.alone {
                mac.keep(alone: k, under: key)
                mac.capacities["codes", default: .init()].alone = Block.smoothing(mac.capacities["codes"]?.alone, k)
            }
            if let r = c.ratio { mac.capacities["codes", default: .init()].ratio = Block.smoothing(mac.capacities["codes"]?.ratio, r) }
            if let curve = Block.Curve(c, cut: nil, arithmetic: "codes", opened: start * w.unit, at: clock) { mac.keep(curve: curve, under: key) }
            return Rendered(opened: start, played: p, best: w.best(0).rows / w.unit)
        }
        for (i, w) in worlds.enumerated() {
            if i < others.count, let o = others[i] { _ = render(o, "other", seed: 100 + i) }
            let r = render(w, "block", seed: i)
            last = r.played.shares.last! / w.unit
            out.append(r)
        }
        return out
    }

    /// The units of a Mac whose ANE gains, and the same while something else holds its ANE: none is then the fastest.
    static func world(noise: Double = 0, held: Bool = false) -> World {
        var w = World(rn: 1.0e-3 / 1.5 * (held ? 8 : 1), kappa: 1.3)
        w.noise = noise
        return w
    }

    static func gap(_ r: Rendered, _ w: World) -> Double { w.seconds(r.opened * w.unit, 0) / w.best(0).seconds }

    /// The flaw this replaces: one render with the ANE held, and every one after it opens at none.
    @Test func theLastShareKeptCondemnsTheNext() {
        let held = Self.world(held: true)
        #expect(held.best(0).rows == 0 && Self.world().best(0).rows > 0)
        let r = Self.renders([Self.world(), Self.world(), held] + Array(repeating: Self.world(), count: 4), rule: .last)
        #expect(r.suffix(4).allSatisfy { $0.opened == 0 })
    }

    /// A render whose ANE was held, wherever it falls past the first, leaves the next to open within 5 % of the best share.
    @Test(arguments: [0, 0.05], [1, 2, 4, 6])
    func aRenderWithTheANEHeldCondemnsNone(noise: Double, at: Int) {
        let worlds = (0..<9).map { Self.world(noise: noise, held: $0 == at) }
        let r = Self.renders(worlds, rule: .curves)
        for i in worlds.indices where i > at { #expect(Self.gap(r[i], worlds[i]) <= 1.05, "render \(i): \(r.map(\.opened))") }
    }

    /// An ANE always slow: once its first render said so, every opening is at none, and nothing is visited, moved or loaded.
    @Test(arguments: [0, 0.05])
    func anANEAlwaysSlowCostsNoVisit(noise: Double) {
        let r = Self.renders((0..<8).map { _ in Self.world(noise: noise, held: true) }, rule: .curves)
        for (i, x) in r.enumerated().dropFirst() {
            #expect(x.opened == 0 && x.played.moves == 0 && x.played.visits == 0 && x.played.revisits.isEmpty, "render \(i): \(r.map(\.opened))")
        }
    }

    /// An ANE that slows for good after four renders is left for none within as many again, and no more visited then.
    @Test func anANESlowedForGoodIsLeft() {
        let r = Self.renders((0..<14).map { Self.world(held: $0 >= 4) }, rule: .curves)
        #expect(r.suffix(5).allSatisfy { $0.opened == 0 && $0.played.moves == 0 }, "\(r.map(\.opened))")
    }

    /// Slow from its first render, then recovered: the block alone cannot know; another of its arithmetic says it, and the next
    /// opening takes a share again.
    @Test func whatOtherBlocksMeasureBringsAShareBack() {
        let worlds = [Self.world(held: true), Self.world(held: true), Self.world(), Self.world()]
        #expect(Self.renders(worlds, rule: .curves).suffix(2).allSatisfy { $0.opened == 0 })
        let r = Self.renders(worlds, rule: .curves, others: [nil, nil, Self.world(), nil])
        #expect(r[1].opened == 0)
        #expect(Self.gap(r[2], worlds[2]) <= 1.05 && Self.gap(r[3], worlds[3]) <= 1.05, "\(r.map(\.opened))")
    }

    /// Two blocks in turn, the ANE always slow for this one and faster by its nature for the other: what sets them apart is
    /// no change, and past its second render this one opens at none, visiting nothing.
    @Test(arguments: [0, 0.05])
    func anotherBlocksOwnRateIsNoChange(noise: Double) {
        let r = Self.renders((0..<8).map { _ in Self.world(noise: noise, held: true) }, rule: .curves, others: (0..<8).map { _ in Self.world(noise: noise) })
        #expect(r.dropFirst(2).allSatisfy { $0.opened == 0 && $0.played.visits == 0 && $0.played.moves == 0 }, "\(r.map(\.opened))")
    }
}
