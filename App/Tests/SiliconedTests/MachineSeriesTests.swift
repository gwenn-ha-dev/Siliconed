import Foundation
import XCTest
@testable import SiliconedKit

/// **The machine in time** (`SeriesRecorder`, `Engine.MachineSeries`): the footprint's 20 ms buckets keeping their
/// lowest and highest reading, the calls' buckets summing their FLOP, the time counted from the render's start, the
/// deltas that carry them to the app (nothing twice, nothing lost), and the crests and the rates that draw them.
final class MachineSeriesTests: XCTestCase {
    private let ms: UInt64 = 1_000_000
    private let origin: UInt64 = 5_000_000_000

    private func recorder() -> SeriesRecorder { SeriesRecorder(origin: origin) }

    func testABucketKeepsItsLowestAndHighestReading() {
        let r = recorder()
        for (t, f) in [(0, 100), (5, 400), (19, 250), (20, 90), (39, 95), (40, 7)] as [(UInt64, Int)] {
            r.record(f, at: origin + t * ms)
        }
        let all = r.drain(final: true)
        XCTAssertEqual(all?.memory, [.init(index: 0, low: 100, high: 400), .init(index: 1, low: 90, high: 95),
                                      .init(index: 2, low: 7, high: 7)])
    }

    func testTimeCountsFromTheRendersStart() {
        let r = recorder()
        r.record(1, at: origin + 1_000 * ms)
        r.record(2, at: origin + 1_019 * ms)
        r.mark(.denoising, at: origin + 1_500 * ms)
        let d = r.drain(final: true)
        XCTAssertEqual(d?.memory.map(\.index), [50], "1.000 s and 1.019 s are one bucket of 20 ms: the 50th")
        XCTAssertEqual(d?.marks, [.init(stage: .denoising, at: 1.5)])
    }

    func testNothingIsSentTwiceAndNothingIsLost() {
        let r = recorder()
        var kept = Engine.MachineSeries()
        var every: [Engine.MemoryBucket] = []
        for t in stride(from: UInt64(0), to: 200, by: 1) {
            let f = Int(t % 7) * 10 + 1
            r.record(f, at: origin + t * ms)
            every.append(.init(index: Int(t / 20), low: f, high: f))
            if t % 37 == 0, let d = r.drain() {
                XCTAssertTrue(d.memory.allSatisfy { $0.index > (kept.memory.last?.index ?? -1) }, "no bucket twice")
                kept.append(d)
            }
        }
        if let d = r.drain(final: true) { kept.append(d) }
        XCTAssertNil(r.drain(final: true), "all handed over")
        let expected = Dictionary(grouping: every, by: \.index).map { i, v in
            Engine.MemoryBucket(index: i, low: v.map(\.low).min()!, high: v.map(\.high).max()!)
        }.sorted { $0.index < $1.index }
        XCTAssertEqual(kept.memory, expected)
    }

    func testTheOpenBucketWaitsForTheEnd() {
        let r = recorder()
        r.record(10, at: origin)
        r.record(30, at: origin + 25 * ms)
        XCTAssertEqual(r.drain()?.memory, [.init(index: 0, low: 10, high: 10)])
        r.record(5, at: origin + 30 * ms)
        XCTAssertNil(r.drain(), "bucket 1 is still open")
        XCTAssertEqual(r.drain(final: true)?.memory, [.init(index: 1, low: 5, high: 30)])
    }

    func testAMarkTravelsOnceWithTheNextDelta() {
        let r = recorder()
        r.mark(.text, at: origin)
        XCTAssertEqual(r.drain()?.marks.count, 1)
        XCTAssertNil(r.drain())
    }

    // MARK: - What the stages hold

    /// **A level travels once**, on the series' clock, with the next delta — a delta with nothing else is still sent;
    /// `nil` where no stage is open.
    func testALevelTravelsOnceWithTheNextDelta() {
        let r = recorder()
        r.level(floor: 900, weights: 4_000, at: origin + 250 * ms)
        r.level(floor: nil, weights: 0, at: origin + 1_000 * ms)
        XCTAssertEqual(r.drain()?.levels, [.init(at: 0.25, floor: 900, weights: 4_000), .init(at: 1, floor: nil, weights: 0)])
        XCTAssertNil(r.drain(), "sent once")
        XCTAssertNil(r.drain(final: true))
    }

    /// The app's series takes each delta's levels after the ones it holds; thinning keeps every one of them, and they
    /// travel as JSON, `nil` floor and all.
    func testTheLevelsAreKeptWholeAcrossDeltasThinningAndJSON() throws {
        let first: [Engine.MemoryLevel] = [.init(at: 0.1, floor: 500, weights: 2_000), .init(at: 0.3, floor: 500, weights: 3_000)]
        let then: [Engine.MemoryLevel] = [.init(at: 2.5, floor: nil, weights: 0)]
        var s = Engine.MachineSeries()
        s.append(Engine.MachineSeries(memory: (0..<10).map { .init(index: $0, low: 1, high: 1) }, levels: first))
        s.append(Engine.MachineSeries(memory: (10..<1000).map { .init(index: $0, low: 1, high: 1) }, levels: then))
        XCTAssertEqual(s.levels, first + then)
        XCTAssertEqual(s.thinned(to: 100).levels, first + then)
        XCTAssertEqual(try JSONDecoder().decode(Engine.MachineSeries.self, from: JSONEncoder().encode(s)), s)
    }

    func testThinningKeepsTheTeeth() {
        let s = Engine.MachineSeries(memory: (0..<1000).map { .init(index: $0, low: $0 == 500 ? 1 : 100, high: $0 == 501 ? 9_000 : 100) })
        let t = s.thinned(to: 100)
        XCTAssertLessThanOrEqual(t.memory.count, 100)
        XCTAssertEqual(t.memory.map(\.low).min(), 1)
        XCTAssertEqual(t.memory.map(\.high).max(), 9_000)
        XCTAssertEqual(t.duration, s.duration, accuracy: t.step)
        XCTAssertEqual(s.thinned(to: 2_000), s, "nothing to thin")
    }

    /// **Smoothed, a spike is not hidden**: whatever the step, the highest crest is the highest reading.
    func testACrestIsTheHighestReadingOfItsStep() {
        let s = Engine.MachineSeries(memory: (0..<1000).map { .init(index: $0, low: 10, high: $0 == 501 ? 9_000 : $0 % 2 == 0 ? 40 : 100) })
        for every in [0.25, 1, 5] {
            let c = s.crests(every: every, levels: [])
            XCTAssertEqual(c.count, Int(s.duration / every))
            XCTAssertEqual(c.map(\.high).max(), 9_000, "\(every) s")
            XCTAssertEqual(Set(c.map(\.high)), [100, 9_000], "a step at its highest reading, never its mean")
        }
    }

    /// A crest says what its highest reading was made of, at that reading's instant; no stage open, all of it is the process's.
    func testACrestIsMadeOfWhatWasHeldAtItsHighestReading() {
        let s = Engine.MachineSeries(memory: [.init(index: 0, low: 50, high: 50), .init(index: 60, low: 900, high: 900), .init(index: 90, low: 700, high: 700),
                                              .init(index: 110, low: 60, high: 60)],
                                     levels: [.init(at: 0.5, floor: 100, weights: 500), .init(at: 1.7, floor: 100, weights: 550), .init(at: 2.1, floor: nil, weights: 0)])
        XCTAssertEqual(s.crests(every: 1, levels: s.levels), [.init(at: 0.5, high: 50, base: 50, weights: 0), .init(at: 1.5, high: 900, base: 100, weights: 500),
                                                              .init(at: 2.5, high: 60, base: 60, weights: 0)])
    }

    /// The step is round and grows with the render, so that what is drawn keeps its shape from one refresh to the next.
    func testTheDrawnStepIsRound() {
        XCTAssertEqual([3, 15, 16, 48, 100, 3_000].map { Engine.MachineSeries.drawnStep($0) }, [0.25, 0.25, 0.5, 1, 2, 60])
    }

    func testTheSeriesAndItsDeltasTravelAsJSON() throws {
        var s = Engine.MachineSeries(memory: [.init(index: 3, low: 1, high: 2)], marks: [.init(stage: .text, at: 0.5)])
        s.step = 0.04
        let back = try JSONDecoder().decode(Engine.MachineSeries.self, from: JSONEncoder().encode(s))
        XCTAssertEqual(back, s)
    }

    // MARK: - The calls

    func testTheCallsBucketsAddWhatComesLate() {
        var s = Engine.MachineSeries(compute: [.init(index: 0, ane: 0, gpu: 10), .init(index: 2, ane: 1, gpu: 0)])
        s.append(Engine.MachineSeries(compute: [.init(index: 1, ane: 0, gpu: 5), .init(index: 2, ane: 2, gpu: 3), .init(index: 4, ane: 0, gpu: 1)]))
        XCTAssertEqual(s.compute, [.init(index: 0, ane: 0, gpu: 10), .init(index: 1, ane: 0, gpu: 5), .init(index: 2, ane: 3, gpu: 3),
                                   .init(index: 4, ane: 0, gpu: 1)])
        XCTAssertEqual(s.duration, 0.1, accuracy: 1e-9, "the calls' last bucket ends the series")
    }

    func testThinningSumsTheCalls() {
        let s = Engine.MachineSeries(memory: [.init(index: 0, low: 1, high: 1)], compute: (0..<1000).map { .init(index: $0, ane: 1, gpu: 2) })
        let t = s.thinned(to: 100)
        XCTAssertLessThanOrEqual(t.compute.count, 100)
        XCTAssertEqual(t.compute.map(\.ane).reduce(0, +), 1000)
        XCTAssertEqual(t.compute.map(\.gpu).reduce(0, +), 2000)
        XCTAssertEqual(t.rate(from: 0, to: t.duration).gpu, s.rate(from: 0, to: s.duration).gpu, accuracy: 1e-9)
    }

    /// 1 TFLOP in each 20 ms bucket is 50 TFLOP/s, at any width; where no call ran, nothing.
    func testTheRatesKeepTheFLOPAtAnyWidth() {
        let s = Engine.MachineSeries(compute: (0..<50).map { .init(index: $0, ane: 0.5e12, gpu: 1e12) })
        for columns in [7, 50, 333] {
            let r = s.rates(columns: columns, duration: 2)
            XCTAssertEqual(r.count, columns)
            let width = 2 / Double(columns)
            XCTAssertEqual(r.map(\.gpu).reduce(0, +) * width, 50, accuracy: 1e-6, "\(columns) columns: the FLOP all there")
            XCTAssertEqual(r[0].gpu, 50, accuracy: 1e-6)
            XCTAssertEqual(r[0].ane, 25, accuracy: 1e-6)
            XCTAssertEqual(r[columns - 1].gpu, 0, "the second second ran nothing")
        }
        XCTAssertEqual(s.rate(from: 0.5, to: 1.5).gpu, 25, accuracy: 1e-6, "half the span ran")
    }

    /// Calls that run one bucket in two, 1 TFLOP each: 25 TFLOP/s on average, which a column of 20 ms reads as 50 then 0
    /// and a window of 0.25 s as 25 within 8 %.
    func testAWindowSmoothsTheRateAndKeepsItsLevel() {
        let s = Engine.MachineSeries(compute: (0..<50).filter { $0 % 2 == 0 }.map { .init(index: $0, ane: 0, gpu: 1e12) })
        XCTAssertEqual(s.rates(columns: 50, duration: 1)[0...1].map(\.gpu), [50, 0])
        let smooth = s.rates(columns: 50, duration: 1, window: 0.25)
        for r in smooth[6..<44] { XCTAssertEqual(r.gpu, 25, accuracy: 2) }
        XCTAssertEqual(s.rates(columns: 2, duration: 1, window: 0.25).map { ($0.gpu * 1e6).rounded() / 1e6 }, [26, 24],
                       "a column wider than the window: its own mean, 13 calls in the first half second")
    }
}
