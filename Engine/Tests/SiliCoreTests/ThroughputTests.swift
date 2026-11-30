import Foundation
import Testing
@testable import SiliCore

/// **A call's FLOP spread over the buckets its span covers** (`Stages.Throughput`): in proportion to the time it spent
/// in each, what lies before the origin left out, a drain handing over what came since the last one.
@Suite struct ThroughputTests {
    let ms: UInt64 = 1_000_000

    @Test func aCallIsSpreadOverItsBuckets() {
        let t = Stages.Throughput(origin: 1000 * ms)
        // 10 ms in bucket 0, 20 in bucket 1, 10 in bucket 2.
        t.add(4_000, neural: false, from: 1010 * ms, to: 1050 * ms)
        t.add(600, neural: true, from: 1020 * ms, to: 1040 * ms)
        #expect(t.drain() == [.init(index: 0, ane: 0, gpu: 1_000), .init(index: 1, ane: 600, gpu: 2_000), .init(index: 2, ane: 0, gpu: 1_000)])
        #expect(t.drain().isEmpty)
    }

    @Test func whatLiesBeforeTheOriginIsLeftOut() {
        let t = Stages.Throughput(origin: 1000 * ms)
        t.add(1_000, neural: false, from: 990 * ms, to: 1010 * ms)
        t.add(1_000, neural: false, from: 900 * ms, to: 950 * ms)
        #expect(t.drain() == [.init(index: 0, ane: 0, gpu: 500)])
    }

    @Test func aCallOfNoLengthLandsInItsBucket() {
        let t = Stages.Throughput(origin: 0)
        t.add(7, neural: true, from: 45 * ms, to: 45 * ms)
        #expect(t.drain() == [.init(index: 2, ane: 7, gpu: 0)])
    }

    /// A call that ends after its first buckets were drained: its FLOP come in the next drain, for those indices.
    @Test func aLateCallLandsInBucketsAlreadyDrained() {
        let t = Stages.Throughput(origin: 0)
        t.add(100, neural: false, from: 0, to: 20 * ms)
        #expect(t.drain() == [.init(index: 0, ane: 0, gpu: 100)])
        t.add(300, neural: true, from: 10 * ms, to: 40 * ms)
        #expect(t.drain() == [.init(index: 0, ane: 100, gpu: 0), .init(index: 1, ane: 200, gpu: 0)])
    }

    /// On an origin an hour ahead: the calls of tests running beside end before it, and are left out.
    @Test func eachRecordingHearsTheCallsUntilCancelled() {
        let origin = DispatchTime.now().uptimeNanoseconds + 3_600_000 * ms
        let a = Stages.Throughput(origin: origin), b = Stages.Throughput(origin: origin)
        let oa = Stages.record(a)
        let ob = Stages.record(b)
        Stages.executed(10, neural: false, from: origin, to: origin + ms)
        oa.cancel()
        Stages.executed(10, neural: false, from: origin, to: origin + ms)
        ob.cancel()
        #expect(a.drain().map(\.gpu) == [10])
        #expect(b.drain().map(\.gpu) == [20])
    }
}
