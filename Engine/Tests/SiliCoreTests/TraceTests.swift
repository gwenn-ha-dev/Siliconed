import Foundation
@testable import SiliCore
import Testing

/// **The trace's account of a run** (`Stages.occupancy`), on calls written by hand, in milliseconds: two groups of a
/// form whose stretches of either unit lie around a step of the GPU alone (`alone`).
@Suite struct Traces {
    static func ms(_ t: Double) -> UInt64 { UInt64(t * 1e6) }
    static func call(_ kind: Stages.Called.Kind, _ step: String, group: Int, place: Int, _ from: Double, _ to: Double) -> Stages.Called {
        Stages.Called(kind: kind, step: step, group: group, place: place, rows: 64, flops: 1_000_000, start: ms(from), end: ms(to))
    }

    static var calls: [Stages.Called] {
        let g1 = Block.places
        return [call(.neural, "q", group: 0, place: 0, 0, 10), call(.past, "q", group: 0, place: 0, 0, 8),
                call(.fixed, "attention", group: 0, place: 1, 12, 20),
                call(.neural, "out", group: 0, place: 2, 22, 30), call(.past, "out", group: 0, place: 2, 20, 28),
                call(.neural, "q", group: 1, place: g1, 35, 40), call(.past, "q", group: 1, place: g1, 31, 39)]
    }

    /// The ANE idle across the GPU's own step and at the next group; the GPU idle before its own step (the ANE drained
    /// first) and at the next group; each unit's busy seconds; nothing outside but the GPU's last millisecond.
    @Test func idleIsToldByWhereItLies() {
        let o = Stages.occupancy(Self.calls, start: 0, end: Self.ms(40))
        func near(_ a: Double, _ b: Double) -> Bool { abs(a - b) < 1e-9 }
        #expect(near(o.seconds, 0.040))
        #expect(near(o.ane, 0.023) && near(o.gpu, 0.032))
        #expect(near(o.aneIdle.acrossAlone, 0.012) && near(o.aneIdle.atGroups, 0.005) && o.aneIdle.between == 0 && o.aneIdle.outside == 0)
        #expect(near(o.gpuIdle.acrossAlone, 0.004) && near(o.gpuIdle.atGroups, 0.003) && o.gpuIdle.between == 0 && near(o.gpuIdle.outside, 0.001))
        #expect(o.unread == 0)
        let q = o.steps.first { $0.unit == "ane" && $0.name == "q" }
        #expect(q?.calls == 2 && q?.rows == 128 && q.map { near($0.seconds, 0.015) } == true)
    }

    /// A copy of the ANE's weights is the CPU's: a step of its own unit, neither unit's busy nor idle; what the ANE's
    /// calls waited for their copies is summed apart.
    @Test func aCopyIsNeitherUnitsAndItsWaitIsSummed() {
        var calls = Self.calls
        calls[0].waited = Self.ms(1.5)
        calls[5].waited = Self.ms(0.5)
        calls.append(Stages.Called(kind: .copy, step: "weights", group: 0, place: 0, start: Self.ms(12), end: Self.ms(19)))
        let o = Stages.occupancy(calls, start: 0, end: Self.ms(40)), plain = Stages.occupancy(Self.calls, start: 0, end: Self.ms(40))
        #expect(o.ane == plain.ane && o.gpu == plain.gpu && o.aneIdle == plain.aneIdle && o.gpuIdle == plain.gpuIdle)
        #expect(abs(o.copyWait - 0.002) < 1e-9 && plain.copyWait == 0)
        let copy = o.steps.first { $0.unit == "copy" }
        #expect(copy?.calls == 1 && copy.map { abs($0.seconds - 0.007) < 1e-9 } == true)
    }

    /// A wait for the ring is neither unit's, and only what of it the GPU stood idle through is told: 28 to 31 of 26 to 32,
    /// its last millisecond past the run's end left out.
    @Test func aWaitForTheRingIsWhatTheGPUStoodIdleThrough() {
        let wait = { Stages.Called(kind: .ring, step: "weights", group: 0, place: 0, start: Self.ms($0), end: Self.ms($1)) }
        let plain = Stages.occupancy(Self.calls, start: 0, end: Self.ms(40))
        let o = Stages.occupancy(Self.calls + [wait(2, 6), wait(26, 32), wait(39.5, 41)], start: 0, end: Self.ms(40))
        #expect(abs(o.ringWait - 0.0035) < 1e-9 && plain.ringWait == 0)
        #expect(o.gpu == plain.gpu && o.gpuIdle == plain.gpuIdle && o.aneIdle == plain.aneIdle)
    }

    /// A GPU call is busy where its command buffers computed, by Metal's times: two that ran at once count once, the gap
    /// between two of them is idle inside the call, neither its step's seconds nor the GPU's busy ones; a call one of
    /// whose buffers is not heard is unread.
    @Test func theGPUIsBusyWhereItsCommandBuffersComputed() {
        func times(_ spans: (Double, Double)...) -> BufferTimes { BufferTimes(spans.map { .init(start: Self.ms($0.0), end: Self.ms($0.1)) }) }
        var a = Self.call(.fixed, "a", group: 0, place: 1, 0, 0), b = a, c = a
        a.times = times((1, 4), (3, 6), (9, 10))
        b.times = times((12, 20))
        c.times = BufferTimes()
        let o = Stages.occupancy([a, b, c], start: 0, end: Self.ms(21))
        func near(_ a: Double, _ b: Double) -> Bool { abs(a - b) < 1e-9 }
        #expect(near(o.gpu, 0.014) && near(o.gpuIdle.inside, 0.003) && near(o.gpuIdle.between, 0.002) && near(o.gpuIdle.outside, 0.002))
        #expect(near(o.gpu + o.gpuIdle.total, o.seconds))
        #expect(o.unread == 1 && o.steps.count == 1 && o.steps[0].calls == 2 && near(o.steps[0].seconds, 0.014))
    }

    /// A call whose end was not read is left out and counted; a unit with no call stood idle the whole run.
    @Test func anUnreadCallIsCountedApart() {
        var calls = Self.calls.filter { !$0.neural }
        calls[0].end = 0
        let o = Stages.occupancy(calls, start: 0, end: Self.ms(40))
        #expect(o.unread == 1)
        #expect(o.ane == 0 && abs(o.aneIdle.outside - 0.040) < 1e-9)
    }

    /// Off, a stage records nothing: the switch is read at its opening, never at a call.
    @Test func theSwitchIsOffUnlessSaid() {
        #expect(Stages.tracing == false)
    }
}
