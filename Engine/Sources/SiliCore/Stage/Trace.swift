import Foundation
import Synchronization

/// **What a stage opened under the trace records** (`Stages.tracing`): its opening and its close piece by piece, and
/// its calls as they ran, summed into where each unit's seconds went. Nothing of it is read or written while the switch
/// was off at the stage's opening: what it records are the times Metal gives each command buffer of a GPU call
/// (`BufferTimes`) and an ANE call's own start and end, no wait added while they run, the calls in the same order.
extension Stages {
    public enum Trace: Sendable, Equatable {
        /// A stage's opening from its start (`DispatchTime` nanoseconds): its arena, its residents read, its ring, its
        /// functions loaded.
        case opening(stage: String, start: UInt64, pieces: [Piece])
        /// A stage's close from its start: everything let go, no wait (`Stage.close`).
        case closing(stage: String, start: UInt64, pieces: [Piece])
        /// A block's cycle, its ordinal among the block's cycles from 0 (told before the cycle's `Event.cycle`), or a
        /// run of calls outside the cycles (nil: groups run once, a stage of bands' run).
        case calls(stage: String, cycle: Int?, Occupancy)
    }

    /// A piece of an opening or a close, its seconds.
    public struct Piece: Sendable, Equatable {
        public let name: String
        public let seconds: Double
    }

    /// **Where a run's seconds went, unit by unit**, from its calls on one clock: each unit's busy seconds; where each
    /// stood idle within the run — between two calls a step of the GPU alone lies between (its calls wait for every
    /// ANE call before them, and the ANE has nothing in flight until they are done), between two calls of two groups,
    /// between two calls of one stretch, before its first call and after its last, and for the GPU between two command
    /// buffers of one call (`inside`) —; each step's calls on each unit
    /// (`Calls.Step`); the calls whose end was not read (a GPU call not done when the run was told, or whose command buffers were not heard). Of the ANE's idle,
    /// what its calls waited for their copies of the weights once everything else they wait for was done (`copyWait`);
    /// the copies themselves, the CPU's, are steps of their own unit (`copy`), counted on neither unit. Of the GPU's idle,
    /// what passed while the loop waited for the ring's weights (`ringWait`): a wait the GPU computed through costs nothing.
    public struct Occupancy: Sendable, Equatable {
        public let start, end: UInt64
        public let ane, gpu: Double
        public let aneIdle, gpuIdle: Idle
        public let copyWait: Double
        public let ringWait: Double
        public let steps: [Calls.Step]
        public let unread: Int
        public var seconds: Double { Double(end &- start) / 1e9 }

        public struct Idle: Sendable, Equatable {
            public internal(set) var acrossAlone = 0.0, atGroups = 0.0, between = 0.0, inside = 0.0, outside = 0.0
            public var total: Double { acrossAlone + atGroups + between + inside + outside }
        }
    }

    /// **A call as the trace saw it**: its unit's kind (the ANE's at a step; the GPU's past the ANE's rows, of a step of
    /// its own, an edge's), its step, the group it ran in (an ordinal over the block's life) and
    /// its place there — 2 × the `gpu` steps before it, + 1 a call of a `gpu` step, so that a `gpu` step's calls lie
    /// between the stretches of the ANE around them —, its rows and FLOP, its start and its end (0: not read), a GPU call's
    /// read of `times` once told: its first command buffer's start, its last one's end, what it computed between; an ANE
    /// call's wait for its copies past everything else it waits for (`waited`). A copy of the ANE's weights, the CPU's
    /// (`copy`), and the loop's wait for the ring's weights (`ring`) are neither unit's call.
    struct Called {
        enum Kind: String { case neural = "ane", past = "beside", fixed = "alone", edge = "edge", copy = "copy", ring = "ring" }
        var kind: Kind
        var step: String
        var group: Int
        var place: Int
        var rows = 0, flops = 0
        var start: UInt64 = 0, end: UInt64 = 0
        var waited: UInt64 = 0
        var times: BufferTimes? = nil
        /// Its start and its end as `times` gives them, and the spans it ran over: one, but for a GPU call's.
        func read() -> (call: Called, spans: [BufferTimes.Span]) {
            guard let times else { return (self, [.init(start: start, end: end)]) }
            var c = self
            let spans = times.spans ?? []
            (c.start, c.end) = (spans.first?.start ?? 0, spans.last?.end ?? 0)
            return (c, spans)
        }
        var neural: Bool { kind == .neural }
    }

    /// The times of `calls`, all done on their stream, given (`BufferTimes.finished`).
    static func finished(_ calls: [Called]) async { for c in calls { await c.times?.finished() } }

    /// **What a program's calls executed so far** (`GraphTraced.run`, on the GPU alone): their FLOP, from the first put on
    /// the stream to the last done, and under the trace each call. Told as `Work`, and where its seconds went.
    struct Ran {
        var flops = 0, first: UInt64?, end: UInt64 = 0
        /// Its calls by function.
        var called: [String: Int] = [:]
        var calls: [Called] = []
        /// Under the trace, its waits for the ring's weights.
        var waits: [Called] = []

        /// Nothing where no call ran.
        func tell(_ stage: String, _ functions: [String: Stage.Function]) async {
            guard let first else { return }
            let end = max(end, first)
            Stages.tell(.work(Work(stage: stage, flops: Flops(gpu: flops), seconds: Double(end - first) / 1e9, end: end,
                                   operations: Ceiling.counted(called.map { (functions[$0]?.work ?? [], false, $1) }))))
            await Stages.finished(calls)
            if !calls.isEmpty { Stages.tell(.traced(.calls(stage: stage, cycle: nil, occupancy(calls + waits, start: first, end: end)))) }
        }
    }

    /// **The occupancy of `calls` over `start ..< end`** (`Occupancy`). Each unit's calls by their start; a gap between
    /// two of the ANE's where a call of a `gpu` step lies between their places is `acrossAlone`, one between two groups
    /// `atGroups`, any other `between`; the GPU's gap before the first call of a `gpu` step after a stretch of the ANE's
    /// is `acrossAlone`, before a group's first call `atGroups`; what no command buffer of a call computed of its span,
    /// `inside`. A unit with no call stood idle the whole run.
    static func occupancy(_ calls: [Called], start: UInt64, end: UInt64) -> Occupancy {
        let heard = calls.map { $0.read() }.filter { $0.call.end > 0 && $0.call.end >= $0.call.start }, read = heard.map(\.call)
        let fixed = read.filter { $0.kind == .fixed }.map(\.place)
        func seconds(_ a: UInt64, _ b: UInt64) -> Double { b > a ? Double(b - a) / 1e9 : 0 }
        func idle(_ unit: [Called], across: (Called, Called) -> Bool) -> (busy: Double, idle: Occupancy.Idle) {
            var idle = Occupancy.Idle()
            guard let first = unit.first, let last = unit.max(by: { $0.end < $1.end }) else {
                idle.outside = seconds(start, end)
                return (0, idle)
            }
            idle.outside = seconds(start, first.start) + seconds(last.end, end)
            var busy = 0.0, reached = first.start
            for (i, c) in unit.enumerated() {
                // Calls of one unit may overlap (two of the GPU's stream ends read late): only the time past the one
                // before counts, as busy and as a gap.
                if i > 0 {
                    let gap = seconds(reached, c.start), p = unit[i - 1]
                    if across(p, c) { idle.acrossAlone += gap } else if p.group != c.group { idle.atGroups += gap } else { idle.between += gap }
                }
                busy += seconds(max(reached, c.start), c.end)
                reached = max(reached, c.end)
            }
            return (busy, idle)
        }
        let ane = read.filter(\.neural).sorted { $0.start < $1.start }
        let gpu = read.filter { !$0.neural && $0.kind != .copy && $0.kind != .ring }.sorted { $0.start < $1.start }
        let a = idle(ane) { p, c in fixed.contains { $0 > p.place && $0 < c.place } }
        var g = idle(gpu) { p, c in c.kind == .fixed && p.kind != .fixed }
        let spans = BufferTimes.joined(heard.filter { !$0.call.neural && $0.call.kind != .copy && $0.call.kind != .ring }.flatMap(\.spans))
        let computed = spans.reduce(0) { $0 + seconds($1.start, $1.end) }
        (g.idle.inside, g.busy) = (max(g.busy - computed, 0), computed)
        // The GPU's idle under the ring's waits: each wait within the run, less what the GPU computed of it.
        let ring = read.filter { $0.kind == .ring }.reduce(0.0) { sum, w in
            let (from, to) = (max(w.start, start), min(w.end, end))
            return sum + seconds(from, to) - spans.reduce(0) { $0 + seconds(max($1.start, from), min($1.end, to)) }
        }
        var steps: [String: Calls.Step] = [:]
        for (c, spans) in heard { steps["\(c.kind.rawValue) \(c.step)", default: .init(name: c.step, unit: c.kind.rawValue)].add(rows: c.rows, seconds: spans.reduce(0) { $0 + seconds($1.start, $1.end) }, flops: c.flops) }
        let waited = ane.reduce(0.0) { $0 + Double($1.waited) / 1e9 }
        return Occupancy(start: start, end: end, ane: a.busy, gpu: g.busy, aneIdle: a.idle, gpuIdle: g.idle, copyWait: waited, ringWait: ring,
                         steps: steps.values.sorted { ($0.unit, $0.name) < ($1.unit, $1.name) }, unread: calls.count - read.count)
    }

    /// **The copies of the ANE's weights as the copier wrote them** (`Block.copier`), each one's start and end, taken
    /// once a run is told: the copier holds the stage, never the block.
    final class Copies: Sendable {
        private let spans = Mutex<[(start: UInt64, end: UInt64)]>([])
        func add(_ start: UInt64, _ end: UInt64) { spans.withLock { $0.append((start, end)) } }
        func take() -> [(start: UInt64, end: UInt64)] { spans.withLock { s in defer { s = [] }; return s } }
    }
}
