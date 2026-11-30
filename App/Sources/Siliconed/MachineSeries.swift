import Foundation
import SiliCore

// **The render's machine in time** — the process's footprint and what its calls executed, as one series on one clock,
// the Machine window's graphs. The worker reads the footprint every millisecond (`FootprintWatch`, one thread a
// process) and `SeriesRecorder` keeps, per bucket of 20 ms, its lowest and highest reading: a ring slot filled then let
// go is a tooth a thinner series would flatten, and the min–max pair survives any later thinning. The engine spreads
// each call's FLOP over the buckets its span covers, by unit (`Stages.Throughput`): a bucket's sum, a rate once
// divided by its length, which any thinning keeps by summing. Beside them, **what the engine's stages say of the
// memory** at each change (`MemoryLevel`): the process's floor under the stages open, and the bytes of weights they
// hold; and where each stage of the render begins. Sent to the app as deltas (`Engine.Event.series`), kept there whole.

extension Engine {
    /// One bucket of the footprint: `index` counts `step`s from the render's start.
    package struct MemoryBucket: Sendable, Codable, Equatable {
        package var index: Int
        package var low, high: Int
        package init(index: Int, low: Int, high: Int) { self.index = index; self.low = low; self.high = high }
    }

    /// **One bucket of the calls**: the FLOP each unit executed over it (`Stages.Throughput`), `index` counting `step`s
    /// from the render's start.
    package struct ComputeBucket: Sendable, Codable, Equatable {
        package var index: Int
        package var ane, gpu: Double
        package init(index: Int, ane: Double, gpu: Double) { (self.index, self.ane, self.gpu) = (index, ane, gpu) }
    }

    /// **From `at` on, what the engine's stages hold**: the process's footprint before the first of them opened
    /// (`floor`; `nil` while none is open: the whole footprint is the process's) and the bytes of weights they hold
    /// (`Stage.Plan.weights`, and the groups kept in flight) — the rest of the footprint is their intermediates and Core
    /// AI's working memory.
    package struct MemoryLevel: Sendable, Codable, Equatable {
        package var at: Double
        package var floor: Int?
        package var weights: Int
        package init(at: Double, floor: Int?, weights: Int) { (self.at, self.floor, self.weights) = (at, floor, weights) }
    }

    /// A stage of the render begins, in seconds from its start.
    package struct MemoryMark: Sendable, Codable, Equatable {
        package var stage: Stage
        package var at: Double
        package init(stage: Stage, at: Double) { self.stage = stage; self.at = at }
    }

    /// **A series, or a part of one** (a delta carries what came since the last one): the footprint's buckets in order
    /// of index, a bucket missing where no reading came; the calls' buckets in order of index, a bucket missing where
    /// no call ran; the stages' starts and what they held.
    package struct MachineSeries: Sendable, Codable, Equatable {
        /// A bucket's length in seconds: 20 ms as recorded, longer once thinned.
        package var step = 0.02
        package var memory: [MemoryBucket] = []
        package var compute: [ComputeBucket] = []
        package var marks: [MemoryMark] = []
        package var levels: [MemoryLevel] = []
        package init() {}
        package init(step: Double = 0.02, memory: [MemoryBucket] = [], compute: [ComputeBucket] = [], marks: [MemoryMark] = [],
                     levels: [MemoryLevel] = []) {
            (self.step, self.memory, self.compute, self.marks, self.levels) = (step, memory, compute, marks, levels)
        }

        package var isEmpty: Bool { memory.isEmpty && compute.isEmpty && marks.isEmpty && levels.isEmpty }

        /// Seconds from the render's start to the end of the last bucket, or to the last stage's start.
        package var duration: Double {
            let last = max(memory.last?.index ?? -1, compute.last?.index ?? -1)
            return max(Double(last + 1) * step, marks.last?.at ?? 0)
        }

        /// The delta that follows. Deltas arrive in order: a footprint's bucket already there (the same index) takes
        /// the pair's extremes. A call's FLOP may come after its first buckets were sent (a call ends after the
        /// buckets it began in): a calls' bucket already there adds them.
        package mutating func append(_ delta: MachineSeries) {
            if isEmpty { step = delta.step }
            for b in delta.memory {
                if let last = memory.last, last.index >= b.index {
                    if last.index == b.index { memory[memory.count - 1].low = min(last.low, b.low); memory[memory.count - 1].high = max(last.high, b.high) }
                } else {
                    memory.append(b)
                }
            }
            for b in delta.compute {
                // From the end: a delta's buckets are the last ones, or a few before them.
                var i = compute.count
                while i > 0, compute[i - 1].index > b.index { i -= 1 }
                if i > 0, compute[i - 1].index == b.index {
                    compute[i - 1].ane += b.ane
                    compute[i - 1].gpu += b.gpu
                } else {
                    compute.insert(b, at: i)
                }
            }
            marks += delta.marks
            levels += delta.levels
        }

        /// At most `count` buckets of each, neighbours merged: the footprint's with their extremes kept, the calls'
        /// summed.
        package func thinned(to count: Int) -> MachineSeries {
            let last = max(memory.last?.index ?? -1, compute.last?.index ?? -1)
            guard count > 0, last >= count else { return self }
            let every = (last + count) / count
            var out = MachineSeries(step: step * Double(every), marks: marks, levels: levels)
            for b in memory {
                let i = b.index / every
                if let l = out.memory.last, l.index == i {
                    out.memory[out.memory.count - 1].low = min(l.low, b.low)
                    out.memory[out.memory.count - 1].high = max(l.high, b.high)
                } else {
                    out.memory.append(MemoryBucket(index: i, low: b.low, high: b.high))
                }
            }
            for b in compute {
                let i = b.index / every
                if let l = out.compute.last, l.index == i {
                    out.compute[out.compute.count - 1].ane = l.ane + b.ane
                    out.compute[out.compute.count - 1].gpu = l.gpu + b.gpu
                } else {
                    out.compute.append(b)
                    out.compute[out.compute.count - 1].index = i
                }
            }
            return out
        }

        /// **The footprint's envelope over `columns` pixel columns** spanning `0 ... duration`: each column's lowest
        /// and highest footprint among the buckets that overlap it, `nil` where none does. A bucket wider than a column
        /// fills every column it covers, so a narrow chart and a wide one show the same teeth.
        package func envelope(columns: Int, duration: Double) -> [(low: Int, high: Int)?] {
            guard columns > 0, duration > 0 else { return [] }
            var out = [(low: Int, high: Int)?](repeating: nil, count: columns)
            let scale = Double(columns) / duration
            for b in memory {
                let first = min(columns - 1, max(0, Int(Double(b.index) * step * scale)))
                let end = min(columns, max(first + 1, Int((Double(b.index + 1) * step * scale).rounded(.up))))
                for c in first..<end {
                    if let e = out[c] { out[c] = (min(e.low, b.low), max(e.high, b.high)) } else { out[c] = (b.low, b.high) }
                }
            }
            return out
        }

        /// **Each unit's rate over `from ..< to`**, in TFLOP/s: the FLOP of the buckets that overlap it, each in
        /// proportion to the part of it the span covers, over the span's seconds.
        package func rate(from: Double, to: Double) -> (ane: Double, gpu: Double) {
            guard to > from else { return (0, 0) }
            var ane = 0.0, gpu = 0.0
            for b in compute {
                let lo = Double(b.index) * step, hi = lo + step
                guard hi > from, lo < to else { continue }
                let part = (min(hi, to) - max(lo, from)) / step
                (ane, gpu) = (ane + b.ane * part, gpu + b.gpu * part)
            }
            return (ane / (to - from) / 1e12, gpu / (to - from) / 1e12)
        }

        /// **Each unit's rate over `columns` pixel columns** spanning `0 ... duration`, in TFLOP/s: the FLOP of the
        /// buckets that overlap a column, each in proportion to the part of it the column covers, over the column's
        /// seconds — the mean over the column, at any width the same FLOP in all. `window`, in seconds: each column's
        /// the mean over the columns that window centred on it covers (the render's ends cut it short), where it is
        /// wider than a column.
        package func rates(columns: Int, duration: Double, window: Double = 0) -> [(ane: Double, gpu: Double)] {
            guard columns > 0, duration > 0 else { return [] }
            var out = [(ane: Double, gpu: Double)](repeating: (0, 0), count: columns)
            let width = duration / Double(columns)
            for b in compute {
                let from = Double(b.index) * step, to = from + step
                var c = max(0, Int(from / width))
                while c < columns, Double(c) * width < to {
                    let part = (min(to, Double(c + 1) * width) - max(from, Double(c) * width)) / step
                    if part > 0 { out[c].ane += b.ane * part; out[c].gpu += b.gpu * part }
                    c += 1
                }
            }
            let k = max(0, Int((window / width / 2).rounded(.down)))
            guard k > 0 else { return out.map { ($0.ane / width / 1e12, $0.gpu / width / 1e12) } }
            var sum = [(ane: 0.0, gpu: 0.0)]
            for o in out { sum.append((sum.last!.ane + o.ane, sum.last!.gpu + o.gpu)) }
            return (0..<columns).map { c in
                let lo = max(0, c - k), hi = min(columns, c + k + 1), seconds = Double(hi - lo) * width * 1e12
                return ((sum[hi].ane - sum[lo].ane) / seconds, (sum[hi].gpu - sum[lo].gpu) / seconds)
            }
        }
    }
}

/// **The worker's side**: every reading of the process's footprint, folded into buckets as it comes (`record` runs on
/// the ticker's thread), and the buckets sent so far forgotten; what the engine's calls executed, on the same clock
/// (`Stages.Throughput`, recorded from the recorder's start to its last reference). `drain` hands over what is new:
/// the footprint's closed buckets, its open one only at the end — so nothing is sent twice and nothing is lost —, and
/// every calls' bucket that received FLOP since.
package final class SeriesRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private let origin: UInt64
    private let throughput: Stages.Throughput
    private let recording: Stages.Observation
    private var pending: [Engine.MemoryBucket] = []
    private var marks: [Engine.MemoryMark] = []
    private var levels: [Engine.MemoryLevel] = []

    package init(origin: UInt64 = DispatchTime.now().uptimeNanoseconds) {
        self.origin = origin
        throughput = Stages.Throughput(origin: origin, step: Engine.MachineSeries().step)
        recording = Stages.record(throughput)
    }

    /// `now` (`DispatchTime` nanoseconds) on the series' clock: seconds from the recorder's start.
    package func seconds(_ now: UInt64) -> Double { Double(now &- min(now, origin)) / 1e9 }

    /// A reading of `footprint` at `now` (`DispatchTime` nanoseconds).
    package func record(_ footprint: Int, at now: UInt64 = DispatchTime.now().uptimeNanoseconds) {
        let index = Int(seconds(now) / Engine.MachineSeries().step)
        lock.withLock {
            if let last = pending.last, last.index >= index {
                // A late reading from another thread (`FootprintWatch.peak`) lands in the bucket it belongs to, or the last.
                pending[pending.count - 1].low = min(last.low, footprint)
                pending[pending.count - 1].high = max(last.high, footprint)
            } else {
                pending.append(Engine.MemoryBucket(index: index, low: footprint, high: footprint))
            }
        }
    }

    package func mark(_ stage: Engine.Stage, at now: UInt64 = DispatchTime.now().uptimeNanoseconds) {
        lock.withLock { marks.append(Engine.MemoryMark(stage: stage, at: seconds(now))) }
    }

    /// What the engine's stages hold from `now` on (`Engine.MemoryLevel`).
    package func level(floor: Int?, weights: Int, at now: UInt64 = DispatchTime.now().uptimeNanoseconds) {
        lock.withLock { levels.append(Engine.MemoryLevel(at: seconds(now), floor: floor, weights: weights)) }
    }

    /// What is new since the last call; `nil` when nothing. `final`: the footprint's open bucket too (the render is
    /// over).
    package func drain(final: Bool = false) -> Engine.MachineSeries? {
        let compute = throughput.drain().map { Engine.ComputeBucket(index: $0.index, ane: $0.ane, gpu: $0.gpu) }
        return lock.withLock {
            let take = final ? pending.count : max(0, pending.count - 1)
            guard take > 0 || !compute.isEmpty || !marks.isEmpty || !levels.isEmpty else { return nil }
            let delta = Engine.MachineSeries(memory: Array(pending.prefix(take)), compute: compute, marks: marks, levels: levels)
            pending.removeFirst(take); marks = []; levels = []
            return delta
        }
    }
}
