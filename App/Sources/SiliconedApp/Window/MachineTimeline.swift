// **What the Machine window draws of a render**, from its events, no view in it (`MachineInspector.swift` shows it): the stages'
// spans, the memory and the compute as curves, the axis with what is still to come, and the figures of an instant.
//
// **Smooth is how it is drawn, never what is said.** A render's footprint goes up and down with every call, its rate with every
// operation: drawn reading by reading, both read as hatching. So one point a step of the drawing (`MachineSeries.drawnStep`): of
// the memory its highest reading, of the compute its mean. The figures, under the pointer or not, and the highest of each are
// those measured.

import Foundation
import SiliconedKit

struct MachineTimeline: Equatable {
    struct Span: Equatable {
        let stage: Engine.Stage
        let from, to: Double
        /// The groups of weights of its largest engine stage, and those it kept in memory.
        let groups, kept: Int
        /// The process's footprint before it opened, `nil` where it told none: for a series without levels.
        let floor: Int?
    }

    /// A DiT cycle on the render's clock: its rows on the Neural Engine, and under `set debug-live` each unit's busy seconds
    /// over the cycle's (`Engine.Occupancy`).
    struct Laid: Equatable {
        let from, to: Double
        let rows: Int
        var busy: Busy? = nil
        struct Busy: Equatable { let ane, gpu: Double }
    }

    /// The compute of one step of the drawing, in TFLOP/s: its mean.
    struct Rate: Equatable { let at, ane, gpu: Double }

    let series: Engine.MachineSeries
    let spans: [Span]
    let laid: [Laid]
    /// What the stages held, in time (`Engine.MemoryLevel`); from a Mac that does not say it, each stage's floor and no weights.
    let levels: [Engine.MemoryLevel]
    /// The render's seconds so far.
    let duration: Double
    /// The axis: while it renders, what is still to come too.
    let whole: Double
    let live: Bool
    /// Siliconed's limit when the stages opened, or the one set.
    let limit: Int
    let crests: [Engine.MachineSeries.Crest]
    let rates: [Rate]
    /// The highest rate of both units together, the most a mean over `window` reached: the curve's scale, never said. A quarter of a
    /// second is no rate the machine holds — 60 was read against the 26 of H3's steps (28/12).
    let top: Double
    /// **The denoising's mean rate**, in TFLOP/s: its engine stages' once over, its cycles' so far while it runs; `nil` before the first.
    let mean: Double?
    /// The Neural Engine's share of the DiT (`Engine.Held.neuralShare`): of its last step while it runs, then of the whole.
    let neuralShare: Double?

    /// **The seconds a rate said is the mean over**: within a step the attention's calls and the products' run at their own
    /// rates, and a Neural Engine call lands whole; a quarter of a second is the window's refresh.
    static let window = 0.25

    /// `remaining`: the seconds left while it renders, where they are known; `ceiling`: the limit set, for a render no stage of
    /// which said its own.
    init(series: Engine.MachineSeries, held: [Engine.Held], live: Bool = false, remaining: Double? = nil, ceiling: Int = 0) {
        self.series = series
        self.live = live
        let dit = held.first { $0.stage == .denoising }
        let ran = dit.map { h in h.work.isEmpty ? h.cycles.map { ($0.tflops, $0.seconds) } : h.work.map { ($0.tflops, $0.seconds) } } ?? []
        let spent = ran.reduce(0) { $0 + $1.1 }, done = ran.reduce(0) { $0 + $1.0 * $1.1 }
        mean = spent > 0 && done > 0 ? done / spent : nil
        neuralShare = dit?.neuralShare(now: live && series.marks.last?.stage == .denoising) ?? (live || dit == nil ? nil : 0)
        let cycles = held.first { $0.stage == .denoising }?.cycles ?? []
        // A cycle has its end on the series' clock; one without it is laid after the one before, from the DiT's start.
        var laid: [Laid] = [], cursor = series.marks.first { $0.stage == .denoising }?.at ?? 0
        for c in cycles {
            let to = c.end ?? cursor + c.seconds
            var l = Laid(from: max(0, to - c.seconds), to: to, rows: c.rows)
            l.busy = c.occupancy.flatMap { o in o.seconds > 0 ? Laid.Busy(ane: o.ane / o.seconds, gpu: o.gpu / o.seconds) : nil }
            laid.append(l)
            cursor = to
        }
        self.laid = laid
        let duration = max(series.duration, laid.last?.to ?? 0, 0.001)
        self.duration = duration
        whole = duration + (live ? max(0, remaining ?? 0) : 0)
        let marks = series.marks
        let spans = marks.indices.map { i in
            let h = held.first { $0.stage == marks[i].stage }
            return Span(stage: marks[i].stage, from: marks[i].at, to: i + 1 < marks.count ? marks[i + 1].at : duration,
                        groups: h?.groups ?? 0, kept: h?.kept ?? 0, floor: h.flatMap { $0.process > 0 ? $0.process - $0.held : nil })
        }
        self.spans = spans
        levels = series.levels.isEmpty ? spans.map { Engine.MemoryLevel(at: $0.from, floor: $0.floor, weights: 0) } : series.levels
        limit = held.map(\.budget).max().flatMap { $0 > 0 ? $0 : nil } ?? ceiling
        let every = Engine.MachineSeries.drawnStep(whole)
        crests = series.crests(every: every, levels: levels)
        rates = Self.rates(series, every: every)
        let columns = max(1, Int((duration / Self.window * 4).rounded(.up)))
        top = series.rates(columns: min(columns, 4_000), duration: duration, window: Self.window).map { $0.ane + $0.gpu }.max() ?? 0
    }

    /// The mean of each step. The last one is not over: its mean is over the part the calls reached, and under half a step it
    /// is not drawn (the curve holds the one before).
    private static func rates(_ series: Engine.MachineSeries, every: Double) -> [Rate] {
        guard let last = series.compute.last else { return [] }
        let end = Double(last.index + 1) * series.step
        let count = max(1, Int((end / every - 1e-9).rounded(.up)))
        var out = series.rates(columns: count, duration: Double(count) * every).enumerated().map { n, r in
            Rate(at: (Double(n) + 0.5) * every, ane: r.ane, gpu: r.gpu)
        }
        let part = (end - Double(count - 1) * every) / every
        if part < 0.5, count > 1 {
            out.removeLast()
        } else if let r = out.last {
            out[out.count - 1] = Rate(at: r.at, ane: r.ane / part, gpu: r.gpu / part)
        }
        return out
    }

    var peak: Int? { series.memory.map(\.high).max() }

    func span(at t: Double) -> Span? { spans.last { $0.from <= t } }

    func cycle(at t: Double) -> Laid? { laid.first { $0.from <= t && t < $0.to } }

    /// Each unit's rate around `t`, in TFLOP/s: over `window` centred on it, the render's ends cutting it short; `nil` where no
    /// call ran.
    func rate(at t: Double) -> (ane: Double, gpu: Double)? {
        let r = series.rate(from: max(0, t - Self.window / 2), to: min(duration, t + Self.window / 2))
        return r.ane + r.gpu > 0 ? r : nil
    }

    func level(at t: Double) -> Engine.MemoryLevel? { levels.last { $0.at <= t } }

    /// The highest footprint of the bucket at `t`.
    func footprint(at t: Double) -> Int? {
        let i = Int(t / series.step)
        return series.memory.last { $0.index <= i }?.high
    }

    // ── The figures ──

    /// A figure and what it is.
    struct Figure: Equatable { let value, words: String }

    /// **The memory held over the memory allowed, the rate, the time**: at the instant `at`; without it, now and what is left
    /// while it renders (`remaining`), and once over the most it held, the denoising's mean rate and the whole time.
    func figures(at: Double?, remaining: Double?) -> [Figure] {
        let allowed = String(localized: "of \(Figures.memory(limit)) allowed")
        if let at {
            let rate = rate(at: at)
            return [Figure(value: footprint(at: at).map(Figures.memory) ?? "—", words: allowed),
                    Figure(value: rate.map { Figures.tflops($0.ane + $0.gpu) } ?? "—", words: "TFLOP/s"),
                    Figure(value: Figures.seconds(at), words: span(at: at)?.stage.label ?? "")]
        }
        if live {
            // Over the last second the calls reached: one that runs tells its work when it ends.
            let end = series.compute.last.map { Double($0.index + 1) * series.step }
            let rate = end.map { series.rate(from: max(0, $0 - 1), to: $0) }
            return [Figure(value: series.memory.last.map { Figures.memory($0.high) } ?? "—", words: allowed),
                    Figure(value: rate.map { Figures.tflops($0.ane + $0.gpu) } ?? "—", words: "TFLOP/s"),
                    Figure(value: remaining.map(Figures.duration) ?? "—", words: String(localized: "left"))]
        }
        return [Figure(value: peak.map(Figures.memory) ?? "—", words: String(localized: "at most, of \(Figures.memory(limit))")),
                Figure(value: mean.map(Figures.tflops) ?? "—", words: String(localized: "TFLOP/s on average")),
                Figure(value: Figures.duration(duration), words: String(localized: "in all"))]
    }

    /// What the three figures leave out of the instant `at`: the weights in the memory, the groups kept, each unit's rate, its
    /// rows, how busy it was.
    func detail(at: Double) -> String {
        var parts: [String] = []
        if let l = level(at: at), l.floor != nil, l.weights > 0 { parts.append(String(localized: "weights \(Figures.memory(l.weights))")) }
        if let span = span(at: at), span.groups > 0 {
            parts.append(span.kept >= span.groups ? String(localized: "all \(span.groups) weight groups kept")
                                                   : String(localized: "\(span.kept) of \(span.groups) weight groups kept"))
        }
        let c = cycle(at: at)
        if let rate = rate(at: at), rate.ane > 0 || (c?.rows ?? 0) > 0 {
            parts.append(String(localized: "Neural Engine \(Figures.tflops(rate.ane)) + GPU \(Figures.tflops(rate.gpu)) TFLOP/s"))
        }
        if let c {
            parts.append(c.rows > 0 ? String(localized: "\(c.rows) rows on the Neural Engine") : String(localized: "GPU only"))
            if let busy = c.busy {
                let ane = Figures.percent(Int((busy.ane * 100).rounded())), gpu = Figures.percent(Int((busy.gpu * 100).rounded()))
                parts.append(String(localized: "busy: Neural Engine \(ane), GPU \(gpu)"))
            }
        }
        return parts.joined(separator: " · ")
    }
}
