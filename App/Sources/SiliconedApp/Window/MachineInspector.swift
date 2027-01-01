// **The « Machine » window**: what the Mac does, in time — a floating panel (`MachinePanel.swift`), opened by the render's progress
// (`ProgressIndicator`, a grid's running cell), by Core AI's light in the line (`CoreAIMark`) and by Window › Machine (⌥⌘U):
//
//     MacBook Pro
//     Apple M1 Pro, 16 GB
//     4.5 GB                7.6                 18 s
//     of 10 GB allowed      TFLOP/s             left
//     Memory                                    max 4.6 GB
//     ┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄
//     ▁▂▅▅▅▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆│
//     ■ Weights ■ Calculation ■ App ┄ limit
//     Throughput                                max 7.9 TFLOP/s
//     ▁▃▃▃▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆│
//     Text  DiT                              VAE
//     ■ GPU ■ Neural Engine
//     Core AI                              compiling
//     Compiled for This Mac                1.2 GB  [Erase…]
//
// - **The Mac that computes**: this one, or the lender in a mirror — named by its model, not by the name its owner gave it.
// - **Three figures**: the memory held over the memory allowed, the rate, the time left; under the pointer, those of the instant,
//   and what else it was made of under the graphs (`MachineTimeline.figures`, `detail`).
// - **One axis for both graphs**, what is still to come on it while a render runs. The memory: the app (the process's footprint
//   before the engine's stages opened), the model's weights they hold (`Engine.MemoryLevel`), and above them the calculation (the
//   stages' tensors and Core AI's working memory), under Siliconed's limit. The throughput: what the calls executed, the Neural
//   Engine's over the GPU's (`Engine.MachineSeries.compute`).
// - **One color per role** (`Palette.weights` and those after it), no yellow: it is a series'.
// - **Core AI**: what it compiles now, the models after it; what it compiled for this Mac, its weight on the disk, and « Erase… »
//   (`EraseCompiledButton`, as in Settings › Macs). Nothing said when nothing compiles: no news, no line.
// - **Its refresh is the data's**: the memory and the calls come four times a second while a stage is open, the time left every
//   second; the pointer redraws the figures and the lines over the graphs, neither the timeline nor the graphs (`RenderTimeline`).

import AppKit
import SiliconedKit
import SwiftUI
import UniformTypeIdentifiers

struct MachineInspector: View {
    let app: AppState

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                mac
                render
                // Read every second for a render's compilation burst (`Measures.burst`); paused at rest.
                TimelineView(.animation(minimumInterval: 1, paused: !app.inProgress)) { context in coreAI(now: context.date) }
            }
            .padding(.horizontal, 22).padding(.bottom, 20).padding(.top, 6)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .scrollBounceBehavior(.basedOnSize)
        .frame(minWidth: 400, minHeight: 320)
        .background(Palette.column)
    }

    private var m: Measures { app.measurements }

    @ViewBuilder private var render: some View {
        let live = app.currentJob != nil && m.job?.ordinal == app.currentJob?.ordinal
        if m.series.memory.isEmpty {
            VStack(alignment: .leading, spacing: 4) {
                Text(app.inProgress ? "The render begins." : "No renders yet.")
                Text("Siliconed holds at most \(Figures.memory(app.memoryCeiling)) of memory.")
                    .foregroundStyle(Palette.secondary)
                    .help("Siliconed’s memory limit, set in Settings › Macs: the most the engine holds while it renders")
            }
            .font(.callout)
        } else {
            TimelineView(.animation(minimumInterval: 1, paused: !live)) { context in
                let remaining = live && !app.compilingCoreAI ? app.remaining(at: context.date) : nil
                RenderTimeline(timeline: MachineTimeline(series: m.series, held: m.held, live: live, remaining: remaining, ceiling: app.memoryCeiling),
                               remaining: remaining)
            }
        }
    }

    // ── The Mac ──

    private static let this = Mac.current()

    /// The Mac that computes: this one, or the lender in a mirror (`nil` fields until it said its machine; `lender`, its
    /// name, only in a mirror).
    private var machine: (hardwareModel: String?, chip: String?, memory: Int?, lender: String?) {
        if let mirror = app.mirror {
            let r = app.mirrorMachine
            return (r?.hardwareModel, r?.chip, r?.memoryBytes, mirror.macName)
        }
        return (Self.this.hardwareModel, Self.this.chip, Self.this.memoryBytes, nil)
    }

    /// « MacBook Pro », as the system names `hw.model`; `nil` for one it does not know.
    private static func modelName(_ hardwareModel: String?) -> String? {
        guard let h = hardwareModel,
              let t = UTType(tag: h, tagClass: UTTagClass(rawValue: "com.apple.device-model-code"), conformingTo: nil),
              !t.isDynamic else { return nil }
        return t.localizedDescription
    }

    private var mac: some View {
        let mac = machine
        return VStack(alignment: .leading, spacing: 2) {
            Text(verbatim: Self.modelName(mac.hardwareModel) ?? mac.chip ?? "Mac").font(.system(size: 17, weight: .semibold))
            Text(verbatim: [mac.chip, mac.memory.map(Figures.memory)].compactMap { $0 }.joined(separator: ", "))
                .font(.callout).foregroundStyle(Palette.secondary)
            if let lender = mac.lender {
                Text("Renders on “\(lender)”").font(.callout).foregroundStyle(Palette.secondary)
            }
        }
        .accessibilityElement(children: .combine)
    }

    // ── Core AI ──

    /// **What Core AI compiles, and what it compiled**: a preparation under way (`AppState.compilingAhead`) — its model,
    /// its size, the specialization it is at of its key's, the models after it —, or the render's own; then what is
    /// compiled for this Mac (not a mirror's: its disk is the other Mac's).
    @ViewBuilder private func coreAI(now: Date) -> some View {
        let rendering = app.inProgress && m.compiling(at: now)
        if app.mirror == nil || app.compilingAhead != nil || rendering {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text(verbatim: "Core AI").font(.callout.weight(.semibold))
                    Spacer()
                    if app.compilingCoreAI { Text("compiling").font(.callout).foregroundStyle(Palette.secondary) }
                }
                if let p = app.compilingAhead {
                    Text(verbatim: "\(app.modelName(p.model)) · \(Figures.size(p.width, p.height)) · \(p.at)/\(p.of)").monospacedDigit()
                    if !p.next.isEmpty {
                        Text("then \(p.next.map(app.modelName).formatted(.list(type: .and)))").foregroundStyle(Palette.secondary)
                    }
                } else if rendering, let job = m.job {
                    Text(verbatim: job.legend)
                }
                if app.mirror == nil { CompiledLine(app: app) }
            }
            .font(.callout)
        }
    }
}

/// **What Core AI compiled for this Mac**: its weight on the disk, weighed when the window opens and when a compilation
/// or an erasure ends, and « Erase… ».
private struct CompiledLine: View {
    let app: AppState

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text("Compiled for This Mac").foregroundStyle(Palette.secondary)
            Spacer(minLength: 12)
            Text(verbatim: words).monospacedDigit()
            EraseCompiledButton(app: app)
        }
        .font(.callout)
        .task(id: app.compilingCoreAI || app.erasingCompiled) {
            if !app.compilingCoreAI && !app.erasingCompiled { await app.weighCompiled() }
        }
    }

    private var words: String {
        if app.erasingCompiled { return String(localized: "Erasing…") }
        guard let bytes = app.compiledBytes else { return "—" }
        return bytes == 0 ? String(localized: "Nothing compiled yet.") : Figures.disk(bytes)
    }
}

// MARK: - The render in time

/// **The figures, the memory and the throughput of one render, on one time axis.** The timeline comes built from the render's
/// data; the pointer's instant is read only by the figures, the detail and the lines (`$hover`, never `hover`, in this body), so a
/// move redraws them and neither rebuilds the timeline nor redraws the graphs.
struct RenderTimeline: View {
    let timeline: MachineTimeline
    let remaining: Double?
    /// The instant under the pointer, in seconds on the render's clock.
    @State private var hover: Double?

    var body: some View {
        let t = timeline
        VStack(alignment: .leading, spacing: 0) {
            FiguresRow(timeline: t, remaining: remaining, hover: $hover).padding(.bottom, 14)
            UnitsBar(share: t.neuralShare).padding(.bottom, 16)
            title("Memory", right: t.peak.map { String(localized: "max \(Figures.memory($0))") })
            lane(height: 110, t) { MemoryLane(timeline: t).equatable() }
            Legend(items: [(Palette.weights, String(localized: "Weights")), (Palette.calculation, String(localized: "Calculation")),
                           (Palette.resting, String(localized: "App"))],
                   dashed: t.limit > 0 ? String(localized: "limit") : nil)
                .padding(.top, 8)
            title("Throughput", right: t.mean.map { String(localized: "\(Figures.tflops($0)) TFLOP/s, denoising mean") }).padding(.top, 16)
            lane(height: 90, t) { ComputeLane(timeline: t).equatable() }
            StageAxis(timeline: t).equatable().frame(height: 16).padding(.top, 6)
            Legend(items: [(Palette.gpu, "GPU"), (Palette.neuralEngine, "Neural Engine")]).padding(.top, 8)
            Detail(timeline: t, hover: $hover).padding(.top, 8)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text(verbatim: (t.figures(at: nil, remaining: remaining).map { "\($0.value) \($0.words)" }
            + [t.neuralShare.map { String(localized: "Neural Engine") + " " + Figures.percent(Int(($0 * 100).rounded())) }].compactMap { $0 }).joined(separator: ", ")))
    }

    private func title(_ title: LocalizedStringKey, right: String?) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Text(title).font(.callout.weight(.semibold))
            Spacer()
            if let right { Text(verbatim: right).font(.caption).monospacedDigit().foregroundStyle(Palette.secondary) }
        }
        .padding(.bottom, 8)
    }

    /// A graph, the line of now and the pointer's over it: hovered, the instant is the figures'.
    private func lane(height: CGFloat, _ t: MachineTimeline, @ViewBuilder _ content: () -> some View) -> some View {
        let graph = content()
        let hover = $hover
        return GeometryReader { g in
            ZStack(alignment: .topLeading) {
                graph
                if t.live {
                    Rectangle().fill(Color.primary).frame(width: 1, height: g.size.height)
                        .offset(x: min(g.size.width - 1, g.size.width * CGFloat(t.duration / t.whole)))
                }
                PointerLine(hover: hover, whole: t.whole, size: g.size)
            }
            .contentShape(Rectangle())
            .onContinuousHover { phase in
                switch phase {
                case .active(let p): hover.wrappedValue = min(max(0, Double(p.x / max(g.size.width, 1)) * t.whole), t.duration)
                case .ended: hover.wrappedValue = nil
                }
            }
        }
        .frame(height: height)
    }
}

/// The three figures, those of the instant under the pointer while there is one.
private struct FiguresRow: View {
    let timeline: MachineTimeline
    let remaining: Double?
    @Binding var hover: Double?

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            ForEach(Array(timeline.figures(at: hover, remaining: remaining).enumerated()), id: \.offset) { _, f in
                VStack(alignment: .leading, spacing: 1) {
                    Text(verbatim: f.value).font(.system(size: 24, weight: .semibold)).monospacedDigit()
                    Text(verbatim: f.words).font(.callout).foregroundStyle(Palette.secondary)
                }
                .lineLimit(1).minimumScaleFactor(0.7)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }
}

/// What else the instant under the pointer was made of; its room is kept, so that nothing moves as the pointer comes.
private struct Detail: View {
    let timeline: MachineTimeline
    @Binding var hover: Double?

    var body: some View {
        Text(verbatim: hover.map(timeline.detail) ?? " ").font(.caption).monospacedDigit().foregroundStyle(Palette.secondary)
            .lineLimit(2, reservesSpace: true)
            .frame(maxWidth: .infinity, alignment: .topLeading)
    }
}

/// The pointer's line across a graph, at its instant.
private struct PointerLine: View {
    @Binding var hover: Double?
    let whole: Double
    let size: CGSize

    var body: some View {
        if let hover {
            Rectangle().fill(Color.primary.opacity(0.55)).frame(width: 1, height: size.height)
                .offset(x: min(size.width - 1, size.width * CGFloat(hover / whole)))
        }
    }
}

/// **An area under a smooth line through its points**, flat at each of them: it reaches every point and never passes one, so a
/// crest is drawn as high as it was measured, and two areas stacked on the same instants never cross. Before the first point and
/// after the last, level to the edges it is given.
enum Curve {
    static func line(_ points: [CGPoint], from left: CGFloat, to right: CGFloat) -> Path {
        Path { p in
            guard let first = points.first, let last = points.last else { return }
            p.move(to: CGPoint(x: min(left, first.x), y: first.y))
            p.addLine(to: first)
            for (a, b) in zip(points, points.dropFirst()) {
                let middle = (a.x + b.x) / 2
                p.addCurve(to: b, control1: CGPoint(x: middle, y: a.y), control2: CGPoint(x: middle, y: b.y))
            }
            if right > last.x { p.addLine(to: CGPoint(x: right, y: last.y)) }
        }
    }

    /// The areas of `stack`, the lowest first, each from the line under it: filled from the highest down, a line of the ground
    /// between two (it tells them apart where their colors would not). Clipped at `right`, the render's end.
    static func fill(_ context: GraphicsContext, _ size: CGSize, right: CGFloat, _ stack: [(points: [CGPoint], color: Color)]) {
        var context = context
        context.clip(to: Path(CGRect(x: 0, y: 0, width: right, height: size.height)))
        for (n, layer) in stack.enumerated().reversed() {
            let line = line(layer.points, from: 0, to: right)
            guard let end = line.currentPoint else { continue }
            var area = line
            area.addLine(to: CGPoint(x: end.x, y: size.height))
            area.addLine(to: CGPoint(x: 0, y: size.height))
            area.closeSubpath()
            context.fill(area, with: .color(layer.color))
            if n < stack.count - 1 { context.stroke(line, with: .color(Palette.column), lineWidth: 1) }
        }
    }
}

/// A thin line where each stage but the first begins.
private func separators(_ context: GraphicsContext, _ size: CGSize, _ t: MachineTimeline) {
    for s in t.spans.dropFirst() {
        let x = size.width * CGFloat(s.from / t.whole)
        context.stroke(Path { $0.move(to: CGPoint(x: x, y: 0)); $0.addLine(to: CGPoint(x: x, y: size.height)) },
                       with: .color(Palette.hairline), lineWidth: 1)
    }
}

/// **The memory**: the app, the weights over it, the calculation above, each step at its highest reading
/// (`MachineSeries.crests`); Siliconed's limit dashed across.
private struct MemoryLane: View, Equatable {
    let timeline: MachineTimeline

    var body: some View {
        Canvas { context, size in
            let t = timeline
            let top = Double(max(t.limit, t.peak ?? 0, 1)) * 1.08
            separators(context, size, t)
            func points(_ bytes: (Engine.MachineSeries.Crest) -> Int) -> [CGPoint] {
                t.crests.map { CGPoint(x: size.width * CGFloat($0.at / t.whole), y: size.height * CGFloat(1 - Double(bytes($0)) / top)) }
            }
            Curve.fill(context, size, right: size.width * CGFloat(t.duration / t.whole),
                       [(points { $0.base }, Palette.resting), (points { $0.base + $0.weights }, Palette.weights), (points { $0.high }, Palette.calculation)])
            if t.limit > 0 {
                let y = size.height * CGFloat(1 - Double(t.limit) / top)
                context.stroke(Path { $0.move(to: CGPoint(x: 0, y: y)); $0.addLine(to: CGPoint(x: size.width, y: y)) },
                               with: .color(Palette.secondary), style: StrokeStyle(lineWidth: 1, dash: [5, 4]))
            }
        }
    }
}

/// **The throughput, in TFLOP/s**: the GPU's, the Neural Engine's over it, each step at its mean; the scale is the highest rate
/// measured.
private struct ComputeLane: View, Equatable {
    let timeline: MachineTimeline

    var body: some View {
        Canvas { context, size in
            let t = timeline, top = max(t.top, 0.1) * 1.05
            separators(context, size, t)
            func points(_ rate: (MachineTimeline.Rate) -> Double) -> [CGPoint] {
                t.rates.map { CGPoint(x: size.width * CGFloat($0.at / t.whole), y: size.height * CGFloat(max(0, 1 - rate($0) / top))) }
            }
            var stack = [(points: points { $0.gpu }, color: Palette.gpu)]
            if t.rates.contains(where: { $0.ane > 0 }) { stack.append((points { $0.gpu + $0.ane }, Palette.neuralEngine)) }
            Curve.fill(context, size, right: size.width * CGFloat(t.duration / t.whole), stack)
        }
    }
}

/// **The stages under both graphs**, each name where its stage begins, pushed right by the one before it and left by the edge (a
/// text of 1 s in a render of 40 s is 10 points wide). The VAE still to come is at the end of the axis.
struct StageAxis: View, Equatable {
    let timeline: MachineTimeline

    var body: some View {
        Canvas { context, size in
            let t = timeline
            var names = t.spans.map { (Self.short($0.stage), size.width * CGFloat($0.from / t.whole)) }
            if t.live, t.whole > t.duration, !t.spans.contains(where: { $0.stage == .decoding }) { names.append((Self.short(.decoding), size.width)) }
            let words = names.map { context.resolve($0.0.font(.callout).foregroundStyle(Palette.secondary)) }
            let widths = words.map { $0.measure(in: size).width }
            for (word, x) in zip(words, Self.places(names.map(\.1), widths: widths, in: size.width)) {
                context.draw(word, at: CGPoint(x: x, y: 0), anchor: .topLeading)
            }
        }
    }

    /// Where each name goes: at its own place or after the one before, then back inside the width from the last one.
    static func places(_ starts: [CGFloat], widths: [CGFloat], in width: CGFloat, gap: CGFloat = 8) -> [CGFloat] {
        var out = starts
        for i in out.indices.dropFirst() { out[i] = max(out[i], out[i - 1] + widths[i - 1] + gap) }
        var limit = width
        for i in out.indices.reversed() {
            out[i] = max(0, min(out[i], limit - widths[i]))
            limit = out[i] - gap
        }
        return out
    }

    private static func short(_ stage: Engine.Stage) -> Text {
        switch stage {
        case .writing: Text("Writer")
        case .text: Text("Text")
        case .image: Text("Image")
        case .denoising: Text(verbatim: "DiT")
        case .decoding: Text(verbatim: "VAE")
        }
    }
}

/// A graph's key: a swatch and its word each, a dashed line's word.
private struct Legend: View {
    let items: [(Color, String)]
    var dashed: String? = nil

    var body: some View {
        HStack(spacing: 14) {
            ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                HStack(spacing: 6) {
                    RoundedRectangle(cornerRadius: Corner.mark).fill(item.0).frame(width: 10, height: 10)
                    Text(verbatim: item.1)
                }
            }
            if let dashed {
                HStack(spacing: 6) {
                    Path { $0.move(to: CGPoint(x: 0, y: 5)); $0.addLine(to: CGPoint(x: 14, y: 5)) }
                        .stroke(Palette.secondary, style: StrokeStyle(lineWidth: 1, dash: [4, 3]))
                        .frame(width: 14, height: 10)
                    Text(verbatim: dashed).foregroundStyle(Palette.secondary)
                }
            }
            Spacer(minLength: 0)
        }
        .font(.callout)
    }
}
