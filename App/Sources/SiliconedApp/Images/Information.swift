// **Information: how an image was computed**, over the image itself, blurred — a sentence first, then a row per stage: its time, its
// memory, the unit that computed. While it renders, then for each image of the session. What it was made from is not here: the line
// is its recipe.
//
// Every figure is the engine's own count of that render (`Measures`, `Engine.Footprints`), never an estimate from a constant.

import SiliconedKit
import SwiftUI

/// Shows it, and leads back to the image: in the top band, and in the progress of a render.
struct InformationButton: View {
    let app: AppState
    /// The image looked at, whose model and time the help says.
    var entry: Entry?

    var body: some View {
        Button { app.show(information: !app.showsInformation) } label: {
            // Coloured only when on: a style of its own kept it bright beside the others in a window that is not the front one.
            if app.showsInformation {
                Label("Back to the Image", systemImage: "info.circle.fill").foregroundStyle(Palette.live)
            } else {
                Label("Information", systemImage: "info.circle")
            }
        }
        .disabled(!app.hasInformation)
        .help(help)
    }

    private var help: Text {
        if app.showsInformation { return Text("Back to the image (⌘I, Esc)") }
        guard let entry else { return Text("Information: how the image was made (⌘I)") }
        // A crop took no time of its own.
        let what = entry.settings.modelName + (entry.cropped == nil ? ", " + Figures.duration(entry.seconds) : "")
        return Text("Information: \(what), stage by stage (⌘I)")
    }
}

struct InformationPanel: View {
    let app: AppState
    /// What the band, the line and the progress take of the window.
    let room: EdgeInsets

    var body: some View {
        // The clock moves the elapsed time and the end of a compilation's burst; at rest it stops.
        TimelineView(.animation(minimumInterval: 1, paused: !live)) { context in
            if let made = live ? Computed(rendering: app, at: context.date) : app.selectedEntry.map(Computed.init) {
                ScrollFit { ScrollView(.vertical) { page(made).frame(maxWidth: .infinity) }.scrollBounceBehavior(.basedOnSize) }
            }
        }
        .padding(room)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var live: Bool { app.currentJob != nil && (app.followsRender || app.history.isEmpty) }

    private func page(_ made: Computed) -> some View {
        let shares = made.shares
        return VStack(alignment: .leading, spacing: 0) {
            Text(verbatim: made.headline).font(.system(size: 26, weight: .semibold)).monospacedDigit()
                .fixedSize(horizontal: false, vertical: true).accessibilityAddTraits(.isHeader)
            Text(verbatim: made.summary).font(.callout).monospacedDigit().foregroundStyle(Palette.secondary)
                .fixedSize(horizontal: false, vertical: true).padding(.top, 5)
            if !made.stages.isEmpty {
                UnitsBar(share: made.neuralShare).padding(.top, 18)
                VStack(spacing: 0) {
                    ForEach(Array(zip(made.stages, shares)), id: \.0.id) { stage, share in
                        Rectangle().fill(Palette.hairline).frame(height: 1)
                        StageRow(stage: stage, share: share)
                    }
                }
                .padding(.top, 16)
                Text("The recipe is in the bar below.").font(.callout).foregroundStyle(Palette.secondary).padding(.top, 8)
            }
        }
        .textSelection(.enabled)
        .padding(.horizontal, 28).padding(.top, 22).padding(.bottom, 20)
        .frame(maxWidth: 920)
        .lineGlass(RoundedRectangle(cornerRadius: Corner.glass, style: .continuous))
        .padding(.horizontal, 28).padding(.vertical, 12)
    }
}

// MARK: - What is read

/// **How a render was computed, or is being**: an image's, or the one under way.
@MainActor
struct Computed {
    struct Stage: Identifiable {
        let id: Engine.Stage
        var seconds: Double?
        /// Its work in a word: the text encoder's file, the DiT's steps.
        var work: String?
        /// What it does now, or did besides computing.
        var note: String?
        var running = false
        var file: (name: String, format: String?)?
        var held: Engine.Held?

        /// The footprint at its most, which the limit bounds; what lay above the floor, in a render that did not tell it.
        var memory: Int? { held.map { max($0.process, $0.held) }.flatMap { $0 > 0 ? $0 : nil } }

        /// Who computed: « GPU », « Neural Engine », or both with the Neural Engine's share of the work; `nil` before it is known.
        var units: String? {
            guard held != nil, !(running && id == .denoising && neuralShare == nil) else { return nil }
            let share = Int(((neuralShare ?? 0) * 100).rounded())
            switch share {
            case 0: return "GPU"
            case 100: return String(localized: "Neural Engine")
            default: return String(localized: "GPU and Neural Engine (\(Figures.percent(share)))")
            }
        }

        /// While it runs, what the Neural Engine takes now; over, what it took of the whole.
        var neuralShare: Double? { held?.neuralShare(now: running) }

        /// The mean over its engine stages' spans, what a cycle's start loaded inside: a cycle's own rate leaves it out,
        /// and weighted by its whole seconds it said too much.
        var tflops: Double? {
            let runs = held.map { h in h.work.map { ($0.tflops, $0.seconds) } } ?? []
            let seconds = runs.reduce(0) { $0 + $1.1 }
            return seconds > 0 ? runs.reduce(0) { $0 + $1.0 * $1.1 } / seconds : nil
        }
    }

    /// « 48 sec, 44 sec of it in the DiT ».
    let headline: String
    /// The model, and the memory under this Mac's limit.
    let summary: String
    private(set) var stages: [Stage] = []
    private(set) var total = 0.0

    /// **The Neural Engine's share of the DiT**: none once a DiT is over that told none, unknown before its first step ends.
    var neuralShare: Double? {
        guard let dit = stages.first(where: { $0.id == .denoising }) else { return nil }
        return dit.neuralShare ?? (dit.running || dit.seconds == nil ? nil : 0)
    }

    /// Each stage's part of the time, 0 to 1.
    var shares: [Double] {
        let lengths = TimeShares.lengths(stages.map { ($0.seconds, $0.running) }, elapsed: total)
        let whole = max(lengths.reduce(0, +), 0.001)
        return lengths.map { $0 / whole }
    }

    init(_ e: Entry) {
        // An enlargement or a crop was not rendered: no stage.
        if let factor = e.enlarged {
            headline = String(localized: "Enlarged ×\(factor) in \(Figures.duration(e.seconds))")
            summary = DetailedEnlargement.maker(e).map { e.brought != nil ? String(localized: "By \($0.name), from an image you brought in") : String(localized: "By \($0.name), from an image of this gallery") }
                ?? String(localized: "By macOS, from an image of this gallery")
            return
        }
        if e.cropped != nil {
            headline = String(localized: "Cropped, not rendered")
            summary = String(localized: "The image it was cut from has its own information")
            return
        }
        let t = e.timings
        let times: [(Engine.Stage, Double)] = [(.writing, t.writing), (.text, t.text), (.image, t.encoding), (.denoising, t.denoising), (.decoding, t.decoding)]
        let stages = times.filter { $0.1 > 0 || $0.0 == .text || $0.0 == .denoising || $0.0 == .decoding }.map { stage, seconds in
            let held = e.footprints.stages.first { $0.stage == stage }
            var s = Stage(id: stage, seconds: seconds, file: Self.file(stage, e.settings, metadata: e.metadata), held: held)
            s.work = Self.work(s, steps: e.settings.steps, evaluations: e.evaluations)
            if let c = held?.compilation, c > 0 { s.note = String(localized: "\(Figures.seconds(c)) compiled by Core AI") }
            return s
        }
        headline = Self.headline(total: t.total, stages)
        summary = Self.summary(e.settings.modelName, stages)
        (self.stages, total) = (stages, t.total)
    }

    init?(rendering app: AppState, at now: Date) {
        guard let job = app.currentJob else { return nil }
        let m = app.measurements
        if job.enlargement != nil {
            total = m.begin.map { max(0, now.timeIntervalSince($0)) } ?? 0
            headline = [String(localized: "\(Figures.duration(total)) so far"), app.remaining(at: now).map { String(localized: "\(Figures.duration($0)) left") }]
                .compactMap { $0 }.joined(separator: ", ")
            summary = job.legend + " · " + (app.stepWords ?? app.stageWords)
            return
        }
        let sources = !job.references.isEmpty || job.start != nil || job.end != nil
        let known: [Engine.Stage] = [.text] + (sources ? [.image] : []) + [.denoising, .decoding]
        let stages = (m.plan?.stages ?? known).map { stage in
            var s = Stage(id: stage, file: Self.file(stage, job.settings, metadata: [:]), held: m.held.first { $0.stage == stage })
            s.running = app.stage == stage
            switch stage {
            case .writing: break
            case .text: s.seconds = m.encoder.map { $0 + (m.tokenizer ?? 0) }
            case .image: s.seconds = m.encoding
            case .denoising: s.seconds = m.stepSeconds.contains { !$0.isEmpty } ? m.stepSeconds.reduce(0) { $0 + $1.reduce(0, +) } : nil
            case .decoding: s.seconds = m.decodings.isEmpty ? nil : m.decodings.reduce(0, +)
            }
            s.work = stage == .denoising && s.running && app.totalSteps > 0 ? String(localized: "step \(app.currentStep)/\(app.totalSteps)")
                : Self.work(s, steps: job.settings.steps, evaluations: nil)
            if m.compiling(stage, at: now) { s.note = String(localized: "Core AI compiling…") }
            else if stage == .text, m.textCached { s.note = String(localized: "read from the session’s cache") }
            return s
        }
        total = m.begin.map { max(0, now.timeIntervalSince($0)) } ?? 0
        let elapsed = String(localized: "\(Figures.duration(total)) so far")
        headline = app.compilingCoreAI ? elapsed
            : [elapsed, app.remaining(at: now).map { String(localized: "\(Figures.duration($0)) left") }].compactMap { $0 }.joined(separator: ", ")
        summary = Self.summary(job.settings.modelName, stages)
        self.stages = stages
    }

    /// The whole, and the stage that took most of it.
    private static func headline(total: Double, _ stages: [Stage]) -> String {
        let whole = Figures.duration(total)
        guard let longest = stages.max(by: { ($0.seconds ?? 0) < ($1.seconds ?? 0) }), let s = longest.seconds, s > 0 else { return whole }
        let part = Figures.duration(s)
        return switch longest.id {
        case .writing: String(localized: "\(whole), \(part) of it in the writer")
        case .text: String(localized: "\(whole), \(part) of it in the text encoder")
        case .image: String(localized: "\(whole), \(part) of it in the image encoder")
        case .denoising: String(localized: "\(whole), \(part) of it in the DiT")
        case .decoding: String(localized: "\(whole), \(part) of it in the VAE decoder")
        }
    }

    /// The model with its DiT's format, and the most memory held under the limit: once a stage has told it.
    private static func summary(_ model: String, _ stages: [Stage]) -> String {
        let format = stages.first { $0.id == .denoising }?.file?.format
        let name = [model, format].compactMap { $0 }.joined(separator: " · ")
        guard let most = stages.compactMap(\.memory).max(), let limit = stages.compactMap({ $0.held?.budget }).max(), limit > 0 else { return name }
        return String(localized: "\(name), at most \(Figures.memory(most)) of memory, of the \(Figures.memory(limit)) allowed")
    }

    private static func work(_ s: Stage, steps: Int, evaluations: Int?) -> String? {
        switch s.id {
        case .text: s.file.map { $0.name.hasSuffix(".safetensors") ? String($0.name.dropLast(".safetensors".count)) : $0.name }
        case .denoising:
            if let evaluations, evaluations != steps { String(localized: "\(evaluations) of \(steps) steps") } else { String(localized: "\(steps) steps") }
        case .writing, .image, .decoding: nil
        }
    }

    /// The file a stage read its weights from, and their format: what the image's own metadata say, or its job's settings.
    private static func file(_ stage: Engine.Stage, _ settings: RenderSettings, metadata: [String: String]) -> (String, String?)? {
        let component: Component
        switch stage {
        case .writing: return nil
        case .text: component = .text
        case .denoising: component = .dit
        case .image, .decoding: component = .vae
        }
        if let said = metadata[component.key].flatMap(WeightsFile.parse) { return (said.name, said.format?.label) }
        return settings.weights[component].map { (WeightsFile(component: component, place: $0, format: nil).stem, nil) }
    }
}

extension Engine.Stage {
    fileprivate var title: LocalizedStringKey {
        switch self {
        case .writing: "Writer"
        case .text: "Text encoder"
        case .image: "Image encoder"
        case .denoising: "DiT"
        case .decoding: "VAE decoder"
        }
    }
}

/// **A stage**: what it is and who computed it, its part of the time as a bar, its time, its memory. The rest on hover: its file, its
/// memory's base, its TFLOP/s.
private struct StageRow: View {
    let stage: Computed.Stage
    let share: Double

    var body: some View {
        HStack(spacing: 18) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 7) {
                    Text(stage.id.title).font(.system(size: 15, weight: .semibold)).lineLimit(1)
                    if stage.running { ProgressView().controlSize(.mini) }
                }
                if !words.isEmpty {
                    Text(verbatim: words).font(.callout).monospacedDigit().foregroundStyle(Palette.secondary).lineLimit(2).truncationMode(.middle)
                }
                if let note = stage.note {
                    Text(verbatim: note).font(.caption).monospacedDigit().foregroundStyle(stage.running ? Palette.live : Palette.secondary)
                }
            }
            .frame(width: 270, alignment: .leading)
            // No colour of its own: here the colours are the two units' (`UnitsBar`).
            GeometryReader { g in
                Capsule().fill(Palette.well)
                    .overlay(alignment: .leading) {
                        if share > 0 { Capsule().fill(Palette.secondary).frame(width: max(8, g.size.width * share)) }
                    }
            }
            .frame(height: 8)
            .accessibilityHidden(true)
            Text(verbatim: stage.seconds.map { Figures.seconds($0) } ?? "—").font(.system(size: 15)).frame(minWidth: 66, alignment: .trailing)
            Text(verbatim: stage.memory.map { Figures.memory($0) } ?? "—").font(.system(size: 15)).foregroundStyle(Palette.secondary)
                .frame(minWidth: 72, alignment: .trailing)
        }
        .monospacedDigit()
        .padding(.vertical, 10)
        .frame(minHeight: 58)
        .contentShape(Rectangle())
        .help(details)
        .accessibilityElement(children: .combine)
    }

    private var words: String { [stage.work, stage.units].compactMap { $0 }.joined(separator: ", ") }

    private var details: String {
        var lines: [String] = []
        if let file = stage.file { lines.append([file.name, file.format].compactMap { $0 }.joined(separator: " · ")) }
        if let h = stage.held, h.held > 0 {
            lines.append(String(localized: "base \(Figures.memory(h.counted)) · peak \(Figures.memory(h.held)) under the limit of \(Figures.memory(h.budget))"))
        }
        if let rate = stage.tflops, rate > 0 { lines.append("\(Figures.tflops(rate)) TFLOP/s") }
        return lines.joined(separator: "\n")
    }
}
