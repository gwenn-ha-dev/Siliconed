// The gallery's tiles that live: a render waiting, the render under way, the new image. An image's is a layer (`GalleryTiles`).

import AppKit
import SiliconedKit
import SwiftUI
import UniformTypeIdentifiers

/// **A render that waits**, after the one under way: noise in the shape of its image, when it starts — learned on this Mac —, its prompt,
/// whole on hover, and its ✕. A double-click puts its recipe in the line, to change it where it waits (`AppState.amend`); the
/// gallery takes its clicks and says its help (`GalleryTiles.waiting`), the button is VoiceOver's.
struct GhostTile: View {
    let app: AppState
    let job: Job
    let side: Double
    let waits: QueueWaits
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        let size = GalleryLayout.size(Double(job.settings.format.width), Double(job.settings.format.height), side: side)
        let shape = RoundedRectangle(cornerRadius: Corner.tile, style: .continuous)
        ZStack(alignment: .bottomLeading) {
            Noise(scheme: scheme)
            VStack(alignment: .leading, spacing: 2) {
                Text(verbatim: job.settings.prompt).font(.caption).foregroundStyle(Palette.secondary).lineLimit(2)
                WaitWords(waits: waits, job: job).font(.callout).lineLimit(2)
            }
            .padding(10)
        }
        .frame(width: size.width, height: size.height)
        .clipShape(shape)
        .overlay(shape.strokeBorder(app.amended?.id == job.id ? Palette.live : Palette.hairline, lineWidth: app.amended?.id == job.id ? 2 : 1))
        .overlay(alignment: .topTrailing) {
            Button { app.remove(job) } label: {
                Image(systemName: "xmark.circle.fill").symbolRenderingMode(.palette).foregroundStyle(.white, Palette.scrim)
            }
            .buttonStyle(.plain).padding(3)
            .help("Remove from the queue")
            .accessibilityLabel(Text("Remove from the queue"))
        }
        .accessibilityElement(children: .contain)
        .accessibilityAction(named: Text("Change This Render")) { app.amend(job) }
        .accessibilityLabel(Text(verbatim: job.settings.prompt))
    }

}

/// When a render that waits starts (`QueueWaits`).
struct WaitWords: View {
    let waits: QueueWaits
    let job: Job

    var body: some View { Text(verbatim: words).monospacedDigit() }

    /// Nothing timed yet: that it waits, no more.
    private var words: String {
        guard let start = waits.starts[job.ordinal], start.isComplete, start.seconds >= 1 else { return String(localized: "Waiting") }
        return String(localized: "Waiting, in \(Figures.duration(start.seconds))")
    }
}

/// **When each render that waits starts, each second**: one clock and one count for them all, where each tile had its own and went
/// through the queue down to itself.
@MainActor @Observable final class QueueWaits {
    /// By the job's ordinal.
    private(set) var starts: [Int: AppState.QueueStart] = [:]
    @ObservationIgnored private var clock: Task<Void, Never>?

    /// Runs while something shows them.
    func run(_ on: Bool, _ app: AppState) {
        guard on != (clock != nil) else { return }
        clock?.cancel()
        clock = nil
        guard on else { return }
        starts = app.queueStarts(at: Date()).starts
        clock = Task { [weak self, weak app] in
            while (try? await Task.sleep(for: .seconds(1))) != nil {
                guard let self, let app else { return }
                self.starts = app.queueStarts(at: Date()).starts
            }
        }
    }

    /// The queue changed: not at the next second.
    func refresh(_ app: AppState) { if clock != nil { starts = app.queueStarts(at: Date()).starts } }
}

extension AppState {
    /// The time before a render starts, and whether all of it is known (`remainingInQueue`).
    struct QueueStart: Equatable { var seconds: Double, isComplete: Bool }

    /// When each render of the queue starts, by its ordinal, and when all are done: the queue gone through once.
    func queueStarts(at date: Date) -> (starts: [Int: QueueStart], end: QueueStart) {
        let running = remaining(at: date)
        var next = QueueStart(seconds: running ?? 0, isComplete: !inProgress || running != nil)
        var starts: [Int: QueueStart] = [:]
        for job in file {
            starts[job.ordinal] = next
            if let e = estimation(job) { next.seconds += e } else { next.isComplete = false }
            // A render still to prepare takes a time no count says.
            if next.isComplete, mirror == nil, !preparedShapes.contains(shape(of: job)) { next.isComplete = false }
        }
        return (starts, next)
    }
}

/// **The new image, at the end of the gallery**: a blank one; before it, in its own tile, the one begun, taken up again where it was left.
struct NewImageTile: View {
    let app: AppState
    let side: Double
    let begun: Bool
    @State private var hover = false

    var body: some View {
        let size = GalleryLayout.size(3, 2, side: side)
        let prompt = begun ? app.begunPrompt : ""
        let shape = RoundedRectangle(cornerRadius: Corner.tile, style: .continuous)
        Button { if begun { app.resumeImage() } else { app.newImage() }; LineModel.shared.write(app) } label: {
            VStack(alignment: .leading, spacing: 6) {
                Text(begun ? "New image, begun" : "＋ New Image").font(.headline)
                Text(verbatim: begun ? prompt : String(localized: "From nothing, with the last settings"))
                    .font(.callout).foregroundStyle(Palette.secondary).lineLimit(side < 150 ? 1 : 3)
            }
            .multilineTextAlignment(.leading)
            .padding(16)
            .frame(width: size.width, height: size.height, alignment: .leading)
            .background(shape.fill(Color.primary.opacity(hover ? 0.08 : 0.03)))
            .overlay(shape.strokeBorder(begun || app.blank && !app.begunHasTile ? Palette.live : Palette.secondary, style: StrokeStyle(lineWidth: 1.5, dash: [5, 4])))
            .contentShape(shape)
        }
        .buttonStyle(.plain)
        .onHover { hover = $0 }
        .help(begun ? "Take up again the image begun" : "Start from nothing (⌘N)")
    }
}

/// **The running render**: its preview in the shape of the coming image, where it is along the bottom, and
/// on hover its stop. Chosen, the canvas follows the render again.
struct LiveTile: View {
    let app: AppState
    let job: Job
    let side: Double
    /// A click: the canvas follows the render, the gallery closed.
    let opened: () -> Void
    @State private var hover = false

    var body: some View {
        let size = GalleryLayout.size(Double(job.settings.format.width), Double(job.settings.format.height), side: side)
        let following = app.followsRender
        ZStack(alignment: .bottom) {
            Color.primary.opacity(0.08)
            if let p = app.preview {
                Image(decorative: p, scale: 1).resizable().interpolation(.medium).scaledToFill()
            }
            TimelineView(.periodic(from: .now, by: 1)) { context in
                Text(verbatim: words(at: context.date)).font(.caption).monospacedDigit().lineLimit(2)
                    .padding(.horizontal, 8).padding(.vertical, 4)
                    .background(.regularMaterial, in: RoundedRectangle(cornerRadius: Corner.tile, style: .continuous))
                    .padding(.horizontal, 6).padding(.bottom, 12)
            }
            GeometryReader { g in
                Capsule().fill(Palette.live)
                    .frame(width: max(4, g.size.width * app.fraction), height: 4)
                    .frame(maxHeight: .infinity, alignment: .bottom)
            }
            .padding(3)
        }
        .frame(width: size.width, height: size.height)
        // A batch is one job and its bar counts the whole batch: the image it is at, said on the tile.
        .overlay(alignment: .topTrailing) {
            if app.batchSize > 1 {
                Text(verbatim: "\(app.batchImage + 1)/\(app.batchSize)")
                    .font(.caption2.weight(.semibold)).monospacedDigit()
                    .foregroundStyle(.white)
                    .padding(.horizontal, 5).padding(.vertical, 1)
                    .background(Capsule().fill(Palette.scrim))
                    .padding(4)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: Corner.tile, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: Corner.tile, style: .continuous).strokeBorder(Palette.live, lineWidth: following ? 2.5 : 1))
        .overlay(alignment: .topLeading) {
            if hover {
                Button { app.cancel() } label: {
                    Image(systemName: "stop.circle.fill").symbolRenderingMode(.palette).foregroundStyle(.white, Palette.scrim)
                }
                .buttonStyle(.plain).padding(3)
                .help("Stop (⌘.)")
                .accessibilityLabel(Text("Stop"))
            }
        }
        .contentShape(Rectangle())
        .onHover { hover = $0 }
        .onTapGesture { app.followsRender = true; app.shownSeries = nil; opened() }
        .help("The render in progress")
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text("The render in progress"))
        .accessibilityValue(Text(verbatim: Figures.percent(Int(app.fraction * 100))))
        .accessibilityAddTraits(.isButton)
    }

    /// « step 5/8 · 18 s left ».
    private func words(at date: Date) -> String {
        let at = app.stepWords ?? app.stageWords
        guard !app.compilingCoreAI, let left = app.remaining(at: date) else { return at }
        return at + " · " + String(localized: "\(Figures.duration(left)) left")
    }
}
