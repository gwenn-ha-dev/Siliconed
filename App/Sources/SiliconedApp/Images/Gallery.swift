// **The gallery: the session, the place an image is opened from**, as in Photos — reached by the arrow at the top left of an image
// (Esc, a pinch, ⌘−, ⌥⌘G) and left by opening an image (a double-click, Return, Space, a pinch out, ⌘+).
//
// - **A click chooses, a double-click opens.** A drag chooses what it crosses, from an image or from between two; from an image already
//   chosen it takes the chosen ones out. Leaving on several shows one, unless « Compare » is asked.
//
// - **In the order of time**: the oldest at the top, then the newest, the render under way, the renders that wait, and at the end the new
//   image (`NewImageTile`). It opens on the image looked at; ← → go back and forth along it, open or not.
// - **Flat**: the images of a series are whole tiles among the others, over a yellow line that says the value of each and opens their grid
//   (`SeriesRule`). In one tile they were cropped, and a click further.
// - **No line at its foot**: images are found, chosen and compared here; a gesture that needs the line opens the image first (`open`).
// - **The image recedes into its tile**, and follows the fingers of a pinch: one transform of the whole gallery (`Recession`), which
//   the window server animates — the main thread does nothing meanwhile.
// - **One view, a layer per image in sight** (`GalleryTiles.swift`). As SwiftUI tiles, each with its menu, its drag and its hover,
//   opening on 60 images held the main thread 450 ms (M1 Pro). `silicontrol gesture` measures it.
// - **Nothing permanent**: no column. A render that goes on while another image is looked at says so in the band (`BackButton`).

import AppKit
import SiliconedKit
import SwiftUI

struct Gallery: View {
    let app: AppState
    /// The room the top band takes.
    let band: CGFloat
    static let head: CGFloat = 44

    var body: some View {
        ZStack(alignment: .top) {
            GalleryStage(app: app, top: band, head: Self.head, open: app.galleryOpen, side: app.thumbnailSide,
                         items: items, shown: shownID, marked: marks, starred: app.starred, chosen: app.chosenEntry?.id)
                .ignoresSafeArea()
            // The rows pass under the band and the head: a ground of the canvas's ink keeps their words readable. Gone where the first
            // row starts, or it washed out the top of its images at rest.
            LinearGradient(stops: [.init(color: Palette.canvas.opacity(0.94), location: 0.8), .init(color: Palette.canvas.opacity(0), location: 1)],
                           startPoint: .top, endPoint: .bottom)
                .frame(height: band + Self.head).ignoresSafeArea().allowsHitTesting(false)
                .opacity(app.galleryOpen ? 1 : 0).animation(Motion.appear, value: app.galleryOpen)
            GalleryHead(app: app).frame(height: Self.head).opacity(app.galleryOpen ? 1 : 0).allowsHitTesting(app.galleryOpen)
                .accessibilityHidden(!app.galleryOpen)
                .animation(Motion.appear, value: app.galleryOpen)
        }
    }

    private var items: [GalleryItem] {
        // The stars alone: neither the queue nor the new image is one.
        if app.filtersStars { return app.history.reversed().filter(app.isStarred).map { GalleryItem(.image($0), app.ruled(app.cell(of: $0))) } }
        var all = app.history.reversed().map { GalleryItem(.image($0), app.ruled(app.cell(of: $0))) }
        if let job = app.currentJob { all.append(GalleryItem(.live(job), app.ruled(app.gridPlace(of: job.ordinal)))) }
        for (n, job) in app.file.enumerated() { all.append(GalleryItem(.waiting(job, place: n + 1), app.ruled(app.gridPlace(of: job.ordinal)))) }
        return all + (app.begunHasTile ? [GalleryItem(.begun)] : []) + [GalleryItem(.new)]
    }

    /// The tile of what the canvas shows: an image, the render it follows, the first of a series, or the new image.
    private var shownID: String? {
        // Its tile grows into it, not the one of the render under way, which the canvas followed until then.
        if let job = app.amended { return GalleryItem(.waiting(job, place: 0)).id }
        if let run = app.shownRun, let first = app.cells(of: run).min(by: { $0.key < $1.key })?.value { return first.id.uuidString }
        if app.followsRender, let job = app.currentJob { return GalleryItem(.live(job)).id }
        if app.blank { return GalleryItem(app.lineState.begunFrom != nil && app.begunHasTile ? .begun : .new).id }
        return app.selectedEntry?.id.uuidString
    }

    /// The tiles that wear the selection's edge.
    private var marks: Set<Entry.ID> {
        if app.marked.count > 1 { return app.marked }
        return app.inProgress && app.followsRender ? [] : Set([app.chosenEntry?.id].compactMap { $0 })
    }

}

/// How many images, how many are marked; the queue's stop; the size. What is done with them is in the band (`ImageTools`).
private struct GalleryHead: View {
    @Bindable var app: AppState

    var body: some View {
        HStack(spacing: 12) {
            Text("Gallery").font(.title3.weight(.semibold)).fixedSize()
            Text(verbatim: count).font(.callout).monospacedDigit().foregroundStyle(Palette.secondary).fixedSize()
            if app.marked.count > 1 {
                Divider().frame(height: 18)
                Text("\(app.targets.count) images selected").font(.callout).monospacedDigit().fixedSize()
                Button("Compare") { app.compareMarked() }
                    .help("The images chosen beside each other, or under a curtain")
                    .unavailable(app.compareRefusal)
                Button("Deselect") { app.deselect() }
                    .help("Choose nothing (Esc, or a click between the images)")
            } else if !app.history.isEmpty {
                Text("Double-click opens an image. Drag across several to select them; drag the selection to take it out.")
                    .font(.caption).foregroundStyle(Palette.secondary).lineLimit(1)
            }
            Spacer(minLength: 0)
            if !app.file.isEmpty {
                // What the whole queue still takes; « at least » while one of its renders was never timed.
                // Not counted while the gallery is closed: the head stays mounted.
                if app.galleryOpen { TimelineView(.periodic(from: .now, by: 1)) { context in
                    let (seconds, whole) = app.remainingInQueue(at: context.date)
                    // Nothing timed yet: nothing to say.
                    if whole || seconds >= 1 { Text(whole ? String(localized: "all done in \(Figures.duration(seconds))") : String(localized: "all done in at least \(Figures.duration(seconds))"))
                        .font(.callout).monospacedDigit().foregroundStyle(Palette.secondary).fixedSize() }
                } }
                Button("Stop All", role: .destructive) { app.stopAll() }
                    .help("Clear the queue and stop the current render")
            }
            if app.hasStars {
                Toggle(isOn: Binding(get: { app.filtersStars }, set: { app.filterStars($0) })) { Label("Starred", systemImage: app.filtersStars ? "star.fill" : "star") }
                    .toggleStyle(.button)
                    .help(app.filtersStars ? "Show every image" : "Show the starred images alone")
            }
            Slider(value: $app.thumbnailSide, in: 90...360).controlSize(.mini).tint(Palette.control).frame(width: 110)
                .help("Thumbnail size")
                .accessibilityLabel(Text("Thumbnail size"))
        }
        .controlSize(.small)
        .padding(.horizontal, 24)
    }

    /// « 9 images, 1 in progress, 2 waiting ».
    private var count: String {
        let n = app.history.count(where: app.isInSight)
        return [n == 0 ? nil : n == 1 ? String(localized: "1 image") : String(localized: "\(n) images"),
                app.inProgress ? String(localized: "1 in progress") : nil,
                app.file.isEmpty ? nil : String(localized: "\(app.file.count) waiting")].compactMap { $0 }.joined(separator: ", ")
    }
}

/// What the gallery lays out: an image, the render under way, a render that waits, the new image.
struct GalleryItem: Identifiable {
    enum Kind { case image(Entry), live(Job), waiting(Job, place: Int), begun, new }
    let kind: Kind
    /// The series it stands under the line of, and its cell.
    let series: (grid: Int, cell: Int)?

    init(_ kind: Kind, _ series: (grid: Int, cell: Int)? = nil) { (self.kind, self.series) = (kind, series) }

    var id: String {
        switch kind {
        case .image(let e): e.id.uuidString
        case .live(let job): "live \(job.ordinal)"
        case .waiting(let job, _): "waiting \(job.ordinal)"
        case .begun: "begun"
        case .new: "new"
        }
    }
    /// Its proportions.
    var shape: CGSize {
        switch kind {
        case .image(let e): CGSize(width: e.width, height: e.height)
        case .live(let job), .waiting(let job, _): CGSize(width: job.settings.format.width, height: job.settings.format.height)
        case .begun, .new: CGSize(width: 3, height: 2)
        }
    }
    var entry: Entry? { if case .image(let e) = kind { e } else { nil } }

    /// The same tile, at the same place in its series.
    func stands(as other: GalleryItem) -> Bool {
        id == other.id && shape == other.shape && series?.grid == other.series?.grid && series?.cell == other.series?.cell
    }
    /// The same tile, saying the same: a render may be changed where it waits.
    func says(as other: GalleryItem) -> Bool {
        switch (kind, other.kind) {
        case (.live(let a), .live(let b)), (.waiting(let a, _), .waiting(let b, _)): a.id == b.id && a.settings == b.settings
        default: id == other.id
        }
    }
}

private struct GalleryStage: NSViewRepresentable {
    let app: AppState
    let top: CGFloat, head: CGFloat
    let open: Bool
    let side: Double
    let items: [GalleryItem]
    let shown: String?
    let marked: Set<Entry.ID>
    let starred: Set<Entry.ID>
    let chosen: Entry.ID?

    func makeNSView(context: Context) -> GalleryView { GalleryView(app: app) }

    func updateNSView(_ view: GalleryView, context: Context) {
        view.update(insets: NSEdgeInsets(top: top + head, left: 0, bottom: 24, right: 0), band: top, side: side, items: items,
                    shown: shown, marked: marked, starred: starred, chosen: chosen)
        view.setOpen(open)
    }
}
