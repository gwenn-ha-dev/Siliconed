// **A series on the canvas and in the gallery** (`Series.swift` says what varies, `Grid.swift` how it renders).
//
//     « Generate » with something bracketed, `silicontrol grid`
//        │ one job per cell (`AppState.enqueueGrid`), each a finished image into the history
//        ▼
//     the gallery  its images among the others, whole, over a yellow line that says the value of each (`SeriesRule`)
//     the canvas   the grid (`SeriesCanvas`): cells fill in as they come, the running one shows its preview and, under
//                  the grid, its settings live; it fills the room and follows the window, larger or smaller, until
//                  pinch, ⌘+ ⌘− or the slider of the top band (`SeriesBar`) size the cells; past the room, it scrolls
//        │ a double-click on a cell, as in the gallery
//        ▼
//     its image, which is in the gallery like any other, its recipe in the line.
//
// What an analogy with a contact sheet would miss:
//
// - **A cell is a finished image**: the render « Generate » would make alone, at the rack's size and steps —
//   nothing to finish. The grid only lays the history's images out, found there by their job (`cell(of:)`): a cell
//   taken out of the history is empty here too, until ⌘Z.
// - **A new series does not replace the last one**: « Generate » queues, as it always does; every series of the session
//   keeps its line, and its click opens its grid again. « Stop » takes the shown one's waiting cells out of the queue.
// - **Seeds alone are not a series to look at**: draws of one recipe, they have neither line nor value in the gallery.
// - **The sheet is an export of the grid** (« Export Sheet… », « Copy Sheet »), never an image of the history.

import AppKit
import SiliconedKit
import SwiftUI

// MARK: - The state

extension AppState {
    /// **The series and the cell an image of the history is** — `nil` for any other, and for what was made from a cell (a
    /// crop, an enlargement: they keep its job).
    func cell(of e: Entry) -> (grid: Int, cell: Int)? {
        e.enlarged == nil && e.cropped == nil ? gridCells[e.job] : nil
    }

    /// The images of a series the history holds now, by cell.
    func cells(of run: GridRun) -> [Int: Entry] {
        var found: [Int: Entry] = [:]
        for e in history {
            if let at = cell(of: e), at.grid == run.ordinal, found[at.cell] == nil { found[at.cell] = e }
        }
        return found
    }

    var shownRun: GridRun? { shownSeries.flatMap { series[$0] } }

    /// Whether a series still has cells on their way.
    func isRunning(_ run: GridRun) -> Bool { !run.isComplete }

    /// **« Stop »**: the series' cells still waiting leave the queue; the running one stops.
    func stop(_ run: GridRun) {
        for job in file where run.jobs.contains(job.ordinal) { remove(job) }
        if let c = currentJob, run.jobs.contains(c.ordinal) { cancel() }
    }

    /// **« Remove Series from Gallery »**: the series leaves the history — its cells, which ⌘Z brings back, and those still waiting, which
    /// leave the queue.
    func removeSeries(_ run: GridRun) {
        stop(run)
        if shownSeries == run.ordinal { shownSeries = nil }
        let ids = Set(cells(of: run).values.map(\.id))
        delete(history.filter { ids.contains($0.id) })
    }

    /// Whether the shown series' cells fill the window: ⌘0 has nothing to give back (nor before its grid is laid out).
    var seriesFillsWindow: Bool {
        guard let f = seriesFit, f.run == shownSeries else { return true }
        return !f.restores(exploreCellSide)
    }

    /// **⌘0 on a series' grid**: its cells take the size that fills the canvas, and follow the window again.
    func fitSeries() {
        guard var f = seriesFit, f.run == shownSeries else { return }
        exploreCellSide = f.restore()
        seriesFit = f
    }

    /// What a column or a row says, for a series: the value alone, the band above says of what (`axisTitle`).
    func exploreLabels(_ axis: RenderGrid.Axis?, of run: GridRun) -> [String] {
        axis.map { run.grid.values(of: $0).map(valueWords) } ?? []
    }

    /// **An image's value in its series**: of the columns' axis, then of the rows'.
    func cellWords(_ cell: Int, of run: GridRun) -> String { run.grid.values(ofCell: cell).map(valueWords).joined(separator: " · ") }

    private func valueWords(_ v: RenderGrid.Value) -> String {
        if case .strength(let f) = v { return f.formatted(.number.precision(.fractionLength(0...2))) }
        return GridWords.label(v, loraName: "", modelName: modelName, addedName: loraName)
    }

    /// **What a series varies**, as a title: « Strength of incase style », « Solver × Prompt ».
    func axisTitle(_ run: GridRun) -> String {
        [run.grid.x, run.grid.y].compactMap { $0 }.map { axis in
            let name = GridWords.name(axis, grid: run.grid, stack: run.settings.loras, loraName: loraName)
            if case .loraStrength = axis { return String(localized: "Strength of \(name)") }
            return name.prefix(1).localizedUppercase + name.dropFirst()
        }.joined(separator: " × ")
    }

    /// The series an image or a job of the gallery stands under the line of.
    func ruled(_ at: (grid: Int, cell: Int)?) -> (grid: Int, cell: Int)? {
        at.flatMap { series[$0.grid]?.grid.variesSeedsAlone == false ? $0 : nil }
    }
}

// MARK: - The grid, in the main window's canvas

/// **The series' cells in the canvas**: they fill in as they come, the running one shows its preview; pinch, ⌘+ ⌘− or
/// the slider size them, the canvas scrolls. A double-click on a cell opens its image, as in the gallery.
struct SeriesCanvas: View {
    @Bindable var app: AppState
    let run: GridRun
    @GestureState private var pinch: CGFloat = 1
    /// The room the cells have (how they were last sized to fill it: `AppState.seriesFit`).
    @State private var area: CGSize = .zero

    var body: some View {
        let images = app.cells(of: run)
        VStack(spacing: 0) {
            ScrollView([.vertical, .horizontal]) {
                // In the middle of a room wider than the grid.
                cells(images).padding(SeriesFit.margin).frame(minWidth: area.width)
            }
            // **A series fills the room**: every cell in sight, as large as they can be, the window larger or smaller.
            // Once the hand sizes them, they keep its size; another series fits again, and ⌘0 (`AppState.fitSeries`).
            .onGeometryChange(for: CGSize.self) { $0.size } action: { size in
                area = size
                fit()
            }
            .gesture(MagnifyGesture()
                .updating($pinch) { value, state, _ in state = value.magnification }
                .onEnded { value in app.exploreCellSide = AppState.clampedCellSide(app.exploreCellSide * value.magnification) })
            if let running {
                Divider()
                Button { MainWindow.shared.showMachine() } label: { live(running).contentShape(Rectangle()) }
                    .buttonStyle(.plain)
                    .help("See what the Mac is doing (⌥⌘U)")
            } else {
                Text(verbatim: shared).font(.callout).foregroundStyle(Palette.secondary).multilineTextAlignment(.center)
                    .padding(.horizontal, 24).padding(.vertical, 10)
            }
        }
    }

    /// What the images share, and what to do of them.
    private var shared: String {
        func varies(_ test: (RenderGrid.Axis) -> Bool) -> Bool { test(run.grid.x) || run.grid.y.map(test) == true }
        let prompt = !varies { if case .prompt = $0 { true } else { false } }
        let seed = !varies { switch $0 { case .seeds, .consecutiveSeeds: true; default: false } }
        let number = String(run.grid.base.seed)
        let same: String? = switch (prompt, seed) {
        case (true, true): String(localized: "Same prompt, same seed \(number).")
        case (true, false): String(localized: "Same prompt.")
        case (false, true): String(localized: "Same seed \(number).")
        case (false, false): nil
        }
        return [same, String(localized: "Double-click the one you like and go on from its recipe.")].compactMap { $0 }.joined(separator: " ")
    }

    /// The cells sized to the room — unless the hand sized them, or only the band under the grid came or went
    /// (`SeriesFit.refit`).
    private func fit() {
        guard area.width > 0, area.height > 0 else { return }
        let g = run.grid, f = run.settings.format
        let fitting = SeriesFit.side(in: area, columns: g.columns, rows: g.rows, aspect: CGFloat(f.width) / CGFloat(f.height),
                                     rowLabels: !app.exploreLabels(g.y, of: run).isEmpty,
                                     columnLabels: !app.exploreLabels(g.x, of: run).isEmpty)
        let (fit, side) = SeriesFit.refit(app.seriesFit, run: run.ordinal, band: running != nil, current: app.exploreCellSide,
                                          fitting: fitting)
        if let side { app.exploreCellSide = side }
        if app.seriesFit != fit { app.seriesFit = fit }
    }

    /// The cell rendering now, if it is one of this grid's.
    private var running: Int? { app.currentJob.flatMap { run.jobs.firstIndex(of: $0.ordinal) } }

    private var side: CGFloat { AppState.clampedCellSide(app.exploreCellSide * pinch) }

    private func cells(_ images: [Int: Entry]) -> some View {
        let g = run.grid
        let columns = app.exploreLabels(g.x, of: run), rows = app.exploreLabels(g.y, of: run)
        let f = run.settings.format
        let (w, h) = f.width >= f.height ? (side, side * CGFloat(f.height) / CGFloat(f.width))
                                         : (side * CGFloat(f.width) / CGFloat(f.height), side)
        return Grid(horizontalSpacing: SeriesFit.gap, verticalSpacing: SeriesFit.gap) {
            GridRow {
                if !rows.isEmpty { Color.clear.frame(width: 1, height: 1) }
                ForEach(columns.indices, id: \.self) { c in
                    Text(columns[c]).font(.title3.weight(.semibold)).foregroundStyle(Palette.bracketText).lineLimit(2).multilineTextAlignment(.center)
                        .frame(width: w)
                }
            }
            ForEach(0..<g.rows, id: \.self) { r in
                GridRow {
                    if !rows.isEmpty {
                        Text(rows[r]).font(.callout.weight(.semibold)).foregroundStyle(Palette.bracketText).lineLimit(3).multilineTextAlignment(.trailing)
                            .frame(width: SeriesFit.rowLabelWidth, alignment: .trailing)
                    }
                    ForEach(0..<g.columns, id: \.self) { c in
                        cell(r * g.columns + c, images[r * g.columns + c]).frame(width: w, height: h)
                    }
                }
            }
        }
    }

    @ViewBuilder private func cell(_ i: Int, _ entry: Entry?) -> some View {
        let job = run.jobs[i]
        ZStack {
            if let e = entry {
                CellImage(entry: e, side: side)
            } else if let p = app.prerenders[job] {
                // Its own last pre-render, kept in its place until its image comes — even once the next cell runs.
                Image(decorative: p, scale: 1).resizable().interpolation(.medium).opacity(0.85)
                if app.currentJob?.ordinal == job { ProgressView().controlSize(.small) }
            } else if app.currentJob?.ordinal == job {
                Rectangle().fill(.quaternary)
                ProgressView().controlSize(.small)
            } else {
                Rectangle().fill(Palette.well)
                Text(note(i))
                    .font(.caption).foregroundStyle(Palette.secondary)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: Corner.mark))
        .overlay(RoundedRectangle(cornerRadius: Corner.mark)
            .strokeBorder(running == i ? Palette.live : .clear, lineWidth: 3))
        .contentShape(Rectangle())
        .onTapGesture(count: 2) { if let entry { app.show(entry.id) } }
        .accessibilityAddTraits(entry == nil ? [] : .isButton)
        .accessibilityAction { if let entry { app.show(entry.id) } }
        .contextMenu { if let entry { MenuEntry(app: app, entry: entry) } }
        .help(run.cellJobs.indices.contains(i)
              ? run.cellJobs[i].settings.prompt + " · " + String(localized: "seed \(String(run.cellJobs[i].seeds[0]))") : "")
    }

    /// Why a cell has no image: on its way, or how it ended — a cell rendered then taken out of the history is removed.
    private func note(_ i: Int) -> String {
        switch run.issues[i] {
        case nil: String(localized: "Waiting")
        case .finished?: GridWords.note(.removed)
        case let issue: GridWords.note(issue)
        }
    }

    /// The cell rendering now: its settings, how far it is.
    private func live(_ i: Int) -> some View {
        let job = run.cellJobs[i]
        let loras = job.settings.loras.map { "\(app.loraName($0.path)) \(Figures.strength($0.strength))" }
        return HStack(alignment: .center, spacing: 14) {
            VStack(alignment: .leading, spacing: 3) {
                // Before its first step and after its last, what the render does: it said « step 0/0 » while another program rendered.
                (app.stepWords == nil ? Text(verbatim: app.stageWords)
                    : Text("Rendering cell \(i + 1) of \(run.jobs.count) — step \(app.currentStep)/\(app.totalSteps)"))
                    .font(.caption.weight(.semibold)).foregroundStyle(Palette.live).monospacedDigit()
                Text(job.settings.prompt).lineLimit(2)
                Text(verbatim: ([job.settings.modelName, String(localized: "\(job.settings.steps) steps"),
                                 String(localized: "seed \(String(job.seeds[0]))")] + loras).joined(separator: " · "))
                    .font(.caption).foregroundStyle(Palette.secondary)
            }
            Spacer()
            TimelineView(.periodic(from: .now, by: 1)) { context in
                if !app.compilingCoreAI, let r = app.remaining(at: context.date) {
                    Text("\(Figures.duration(r)) left").font(.title3.weight(.semibold)).monospacedDigit().contentTransition(.numericText())
                }
            }
        }
        .padding(.horizontal, 16).padding(.vertical, 10)
    }
}

/// **The grid's controls, in the window's top band**, at the top of the window as the grid is the canvas: what the series is,
/// how many cells came, their size, « Stop » while it runs, the sheet's export.
struct SeriesBar: View {
    @Bindable var app: AppState
    let run: GridRun

    var body: some View {
        let count = app.cells(of: run).count
        HStack(spacing: 12) {
            Image(systemName: "square.grid.3x3").foregroundStyle(Palette.bracket)
            Text(verbatim: app.axisTitle(run)).font(.callout.weight(.semibold)).lineLimit(1).truncationMode(.middle)
                .frame(maxWidth: 280, alignment: .leading)
                .help(Text(verbatim: run.grid.title))
            Text("\(count) of \(run.jobs.count)").font(.callout).monospacedDigit().foregroundStyle(Palette.secondary)
            HStack(spacing: 4) {
                Image(systemName: "photo").imageScale(.small)
                Slider(value: $app.exploreCellSide, in: AppState.cellSides).frame(width: 110).controlSize(.small).tint(Palette.control)
                Image(systemName: "photo").imageScale(.large)
            }
            .foregroundStyle(Palette.secondary)
            .help("Cell size — or pinch, ⌘+ and ⌘−")
            if app.isRunning(run) {
                Button("Stop") { app.stop(run) }
                    .help("The cells still waiting leave the queue; the running one stops")
            }
            Button("Export Sheet…") { app.exportSheet(run) }
                .help("The images side by side, labelled, as a PNG file")
                .unavailable(count == 0 ? String(localized: "No cell has its image yet.") : nil)
        }
        .controlSize(.small)
        .padding(.horizontal, 10)
        .fixedSize()
    }
}

/// A cell's image: its thumbnail while it is small; shown larger, its PNG read at that size (`ScreenImage`).
private struct CellImage: View {
    let entry: Entry
    let side: CGFloat
    @Environment(\.displayScale) private var scale
    @State private var read: (id: Entry.ID, image: CGImage)?

    /// What is to be read: of which image, on how many pixels.
    private struct Reading: Equatable { let id: Entry.ID, pixels: Int? }

    var body: some View {
        let wanted = Reading(id: entry.id, pixels: ScreenImage.pixels(of: entry, points: side, scale: scale))
        Image(read.flatMap { $0.id == entry.id ? $0.image : nil } ?? entry.vignette, scale: 1,
              label: Text(verbatim: "\(entry.settings.prompt) · \(entry.legend)"))
            .resizable().interpolation(.high)
            .task(id: wanted) {
                guard let pixels = wanted.pixels else { read = nil; return }
                // Read already at another size: the size under the hand settles first.
                if read?.id == wanted.id { guard (try? await Task.sleep(for: .milliseconds(150))) != nil else { return } }
                let image = await ScreenImage.read(entry.png, side: pixels).image
                guard !Task.isCancelled, let image else { return }
                read = (wanted.id, image)
            }
    }
}
