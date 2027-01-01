// **The app's window: three planes, each with one role**.
//
// - **The image has the window**: the canvas is the background, from edge to edge — the step-by-step preview in the frame
//   of the coming image, then the image, as large as the window; what it leaves is its own light, blurred (`Backdrop`). The components
//   are over it. Space moves them aside: the line, the
//   panel and the band's buttons go. The toolbar stays, its view unseen: hiding it brought the window's title back, and kept it.
// - **Glass carries only what floats over the image**: the line, the top band's buttons, the bar under the image.
//   Glass composes again only when something moves under it: a still image costs nothing.
// - **Over its foot, the line: where things are set** (`LineView.swift`): the text, the source images, the settings said in
//   words, « Generate »; in an empty window it stands in the middle. Every setting at once is a panel of its own (`SettingsPanel`).
// - **Further back, time**: the gallery (`Gallery.swift`), the whole session the image is zoomed out of — in memory, gone
//   with the app. Nothing of it stays beside the image.
//
// What is read and not set is over the image, blurred (`Information.swift`), and in the Machine window (`MachinePanel.swift`). The sheets: the models (`ModelsSheet.swift`), a
// license to accept (`LicenseSheet.swift`).

import AppKit
import SiliconedKit
import SwiftUI
import UniformTypeIdentifiers

struct MainView: View {
    @Bindable var app: AppState

    /// A column folding, the components moving aside: very fast at first, a little slower at the very end, short in all.
    static var away: Animation? { Motion.pick(.timingCurve(0.16, 0.9, 0.3, 1, duration: 0.32)) }

    var body: some View {
        GraphCanvas(app: app, line: LineModel.shared)
        // **The top band, the window having no bar** (`MainWindow.show`): the way back to the gallery beside the lights, then what is
        // looked at — what it is, what is done with it. Nothing of an image's is at its foot.
        .toolbar { band }
        // Emptied, the gallery is the empty window again.
        .onChange(of: app.canOpenGallery) { _, can in if !can { app.galleryOpen = false; app.shownSeries = nil } }
        .sheet(isPresented: $app.managementOpen) { ModelManagement(app: app) }
        .sheet(item: $app.hubOffer) { _ in HubSheet(app: app) }
        .sheet(item: $app.licenseRequest) { request in LicenseSheet(app: app, card: request.card) }
    }

    /// The image looked at, when that is what the canvas shows.
    private var looked: Entry? {
        app.galleryOpen || app.shownRun != nil || app.cropping != nil || app.renderShown != nil || app.amended != nil || app.blank
            ? nil : app.selectedEntry
    }

    @ToolbarContentBuilder private var band: some ToolbarContent {
        // **The same buttons over an image and over the gallery**, greyed where they do nothing: changed, SwiftUI made them again and AppKit
        // laid the band out again, 80 to 135 ms of the main thread at each way in and out, dearer as the session went (M1 Pro). The image
        // alone keeps them too, out of sight (`MainWindow.band`).
        if app.canOpenGallery, app.cropping == nil {
            ToolbarItem(placement: .navigation) { BackButton(app: app) }
        }
        if let run = app.shownRun, app.amended == nil, !app.galleryOpen {
            // A series' grid on the canvas: its controls at the top of the window, in the band.
            ToolbarItem(placement: .principal) { SeriesBar(app: app, run: run) }
        } else if looked != nil, Curtain.pair(app) != nil || app.showsOriginal {
            ToolbarItem(placement: .principal) { CurtainSwitch(app: app) }
        }
        // Without the spacer the title hidden leaves the right-hand group beside the left one.
        ToolbarSpacer(.flexible)
        if !app.canOpenGallery {
            // Its own capsule, not the button's: a name, not a control. The band's clear glass took the colour of the image under
            // it: the capsule is the window's own night (or paper), nearly opaque, the ground its gradient was drawn for.
            ToolbarItem(placement: .primaryAction) { EditionMark() }.sharedBackgroundVisibility(.hidden)
        }
        // The render looked at: the image's buttons, greyed, and « Stop » after them, over the canvas as over the gallery. « Stop » alone
        // there, the six icons were made at each opening of the gallery beside a render: half of its time.
        let watched = app.renderShown != nil && app.amended == nil && app.shownRun == nil && app.cropping == nil
        if looked != nil || (app.galleryOpen || watched) && !app.history.isEmpty {
            ToolbarItemGroup(placement: .primaryAction) { ImageTools(app: app, entry: looked ?? (app.galleryOpen ? app.chosenEntry : nil), inGallery: app.galleryOpen) }
        }
        if watched {
            // A series' grid has its own (`SeriesBar`).
            ToolbarItem(placement: .primaryAction) { StopButton(app: app) }
        }
        // The app's own, in their capsule, whatever is on screen: from an empty window too. On the right, where nothing that comes or goes
        // on the left moves them.
        ToolbarSpacer(.fixed)
        ToolbarItemGroup(placement: .primaryAction) { AppTools(app: app) }
        if app.offersAssistant {
            // Its own capsule, the last: what is beside it changes with what is looked at, it does not.
            ToolbarSpacer(.fixed)
            ToolbarItem(placement: .primaryAction) { AssistantButton(app: app, assistant: AssistantModel.shared) }
        }
    }
}

// MARK: - The image alone

/// **The way back from the image alone**: Space and Esc do it, this says so and does it with a click. It fades after two seconds, for
/// nothing to be over the image, and comes back when the pointer moves.
private struct WayBack: ViewModifier {
    let app: AppState
    @State private var said = true
    /// Counts the pointer's moves: the two seconds start again.
    @State private var moves = 0

    func body(content: Content) -> some View {
        let away = app.componentsAway
        content
            .onContinuousHover { if away, case .active = $0 { moves += 1 } }
            .overlay(alignment: .bottom) {
                if away {
                    Button("Space brings everything back") { withAnimation(MainView.away) { app.componentsAway = false } }
                        .buttonStyle(.plain)
                        .font(.callout)
                        .padding(.horizontal, 16).padding(.vertical, 9)
                        .glass(Capsule())
                        .padding(.bottom, 28)
                        .help("Show the controls (Space, Esc)")
                        .opacity(said ? 1 : 0)
                        .allowsHitTesting(said)
                        .transition(.opacity)
                }
            }
            .task(id: away ? moves : -1) {
                said = true
                guard away, (try? await Task.sleep(for: .seconds(2))) != nil else { return }
                said = false
            }
            .animation(Motion.pick(.easeOut(duration: 0.3)), value: said)
    }
}

// MARK: - The edition

/// **The edition's name, at the right of the top band**: the place in a serif italic, washed in the colors of an Atlantic
/// evening — the sea's teal into its dusk —, the word « edition » small and quiet after it. A name, not a control.
private struct EditionMark: View {
    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 5) {
            Text(verbatim: MainWindow.edition)
                .font(.system(size: 13, weight: .semibold, design: .serif).italic())
                .foregroundStyle(LinearGradient(colors: [Palette.editionSea, Palette.editionDusk],
                                                startPoint: .leading, endPoint: .trailing))
            Text(verbatim: "edition")
                .font(.system(size: 8, weight: .medium)).textCase(.uppercase).tracking(1)
                .foregroundStyle(Palette.secondary)
        }
        .fixedSize()
        .padding(.horizontal, 12).padding(.vertical, 6)
        .glassEffect(.regular.tint(Palette.canvas.opacity(0.85)), in: Capsule())
        .contrastRim(Capsule())
        // As far from the window's right edge as from its top.
        .padding(.trailing, 6)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text(verbatim: MainWindow.editionLine))
    }
}

extension View {
    /// macOS 26's glass.
    func glass<S: InsettableShape>(_ shape: S) -> some View {
        glassEffect(.regular, in: shape).contrastRim(shape)
    }
}

// MARK: - The canvas

/// **The canvas**: the image under the whole window, the line at its foot; over them the gallery when it is open, which has none.
private struct GraphCanvas: View {
    @Bindable var app: AppState
    let line: LineModel
    private let assistant = AssistantModel.shared
    /// The top band's height: the room it takes from a fitted image.
    @State private var band: CGFloat = 0
    /// What the line and the comparison's bar take at the foot from a fitted image, margin included; each its own, for one fades while the
    /// other comes: the one that left said its height last, and what stands above the line went under it.
    @State private var lineFoot: CGFloat = 0
    @State private var comparisonFoot: CGFloat = 0
    /// The window is small: the line keeps its source images small (`LabTile.isSmall`).
    @State private var small = false
    private static let margin: CGFloat = 18

    /// Nothing made yet and a model to render with: the line stands in the middle of the window, until the first render is launched —
    /// whatever is chosen in it.
    private var bare: Bool {
        app.history.isEmpty && app.shownRun == nil && !app.busy && app.libraryBlocker == nil
            && !app.visibleReady.isEmpty && !app.hasRendered
    }

    /// A grid with words above its columns is what the canvas shows.
    private var gridLabelled: Bool { !app.galleryOpen && app.shownRun.map { !app.exploreLabels($0.grid.x, of: $0).isEmpty } == true }

    var body: some View {
        let away = app.componentsAway
        let bare = self.bare
        let out = line.isOut(app)
        // **The room the components leave**: a series, a comparison, a video are laid out in it; an image takes the whole window.
        let room = EdgeInsets(top: away ? 0 : band, leading: 0, bottom: away || bare || out ? 0 : app.compares ? comparisonFoot : lineFoot, trailing: 0)
        ZStack {
            Backdrop(app: app).ignoresSafeArea()
            stage(room).ignoresSafeArea()
                .simultaneousGesture(MagnifyGesture().onChanged { app.pinch($0.magnification) }.onEnded { _ in app.pinchEnded() })
            Gallery(app: app, band: band)
                .simultaneousGesture(MagnifyGesture().onChanged { app.pinch($0.magnification) }.onEnded { _ in app.pinchEnded() })
            toast(room)
            // Under the line: a click beside the assistant's prompt closes it, one on the line is the line's.
            if assistant.open {
                Color.clear.contentShape(Rectangle()).ignoresSafeArea().onTapGesture { assistant.close() }.accessibilityHidden(true)
            }
            VStack(spacing: 0) {
                Spacer(minLength: 0)
                if app.compares {
                    if !away { ComparisonBar(app: app)
                        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { comparisonFoot = $0 + Self.margin }
                        .padding([.horizontal, .bottom], Self.margin)
                        .transition(.opacity) }
                } else if !out {
                    // **Out of sight, it stays**: made again at each return from the gallery or from the image alone, its field, its
                    // words and its glass held the window as the image began to move.
                    let hidden = away || app.galleryOpen
                    // The empty window says what to do in it; an image needs no word.
                    if bare, !hidden {
                        Text("Describe an image").font(.system(size: 28, weight: .semibold)).padding(.bottom, 22)
                            .accessibilityAddTraits(.isHeader).transition(.opacity)
                    }
                    LineView(app: app, lab: LabModel.shared, line: line, small: small)
                        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { lineFoot = $0 + Self.margin }
                        .padding([.horizontal, .bottom], Self.margin)
                        .offset(y: hidden ? lineFoot : 0).opacity(hidden ? 0 : 1)
                        .allowsHitTesting(!hidden).accessibilityHidden(hidden)
                        .transition(.move(edge: .bottom).combined(with: .opacity))
                        // Its bubble does not outlive it, nor the keyboard in its text.
                        .onChange(of: hidden) { _, gone in if gone { line.close(); MainWindow.shared.releaseTextFocus() } }
                }
                if bare { Spacer(minLength: 0) }
            }
            .frame(maxWidth: .infinity)
            .animation(MainView.away, value: bare)
            .animation(MainView.away, value: out)
            .animation(MainView.away, value: app.galleryOpen)
            if assistant.open {
                AssistantPrompt(app: app, assistant: assistant)
                    .padding(.top, 12).padding(.horizontal, Self.margin)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                    .transition(.move(edge: .top).combined(with: .opacity))
            }
        }
        .animation(MainView.away, value: assistant.open)
        // Another Mac's window, or switched off: it has no place.
        .onChange(of: app.offersAssistant) { _, offered in if !offered { assistant.close() } }
        .onGeometryChange(for: CGFloat.self) { $0.safeAreaInsets.top } action: { band = $0 }
        .onGeometryChange(for: Bool.self) { LabTile.isSmall($0.size.height + $0.safeAreaInsets.top + $0.safeAreaInsets.bottom) } action: { small = $0 }
        .modifier(WayBack(app: app))
        .animation(MainView.away, value: away)
        .onChange(of: away) { _, gone in MainWindow.shared.band(hidden: gone) }
        .onChange(of: line.showsPanel(app), initial: true) { _, shown in MainWindow.shared.settingsPanel(shown) }
        .onChange(of: app.bracketing) { _, key in if let key { line.reveal(key) } }
    }

    /// **What the app answers to a gesture**, over the canvas and the gallery alike: under the gallery, a refused double-click said nothing.
    private func toast(_ room: EdgeInsets) -> some View {
        ZStack {
            if let toast = app.toast {
                HStack(spacing: 12) {
                    Text(toast)
                    if let offer = app.toastOffer {
                        Button("Use") { offer.act() }.controlSize(.small).help(offer.help)
                    }
                }
                    .font(.callout)
                    .padding(.horizontal, 16).padding(.vertical, 9)
                    .glass(Capsule())
                    // Under a grid's column labels, or the gallery's head, which it would cover.
                    .padding(.top, 14 + (app.galleryOpen ? band + Gallery.head : room.top + (gridLabelled ? SeriesFit.columnLabelHeight : 0)))
                    .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .ignoresSafeArea()
        .animation(Motion.move, value: app.toast)
    }

    private func stage(_ room: EdgeInsets) -> some View {
        let lab = LabModel.shared
        return Group {
            if let run = app.shownRun, app.amended == nil {
                // Another series is another grid: its cells keep nothing of the last one's.
                SeriesCanvas(app: app, run: run).id(run.ordinal).safeAreaPadding(room)
            } else {
                SceneView(app: app, line: line, room: room)
            }
        }
        .frame(minWidth: 0, maxWidth: .infinity, minHeight: 0, maxHeight: .infinity)
        .overlay(alignment: .top) {
            if app.toast == nil, let id = app.enlarging, id == app.selectedEntry?.id, app.renderShown == nil, app.shownRun == nil {
                // Over the image it is made from; its model is downloaded once, by macOS, before the first.
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text(app.enlargeDownload.map { Figures.percent(Int($0 * 100)) } ?? String(localized: "Enlarging…")).monospacedDigit()
                }
                .font(.callout)
                .padding(.horizontal, 16).padding(.vertical, 9)
                .glass(Capsule())
                .padding(.top, 14 + room.top)
            }
        }
        // An image dropped on the canvas goes to the line's images, as any image: the role a newcomer takes there. A PNG
        // Siliconed wrote does not bring its settings back by itself — « Take This File’s Recipe » is on its tile's menu.
        .dropDestination(for: DroppedImage.self) { dropped, _ in
            let rest = app.takingPresets(dropped)
            if rest.isEmpty { return !dropped.isEmpty }
            // A `.safetensors` dropped anywhere is imported (model or LoRA), never read as an image.
            let files = rest.compactMap { item -> URL? in if case .file(let url) = item, AppState.importable(url) { url } else { nil } }
            let imported = !files.isEmpty && app.perform(files)
            let items = rest.filter { if case .file(let url) = $0 { !AppState.importable(url) } else { true } }
            guard !items.isEmpty else { return imported }
            for image in items { lab.load(image) }
            LineModel.shared.show(app)
            return true
        }
    }
}
