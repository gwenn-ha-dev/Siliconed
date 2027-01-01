// The canvas's scene: the image being drawn or chosen, the comparison with the original
// and the details of what the engine did. Split from `MainView.swift`.

import AppKit
import SiliconedKit
import SwiftUI
import UniformTypeIdentifiers

/// The image at the center: the preview of the running render in the frame of the coming image, or the
/// chosen image, or the invitation to begin.
struct SceneView: View {
    @Bindable var app: AppState
    let line: LineModel
    /// What the components take of the window.
    let room: EdgeInsets

    // Pinch (or a mouse's wheel, or ⌘+ ⌘−) to zoom, drag to pan, double-click (or ⌘0) to return. The zoom is the app's,
    // for the menu to reach it.
    private var zoom: CGFloat { app.zoom }
    @State private var offset: CGSize = .zero
    @GestureState private var pinchScale: CGFloat = 1
    @GestureState private var dragOffset: CGSize = .zero
    /// The image's zone, and whether the pointer is over it: what the two-finger scroll needs.
    @State private var zone: CGSize = .zero
    @State private var hovering = false
    /// Where the pointer is over the image's zone — what a zoom keeps still (`ZoomAnchor`).
    @State private var pointer: CGPoint?
    /// A pinch just set the zoom and the offset together: nothing is left to place (`onChange(of: app.zoom)`).
    @State private var settled = false
    @State private var scrollMonitor: Any?
    /// When the render that waits, opened, starts.
    @State private var waits = QueueWaits()

    var body: some View {
        ZStack {
            if let crop = app.cropping {
                CropEditor(app: app, session: crop)
            } else if let job = app.amended {
                waiting(job)
            } else if let job = app.renderShown {
                inProgress(job)
            } else if app.blank {
                empty
            } else if app.showsOriginal, let original = app.original, let selected = app.selectedImage,
                      let entry = app.selectedEntry {
                // The same three ways as two marked images, and the same choice (issue #22).
                let tags = (String(localized: "Original"), entry.enlarged == nil ? String(localized: "Edited") : String(localized: "Enlarged"))
                staged(whole: Curtain.shared.preferred) {
                    if Curtain.shared.preferred {
                        CurtainView(app: app, a: original.image, b: selected.image, width: entry.width, height: entry.height,
                                    tags: tags, room: clear)
                    } else {
                        Beside(first: original.image, second: selected.image, width: entry.width, height: entry.height,
                               tags: tags)
                    }
                }
            } else if !app.compared.isEmpty, app.selectedEntry != nil {
                staged(whole: Curtain.shared.preferred && Curtain.pair(app) != nil) {
                    if let pair = Curtain.pair(app), Curtain.shared.preferred {
                        // The larger's size: the smaller is stretched to it, as the curtain of an enlargement shows it.
                        let big = pair.a.entry.width >= pair.b.entry.width ? pair.a.entry : pair.b.entry
                        CurtainView(app: app, a: pair.a.image, b: pair.b.image, width: big.width,
                                    height: big.height, tags: Curtain.tags(pair.a.entry, pair.b.entry, loraName: app.loraName), room: clear)
                    } else {
                        Comparison(app: app)
                    }
                }
            } else if let entry = app.selectedEntry, entry.movie != nil {
                staged {
                    MoviePlayer(entry: entry, covered: app.galleryOpen || app.showsInformation).id(entry.id)
                        .aspectRatio(CGFloat(entry.width) / CGFloat(entry.height), contentMode: .fit)
                        .frame(maxWidth: CGFloat(entry.width), maxHeight: CGFloat(entry.height))
                        .clipShape(RoundedRectangle(cornerRadius: Corner.control))
                        .imageShadow()
                        .contextMenu { MenuEntry(app: app, entry: entry) }
                }
            } else if let selected = app.selectedImage, app.selectedEntry != nil {
                staged(whole: true) { image(selected.image) }
            } else {
                empty
            }
        }
        // The same zoom and place from one image to the next of its size: the same detail, compared from seed to seed.
        // Another size, or an image gone, starts fitted.
        .onChange(of: app.selection) { old, new in
            let size = { (id: Entry.ID?) in app.history.first { $0.id == id }.map { [$0.width, $0.height] } }
            if size(old) == nil || size(old) != size(new) { app.zoom = 1; offset = .zero }
        }
        // A render starting or ending refits the canvas only when the canvas follows it: an image of the history looked at
        // meanwhile keeps its zoom from one job of the queue to the next.
        .onChange(of: app.inProgress) { if app.followsRender { app.zoom = 1; offset = .zero } }
        .onChange(of: app.zoom) { z1, z2 in
            if settled { settled = false; return }
            // At once, as the size: an offset that caught up with it later slid the image under the pointer.
            offset = z2 == 1 ? .zero : clamped(ZoomAnchor.offset(offset, from: z1, to: z2, at: pointer, in: zone), at: z2)
        }
        .onAppear(perform: watchScroll)
        .onDisappear { scrollMonitor.map(NSEvent.removeMonitor); scrollMonitor = nil }
    }

    /// **Two fingers move the image in its zone; a mouse's wheel zooms toward the pointer** (`Wheel`, issue #10), its horizontal
    /// wheel still moves it — caught while the pointer is over the image's zone; elsewhere (the line) it scrolls as usual.
    private func watchScroll() {
        guard scrollMonitor == nil else { return }
        scrollMonitor = NSEvent.addLocalMonitorForEvents(matching: .scrollWheel) { event in
            guard hovering, !app.showsInformation, app.currentJob == nil || !app.followsRender, app.selectedImage != nil else { return event }
            guard let move = Wheel.zoomedOrMoved(event, app: app) else { return nil }
            offset = clamped(CGSize(width: offset.width + move.width, height: offset.height + move.height))
            return nil
        }
    }

    /// The image's size in its zone at zoom 1.
    private func shown(_ image: CGImage, in zone: CGSize) -> CGSize { Zoom.fitted(CGSize(width: image.width, height: image.height), in: zone) }
    private func clamped(_ o: CGSize, at z: CGFloat? = nil) -> CGSize {
        guard let image = app.selectedImage?.image else { return o }
        return Zoom.clamped(o, shown: shown(image, in: zone), zoom: z ?? zoom, in: zone)
    }

    /// What keeps clear of the band and the line.
    private var clear: EdgeInsets { EdgeInsets(top: room.top + 14, leading: 28, bottom: room.bottom + 14, trailing: 28) }

    /// **The image and what floats over its foot, never laid out together**: an image has the whole window (`whole`), a render's progress
    /// over it; what has controls or captions of its own — a pair, a video — keeps clear of the band and the line.
    private func staged<Content: View>(progress: Bool = false, whole: Bool = false, @ViewBuilder _ content: () -> Content) -> some View {
        content()
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .padding(whole ? EdgeInsets() : clear)
            // What is behind is this image, blurred once and for all (`Backdrop`): it fades, and no live blur is composed.
            .opacity(app.showsInformation ? 0 : 1)
            .overlay {
                if app.showsInformation {
                    InformationPanel(app: app, room: EdgeInsets(top: room.top, leading: 0, bottom: room.bottom + (progress ? Self.band : 0), trailing: 0))
                        .transition(.opacity)
                }
            }
            .animation(Motion.appear, value: app.showsInformation)
            .overlay(alignment: .bottom) {
                if progress { ProgressIndicator(app: app).padding(.horizontal, 18).padding(.bottom, room.bottom == 0 ? 18 : room.bottom + 10) }
            }
    }

    /// The room of the progress: its height (≈ 46 points) and the gaps around it.
    private static let band: CGFloat = 46 + 28

    // ── A render that waits, opened ──

    /// **The tile double-clicked, at its image's shape**: with the render under way left behind the line, one believed the wrong one opened
    /// (28/12). Its recipe is in the line; the progress is the other's, and is not here.
    @Environment(\.colorScheme) private var scheme
    private func waiting(_ job: Job) -> some View {
        // The whole window, as any image: the gallery's tile grows to exactly there.
        staged(whole: true) {
            Noise(scheme: scheme)
                .overlay { WaitWords(waits: waits, job: job).font(.title3).foregroundStyle(Palette.secondary) }
                .aspectRatio(CGFloat(job.settings.format.width) / CGFloat(job.settings.format.height), contentMode: .fit)
                .overlay(Rectangle().strokeBorder(Palette.hairline))
                .accessibilityElement(children: .combine)
                .onAppear { waits.run(true, app) }
                .onDisappear { waits.run(false, app) }
        }
    }

    // ── During the render ──

    /// The frame already has the shape of the coming image; each step's preview is drawn in it, and
    /// the progress floats below.
    private func inProgress(_ job: Job) -> some View {
        let l = CGFloat(job.settings.format.width), h = CGFloat(job.settings.format.height)
        return staged(progress: !app.componentsAway, whole: true) {
            ZStack {
                if let preview = app.preview {
                    Image(decorative: preview, scale: 1)
                        .resizable()
                        .interpolation(.medium)
                        .transition(.opacity)
                } else {
                    Waiting(words: app.stageWords, alone: app.componentsAway)
                }
            }
            .aspectRatio(l / h, contentMode: .fit)
            .animation(Motion.appear, value: app.preview == nil)
        }
    }

    // ── The chosen image ──

    private func image(_ cg: CGImage) -> some View {
        let width = shown(cg, in: zone).width
        return Image(cg, scale: 1, label: Text(verbatim: app.selectedEntry?.settings.prompt ?? ""))
            .resizable()
            .interpolation(Zoom.interpolation(liveZoom, pixels: CGFloat(cg.width), fitted: width))
            .scaledToFit()
            .scaleEffect(liveZoom)
            .offset(liveOffset)
            .gesture(zoomGesture)
            .simultaneousGesture(dragGesture)
            .onTapGesture(count: 2) { withAnimation(Motion.move) { app.zoom = 1; offset = .zero } }
            .onTapGesture {
                MainWindow.shared.releaseTextFocus()
                line.close()
            }
            .dragsOut(app.selectedEntry, app, side: 160, when: zoom == 1)
            .contextMenu { if let e = app.selectedEntry { MenuEntry(app: app, entry: e) } }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .onGeometryChange(for: CGSize.self) { $0.size } action: { size in
                zone = size
                guard size.width > 0, size.height > 0 else { return }
                offset = Zoom.clamped(offset, shown: shown(cg, in: size), zoom: zoom, in: size)
            }
            // Of the zone and of the image: the next image takes the same zone with another shape.
            .onChange(of: Zoom.limit(pixels: CGFloat(cg.width), fitted: width), initial: true) { _, limit in app.zoomLimit = limit }
            .contentShape(Rectangle())
            .onContinuousHover { phase in
                switch phase {
                case .active(let p): hovering = true; pointer = p
                case .ended: hovering = false; pointer = nil
                }
            }
            // The pointer's `.ended` is not delivered to a view that goes away under it (a curtain replaces the image):
            // without this the wheel would stay caught here.
            .onDisappear { hovering = false; pointer = nil }
            .zIndex(1)
    }

    private var liveZoom: CGFloat { Zoom.pinched(zoom, by: pinchScale, limit: app.zoomLimit) }
    /// The offset as drawn: during a drag, where the hand has carried the image; during a pinch, moved so that the point under the fingers
    /// stays there, within the bounds it is released in.
    private var liveOffset: CGSize {
        let o = dragOffset == .zero ? offset : clamped(CGSize(width: offset.width + dragOffset.width, height: offset.height + dragOffset.height))
        guard pinchScale != 1 else { return o }
        let target = ZoomAnchor.offset(o, from: zoom, to: liveZoom, at: pointer, in: zone)
        return liveZoom < 1 ? target : clamped(target, at: liveZoom)
    }

    // ── Nothing yet ──

    private var empty: some View {
        VStack(spacing: 12) {
            if let absent = app.libraryBlocker {
                // The library's disk is not there: no welcome, no « Install » — never another library.
                Image(systemName: "externaldrive.badge.xmark")
                    .font(.system(size: 46, weight: .light))
                    .foregroundStyle(Palette.secondary)
                Text(absent).font(.title3).foregroundStyle(Palette.secondary)
                Text("Connect it to render. Settings can also go back to this Mac’s library.")
                    .font(.callout).foregroundStyle(Palette.secondary)
                Button("Settings…") { SettingsWindow.shared.show() }
                    .padding(.top, 4)
            } else if app.visibleReady.isEmpty {
                Welcome(app: app, foot: room.bottom)
            }
            // A model ready and nothing drawn yet: the line stands here alone (`MainView`), and says what its model misses.
        }
        .multilineTextAlignment(.center)
        // The models scroll to the window's edges.
        .padding(app.visibleReady.isEmpty ? 0 : 16)
    }

    private var zoomGesture: some Gesture {
        MagnifyGesture()
            .updating($pinchScale) { value, state, _ in state = value.magnification }
            .onEnded { value in
                // Released where it was drawn: the zoom and the offset in one update. Back to the fitted size, it glides to its place.
                let z = max(Zoom.pinched(zoom, by: value.magnification, limit: app.zoomLimit), 1)
                let target = clamped(ZoomAnchor.offset(offset, from: zoom, to: z, at: pointer, in: zone), at: z)
                settled = z != zoom
                if z == 1 { withAnimation(Motion.move) { app.zoom = 1; offset = .zero } } else { app.zoom = z; offset = target }
            }
    }

    private var dragGesture: some Gesture {
        DragGesture()
            .updating($dragOffset) { value, state, _ in if zoom > 1 { state = value.translation } }
            .onEnded { value in
                guard zoom > 1 else { return }
                offset = clamped(CGSize(width: offset.width + value.translation.width, height: offset.height + value.translation.height))
            }
    }
}

/// **What an image beside others is**, under it, on the line's glass: over the halo of a dark image its grey words were lost.
private struct Caption: View {
    let text: String

    var body: some View {
        Text(verbatim: text).font(.caption).monospacedDigit().lineLimit(1)
            .padding(.horizontal, 9).padding(.vertical, 4)
            .lineGlass(Capsule())
    }
}

/// **An image and its original side by side** — the curtain's pair (`Curtain.Mode.sideBySide`), both at the output's size.
private struct Beside: View {
    let first: CGImage, second: CGImage
    let width: Int, height: Int
    let tags: (String, String)

    var body: some View {
        HStack(spacing: 14) {
            cell(first, tags.0)
            cell(second, tags.1)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func cell(_ image: CGImage, _ tag: String) -> some View {
        VStack(spacing: 6) {
            Image(image, scale: 1, label: Text(verbatim: tag))
                .resizable()
                .interpolation(.high)
                .scaledToFit()
                .clipShape(RoundedRectangle(cornerRadius: Corner.control))
                .imageShadow()
                .frame(maxWidth: CGFloat(width), maxHeight: CGFloat(height))
                // The frame no taller than the image: its caption stays right under it.
                .aspectRatio(CGFloat(image.width) / CGFloat(image.height), contentMode: .fit)
            Caption(text: tag)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .accessibilityElement(children: .combine)
    }
}

/// **Several images side by side** — two to four marked in the gallery, to choose between seeds or
/// settings: each fitted in its cell, its seed under it. A click keeps that one alone.
private struct Comparison: View {
    let app: AppState

    var body: some View {
        let items = app.compared
        // Empty while the marked images are decoded (`loadCompared`, off the main thread — a 4096²
        // enlargement takes a while): a stride by 0 would trap.
        let columns = max(1, items.count == 4 ? 2 : items.count)
        Grid(horizontalSpacing: 14, verticalSpacing: 14) {
            ForEach(Array(stride(from: 0, to: items.count, by: columns)), id: \.self) { start in
                GridRow {
                    ForEach(items[start..<min(start + columns, items.count)], id: \.entry.id) { item in
                        cell(item.entry, item.image)
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func cell(_ e: Entry, _ image: CGImage) -> some View {
        VStack(spacing: 6) {
            Image(image, scale: 1, label: Text(verbatim: e.settings.prompt))
                .resizable()
                .interpolation(.high)
                .scaledToFit()
                .clipShape(RoundedRectangle(cornerRadius: Corner.control))
                .imageShadow()
                .frame(maxWidth: CGFloat(e.width), maxHeight: CGFloat(e.height))
                // The frame no taller than the image: its caption stays right under it.
                .aspectRatio(CGFloat(image.width) / CGFloat(image.height), contentMode: .fit)
            Caption(text: e.legend)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .contentShape(Rectangle())
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(.isButton)
        .onTapGesture { app.show(e.id) }
        .dragsOut(e, app, side: 96)
        .contextMenu { MenuEntry(app: app, entry: e) }
        .help("Continue with This One")
    }
}

