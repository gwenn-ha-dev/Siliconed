// **The curtain: two images in one frame, a line drawn across them** — what a LoRA, a setting or a
// variation changed, seen at the same place.
//
//     ┌──────────────┬──────────────┐
//     │ 42           ┃           43 │   A (left of the line) over B (right of it): the same pixels
//     │      A       ◀▶      B      │   of the same frame — only the line decides which one shows.
//     │              ┃              │
//     └──────────────┴──────────────┘
//
// Exactly two images marked in the gallery, of the same size: the curtain is the default; the switch in
// the top band (`CurtainSwitch`) goes back to side by side, or to the switch — and is remembered.
// Two sizes: side by side only, the switch says why. An edit or an enlargement against its original (« Compare
// with Original », in the image's menu) offers the same three, under the same remembered choice (issue #22).
//
// - The line is dragged; a click anywhere brings it there. ← → move it by a twentieth of the frame
//   (`MainWindow.key`, only while the curtain is shown — Esc leaves the comparison as before).
// - **The switch** (`Mode.alternate`, issue #10): the same two layers, the line hidden and parked at an end — one image
//   at a time, at the same place and zoom, which is what the eye compares best. A click on the image shows the other;
//   ← shows A and → shows B (A is the left one, the older). The swap is instant: a fade would blend them.
// - **Zoomed in, a drag moves the images** (issue #10, `CurtainGesture`): anywhere in the switch — a click still
//   switches —, anywhere but on the line in the curtain, whose line then moves only by its handle and ← →.
// - Zoom (pinch, a mouse's wheel, ⌘+ ⌘− ⌘0 — the app's `zoom`) and the two-finger scroll apply to the two images
//   together, at the same place: one transform, two layers. The line stays where it is on screen, and zoomed in, it runs
//   over the whole window, as the images do.
//   A zoom keeps the point under the pointer still (`ZoomAnchor`), as on the canvas.
// - Zoomed in, the two images leave the frame and slide under the window's components to its edges, as the canvas's
//   image does: the line runs on across all of it, from the window's top edge to its foot. The frame is where the fitted
//   pair stands, and what the line's position is a fraction of.
// - A is the older, B the newer: the order the gallery shows them in.
// - Each side's tag says what differs between the two (`Curtain.tags`): only the seed → « Seed 42 » /
//   « Seed 43 »; nothing → their short names, as the remote control gives them.

import AppKit
import SiliconedKit
import SwiftUI

/// What the curtain keeps between two comparisons: its mode (remembered across launches) and where the
/// line is (for the session — the next pair starts where the last one was left).
@MainActor @Observable
final class Curtain {
    static let shared = Curtain()
    /// The mode's key.
    private static let key = "comparisonMode"

    /// How two images of one size are shown.
    enum Mode: String { case sideBySide, curtain, alternate }

    /// The user's choice with two images; a pair of different sizes is shown side by side whatever it is.
    var mode: Mode = Curtain.storedMode() {
        didSet {
            UserDefaults.standard.set(mode.rawValue, forKey: Self.key)
            // Entering the switch shows A; leaving it, the line comes back to the middle.
            if mode == .alternate { position = 1 } else if oldValue == .alternate { position = 0.5 }
        }
    }
    /// The two images in one frame — the curtain or the switch, not side by side.
    var preferred: Bool { mode != .sideBySide }
    var alternates: Bool { mode == .alternate }

    private static func storedMode() -> Mode {
        UserDefaults.standard.string(forKey: key).flatMap(Mode.init(rawValue:)) ?? .curtain
    }

    /// The line, from 0 (all B) to 1 (all A).
    var position: CGFloat = Curtain.storedMode() == .alternate ? 1 : 0.5

    /// ← → : the curtain moves its line a twentieth of the frame per press; the switch shows A (←) or B (→).
    func nudge(_ direction: CGFloat) {
        if alternates { position = direction < 0 ? 1 : 0; return }
        withAnimation(Motion.pick(.easeOut(duration: 0.12))) { position = min(max(position + direction / 20, 0), 1) }
    }

    /// The switch: the other image.
    func swap() { position = position > 0.5 ? 0 : 1 }

    /// The two images compared, when the curtain can show them: exactly two, of the same proportions —
    /// an enlargement and its original are one picture at two sizes, each layer is fitted to the frame.
    static func pair(_ app: AppState) -> (a: (entry: Entry, image: CGImage), b: (entry: Entry, image: CGImage))? {
        let c = app.compared
        guard c.count == 2, c[0].entry.width * c[1].entry.height == c[1].entry.width * c[0].entry.height else { return nil }
        return (c[0], c[1])
    }

    /// Whether the canvas shows the curtain or the switch now: two images marked, or an edit against its original.
    static func shown(_ app: AppState) -> Bool { shared.preferred && (pair(app) != nil || app.showsOriginal) }

    /// **Each side's tag: what differs between the two**, in the fewest words (`RecipeChange`). Nothing differs (a redo): their names.
    static func tags(_ a: Entry, _ b: Entry, loraName: (String) -> String) -> (String, String) {
        let changes = RecipeChange.between(a, b, loraName: loraName)
        if changes.isEmpty { return (a.name, b.name) }
        func side(_ words: (RecipeChange) -> String) -> String { changes.map(words).filter { !$0.isEmpty }.map(short).joined(separator: " · ") }
        let (x, y) = (side(\.from), side(\.to))
        return (x.isEmpty ? a.name : x, y.isEmpty ? b.name : y)
    }

    private static func short(_ words: String) -> String {
        words.count <= 36 ? words : String(words.prefix(35)) + "…"
    }
}

/// **The curtain itself**, in the place of the side-by-side grid — or of an edit, its original
/// under it. A and B are drawn in a `width × height` frame, the size of the image they compare.
struct CurtainView: View {
    @Bindable var app: AppState
    let a: CGImage
    let b: CGImage
    let width: Int, height: Int
    let tags: (String, String)
    /// What the fitted pair keeps clear of, in the window: zoomed in, the pair and its line have the whole of it.
    let room: EdgeInsets

    private var curtain: Curtain { .shared }
    /// The two images' common offset when zoomed in, in the frame's points.
    @State private var offset: CGSize = .zero
    @GestureState private var pinch: CGFloat = 1
    @State private var dragging = false
    /// What the press under way carries (`CurtainGesture.role`), decided where it began; `nil` between presses.
    @State private var pressRole: CurtainGesture.Role?
    /// How far the press under way has moved the images (zoomed in), not yet added to `offset`.
    @State private var panning: CGSize = .zero
    /// The fitted pair in the window, and the window's size: what every place below is in.
    @State private var fit: CGRect = .zero
    @State private var window: CGSize = .zero
    private var frame: CGSize { fit.size }
    @State private var hovering = false
    /// Where the pointer is in the window — what a zoom keeps still (`ZoomAnchor`).
    @State private var pointer: CGPoint?
    /// A pinch just set the zoom and the offset together: nothing is left to place (`onChange(of: app.zoom)`).
    @State private var settled = false
    @State private var scrollMonitor: Any?

    private var zoom: CGFloat { Zoom.pinched(app.zoom, by: pinch, limit: app.zoomLimit) }

    var body: some View {
        let w = CGFloat(width), h = CGFloat(height)
        let (tagA, tagB) = tags
        ZStack {
            layer(b, liveOffset)
            // A's side: left of the line, unbounded above, below and to the left, for a zoomed pair beyond the frame.
            layer(a, liveOffset)
                .mask(alignment: .leading) {
                    Rectangle().frame(width: maskWidth, height: frame.height + 2 * Self.beyond)
                        .offset(x: -Self.beyond)
                }
        }
        .aspectRatio(w / h, contentMode: .fit)
        .mask { if zoomed { Rectangle().padding(-Self.beyond) } else { RoundedRectangle(cornerRadius: Corner.control) } }
        .onGeometryChange(for: CGRect.self) { $0.frame(in: .named(Self.space)) } action: {
            fit = $0
        }
        // Another pair may take the same place with other pixels.
        .onChange(of: Zoom.limit(pixels: w, fitted: fit.width), initial: true) { _, limit in app.zoomLimit = limit }
        .imageShadow()
        .frame(maxWidth: w, maxHeight: h)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(room)
        .overlay { if !curtain.alternates { handle } }
        .overlay(alignment: .topLeading) {
            // Over the pair, or zoomed in at the window's edges, under the band.
            ZStack(alignment: .top) {
                tag(tagA, .leading).opacity(curtain.position > 0.12 ? 1 : 0).frame(maxWidth: .infinity, alignment: .leading)
                tag(tagB, .trailing).opacity(curtain.position < 0.88 ? 1 : 0).frame(maxWidth: .infinity, alignment: .trailing)
            }
            .frame(width: span.upperBound - span.lowerBound)
            .offset(x: span.lowerBound, y: zoomed ? room.top : fit.minY)
        }
        .animation(Motion.pick(.easeOut(duration: 0.15)), value: curtain.position > 0.12)
        .animation(Motion.pick(.easeOut(duration: 0.15)), value: curtain.position < 0.88)
        .coordinateSpace(.named(Self.space))
        .onGeometryChange(for: CGSize.self) { $0.size } action: { window = $0 }
        .contentShape(Path(zoomed ? CGRect(origin: .zero, size: window) : fit))
        .pointerStyle(cursor)
        .gesture(pressGesture)
        .simultaneousGesture(zoomGesture)
        .simultaneousGesture(TapGesture(count: 2).onEnded {
            withAnimation(Motion.move) { app.zoom = 1; offset = .zero }
        })
        .onContinuousHover { phase in
            switch phase {
            case .active(let p): hovering = true; pointer = p
            case .ended: hovering = false; pointer = nil
            }
        }
        .onChange(of: app.zoom) { z1, z2 in
            // The line stays where it is on screen, what it runs over being another width.
            if !curtain.alternates, (z1 > 1) != (z2 > 1) {
                let before = span(zoomed: z1 > 1)
                curtain.position = position(of: before.lowerBound + curtain.position * (before.upperBound - before.lowerBound))
            }
            if settled { settled = false; return }
            offset = z2 == 1 ? .zero : clamped(ZoomAnchor.offset(offset, from: z1, to: z2, at: held, in: frame), at: z2)
        }
        .onAppear(perform: watchScroll)
        .onDisappear { scrollMonitor.map(NSEvent.removeMonitor); scrollMonitor = nil; hovering = false }
        .help(help)
        // The line is dragged: VoiceOver moves it with the adjustable actions instead (up and down).
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text(verbatim: tagA + " / " + tagB))
        .accessibilityValue(Text(verbatim: curtain.alternates ? (curtain.position > 0.5 ? tagA : tagB)
                                                               : Figures.percent(Int((curtain.position * 100).rounded()))))
        .accessibilityAdjustableAction { direction in
            curtain.nudge(direction == .increment ? 1 : -1)
        }
    }

    /// One image, under the common zoom and offset.
    private func layer(_ image: CGImage, _ o: CGSize) -> some View {
        Image(decorative: image, scale: 1)
            .resizable()
            .interpolation(Zoom.interpolation(zoom, pixels: CGFloat(width), fitted: frame.width))
            .scaleEffect(zoom)
            .offset(o)
    }

    /// The offset as drawn: during a drag, where the hand has carried the images; during a pinch, moved so that the
    /// point under the fingers stays there.
    private var liveOffset: CGSize {
        let o = panning == .zero ? offset : clamped(CGSize(width: offset.width + panning.width, height: offset.height + panning.height))
        guard pinch != 1 else { return o }
        let target = ZoomAnchor.offset(o, from: app.zoom, to: zoom, at: held, in: frame)
        return zoom < 1 ? target : clamped(target, at: zoom)
    }

    /// A's mask, from `beyond` left of the frame: to the line in the curtain; in the switch, all of it or nothing — zoomed
    /// in, the images pass the frame's edges, and a mask stopped at the frame left the other image showing beyond it.
    private var maskWidth: CGFloat {
        if curtain.alternates { return curtain.position > 0.5 ? frame.width + 2 * Self.beyond : 0 }
        return lineX - fit.minX + Self.beyond
    }

    private var zoomed: Bool { app.zoom > 1 }
    private nonisolated static let space = "curtain"
    /// The pointer from the fitted pair's corner, as `ZoomAnchor` takes it.
    private var held: CGPoint? { pointer.map { CGPoint(x: $0.x - fit.minX, y: $0.y - fit.minY) } }
    /// What the line runs over: the fitted pair; zoomed in, the window.
    private func span(zoomed: Bool) -> ClosedRange<CGFloat> { zoomed ? 0...max(window.width, 0) : fit.minX...max(fit.maxX, fit.minX) }
    private var span: ClosedRange<CGFloat> { span(zoomed: zoomed) }
    private var lineX: CGFloat { span.lowerBound + curtain.position * (span.upperBound - span.lowerBound) }
    private func position(of x: CGFloat) -> CGFloat {
        let s = span
        return s.upperBound > s.lowerBound ? min(max((x - s.lowerBound) / (s.upperBound - s.lowerBound), 0), 1) : 0.5
    }

    /// The pointer says what a press would carry: the line (on it, or anywhere when fitted), the images (zoomed in),
    /// nothing to drag in the fitted switch.
    private var cursor: PointerStyle {
        let role = pressRole ?? CurtainGesture.role(alternates: curtain.alternates, zoomed: zoomed,
                                                    startX: pointer?.x ?? -.infinity, lineX: lineX)
        switch role {
        case .line: return .columnResize
        case .pan: return pressRole == .pan ? .grabActive : .grabIdle
        case .none: return .default
        }
    }

    private var help: LocalizedStringKey {
        switch (curtain.alternates, zoomed) {
        case (true, false): "Click the image, or press ← →, to show one image or the other"
        case (false, false): "Drag the line, or press ← →, to reveal one image or the other"
        case (true, true): "Click the image, or press ← →, to show one image or the other; drag it to move it"
        case (false, true): "Drag the line, or press ← →, to reveal one image or the other; drag the image to move it"
        }
    }

    /// The line and its knob: white with a shadow, legible on any image; the knob takes the accent
    /// while it is held.
    /// Farther than any window's edge from the frame: how far a zoomed pair, its mask and its line may reach.
    private static let beyond: CGFloat = 8000

    private var handle: some View {
        ZStack {
            Rectangle()
                .fill(.white)
                .frame(width: 2, height: zoomed ? window.height : fit.height)
                .shadow(color: .black.opacity(0.5), radius: 2)
            Image(systemName: "arrow.left.and.right")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(dragging ? Palette.onLive : Color.primary)
                .frame(width: 30, height: 30)
                .background(Circle().fill(dragging ? AnyShapeStyle(Palette.live) : AnyShapeStyle(.regularMaterial)))
                .overlay(Circle().strokeBorder(.white.opacity(0.9), lineWidth: 1.5))
                .shadow(color: .black.opacity(0.35), radius: 4, y: 1)
        }
        .position(x: lineX, y: fit.midY)
        .allowsHitTesting(false)
    }

    private func tag(_ text: String, _ side: Alignment) -> some View {
        Text(verbatim: text)
            .font(.caption).monospacedDigit()
            .lineLimit(1).truncationMode(.middle)
            .padding(.horizontal, 8).padding(.vertical, 3)
            .background(.regularMaterial, in: Capsule())
            .frame(maxWidth: max(frame.width * 0.45, 60), alignment: side)
            .fixedSize(horizontal: false, vertical: true)
            .padding(10)
            .allowsHitTesting(false)
    }

    /// **One gesture for every press** (`CurtainGesture`): where it begins decides whether it carries the line or the
    /// images; its release, whether it was the switch's click.
    private var pressGesture: some Gesture {
        DragGesture(minimumDistance: 0)
            .onChanged { value in
                let role: CurtainGesture.Role
                if let r = pressRole { role = r } else {
                    MainWindow.shared.releaseTextFocus()
                    role = CurtainGesture.role(alternates: curtain.alternates, zoomed: zoomed, startX: value.startLocation.x, lineX: lineX)
                    pressRole = role
                }
                switch role {
                case .line:
                    dragging = true
                    guard frame.width > 0 else { return }
                    curtain.position = position(of: value.location.x)
                case .pan:
                    panning = CurtainGesture.panned(value.translation, role: role)
                case .none:
                    break
                }
            }
            .onEnded { value in
                switch CurtainGesture.release(alternates: curtain.alternates, role: pressRole ?? .none, translation: value.translation) {
                case .swap: curtain.swap()
                case .keepPan: offset = clamped(CGSize(width: offset.width + value.translation.width, height: offset.height + value.translation.height))
                case .nothing: break
                }
                pressRole = nil
                panning = .zero
                dragging = false
            }
    }

    private var zoomGesture: some Gesture {
        MagnifyGesture()
            .updating($pinch) { value, state, _ in state = value.magnification }
            .onEnded { value in
                let z = max(Zoom.pinched(app.zoom, by: value.magnification, limit: app.zoomLimit), 1)
                let target = clamped(ZoomAnchor.offset(offset, from: app.zoom, to: z, at: held, in: frame), at: z)
                settled = z != app.zoom
                if z == 1 { withAnimation(Motion.move) { app.zoom = 1; offset = .zero } } else { app.zoom = z; offset = target }
            }
    }

    /// A mouse's wheel zooms toward the pointer (`Wheel`); two fingers (or a horizontal wheel) move both images, zoomed in;
    /// fitted, the scroll goes on as usual.
    private func watchScroll() {
        guard scrollMonitor == nil else { return }
        scrollMonitor = NSEvent.addLocalMonitorForEvents(matching: .scrollWheel) { event in
            guard hovering else { return event }
            guard let move = Wheel.zoomedOrMoved(event, app: app) else { return nil }
            guard app.zoom > 1 else { return event }
            offset = clamped(CGSize(width: offset.width + move.width, height: offset.height + move.height))
            return nil
        }
    }

    /// Zoomed in, no empty band beside the images: they cover the window's width, or stay inside it while they are narrower.
    /// In height they cover the fitted pair's place alone, so that their foot comes out from behind the line.
    private func clamped(_ o: CGSize, at z: CGFloat? = nil) -> CGSize {
        let z = z ?? app.zoom
        let half = frame.width * z / 2, y = frame.height * (z - 1) / 2
        let (left, right) = (half - fit.midX, window.width - fit.midX - half)
        return CGSize(width: min(max(o.width, min(left, right)), max(left, right)), height: min(max(o.height, -y), y))
    }
}

/// **Side by side, the curtain, or the switch**: three icons in the top band, the active one in the
/// accent. Two images of different sizes: grayed, and its help says why.
struct CurtainSwitch: View {
    let app: AppState
    private var curtain: Curtain { .shared }

    var body: some View {
        // An edit's original is decoded at the output's size: always one frame.
        let possible = app.showsOriginal || Curtain.pair(app) != nil
        HStack(spacing: 2) {
            segment("square.split.2x1", name: "Side by Side", help: "Side by side", active: curtain.mode == .sideBySide, possible: possible) {
                curtain.mode = .sideBySide
            }
            segment("square.lefthalf.filled", name: "Curtain", help: "Curtain: drag the line across the two images (← →)",
                    active: curtain.mode == .curtain, possible: possible) {
                curtain.mode = .curtain
            }
            segment("rectangle.2.swap", name: "Switch",
                    help: "Switch: one image at a time, at the same place and zoom — click it, or ← for A and → for B",
                    active: curtain.mode == .alternate, possible: possible) {
                curtain.mode = .alternate
            }
        }
        .padding(2)
        .background(Palette.well, in: RoundedRectangle(cornerRadius: Corner.control))
    }

    /// Greyed by `unavailable`, which says the reason on hover; its own help is set under it, so that the reason replaces it.
    private func segment(_ symbol: String, name: LocalizedStringKey, help: LocalizedStringKey, active: Bool, possible: Bool,
                         action: @escaping () -> Void) -> some View {
        Button {
            withAnimation(Motion.appear) { action() }
        } label: {
            Image(systemName: symbol)
                .imageScale(.medium)
                .frame(width: 30, height: 22)
                .foregroundStyle(!possible ? AnyShapeStyle(.tertiary) : active ? AnyShapeStyle(Palette.live) : AnyShapeStyle(Palette.secondary))
                .background(RoundedRectangle(cornerRadius: Corner.control).fill(active && possible ? Palette.surface : .clear))
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(Text(name))
        .accessibilityAddTraits(active && possible ? .isSelected : [])
        .help(help)
        .unavailable(possible ? nil : String(localized: "The two images are not the same size: they can only be shown side by side"))
    }
}

/// **A mouse's wheel zooms; a trackpad's two fingers move** (issue #10). A trackpad and a Magic Mouse send their scrolls in
/// phases (began, changed, ended, then the momentum's); a wheel never does — the phases tell the devices apart where the deltas'
/// precision would not (a mouse driver's smooth scrolling sends precise deltas too). A mouse cannot pinch: its vertical wheel is
/// its only zoom. A horizontal wheel — a thumb wheel, or ⇧ with the wheel — still moves the image.
enum Wheel {
    static func isWheel(_ event: NSEvent) -> Bool { event.phase.isEmpty && event.momentumPhase.isEmpty }

    /// The zoom after a wheel's vertical event, `nil` for anything else: turned away from the hand, in; toward it, out — whatever
    /// the system's natural scrolling (`isDirectionInvertedFromDevice` undoes it). A notch is 15 %; a smooth-scrolling driver's
    /// precise deltas count about ten points to a notch.
    static func zoom(_ z: CGFloat, by event: NSEvent, limit: CGFloat) -> CGFloat? {
        guard isWheel(event), abs(event.scrollingDeltaY) > abs(event.scrollingDeltaX) else { return nil }
        let away = event.scrollingDeltaY * (event.isDirectionInvertedFromDevice ? -1 : 1)
        let notches = event.hasPreciseScrollingDeltas ? away / 10 : away
        return min(max(z * pow(1.15, notches), 1), limit)
    }

    /// **A wheel event as the canvas and the curtain read it, the same way**: a wheel zooms (`app.zoom`), anything else
    /// is a move, handed back as the offset it adds (two fingers; a horizontal wheel). `nil`: the wheel zoomed, the event is taken.
    @MainActor static func zoomedOrMoved(_ event: NSEvent, app: AppState) -> CGSize? {
        if let z = zoom(app.zoom, by: event, limit: app.zoomLimit) { if z != app.zoom { app.zoom = z }; return nil }
        let k: CGFloat = event.hasPreciseScrollingDeltas ? 1 : 10
        return CGSize(width: event.scrollingDeltaX * k, height: event.scrollingDeltaY * k)
    }
}

/// **The zoom's bound, in the image's pixels** — not a multiple of the fitted size, which stopped a small image short and
/// took a large one only so far: up to `pointsPerPixel` points of the screen for one pixel.
enum Zoom {
    static let pointsPerPixel: CGFloat = 16

    /// The bound for an image `pixels` wide, drawn `fitted` points wide at zoom 1.
    static func limit(pixels: CGFloat, fitted: CGFloat) -> CGFloat {
        guard fitted > 0 else { return pointsPerPixel }
        return max(1, pointsPerPixel * pixels / fitted)
    }

    /// The zoom under the fingers: never past the limit, nor under the fitted size once zoomed in. From the fitted size, a pinch in goes
    /// on under it: the image recedes to the gallery.
    static func pinched(_ zoom: CGFloat, by magnification: CGFloat, limit: CGFloat) -> CGFloat {
        let z = min(zoom * magnification, limit)
        return zoom > 1 ? max(z, 1) : z
    }

    /// Zoomed in to look at the pixels, from two points each, they are drawn as squares: smoothed, they would show blur. An image the window
    /// alone enlarges is smooth: nobody asked for its pixels.
    static func interpolation(_ zoom: CGFloat, pixels: CGFloat, fitted: CGFloat) -> Image.Interpolation {
        zoom > 1 && fitted * zoom >= 2 * pixels ? .none : .high
    }

    /// The size of an image of `pixels` fitted in `zone`.
    static func fitted(_ pixels: CGSize, in zone: CGSize) -> CGSize {
        guard pixels.width > 0, pixels.height > 0 else { return .zero }
        let k = min(zone.width / pixels.width, zone.height / pixels.height)
        return CGSize(width: pixels.width * k, height: pixels.height * k)
    }

    /// The image may leave its place, never its zone: a quarter of the zone beyond its edges at most. `shown`: its size at zoom 1.
    static func clamped(_ o: CGSize, shown: CGSize, zoom: CGFloat, in zone: CGSize) -> CGSize {
        let x = max(0, (shown.width * zoom - zone.width) / 2) + zone.width / 4
        let y = max(0, (shown.height * zoom - zone.height) / 2) + zone.height / 4
        return CGSize(width: min(max(o.width, -x), x), height: min(max(o.height, -y), y))
    }
}

/// **Zooming toward the pointer**, as Preview does: the point under it stays under it. An image drawn
/// centered in a frame of `size`, scaled by `z` about that center then moved by `o`, shows its point
/// `u` (from its center) at `center + u·z + o`; keeping that fixed from `z1` to `z2` gives the new
/// offset below. Without a pointer (⌘+ from the menu, the pointer elsewhere), the frame's center holds.
enum ZoomAnchor {
    static func offset(_ o: CGSize, from z1: CGFloat, to z2: CGFloat, at pointer: CGPoint?, in size: CGSize) -> CGSize {
        guard z1 > 0 else { return o }
        let k = z2 / z1
        let q = pointer.map { CGSize(width: $0.x - size.width / 2, height: $0.y - size.height / 2) } ?? .zero
        return CGSize(width: q.width - (q.width - o.width) * k, height: q.height - (q.height - o.height) * k)
    }
}
