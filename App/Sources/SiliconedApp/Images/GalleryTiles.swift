// **The gallery's view**: its rows in a scroll view, a layer for each image in sight, one tracking area, one menu, one drag. Only the
// few tiles that live — the render under way, those that wait, the new image — are SwiftUI's, hosted at their place.

import AppKit
import SiliconedKit
import SwiftUI
import UniformTypeIdentifiers

/// The gallery's ground and its scroll view, and their coming and going over the canvas.
@MainActor final class GalleryView: NSView {
    /// A hosting menu inherits no environment, its locale is empty: without this one its words show as the English keys.
    static func hosted(_ content: some View) -> NSMenu { NSHostingMenu(rootView: content.environment(\.locale, .current)) }

    private let app: AppState
    /// Holds the scroll view: its sublayers' transform is the gallery's recession.
    private let stage = Stage()
    private let ground = NSView()
    private let scroll = NSScrollView()
    private let tiles: GalleryTiles
    private var open = false
    /// 0 the image, 1 the gallery at rest.
    private var progress: CGFloat = 0
    /// Between the two ends: what the canvas holds may land meanwhile, the gallery leaves only once arrived.
    private var moving = false
    /// Counts the comings and goings: the end of one that another replaced does nothing.
    private var turn = 0
    private static let gone = "gone"

    init(app: AppState) {
        self.app = app
        tiles = GalleryTiles(app: app)
        super.init(frame: .zero)
        wantsLayer = true
        for view in [ground, stage] { view.wantsLayer = true; view.autoresizingMask = [.width, .height]; addSubview(view) }
        scroll.autoresizingMask = [.width, .height]
        scroll.drawsBackground = false
        scroll.contentView.drawsBackground = false
        scroll.hasVerticalScroller = true
        scroll.scrollerStyle = .overlay
        scroll.automaticallyAdjustsContentInsets = false
        scroll.documentView = tiles
        stage.addSubview(scroll)
        isHidden = true
        app.galleryRow = { [weak self] in self?.tiles.row(up: $0) }
        app.galleryPinch = { [weak self] in self?.pinch($0) }
        app.galleryPinchEnded = { [weak self] in self?.pinchEnded(open: $0) }
    }
    required init?(coder: NSCoder) { fatalError("not from a nib") }

    override var isFlipped: Bool { true }
    override func updateLayer() {}
    override func viewDidChangeEffectiveAppearance() { super.viewDidChangeEffectiveAppearance(); paint() }
    private func paint() {
        effectiveAppearance.performAsCurrentDrawingAppearance { ground.layer?.backgroundColor = NSColor(Palette.canvas).cgColor }
        tiles.paint()
    }
    /// The canvas has the mouse back as soon as the gallery leaves.
    override func hitTest(_ point: NSPoint) -> NSView? { open ? super.hitTest(point) : nil }
    override func layout() { super.layout(); tiles.lay(width: bounds.width) }

    func update(insets: NSEdgeInsets, band: CGFloat, side: Double, items: [GalleryItem], shown: String?, marked: Set<Entry.ID>, starred: Set<Entry.ID>,
                chosen: Entry.ID?) {
        if scroll.contentInsets.top != insets.top || scroll.contentInsets.bottom != insets.bottom {
            scroll.contentInsets = insets
            scroll.scrollerInsets = NSEdgeInsets(top: -insets.top + band, left: 0, bottom: 0, right: 0)
        }
        let moved = tiles.shown != shown
        tiles.set(items: items, side: side, shown: shown, marked: marked, starred: starred, chosen: chosen)
        if isHidden { return }
        tiles.lay(width: bounds.width)
        if moved, open { tiles.reveal(animated: true) }
        // Closed on an image still being read: its tile stands for it until then, then wears it.
        if !open { tiles.sharpen(app.selectedImage); if progress == 0 { leave() } }
    }

    // MARK: Coming and going

    func setOpen(_ open: Bool) {
        guard open != self.open else { return }
        self.open = open
        // The arrows, Space and Esc are the gallery's, no longer the prompt's.
        // The tile grows as the image itself, not as its thumbnail.
        if open { MainWindow.shared.releaseTextFocus(); appear() } else { tiles.ahead = false; tiles.sharpen(app.selectedImage) }
        go(to: open ? 1 : 0)
    }

    private func appear() {
        show(at: 1)
        guard isHidden else { return }
        isHidden = false
        paint()
        layoutSubtreeIfNeeded()
        tiles.lay(width: bounds.width)
        tiles.reveal(animated: false)
        tiles.sharpen(app.selectedImage)
        apply(0)
    }

    /// The image's place on the canvas: the whole window, at its proportions (`SceneView`).
    private var recession: Recession? {
        guard let tile = tiles.shownFrame, bounds.width > 0 else { return nil }
        let shape = tiles.shownShape, zone = bounds
        let k = max(0.01, min(zone.width / shape.width, zone.height / shape.height))
        let size = CGSize(width: shape.width * k, height: shape.height * k)
        return Recession(image: CGRect(x: zone.midX - size.width / 2, y: zone.midY - size.height / 2, width: size.width, height: size.height),
                         tile: tiles.convert(tile, to: self))
    }

    private func transform(_ progress: CGFloat) -> CATransform3D {
        guard let recession else { return CATransform3DMakeScale(1 + 0.3 * (1 - progress), 1 + 0.3 * (1 - progress), 1) }
        return CATransform3DMakeAffineTransform(recession.transform(progress))
    }

    /// At once, under the fingers.
    private func apply(_ progress: CGFloat) {
        self.progress = progress
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        stage.layer?.removeAnimation(forKey: Self.gone)
        stage.layer?.sublayerTransform = transform(progress)
        CATransaction.commit()
    }

    /// To one end, by the window server.
    private func go(to end: CGFloat) {
        guard let layer = stage.layer else { return }
        turn += 1
        moving = true
        let turn = self.turn
        let from = layer.presentation()?.sublayerTransform ?? layer.sublayerTransform
        progress = end
        let target = transform(end)
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        CATransaction.setCompletionBlock { MainActor.assumeIsolated { if turn == self.turn { self.arrived() } } }
        layer.sublayerTransform = target
        if NSWorkspace.shared.accessibilityDisplayShouldReduceMotion {
            layer.removeAnimation(forKey: Self.gone)
        } else {
            let spring = CASpringAnimation(perceptualDuration: 0.36, bounce: 0)
            spring.keyPath = "sublayerTransform"
            spring.fromValue = from
            spring.toValue = target
            spring.duration = min(spring.settlingDuration, 0.6)
            layer.add(spring, forKey: Self.gone)
        }
        CATransaction.commit()
    }

    private func arrived() {
        moving = false
        guard open else { leave(); return }
        tiles.sharpen(nil)
        tiles.ahead = true
    }

    private func leave() {
        // The canvas holds the image: the tile that covered it goes. Not yet, and it stays a moment more.
        if app.shownSeries == nil, let id = tiles.chosen, tiles.shown == id.uuidString, app.selectedImage?.id != id { return }
        guard !open, !moving, !isHidden, alphaValue == 1 else { return }
        // The image is there, under its tile, at the same place: only what is around it changes, and it fades.
        let turn = self.turn
        NSAnimationContext.runAnimationGroup {
            $0.duration = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion ? 0 : 0.18
            animator().alphaValue = 0
        } completionHandler: { MainActor.assumeIsolated {
            guard turn == self.turn, !self.open else { return }
            self.isHidden = true
            self.show(at: 1)
            self.tiles.sharpen(nil)
            self.tiles.clear()
        } }
    }
    /// At once, whatever fade was under way.
    private func show(at alpha: CGFloat) {
        guard alphaValue != alpha else { return }
        NSAnimationContext.runAnimationGroup { $0.duration = 0; animator().alphaValue = alpha }
    }

    // MARK: The pinch

    private func pinch(_ magnification: CGFloat) {
        // Fingers spread over the image zoom it: the gallery, whose ground is opaque, stays out of it.
        guard open || magnification < 1 || progress > 0 else { return }
        turn += 1
        appear()
        guard let recession else { return }
        // Spread from the gallery, the tile is already the image: its own pixels, no edge to grow with it.
        if open { tiles.sharpen(app.selectedImage) }
        if open || magnification < 1 || progress > 0 { apply(recession.progress(magnification: magnification, fromGallery: open)) }
    }

    private func pinchEnded(open: Bool) {
        // `setOpen` animates when the state changes; the same state is come back to from where the fingers left it.
        if open == self.open { go(to: open ? 1 : 0) }
    }
}

/// The rows.
@MainActor private final class GalleryTiles: NSView, NSDraggingSource, NSViewToolTipOwner {
    private let app: AppState
    private var items: [GalleryItem] = []
    private var side: Double = 0
    private(set) var shown: String?
    private(set) var chosen: Entry.ID?
    private var marked: Set<Entry.ID> = []
    private var starred: Set<Entry.ID> = []
    private var layout = GalleryLayout(shapes: [], width: 0, side: 1)
    private var laidWidth: CGFloat = 0
    private var stale = true
    private var index: [String: Int] = [:]
    /// The tiles in sight, by their item's id.
    private var images: [String: TileLayer] = [:]
    private var hosts: [String: TileHost] = [:]
    private let waits = QueueWaits()
    /// Reads the tiles in sight larger than their thumbnails, one at a time.
    private var reading: Task<Void, Never>?
    /// The series' lines in sight, by the item their piece begins at.
    private var rules: [String: SeriesRule] = [:]
    private let lassoLayer = CALayer()
    private var hovered: String?
    private let cross = NSButton()
    private var pressed: (point: NSPoint, tile: Int?)?
    private var clicked: String?
    private var lassoing = false, kept: Set<Entry.ID> = []
    private var colors = Colors()

    struct Colors { var live = CGColor.white, hairline = CGColor.white, hover = CGColor.white, wash = CGColor.white }

    init(app: AppState) {
        self.app = app
        super.init(frame: .zero)
        wantsLayer = true
        lassoLayer.borderWidth = 1
        lassoLayer.zPosition = 10
        lassoLayer.isHidden = true
        layer?.addSublayer(lassoLayer)
        cross.image = NSImage(systemSymbolName: "xmark.circle.fill", accessibilityDescription: nil)?
            .withSymbolConfiguration(.init(paletteColors: [.white, .black.withAlphaComponent(0.55)]))
        cross.isBordered = false
        cross.target = self
        cross.action = #selector(removeHovered)
        cross.toolTip = String(localized: "Remove from Gallery (⌘Z brings it back)")
        cross.setAccessibilityLabel(String(localized: "Remove from Gallery"))
        cross.isHidden = true
        cross.wantsLayer = true
        cross.layer?.zPosition = 9
        addSubview(cross)
        setAccessibilityRole(.group)
    }
    required init?(coder: NSCoder) { fatalError("not from a nib") }
    override var isFlipped: Bool { true }

    override func viewDidMoveToSuperview() {
        super.viewDidMoveToSuperview()
        guard let clip = superview as? NSClipView else { return }
        clip.postsBoundsChangedNotifications = true
        NotificationCenter.default.addObserver(self, selector: #selector(scrolled), name: NSView.boundsDidChangeNotification, object: clip)
    }
    @objc private func scrolled() {
        app.galleryScrolled = superview?.bounds.minY ?? 0
        populate()
    }

    func paint() {
        effectiveAppearance.performAsCurrentDrawingAppearance {
            colors = Colors(live: Palette.liveInk.cgColor, hairline: NSColor(Palette.hairline).cgColor, hover: NSColor.secondaryLabelColor.cgColor,
                            wash: Palette.liveInk.withAlphaComponent(0.12).cgColor)
        }
        lassoLayer.backgroundColor = colors.wash
        lassoLayer.borderColor = colors.live
        dress()
    }

    // MARK: What is laid out

    func set(items: [GalleryItem], side: Double, shown: String?, marked: Set<Entry.ID>, starred: Set<Entry.ID>, chosen: Entry.ID?) {
        if side != self.side || items.count != self.items.count || !zip(items, self.items).allSatisfy({ $0.stands(as: $1) }) { stale = true; waits.refresh(app) }
        (self.items, self.side, self.shown, self.marked, self.starred, self.chosen) = (items, side, shown, marked, starred, chosen)
    }

    func lay(width: CGFloat) {
        guard !isHiddenOrHasHiddenAncestor, width > 0 else { return }
        defer { fill() }
        if stale || width != laidWidth {
            // What was in the middle stays there as the tiles change size.
            let clip = superview?.bounds ?? .zero
            let pivot = layout.tile(at: CGPoint(x: clip.midX, y: clip.midY)) ?? layout.shown(from: clip.midY - 40, to: clip.midY + 40).first
            let kept = !stale || laidWidth == 0 ? nil : pivot.map { (items: $0, offset: layout.frames[$0].midY - clip.minY) }
            layout = GalleryLayout(shapes: items.map(\.shape), series: items.map(\.series?.grid), width: width, side: side)
            index = Dictionary(items.enumerated().map { ($1.id, $0) }, uniquingKeysWith: { a, _ in a })
            stale = false
            laidWidth = width
            window?.invalidateCursorRects(for: self)
            fill()
            if let kept, layout.frames.indices.contains(kept.items) { scroll(to: layout.frames[kept.items].midY - kept.offset, animated: false) }
        }
        populate()
    }
    /// As tall as the room at least: what is empty under the last row deselects and starts a lasso as well.
    private func fill() {
        let insets = enclosingScrollView?.contentInsets ?? NSEdgeInsets()
        let room = (superview?.bounds.height ?? 0) - insets.top - insets.bottom
        let size = NSSize(width: laidWidth, height: max(layout.height, room))
        if frame.size != size { setFrameSize(size) }
    }

    var shownFrame: CGRect? { shown.flatMap { index[$0] }.map { layout.frames[$0] } }
    var shownShape: CGSize { shown.flatMap { index[$0] }.map { items[$0].shape } ?? CGSize(width: 1, height: 1) }

    /// Tiles made half a window ahead of the scroll — once the gallery is there, not as it comes.
    var ahead = false { didSet { if ahead, !oldValue { populate() } } }

    /// The layers of what is in sight: made, moved, taken away.
    private func populate() {
        guard let clip = superview?.bounds, !isHiddenOrHasHiddenAncestor else { return }
        let more = ahead ? clip.height / 2 : 0
        // The line of a row whose images are gone past the top still shows.
        let range = layout.shown(from: clip.minY - more - GalleryLayout.ruleHeight, to: clip.maxY + more)
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        defer { CATransaction.commit() }
        var there = Set<String>()
        for i in range {
            let item = items[i], frame = layout.frames[i]
            there.insert(item.id)
            if let entry = item.entry {
                let tile = images[item.id] ?? {
                    let new = TileLayer()
                    new.contentsScale = window?.backingScaleFactor ?? 2
                    layer?.addSublayer(new)
                    images[item.id] = new
                    return new
                }()
                if tile.contents == nil { tile.contents = entry.vignette }
                if tile.detail != nil, pixels(entry, frame) == nil { tile.detail = nil; if !tile.sharp { tile.contents = entry.vignette } }
                if tile.frame != frame { tile.frame = frame }
                dress(tile, item)
            } else {
                let host = hosts[item.id] ?? {
                    let new = TileHost(rootView: AnyView(EmptyView()))
                    new.sizingOptions = []
                    addSubview(new)
                    hosts[item.id] = new
                    return new
                }()
                // It follows the app by itself: set again at each step of a scroll, every tile that lives was made again.
                if host.side != side || host.item.map({ item.says(as: $0) }) != true { host.rootView = hosted(item); (host.item, host.side) = (item, side) }
                if host.frame != frame { host.frame = frame }
            }
        }
        for (id, tile) in images where !there.contains(id) { tile.removeFromSuperlayer(); images[id] = nil }
        for (id, host) in hosts where !there.contains(id) { host.removeFromSuperview(); hosts[id] = nil }
        waits.run(range.contains { if case .waiting = items[$0].kind { true } else { false } }, app)
        rule(range)
        placeCross()
        read()
    }

    // MARK: Larger than its thumbnail

    /// The pixels a tile wants beyond its thumbnail's (`ScreenImage`): of its image as it fills the tile, a very long one cropped.
    private func pixels(_ entry: Entry, _ frame: CGRect) -> Int? {
        let w = CGFloat(max(1, entry.width)), h = CGFloat(max(1, entry.height))
        return ScreenImage.pixels(of: entry, points: max(frame.width / w, frame.height / h) * max(w, h), scale: window?.backingScaleFactor ?? 2)
    }

    /// Once the gallery is there (`ahead`), never as it comes. A tile keeps what was read for it, and goes with it out of sight.
    private func read() {
        guard reading == nil, unread() != nil else { return }
        reading = Task { [weak self] in
            while let next = self?.unread() {
                let image = await ScreenImage.read(next.entry.png, side: next.pixels).image
                self?.take(image, for: next.entry, pixels: next.pixels)
            }
            self?.reading = nil
        }
    }

    /// The first tile in sight whose image is not read at its size.
    private func unread() -> (entry: Entry, pixels: Int)? {
        guard ahead, let clip = superview?.bounds, !isHiddenOrHasHiddenAncestor else { return nil }
        for i in layout.shown(from: clip.minY, to: clip.maxY) where items.indices.contains(i) {
            guard let entry = items[i].entry, let tile = images[items[i].id], let pixels = self.pixels(entry, layout.frames[i]),
                  tile.detail?.pixels != pixels else { continue }
            return (entry, pixels)
        }
        return nil
    }

    private func take(_ image: CGImage?, for entry: Entry, pixels: Int) {
        guard let tile = images[entry.id.uuidString] else { return }
        // Unreadable, its thumbnail stands for it: it is not asked for again.
        let image = image ?? entry.vignette
        tile.detail = (pixels, image)
        guard !tile.sharp else { return }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        tile.contents = image
        CATransaction.commit()
    }

    private func hosted(_ item: GalleryItem) -> AnyView {
        let close = { [app] in app.galleryOpen = false }
        return switch item.kind {
        case .live(let job): AnyView(LiveTile(app: app, job: job, side: side, opened: close))
        case .waiting(let job, _): AnyView(GhostTile(app: app, job: job, side: side, waits: waits))
        case .begun: AnyView(NewImageTile(app: app, side: side, begun: true))
        case .new: AnyView(NewImageTile(app: app, side: side, begun: false))
        case .image: AnyView(EmptyView())
        }
    }

    /// The lines under the series in sight.
    private func rule(_ range: Range<Int>) {
        var there = Set<String>()
        for r in layout.rules where r.tiles.overlaps(range) {
            guard let run = app.series[r.series] else { continue }
            let id = items[r.tiles.lowerBound].id
            there.insert(id)
            let view = rules[id] ?? {
                let new = SeriesRule()
                addSubview(new)
                rules[id] = new
                return new
            }()
            if view.frame != r.frame { view.frame = r.frame }
            view.say(r.tiles.map { i in
                (app.cellWords(items[i].series?.cell ?? 0, of: run), layout.frames[i].offsetBy(dx: -r.frame.minX, dy: 0).minX, layout.frames[i].width)
            })
        }
        for (id, view) in rules where !there.contains(id) { view.removeFromSuperview(); rules[id] = nil }
    }
    private func run(at p: NSPoint) -> GridRun? { layout.rule(at: p).flatMap { app.series[$0.series] } }
    private func openGrid(_ run: GridRun) {
        app.shownSeries = run.ordinal
        app.galleryOpen = false
    }
    /// A line is pressed, as a button.
    override func resetCursorRects() { for r in layout.rules { addCursorRect(r.frame, cursor: .pointingHand) } }

    /// The edges: what is marked, what the pointer is over.
    private func dress() {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for (id, tile) in images { if let i = index[id] { dress(tile, items[i]) } }
        CATransaction.commit()
    }
    private func dress(_ tile: TileLayer, _ item: GalleryItem) {
        guard let entry = item.entry else { return }
        let on = marked.contains(entry.id), over = hovered == item.id
        tile.borderColor = on ? colors.live : over ? colors.hover : colors.hairline
        tile.borderWidth = tile.sharp ? 0 : on ? (marked.count > 1 && entry.id == chosen ? 3.5 : 2.5) : 1
        tile.opacity = on || over || tile.sharp ? 1 : 0.88
        tile.wear(star: starred.contains(entry.id) && !tile.sharp)
    }

    /// The image itself on its own tile while it is magnified: a thumbnail would show its pixels.
    func sharpen(_ full: (id: Entry.ID, image: CGImage)?) {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for (id, tile) in images {
            guard let i = index[id], let entry = items[i].entry else { continue }
            let sharp = full?.id == entry.id
            tile.zPosition = sharp ? 5 : 0
            // Magnified, its corners and its edge would be too: bare, as the image it stands for.
            if sharp { tile.contents = full?.image; tile.sharp = true } else if tile.sharp { tile.contents = tile.detail?.image ?? entry.vignette; tile.sharp = false }
            tile.cornerRadius = sharp ? 0 : 8
            dress(tile, items[i])
        }
        CATransaction.commit()
    }

    /// Closed: no layer is kept, the memory is the render's.
    func clear() {
        images.values.forEach { $0.removeFromSuperlayer() }
        hosts.values.forEach { $0.removeFromSuperview() }
        rules.values.forEach { $0.removeFromSuperview() }
        (images, hosts, rules, hovered) = ([:], [:], [:], nil)
        cross.isHidden = true
        ahead = false
        waits.run(false, app)
    }

    // MARK: Scrolling

    private func scroll(to y: CGFloat, animated: Bool) {
        guard let clip = superview as? NSClipView, let scroll = enclosingScrollView else { return }
        let low = -scroll.contentInsets.top, high = max(low, frame.height + scroll.contentInsets.bottom - clip.bounds.height)
        let point = NSPoint(x: 0, y: min(max(y, low), high))
        if animated, !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion {
            NSAnimationContext.runAnimationGroup { $0.duration = 0.25; clip.animator().setBoundsOrigin(point) }
        } else {
            clip.setBoundsOrigin(point)
        }
        scroll.reflectScrolledClipView(clip)
    }

    /// ↑ ↓: the tile above or below the one chosen.
    func row(up: Bool) {
        guard !app.nothingChosen, let i = shown.flatMap({ index[$0] }) else { app.chooseAdjacent(0); return }
        guard let j = layout.beside(i, up: up, where: { items[$0].entry != nil }), let entry = items[j].entry else { return }
        app.show(entry.id)
    }

    /// The tile of what the canvas shows, brought in sight: in the middle as the gallery opens, no further than needed after.
    func reveal(animated: Bool) {
        guard let clip = superview?.bounds, let insets = enclosingScrollView?.contentInsets, let tile = shownFrame else { return }
        let sight = clip.minY + insets.top...max(clip.minY + insets.top, clip.maxY - insets.bottom)
        // A tile clicked is in sight: moved, the double-click's second would fall on another.
        if animated, clicked == shown { clicked = nil; return }
        if animated, !lassoing {
            // With its value, for one of a series.
            let foot = tile.maxY + (shown.flatMap { index[$0] }.flatMap { items[$0].series } == nil ? 0 : GalleryLayout.ruleHeight)
            if tile.minY < sight.lowerBound { scroll(to: tile.minY - insets.top - 12, animated: true) }
            else if foot > sight.upperBound { scroll(to: foot + insets.bottom - clip.height + 12, animated: true) }
        } else if !animated {
            scroll(to: tile.midY - (insets.top + clip.height - insets.bottom) / 2, animated: false)
            populate()
        }
    }

    // MARK: The mouse

    /// A click that brings the app forward chooses nothing; `silicontrol gesture`'s, under which the app answers as active, does.
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { NSApp.isActive }

    /// **A waiting render's tile takes its clicks here, not in its own view**: SwiftUI's double tap wants its two clicks closer than macOS does. With
    /// 200 ms or more between them it took none, where an image's tile, here, takes them all (28/12).
    override func hitTest(_ point: NSPoint) -> NSView? {
        guard let hit = super.hitTest(point) else { return nil }
        return waiting(at: convert(point, from: superview)) == nil ? hit : self
    }
    /// The render that waits at `p`, and whether `p` is on its ✕.
    private func waiting(at p: NSPoint) -> (job: Job, cross: Bool)? {
        guard let i = layout.tile(at: p), items.indices.contains(i), case .waiting(let job, _) = items[i].kind else { return nil }
        let tile = layout.frames[i]
        return (job, p.x > tile.maxX - 24 && p.y < tile.minY + 24)
    }

    override func mouseDown(with event: NSEvent) {
        MainWindow.shared.releaseTextFocus()
        let p = convert(event.locationInWindow, from: nil)
        pressed = (p, layout.tile(at: p))
    }

    override func mouseDragged(with event: NSEvent) {
        guard let pressed else { return }
        let p = convert(event.locationInWindow, from: nil)
        if !lassoing {
            guard hypot(p.x - pressed.point.x, p.y - pressed.point.y) > 4 else { return }
            // From an image already chosen, the drag takes what is chosen out; from anywhere else, an image included, it chooses.
            if let i = pressed.tile, let entry = items[i].entry, marked.contains(entry.id), event.modifierFlags.isDisjoint(with: [.command, .shift]) {
                self.pressed = nil
                drag(from: i, event)
                return
            }
            lassoing = true
            let held = !event.modifierFlags.isDisjoint(with: [.command, .shift])
            kept = held ? Set(app.targets.map(\.id)) : []
        }
        autoscroll(with: event)
        let r = CGRect(x: min(pressed.point.x, p.x), y: min(pressed.point.y, p.y), width: abs(p.x - pressed.point.x), height: abs(p.y - pressed.point.y))
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        lassoLayer.isHidden = false
        lassoLayer.frame = r
        CATransaction.commit()
        let covered = Set(layout.tiles(in: r).compactMap { items[$0].entry?.id })
        if covered.isEmpty, kept.isEmpty { app.deselect() } else { app.lasso(covered, kept: kept) }
    }

    override func mouseUp(with event: NSEvent) {
        defer { pressed = nil; lassoing = false; lassoLayer.isHidden = true }
        guard !lassoing, let pressed else { return }
        let modifiers = event.modifierFlags
        guard let i = pressed.tile else {
            // A series' line opens its grid; between the images, nothing is chosen any more.
            if let run = run(at: pressed.point) { openGrid(run); return }
            if modifiers.isDisjoint(with: [.command, .shift]) { app.deselect() }
            return
        }
        if let (job, cross) = waiting(at: pressed.point) {
            if cross { app.remove(job) } else if event.clickCount == 2 { app.amend(job) }
            return
        }
        guard items.indices.contains(i), let entry = items[i].entry else { return }
        clicked = items[i].id
        // A click chooses, a double-click opens, as in Photos and the Finder.
        let opens = event.clickCount == 2 && modifiers.isDisjoint(with: [.command, .shift])
        app.click(entry.id, modifiers: modifiers)
        if opens { app.galleryOpen = false }
    }

    override func menu(for event: NSEvent) -> NSMenu? {
        let p = convert(event.locationInWindow, from: nil)
        if let run = run(at: p) { return GalleryView.hosted(SeriesMenu(app: app, run: run) { [weak self] in self?.openGrid(run) }) }
        guard let i = layout.tile(at: p), let entry = items[i].entry else { return nil }
        return GalleryView.hosted(MenuEntry(app: app, entry: entry))
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(NSTrackingArea(rect: .zero, options: [.mouseMoved, .mouseEnteredAndExited, .activeInKeyWindow, .inVisibleRect], owner: self))
        removeAllToolTips()
        addToolTip(visibleRect, owner: self, userData: nil)
    }
    func view(_ view: NSView, stringForToolTip tag: NSView.ToolTipTag, point: NSPoint, userData data: UnsafeMutableRawPointer?) -> String {
        if run(at: point) != nil { return String(localized: "These images as a grid, with their values") }
        if let (job, cross) = waiting(at: point) {
            return cross ? String(localized: "Remove from the queue")
                : "\(job.settings.prompt)\n\(job.legend)\n" + (app.amendRefusal(job) ?? String(localized: "Double-click to change it where it waits"))
        }
        guard let i = layout.tile(at: point), let entry = items[i].entry else { return "" }
        return "\(entry.brought?.name ?? entry.settings.prompt)\n\(entry.legend)"
    }
    override func mouseMoved(with event: NSEvent) {
        let p = convert(event.locationInWindow, from: nil)
        for view in rules.values { view.hovered = view.frame.contains(p) }
        hover(layout.tile(at: convert(event.locationInWindow, from: nil)).flatMap { items[$0].entry == nil ? nil : items[$0].id })
    }
    override func mouseExited(with event: NSEvent) {
        for view in rules.values { view.hovered = false }
        hover(nil)
    }
    private func hover(_ id: String?) {
        guard id != hovered else { return }
        hovered = id
        dress()
        placeCross()
    }
    /// The ✕ of the tile under the pointer (issue 16): on this image alone, even among several marked. ⌘Z brings it back.
    private func placeCross() {
        guard let hovered, let i = index[hovered] else { cross.isHidden = true; return }
        let tile = layout.frames[i]
        cross.frame = NSRect(x: tile.maxX - 23, y: tile.minY + 3, width: 20, height: 20)
        cross.isHidden = false
    }
    @objc private func removeHovered() {
        guard let hovered, let i = index[hovered], let entry = items[i].entry else { return }
        hover(nil)
        app.delete(entry)
    }

    // MARK: A drag out

    /// Every chosen image, the one under the pointer first; those out of sight leave from under it.
    private func drag(from tile: Int, _ event: NSEvent) {
        let sight = visibleRect
        let tiles = [tile] + items.indices.filter { $0 != tile }
        let chosen = tiles.compactMap { i in items[i].entry.flatMap { marked.contains($0.id) ? (i, $0) : nil } }
        beginDraggingSession(with: chosen.map { i, entry in
            let item = NSDraggingItem(pasteboardWriter: DraggedImage(app.transferable(entry)) { [app] in app.saved.insert(entry.id) })
            let frame = layout.frames[layout.frames[i].intersects(sight) ? i : tile]
            item.setDraggingFrame(frame, contents: NSImage(cgImage: entry.vignette, size: frame.size))
            return item
        }, event: event, source: self)
    }
    func draggingSession(_ session: NSDraggingSession, sourceOperationMaskFor context: NSDraggingContext) -> NSDragOperation { .copy }

    // MARK: VoiceOver

    override func accessibilityChildren() -> [Any]? {
        let range = superview.map { layout.shown(from: $0.bounds.minY, to: $0.bounds.maxY) } ?? 0..<0
        func framed(_ element: TileElement, _ r: CGRect) -> TileElement {
            element.setAccessibilityRole(.button)
            element.setAccessibilityParent(self)
            element.setAccessibilityFrameInParentSpace(CGRect(x: r.minX, y: bounds.height - r.maxY, width: r.width, height: r.height))
            return element
        }
        let lines = layout.rules.filter { $0.tiles.overlaps(range) }.compactMap { r -> Any? in
            guard let run = app.series[r.series] else { return nil }
            let element = TileElement()
            element.open = { [weak self] in self?.openGrid(run) }
            element.setAccessibilityLabel(app.axisTitle(run))
            element.setAccessibilityHelp(String(localized: "These images as a grid, with their values"))
            return framed(element, r.frame)
        }
        return range.compactMap { i -> Any? in
            guard let entry = items[i].entry else { return hosts[items[i].id] }
            let element = TileElement()
            element.open = { [weak self] in self?.app.click(entry.id, modifiers: []); self?.app.galleryOpen = false }
            element.setAccessibilityLabel(entry.brought?.name ?? entry.settings.prompt)
            let value = items[i].series.flatMap { at in app.series[at.grid].map { app.cellWords(at.cell, of: $0) } }
            element.setAccessibilityValue([starred.contains(entry.id) ? String(localized: "Starred") : nil, value, entry.legend].compactMap { $0 }.joined(separator: " · "))
            element.setAccessibilitySelected(marked.contains(entry.id))
            return framed(element, layout.frames[i])
        } + lines
    }
}

/// Flipped as the gallery is: its layer's transform is written in the gallery's coordinates, and from the bottom up the tile grew
/// towards the wrong place, above the image it opens.
private final class Stage: NSView { override var isFlipped: Bool { true } }

/// What VoiceOver reads of a tile.
private final class TileElement: NSAccessibilityElement {
    var open: (@MainActor () -> Void)?
    override func accessibilityPerformPress() -> Bool { let open = open; MainActor.assumeIsolated { open?() }; return true }
}

/// A tile that lives, and what it was made of.
private final class TileHost: NSHostingView<AnyView> {
    var item: GalleryItem?
    var side = 0.0
}

/// An image's tile.
private final class TileLayer: CALayer {
    var sharp = false
    /// The image read at the tile's size, and the pixels it was read for: only where the thumbnail has too few.
    var detail: (pixels: Int, image: CGImage)?
    private var star: CALayer?

    /// White as the ✕ is: yellow says a series and nothing else.
    @MainActor private static let symbol = NSImage(systemSymbolName: "star.fill", accessibilityDescription: nil)?
        .withSymbolConfiguration(.init(pointSize: 13, weight: .semibold).applying(.init(paletteColors: [.white])))

    /// The star at its foot, on the left.
    @MainActor func wear(star on: Bool) {
        guard on else { star?.removeFromSuperlayer(); star = nil; return }
        let layer = star ?? {
            let new = CALayer()
            new.contents = Self.symbol?.layerContents(forContentsScale: contentsScale)
            new.contentsScale = contentsScale
            new.contentsGravity = .resizeAspect
            (new.shadowOpacity, new.shadowRadius, new.shadowOffset) = (0.7, 2, .zero)
            addSublayer(new)
            star = new
            return new
        }()
        layer.frame = CGRect(x: 7, y: bounds.height - 23, width: 16, height: 16)
    }

    override init() {
        super.init()
        contentsGravity = .resizeAspectFill
        minificationFilter = .trilinear
        cornerRadius = 8
        cornerCurve = .continuous
        masksToBounds = true
    }
    override init(layer: Any) { super.init(layer: layer) }
    required init?(coder: NSCoder) { fatalError("not from a nib") }
}

/// **An image dragged out**: its file for the Finder, promised, and its bytes for an app that takes them — this one's line included.
private final class DraggedImage: NSFilePromiseProvider, NSFilePromiseProviderDelegate {
    private var image: PNGImage?
    /// Its file written where it was dropped: the image is saved.
    private var written: (@MainActor @Sendable () -> Void)?

    convenience init(_ image: PNGImage, written: @escaping @MainActor @Sendable () -> Void) {
        self.init()
        self.image = image
        self.written = written
        fileType = image.type.identifier
        delegate = self
    }
    override func writableTypes(for pasteboard: NSPasteboard) -> [NSPasteboard.PasteboardType] {
        super.writableTypes(for: pasteboard) + (image.map { [.init($0.type.identifier)] } ?? [])
    }
    override func pasteboardPropertyList(forType type: NSPasteboard.PasteboardType) -> Any? {
        type.rawValue == image?.type.identifier ? image?.data : super.pasteboardPropertyList(forType: type)
    }
    func filePromiseProvider(_ provider: NSFilePromiseProvider, fileNameForType fileType: String) -> String { image?.name ?? "image.png" }
    func filePromiseProvider(_ provider: NSFilePromiseProvider, writePromiseTo url: URL) async throws {
        guard let image else { return }
        try image.data.write(to: url)
        await written?()
    }
}

/// **An image dragged out of the canvas**, as out of the gallery: saved once its file is written where it fell, which `draggable` does not tell.
@MainActor
private final class CanvasDrag: NSObject, NSDraggingSource {
    static let shared = CanvasDrag()
    private var under = false

    func begin(_ entry: Entry, _ app: AppState, side: CGFloat) {
        guard !under, let event = NSApp.currentEvent, event.type == .leftMouseDragged, let view = event.window?.contentView else { return }
        let item = NSDraggingItem(pasteboardWriter: DraggedImage(app.transferable(entry)) { app.saved.insert(entry.id) })
        let vignette = entry.vignette, scale = side / CGFloat(max(vignette.width, vignette.height))
        let size = NSSize(width: CGFloat(vignette.width) * scale, height: CGFloat(vignette.height) * scale)
        let at = view.convert(event.locationInWindow, from: nil)
        item.setDraggingFrame(NSRect(x: at.x - size.width / 2, y: at.y - size.height / 2, width: size.width, height: size.height),
                              contents: NSImage(cgImage: vignette, size: size))
        under = true
        view.beginDraggingSession(with: [item], event: event, source: self)
    }
    func draggingSession(_ session: NSDraggingSession, sourceOperationMaskFor context: NSDraggingContext) -> NSDragOperation { .copy }
    func draggingSession(_ session: NSDraggingSession, endedAt screenPoint: NSPoint, operation: NSDragOperation) { under = false }
}

extension View {
    /// `entry` leaves by a drag, its thumbnail `side` points long under the pointer — `when`: not zoomed in, where a drag pans it.
    func dragsOut(_ entry: Entry?, _ app: AppState, side: CGFloat, when fitted: Bool = true) -> some View {
        simultaneousGesture(DragGesture(minimumDistance: 6).onChanged { _ in
            if let entry { CanvasDrag.shared.begin(entry, app, side: side) }
        }, including: fitted && entry != nil ? .all : .subviews)
    }
}
