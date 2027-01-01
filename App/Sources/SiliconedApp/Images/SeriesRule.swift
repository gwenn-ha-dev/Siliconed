// A series in the gallery: the yellow line under its images, and its menu.

import AppKit
import SiliconedKit
import SwiftUI

/// **The line under a series' images**: the value of each, the line across them all, the button that opens their grid. The mouse on
/// it is the gallery's (`GalleryTiles`), as on an image: a click anywhere on it is the button's.
final class SeriesRule: NSView {
    /// The pointer is on it.
    var hovered = false { didSet { if hovered != oldValue { needsDisplay = true } } }
    private var values: [(words: String, x: CGFloat, width: CGFloat)] = []

    override var isFlipped: Bool { true }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    func say(_ values: [(words: String, x: CGFloat, width: CGFloat)]) {
        guard values.count != self.values.count || !zip(values, self.values).allSatisfy({ $0 == $1 }) else { return }
        self.values = values
        needsDisplay = true
    }

    override func draw(_ dirty: NSRect) {
        let ink = NSColor(Palette.bracketText)
        for v in values { write(v.words, NSRect(x: v.x, y: 4, width: v.width, height: 16), .systemFont(ofSize: 12, weight: .medium), ink) }
        Palette.bracketInk.setFill()
        NSRect(x: 0, y: 22, width: bounds.width, height: 2).fill()
        button()
    }

    /// A full yellow capsule, its glyph and its words; the glyph alone under an image too narrow for them.
    private func button() {
        let ink = NSColor(Palette.onBracket), font = NSFont.systemFont(ofSize: 11, weight: .semibold)
        let words = String(localized: "Show the Grid"), long = ceil((words as NSString).size(withAttributes: [.font: font]).width)
        let glyph: CGFloat = 12, wide = 10 + glyph + 5 + long + 10, told = wide <= bounds.width
        let width = told ? wide : 32, pill = NSRect(x: (bounds.width - width) / 2, y: 29, width: width, height: 20)
        NSColor(Palette.bracketFill).withAlphaComponent(hovered ? 1 : 0.86).setFill()
        NSBezierPath(roundedRect: pill, xRadius: 10, yRadius: 10).fill()
        let look = NSImage.SymbolConfiguration(pointSize: 10, weight: .semibold).applying(.init(paletteColors: [ink]))
        if let image = NSImage(systemSymbolName: "square.grid.3x3.fill", accessibilityDescription: nil)?.withSymbolConfiguration(look) {
            image.draw(in: NSRect(x: pill.minX + 10, y: pill.midY - glyph / 2, width: glyph, height: glyph), from: .zero, operation: .sourceOver,
                       fraction: 1, respectFlipped: true, hints: nil)
        }
        if told { write(words, NSRect(x: pill.minX + 10 + glyph + 5, y: pill.minY + 3, width: long + 1, height: 15), font, ink) }
    }

    private func write(_ words: String, _ room: NSRect, _ font: NSFont, _ ink: NSColor) {
        let line = NSMutableParagraphStyle()
        line.alignment = .center
        // Two files of one model differ by the end of their names.
        line.lineBreakMode = .byTruncatingMiddle
        words.draw(with: room, options: [.usesLineFragmentOrigin, .truncatesLastVisibleLine], attributes: [.font: font, .foregroundColor: ink, .paragraphStyle: line])
    }
}

/// What is done with a series whole.
struct SeriesMenu: View {
    let app: AppState
    let run: GridRun
    let open: () -> Void

    var body: some View {
        let empty = app.cells(of: run).isEmpty
        Button("Show the Grid", action: open)
        Button("Export Sheet…") { app.exportSheet(run) }.disabled(empty)
        Button("Copy Sheet") { app.copySheet(run) }.disabled(empty)
        Divider()
        if app.isRunning(run) { Button("Stop") { app.stop(run) } }
        Button("Remove Series from Gallery", role: .destructive) { app.removeSeries(run) }
    }
}
