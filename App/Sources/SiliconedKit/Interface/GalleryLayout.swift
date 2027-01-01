// **Where the gallery's tiles stand, and how the image recedes into its own** — arithmetic alone: rows of one height, each tile at its
// image's proportions; under a row that holds images of a series, the room of its yellow line. Pure, so that the tests read it and a
// session of thousands of images costs nothing to lay out.

import CoreGraphics

package struct GalleryLayout: Equatable, Sendable {
    /// **The line under images of one series that follow each other on a row**: cut by the end of a row, or by another image, the series
    /// has one on each piece.
    package struct Rule: Equatable, Sendable {
        package let series: Int
        package let tiles: Range<Int>
        package let frame: CGRect
    }

    package let frames: [CGRect]
    package let rules: [Rule]
    package let height: CGFloat
    /// The room under a row for its series' lines: each image's value, the line, its words.
    package static let ruleHeight: CGFloat = 52

    /// A tile's size: the row's height, the image's own proportions, a very long one cropped.
    package static func size(_ width: Double, _ height: Double, side: Double) -> CGSize {
        CGSize(width: side * min(max(width / max(1, height), 0.4), 2.6), height: side)
    }

    /// `series`: the one each tile stands under the line of, `nil` for none.
    package init(shapes: [CGSize], series: [Int?] = [], width: CGFloat, side: CGFloat, gap: CGFloat = 12, margin: CGFloat = 24) {
        var frames: [CGRect] = [], rules: [Rule] = [], x = margin, y: CGFloat = 0, first = 0
        /// The row's lines, once all its tiles stand; the room they take under it.
        func ruled() -> CGFloat {
            let before = rules.count
            var i = first
            while i < frames.count {
                guard series.indices.contains(i), let one = series[i] else { i += 1; continue }
                var end = i + 1
                while end < frames.count, series.indices.contains(end), series[end] == one { end += 1 }
                rules.append(Rule(series: one, tiles: i..<end, frame: CGRect(x: frames[i].minX, y: y + side, width: frames[end - 1].maxX - frames[i].minX,
                                                                              height: Self.ruleHeight)))
                i = end
            }
            return rules.count > before ? Self.ruleHeight : 0
        }
        for shape in shapes {
            let size = Self.size(shape.width, shape.height, side: side)
            if x > margin, x + size.width > width - margin { x = margin; y += side + ruled() + gap; first = frames.count }
            frames.append(CGRect(origin: CGPoint(x: x, y: y), size: size))
            x += size.width + gap
        }
        height = frames.isEmpty ? 0 : y + side + ruled()
        self.frames = frames
        self.rules = rules
    }

    /// The tiles a band of the rows shows: found by halves, the rows being in order.
    package func shown(from top: CGFloat, to bottom: CGFloat) -> Range<Int> {
        func first(_ past: (CGRect) -> Bool) -> Int {
            var low = 0, high = frames.count
            while low < high { let mid = (low + high) / 2; if past(frames[mid]) { high = mid } else { low = mid + 1 } }
            return low
        }
        let start = first { $0.maxY > top }
        return start..<max(start, first { $0.minY >= bottom })
    }

    /// The tile of the row above or below whose middle is the nearest, of those `counts` keeps; `nil` with none that way.
    package func beside(_ i: Int, up: Bool, where counts: (Int) -> Bool = { _ in true }) -> Int? {
        let here = frames[i]
        let others = frames.indices.filter { counts($0) }.filter { up ? frames[$0].minY < here.minY : frames[$0].minY > here.minY }
        guard let y = up ? others.last.map({ frames[$0].minY }) : others.first.map({ frames[$0].minY }) else { return nil }
        return others.filter { frames[$0].minY == y }.min { abs(frames[$0].midX - here.midX) < abs(frames[$1].midX - here.midX) }
    }

    package func tile(at p: CGPoint) -> Int? { shown(from: p.y - 1, to: p.y + 1).first { frames[$0].contains(p) } }
    package func rule(at p: CGPoint) -> Rule? { rules.first { $0.frame.contains(p) } }
    package func tiles(in r: CGRect) -> [Int] { shown(from: r.minY, to: r.maxY).filter { frames[$0].intersects(r) } }
}

/// **The image receding into its tile**: at 0 the gallery is so magnified that the image's tile covers the image; at 1 it is at rest.
/// Between, the tile goes from one to the other in a straight line, its size by equal ratios — what a pinch does.
package struct Recession: Equatable, Sendable {
    package let image, tile: CGRect
    package init(image: CGRect, tile: CGRect) { self.image = image; self.tile = tile }

    /// How many times its tile the image is.
    package var ratio: CGFloat { max(1.05, max(image.width / max(tile.width, 1), image.height / max(tile.height, 1))) }

    package func scale(_ progress: CGFloat) -> CGFloat { pow(ratio, 1 - min(max(progress, 0), 1)) }

    /// The gallery's transform at `progress`: x' = scale · x + translation.
    package func transform(_ progress: CGFloat) -> CGAffineTransform {
        let k = scale(progress), t = (k - 1) / (ratio - 1)
        let middle = CGPoint(x: tile.midX + (image.midX - tile.midX) * t, y: tile.midY + (image.midY - tile.midY) * t)
        return CGAffineTransform(a: k, b: 0, c: 0, d: k, tx: middle.x - k * tile.midX, ty: middle.y - k * tile.midY)
    }

    /// Where a pinch is: the fingers' gap over what it was, begun on the image or in the gallery. The image follows the fingers exactly.
    package func progress(magnification m: CGFloat, fromGallery: Bool) -> CGFloat {
        let p = -log(max(m, 0.01)) / log(ratio)
        return min(max(fromGallery ? 1 + p : p, 0), 1)
    }
}
