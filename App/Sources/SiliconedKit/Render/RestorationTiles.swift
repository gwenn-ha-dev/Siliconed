import Foundation

/// **A picture enlarged tile by tile** (Kandinsky ImageSR 2.0's `tiling.py`): tiles of `side` pixels of the result over a
/// picture `width × height` enlarged `factor` times, a quarter of each over the next, the last against the edge; each
/// weighted by a Hann window, its half against the picture's edge at 1. A picture smaller than a tile is completed by its
/// last line and column, cut from the result.
///
/// The tiles lie on a grid, so the windows' sum over the tiles is a product of one sum a row and one a column: each window
/// is divided by its sum beforehand (`rows`, `columns`), and the result is a plain sum of the tiles.
package struct RestorationTiles: Sendable {
    package let width: Int, height: Int, factor: Int, side: Int
    /// The tiles' first pixel in the source, down and across.
    package let tops: [Int], lefts: [Int]
    /// Each tile's weights along its side, by its place on the grid, their sum over the tiles 1 at every pixel.
    let rows: [[Float]], columns: [[Float]]

    package init(width: Int, height: Int, factor: Int, side: Int = 1024, overlap: Double = 0.25) {
        precondition(width > 0 && height > 0 && factor > 0 && side % factor == 0, "tiles of \(side) at ×\(factor) over \(width)×\(height)")
        (self.width, self.height, self.factor, self.side) = (width, height, factor, side)
        let tile = side / factor, stride = max(1, Int(Double(tile) * (1 - overlap)))
        tops = Self.positions(max(height, tile), tile: tile, stride: stride)
        lefts = Self.positions(max(width, tile), tile: tile, stride: stride)
        rows = Self.windows(tops, factor: factor, side: side)
        columns = Self.windows(lefts, factor: factor, side: side)
    }

    package var count: Int { tops.count * lefts.count }
    /// The source's pixels a side of a tile.
    package var source: Int { side / factor }
    /// The result's sides.
    package var result: (width: Int, height: Int) { (width * factor, height * factor) }

    static func positions(_ length: Int, tile: Int, stride: Int) -> [Int] {
        guard length > tile else { return [0] }
        var p = Array(Swift.stride(from: 0, to: length - tile, by: stride))
        if p.last! + tile < length { p.append(length - tile) }
        return p
    }

    private static func windows(_ positions: [Int], factor: Int, side: Int) -> [[Float]] {
        var all = positions.indices.map { i in
            (0..<side).map { k -> Double in
                if i == 0 && k < side / 2 || i == positions.count - 1 && k >= side / 2 { return 1 }
                return 0.5 - 0.5 * cos(2 * .pi * Double(k) / Double(side))
            }
        }
        var sum = [Double](repeating: 0, count: positions.last! * factor + side)
        for (p, w) in zip(positions, all) { for k in 0..<side { sum[p * factor + k] += w[k] } }
        for (i, p) in positions.enumerated() { for k in 0..<side { all[i][k] /= max(sum[p * factor + k], 1e-6) } }
        return all.map { $0.map(Float.init) }
    }

    /// **Tile `i` as the encoder reads it**: its part of `planes` (`[3, height, width]` in [−1, 1]) at `side × side`, by
    /// torch's bicubic (a = −0.75, no antialiasing, `align_corners` off) within the tile alone, clamped to [−1, 1].
    package func tile(_ i: Int, of planes: [Float]) -> [Float] {
        let (top, left, n) = (tops[i / lefts.count], lefts[i % lefts.count], source)
        var cut = [Float](repeating: 0, count: 3 * n * n)
        for c in 0..<3 { for y in 0..<n {
            let line = (c * height + min(top + y, height - 1)) * width
            for x in 0..<n { cut[(c * n + y) * n + x] = planes[line + min(left + x, width - 1)] }
        } }
        guard factor > 1 else { return cut }
        let taps = (0..<side).map { taps($0) }
        var wide = [Float](repeating: 0, count: 3 * n * side), out = [Float](repeating: 0, count: 3 * side * side)
        cut.withUnsafeBufferPointer { a in wide.withUnsafeMutableBufferPointer { b in out.withUnsafeMutableBufferPointer { o in
            for line in 0..<3 * n {
                for x in 0..<side {
                    let (at, w) = taps[x], from = line * n
                    b[line * side + x] = a[from + at[0]] * w[0] + a[from + at[1]] * w[1] + a[from + at[2]] * w[2] + a[from + at[3]] * w[3]
                }
            }
            for c in 0..<3 { for y in 0..<side {
                let (at, w) = taps[y], into = (c * side + y) * side
                let (p, q, r, s) = ((c * n + at[0]) * side, (c * n + at[1]) * side, (c * n + at[2]) * side, (c * n + at[3]) * side)
                for x in 0..<side { o[into + x] = min(max(b[p + x] * w[0] + b[q + x] * w[1] + b[r + x] * w[2] + b[s + x] * w[3], -1), 1) }
            } }
        } } }
        return out
    }

    /// The four pixels of a tile's source that pixel `k` of its side reads, and their weights.
    private func taps(_ k: Int) -> (SIMD4<Int>, SIMD4<Float>) {
        let x = (Double(k) + 0.5) / Double(factor) - 0.5, whole = x.rounded(.down), t = x - whole, a = -0.75, last = source - 1
        func near(_ d: Double) -> Double { ((a + 2) * d - (a + 3)) * d * d + 1 }
        func far(_ d: Double) -> Double { ((a * d - 5 * a) * d + 8 * a) * d - 4 * a }
        let first = Int(whole) - 1
        return (SIMD4((0..<4).map { min(max(first + $0, 0), last) }), SIMD4([far(1 + t), near(t), near(1 - t), far(2 - t)].map(Float.init)))
    }

    /// **Tile `i` of the result added to it**: `pixels` `[3, side, side]` weighted into `result` `[3, H, W]`, what falls past
    /// the picture left out.
    package func add(_ i: Int, _ pixels: [Float], to result: inout [Float]) {
        let (r, c) = (i / lefts.count, i % lefts.count), (w, h) = self.result
        let (top, left) = (tops[r] * factor, lefts[c] * factor), across = columns[c], down = rows[r]
        let (lines, places) = (min(side, h - top), min(side, w - left))
        pixels.withUnsafeBufferPointer { p in across.withUnsafeBufferPointer { across in result.withUnsafeMutableBufferPointer { o in
            for plane in 0..<3 { for y in 0..<lines {
                let from = (plane * side + y) * side, into = (plane * h + top + y) * w + left, weight = down[y]
                for x in 0..<places { o[into + x] += p[from + x] * weight * across[x] }
            } }
        } } }
    }
}
