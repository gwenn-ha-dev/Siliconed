import Foundation

/// **The tiles of a picture `height × width`** (pixels), as a tiled VAE lays them (diffusers' `_split_tiles` and
/// `_stitch_tiles`, `autoencoder_kl_minimax_h3_image.py`), row-major, and their blend: into the picture (a decoder's,
/// `cell` 1) or into the latent (an encoder's, `cell` the latent's pixels a side).
package struct Tiling: Sendable {
    /// The picture's sides, a tile's side and the step every boundary keeps to (the latent's pixels a side), in pixels.
    package let height, width, tile, step: Int
    let rows, columns: (starts: [Int], overlaps: [Int])

    package init(height: Int, width: Int, tile: Int, overlap: Int, step: Int) {
        (self.height, self.width, self.tile, self.step) = (height, width, tile, step)
        rows = Self.split(height, tile: tile, overlap: overlap, step: step)
        columns = Self.split(width, tile: tile, overlap: overlap, step: step)
    }

    /// **`_split_tiles` along `length` pixels**: the fewest tiles of `tile` whose overlaps are all at least `overlap`,
    /// the slack spread over the overlaps by `step` px in turn. Each tile's start, and each overlap with the next.
    static func split(_ length: Int, tile: Int, overlap: Int, step: Int) -> (starts: [Int], overlaps: [Int]) {
        precondition(length > tile && length % step == 0, "tiles: \(length) px is no tiled length")
        var n = (length + tile - 1) / tile
        while tile * n - overlap * (n - 1) - length < 0 { n += 1 }
        var overlaps = [Int](repeating: overlap, count: n - 1)
        let remaining = tile * n - overlaps.reduce(0, +) - length
        for i in 0..<(remaining / step) { overlaps[i % (n - 1)] += step }
        var starts = [0]
        for o in overlaps { starts.append(starts.last! + tile - o) }
        return (starts, overlaps)
    }

    /// The tiles a row, and in all.
    package var across: Int { columns.starts.count }
    package var count: Int { rows.starts.count * columns.starts.count }

    /// Tile `t`'s first row and column, in pixels.
    package func pixelOrigin(_ t: Int) -> (y: Int, x: Int) { (rows.starts[t / across], columns.starts[t % across]) }

    /// **The tiles a call for `batch` at most**: the fewest calls, the tiles shared evenly among them, so that a call
    /// computes as few empty slots as can be — 16 tiles at 5 a call go 4 × 4, not 4 × 5.
    package func batch(_ most: Int) -> Int {
        let calls = (count + most - 1) / most
        return (count + calls - 1) / calls
    }

    /// **Tile (i, j) into the picture as `_stitch_tiles` puts it**, each of its `planes` `[tile / cell, tile / cell]`
    /// (`cell`: the pixels a value spans): its top overlap blended with the tile above as given, then its left overlap
    /// with the tile on its left as given (weights `y / e` in f32), its bottom and right overlaps left to the tiles after
    /// it. `_blend` returns a new tensor (the classic VAEs' blend in place), so a corner never reads the tile diagonally
    /// before it.
    package func blend(_ i: Int, _ j: Int, current: [Float], above: [Float], left: [Float], planes: Int, cell: Int = 1,
                       into picture: inout [Float]) {
        let n = tile / cell, width = self.width / cell, plane = height / cell * width
        let keepH = n - (i < rows.overlaps.count ? rows.overlaps[i] / cell : 0), keepW = n - (j < columns.overlaps.count ? columns.overlaps[j] / cell : 0)
        let eV = i > 0 ? rows.overlaps[i - 1] / cell : 0, eH = j > 0 ? columns.overlaps[j - 1] / cell : 0
        let (y0, x0) = (rows.starts[i] / cell, columns.starts[j] / cell)
        picture.withUnsafeMutableBufferPointer { p in
            for frame in 0..<planes {
                let t = frame * n * n
                for y in 0..<keepH {
                    let wy = y < eV ? Float(y) / Float(eV) : 1
                    for x in 0..<keepW {
                        var v = current[t + y * n + x]
                        if y < eV { v = above[t + (n - eV + y) * n + x] * (1 - wy) + v * wy }
                        if x < eH {
                            let wx = Float(x) / Float(eH)
                            v = left[t + y * n + n - eH + x] * (1 - wx) + v * wx
                        }
                        p[frame * plane + (y0 + y) * width + x0 + x] = v
                    }
                }
            }
        }
    }
}
