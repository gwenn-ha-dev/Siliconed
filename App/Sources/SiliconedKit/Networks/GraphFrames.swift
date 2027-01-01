import Foundation
import SiliCore

extension GraphDiT {
    /// **A DiT's frames**: each image on a frame of its own on the rotary clock after the text, each on its own grid, where
    /// its manifest says so (`ModelManifest.Denoiser.Frames`, MiniMax-H3-Image's `build_image_packed_sequence`):
    ///
    ///     the text's row j            at (j, 0, 0), tagged text but in its pictures' vision blocks
    ///     reference k's patches       at frame T + k, on its grid — the references' rows, given once (`pictures`, `places`)
    ///     the generated image         at frame T + K, on its grid — its axes given once (`frame`, `lines`, `columns`)
    ///
    /// T the text's rows, K the references' count. **An image's grid** (in float64, rounded to f32 where the rotation reads
    /// it): each axis `np.linspace(l, l + r, n, endpoint=False) · scale`, n its patches, r = the axis's latent length /
    /// √(the image's latent area), l = (1 − r) / 2: a square spans [0, scale) whatever its size.
    package struct Frames: Sendable {
        /// An image's latent sides, as the DiT reads its latent (even sides at a patch of 2).
        package struct Grid: Sendable, Equatable {
            package let height, width: Int
            package init(height: Int, width: Int) { (self.height, self.width) = (height, width) }
        }

        package let names: ModelManifest.Denoiser.Frames
        /// Each reference's latent sides, in packed order.
        package let references: [Grid]
        /// The text's rows; the rows of its pictures' vision blocks (tagged image), counted from its first.
        package let text: Int, pictures: [Range<Int>]

        package init(_ names: ModelManifest.Denoiser.Frames, text: Int, references: [Grid] = [], pictures: [Range<Int>] = []) throws {
            try Self.check(references, names)
            (self.names, self.references, self.text, self.pictures) = (names, references, text, pictures)
        }

        static func check(_ grids: [Grid], _ names: ModelManifest.Denoiser.Frames) throws {
            for g in grids where g.height % names.patch != 0 || g.width % names.patch != 0 {
                throw Failure("a latent of \(g.height) × \(g.width) cut to patches of \(names.patch)")
            }
        }

        /// An image's rows: its patches.
        func rows(_ g: Grid) -> Int { (g.height / names.patch) * (g.width / names.patch) }
        /// The references' rows.
        package var referenceRows: Int { references.reduce(0) { $0 + rows($1) } }

        /// **The sizes it sets**: the references' rows.
        package var sizes: [String: Int] { [names.rows: referenceRows] }

        /// Whether each text row is tagged text: all but its pictures' vision blocks.
        package var tags: HostTensor {
            HostTensor(element: "bool", shape: [text], real: (0..<text).map { r in pictures.contains { $0.contains(r) } ? 0 : 1 })
        }

        /// **The inputs the block is drawn by** (`GraphDiT.Kind.drawn`): the tags pick each row's line of the time's table.
        package var values: [String: HostTensor] { [names.tags: tags] }

        /// **The rows' positions `(t, h, w)`** as the reference lays its rows, `[text | references | image]`, in float64,
        /// the generated image's latent `image`.
        package func positions(_ image: Grid) -> [(Double, Double, Double)] {
            var out = (0..<text).map { (Double($0), 0.0, 0.0) }
            for (k, grid) in (references + [image]).enumerated() {
                let (hs, ws) = axes(grid), w = grid.width / names.patch
                for i in 0..<rows(grid) { out.append((Double(text + k), hs[i / w], ws[i % w])) }
            }
            return out
        }

        /// An image's two axes on its own grid.
        func axes(_ grid: Grid) -> (lines: [Double], columns: [Double]) {
            let area = Double(grid.height * grid.width).squareRoot()
            return (axis(grid.height, area: area), axis(grid.width, area: area))
        }

        /// One axis: `np.linspace(l, l + r, length / patch, endpoint=False) · scale` as numpy computes it (start + i ·
        /// step, step = (stop − start) / num).
        func axis(_ length: Int, area: Double) -> [Double] { Self.axis(length, area: area, patch: names.patch, scale: names.scale) }

        /// One axis of `length` latents at a patch of `patch`, the image's latent area √`area`, its scale `scale`.
        static func axis(_ length: Int, area: Double, patch: Int, scale: Double) -> [Double] {
            let ratio = Double(length) / area, left = (1 - ratio) / 2, num = length / patch
            let step = ((left + ratio) - left) / Double(num)
            return (0..<num).map { (Double($0) * step + left) * scale }
        }

        /// **The inputs given once** the CPU's tables read (`GraphDenoiser.Prompt.given`) for the generated image's latent
        /// `image`, as the DiT reads it: each text row's tag, the references' positions, the image's frame on the clock and
        /// its grid's two axes.
        package func given(_ image: Grid) throws -> [String: HostTensor] {
            try Self.check([image], names)
            let laid = positions(image), places = laid[text..<(text + referenceRows)], (lines, columns) = axes(image)
            return [names.tags: tags,
                    names.places: HostTensor(element: "float32", shape: [referenceRows, 3], real: places.flatMap { [$0.0, $0.1, $0.2] }),
                    names.frame: HostTensor(element: "float32", shape: [1], real: [Double(text + references.count)]),
                    names.lines: HostTensor(element: "float32", shape: [lines.count], real: lines),
                    names.columns: HostTensor(element: "float32", shape: [columns.count], real: columns)]
        }

        /// **A reference's latent `[c, h, w]` cut to whole patches of `patch`** (the bottom rows and the right columns past
        /// the last whole patch dropped, as the pipeline crops it): the latent and its sides.
        package static func cut(_ latent: [Float], height lh: Int, width lw: Int, patch: Int) -> (latent: [Float], grid: Grid) {
            let (h, w) = (lh / patch * patch, lw / patch * patch), c = latent.count / (lh * lw)
            if (h, w) == (lh, lw) { return (latent, Grid(height: h, width: w)) }
            var out = [Float](repeating: 0, count: c * h * w)
            for ch in 0..<c { for y in 0..<h { for x in 0..<w { out[(ch * h + y) * w + x] = latent[(ch * lh + y) * lw + x] } } }
            return (out, Grid(height: h, width: w))
        }

        /// **The references' patches** the DiT reads (`pictures`): each latent `[c, h, w]` in packed order, patched on its
        /// own grid as `patchify_video_latents` at one frame, "c (h p1) (w p2) → (h w) (c p1 p2)", the channel slowest.
        package func patched(_ latents: [[Float]]) throws -> [Float] {
            guard latents.count == references.count else { throw Failure("\(latents.count) references' latents for \(references.count)") }
            let p = names.patch
            var out: [Float] = []
            out.reserveCapacity(latents.reduce(0) { $0 + $1.count })
            for (latent, g) in zip(latents, references) {
                let c = latent.count / (g.height * g.width)
                guard c * g.height * g.width == latent.count else { throw Failure("a reference's latent of \(latent.count) values on \(g.height) × \(g.width)") }
                for i in 0..<(g.height / p) { for j in 0..<(g.width / p) { for ch in 0..<c { for p1 in 0..<p { for p2 in 0..<p {
                    out.append(latent[(ch * g.height + p * i + p1) * g.width + p * j + p2])
                } } } } }
            }
            return out
        }
    }
}
