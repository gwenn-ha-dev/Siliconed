import Foundation
import SiliCore

extension GraphDiT {
    /// **A DiT's clock**: a video and its sound on one rotary clock after the text, where its manifest says so
    /// (`ModelManifest.Denoiser.Clock`, MiniMax H3's `build_packed_sequence`):
    ///
    ///     the text's row j            at (j, 0, 0), tagged text but in its pictures' vision blocks
    ///     the sound's latent a        at (T + a, 0, a frame's first column, then its last): the graph draws it
    ///     a keyframe                  at the time of the end of the video it holds (`Anchor`), on the frame's grid, before
    ///                                 the video's rows (`pictures`, `anchors`)
    ///     latent frame f              at T + the spans of the frames before it, on the frame's grid — given once
    ///                                 (`frames`, `lines`, `columns`)
    ///
    /// T the text's rows; frame f spans `rescale · spans[f mod |spans|]` (MiniMax H3: 5/3 · (1, 4, 4, 4, 4), the VAE's
    /// 17 frames to 5 latent frames), summed in float64 in order (`_temporal_position_grid`). A frame's grid is an image's
    /// (`GraphDiT.Frames.axis`). The time a keyframe's rows are read at, `max(t, held)`, is the graph's.
    package struct Clock: Sendable {
        package let names: ModelManifest.Denoiser.Clock
        /// The text's rows, the latent frames, the sound's latents a channel.
        package let text: Int, frames: Int, sound: Int
        /// The end of the video each keyframe holds, in packed order (the first, then the last).
        package let keyframes: [Anchor]
        /// The text's rows of the keyframes' vision blocks (tagged video), counted from its first.
        package let pictures: [Range<Int>]

        /// The end of the video a keyframe holds: the first generated frame's time, or the last pixel frame's.
        package enum Anchor: String, Sendable, CaseIterable { case first, last }

        package init(_ names: ModelManifest.Denoiser.Clock, text: Int, frames: Int, sound: Int, keyframes: [Anchor] = [], pictures: [Range<Int>] = []) {
            (self.names, self.text, self.frames, self.sound) = (names, text, frames, sound)
            (self.keyframes, self.pictures) = (keyframes, pictures)
        }

        /// **The sizes it sets**: the latent frames, the sound's latents a channel, the keyframes.
        package var sizes: [String: Int] { [names.sizes.frames: frames, names.sizes.sound: sound, names.sizes.keyframes: keyframes.count] }

        /// Whether each text row is tagged text: all but its pictures' vision blocks.
        package var tags: HostTensor {
            HostTensor(element: "bool", shape: [text], real: (0..<text).map { r in pictures.contains { $0.contains(r) } ? 0 : 1 })
        }

        /// **The inputs the block is drawn by** (`GraphDiT.Kind.drawn`): the tags pick each row's line of the time's table.
        package var values: [String: HostTensor] { [names.tags: tags] }

        /// **Each latent frame's time**, in float64: T, then each frame's span added in turn.
        package var times: [Double] {
            var out: [Double] = [], t = Double(text)
            for f in 0..<frames {
                out.append(t)
                t += names.rescale * names.spans[f % names.spans.count]
            }
            return out
        }

        /// **Each keyframe's time**, in float64: the first's T, the last's T + the spans of every frame − `rescale`, those
        /// summed as numpy sums them (`pairwise`: the published code's order there, not the frames' own).
        package var anchors: [Double] {
            let spans = (0..<frames).map { names.rescale * names.spans[$0 % names.spans.count] }
            return keyframes.map { $0 == .first ? Double(text) : Double(text) + Self.pairwise(spans[...]) - names.rescale }
        }

        /// `np.sum` of a contiguous float64 vector: eight sums side by side up to 128 values, halves past them.
        static func pairwise(_ v: ArraySlice<Double>) -> Double {
            let n = v.count, at = v.startIndex
            guard n >= 8 else { return v.reduce(0, +) }
            guard n <= 128 else {
                let half = n / 2 - (n / 2) % 8
                return pairwise(v[at..<at + half]) + pairwise(v[(at + half)...])
            }
            var r = Array(v[at..<at + 8])
            let whole = n - n % 8
            for i in stride(from: 8, to: whole, by: 8) { for j in 0..<8 { r[j] += v[at + i + j] } }
            return v[(at + whole)...].reduce(((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7])), +)
        }

        /// **A video's draws**, in the pipeline's order off one generator: each keyframe's noise in packed order, the
        /// video's (`video` values), the sound's (`sound` values, its rows' layout). `conditions`: each keyframe's clean
        /// latent noised to `held`, each operation in f32 (`scale_noise` on a float32 tensor) — what the DiT holds.
        package static func drawn(seed: UInt64, keyframes: [[Float]], held: Float, video: Int, sound: Int)
            -> (conditions: [[Float]], video: [Float], sound: [Float]) {
            var generator = TorchNoise(seed: seed)
            func draw(_ n: Int) -> [Float] {
                var v = [Float](repeating: 0, count: n)
                v.withUnsafeMutableBufferPointer { generator.fill($0.baseAddress!, count: $0.count) }
                return v
            }
            let conditions = keyframes.map { clean in
                zip(clean, draw(clean.count)).map { x, n in
                    let (a, b) = (held * x, (1 - held) * n)
                    return a + b
                }
            }
            return (conditions, draw(video), draw(sound))
        }

        /// **The latent's streams** (`RenderParts.streams`), laid as `drawn` draws them: the video's `video` values on
        /// `schedule`, the render's; the sound's rows on its own scheduler's walk of as many steps, for the same picture of
        /// `height` × `width` pixels.
        package func streams(_ pipeline: PublishedPipeline, video: Int, schedule: [Float], height: Int, width: Int) throws -> [LatentStream] {
            guard let track = pipeline.sound, let name = pipeline.streams.keys.first, pipeline.streams.count == 1 else {
                throw Failure("\(pipeline.repo): \(pipeline.streams.count) schedulers beside the video's for a clock's one sound")
            }
            return [LatentStream("", count: video, schedule: schedule),
                    LatentStream(name, count: track.channels * sound * track.mean.count, schedule: try pipeline.walk(steps: schedule.count - 1, height: height, width: width, stream: name))]
        }

        /// **The inputs a prompt writes beside its text** (`GraphDenoiser.Prompt.also`): the keyframes' conditions, each
        /// `[channels, h, w]` in packed order, as the graph reads them, `[channels, keyframes, h, w]`; none, nothing.
        package func also(_ conditions: [[Float]], channels: Int) throws -> [String: [Float]] {
            guard conditions.count == keyframes.count, conditions.allSatisfy({ $0.count == conditions[0].count && $0.count % channels == 0 }) else {
                throw Failure("\(conditions.count) conditions for \(keyframes.count) keyframes, or not of one size")
            }
            guard let first = conditions.first else { return [:] }
            let plane = first.count / channels
            return [names.pictures: (0..<channels).flatMap { c in conditions.flatMap { $0[(c * plane)..<((c + 1) * plane)] } }]
        }

        /// **Where the stream holds its rows, in the published order** `[text | keyframes | sound | video]`: the graph packs
        /// `[sound | keyframes | video | text]`. `grid` a latent frame's, `channels` the sound's.
        package func published(_ grid: Frames.Grid, channels: Int) -> [Range<Int>] {
            let cells = (grid.height / names.patch) * (grid.width / names.patch)
            let heard = channels * sound, held = heard + keyframes.count * cells, seen = held + frames * cells
            return [seen..<(seen + text), heard..<held, 0..<heard, held..<seen]
        }

        /// **The inputs given once** the CPU's tables read (`GraphDenoiser.Prompt.given`) for a latent frame of `grid`, as
        /// the DiT reads it: each text row's tag, each latent frame's time, a frame's two axes, each
        /// keyframe's time.
        package func given(_ grid: Frames.Grid) throws -> [String: HostTensor] {
            guard grid.height % names.patch == 0, grid.width % names.patch == 0 else {
                throw Failure("a latent of \(grid.height) × \(grid.width) cut to patches of \(names.patch)")
            }
            let area = Double(grid.height * grid.width).squareRoot()
            let lines = Frames.axis(grid.height, area: area, patch: names.patch, scale: names.scale)
            let columns = Frames.axis(grid.width, area: area, patch: names.patch, scale: names.scale)
            return [names.tags: tags,
                    names.frames: HostTensor(element: "float32", shape: [frames], real: times),
                    names.lines: HostTensor(element: "float32", shape: [lines.count], real: lines),
                    names.columns: HostTensor(element: "float32", shape: [columns.count], real: columns),
                    names.anchors: HostTensor(element: "float32", shape: [keyframes.count], real: anchors)]
        }
    }
}
