import Foundation
import SiliCore

extension GraphDiT {
    /// **A DiT's prefix**: its text and an edit's references laid out ahead of the target as one sequence, where its
    /// manifest says so (`ModelManifest.Denoiser.Prefix`): runs of text and reference blocks in the encoder's order, the
    /// target last.
    ///
    ///     the encoder's rows ─ a picture's slots dropped ─ text rows ─┐
    ///     each reference's latent [c, hᵢ, wᵢ] ─ tokens, row-major ────┤ the prefix, P rows: each reference's h·w tokens AT
    ///                                                                 │ its picture's slots, the text where it was
    ///     target latent [c, h, w] ────────────────────────────────────┘ the target, S = h·w rows, last
    ///
    /// The graph takes the prefix a row per token, at fixed sizes (the recipe's `Denoise`, Qwen-Image 2.1's): the text
    /// at the text's rows, the references' tokens at theirs, each row's picture (−1 a text row), each row's position on
    /// the frame, height and width axes, the frame the target starts at. What a port by analogy would miss:
    ///
    ///   - **a slot of the encoder stands for a 2 × 2 group**: reference `i` takes `hᵢ·wᵢ / 4` slots, its tokens
    ///     row-major (`_pack_latents` is a plain flatten); the blocks come from the grids, not from the runs of slots —
    ///     two references side by side stay two blocks (`build_token_metadata`);
    ///   - **the positions** (`QwenImage21Rope.forward`): text counts up on the three axes; a picture freezes the frame
    ///     at the position reached, lays its rows and columns **centred on zero** (`y ∈ [−(h − h/2), h/2)`), then
    ///     advances the position by `max(h, w)`; the target is laid out so after the prefix;
    ///   - **the prefix's time is zero** (`t.new_zeros(1)`): its rows are modulated by t = 0, and the part of the graph run
    ///     once a prompt reads the time input at it.
    package struct Prefix: Sendable, Equatable {
        package enum Segment: Sendable, Equatable {
            case text(Int)
            /// A reference's latent grid.
            case image(height: Int, width: Int)

            package var rows: Int {
                switch self {
                case .text(let n): return n
                case .image(let h, let w): return h * w
                }
            }
        }
        package let segments: [Segment]
        /// The target's latent sides.
        package let height: Int, width: Int

        package init(_ segments: [Segment], height: Int, width: Int) {
            self.segments = segments.filter { $0.rows > 0 }
            (self.height, self.width) = (height, width)
        }

        /// **From the encoder's rows** (`GraphText.textSlots`: whether each is a picture's slot) and each reference's
        /// latent grid.
        package init(slots: [Bool], references: [(height: Int, width: Int)], height: Int, width: Int) throws {
            var segments: [Segment] = [], text = 0, index = 0, next = 0
            while index < slots.count {
                guard slots[index] else { text += 1; index += 1; continue }
                guard next < references.count else { throw ProgramError("an image slot without its reference") }
                let r = references[next]
                next += 1
                let count = r.height * r.width / 4
                guard index + count <= slots.count, slots[index..<(index + count)].allSatisfy({ $0 }) else {
                    throw ProgramError("reference \(next): \(count) slots expected at row \(index)")
                }
                if text > 0 { segments.append(.text(text)); text = 0 }
                segments.append(.image(height: r.height, width: r.width))
                index += count
            }
            guard next == references.count else { throw ProgramError("\(references.count) references for \(next) runs of slots") }
            if text > 0 { segments.append(.text(text)) }
            self.init(segments, height: height, width: width)
        }

        package var textRows: Int { segments.reduce(0) { if case .text(let n) = $1 { return $0 + n } else { return $0 } } }
        package var referenceRows: Int { rows - textRows }
        /// The prefix's rows.
        package var rows: Int { segments.reduce(0) { $0 + $1.rows } }

        /// The prefix's segments as rows: `[start, end)` and whether it is text.
        package var spans: [(start: Int, end: Int, isText: Bool)] {
            var out: [(Int, Int, Bool)] = [], start = 0
            for s in segments {
                if case .text = s { out.append((start, start + s.rows, true)) } else { out.append((start, start + s.rows, false)) }
                start += s.rows
            }
            return out
        }

        /// **Each row's position**, `(frame, height, width)`, the prefix's rows then the target's.
        package var positions: [(Int, Int, Int)] {
            var out: [(Int, Int, Int)] = [], position = 0
            func block(_ h: Int, _ w: Int) {
                for y in -(h - h / 2)..<(h / 2) { for x in -(w - w / 2)..<(w / 2) { out.append((position, y, x)) } }
                position += max(h, w)
            }
            for s in segments {
                switch s {
                case .text(let n):
                    for _ in 0..<n { out.append((position, position, position)); position += 1 }
                case .image(let h, let w): block(h, w)
                }
            }
            block(height, width)
            return out
        }

        /// **What the prefix's rows are**, into the inputs `names` says: each row's picture (−1 a text row, else the
        /// reference's index: `build_token_metadata`'s `image_ids`), its position, and the frame the target starts at.
        package func layout(_ names: ModelManifest.Denoiser.Prefix) -> [String: HostTensor] {
            let p = rows, positions = positions
            var blocks: [Double] = [], picture = 0
            for segment in segments {
                if case .text = segment { blocks += Array(repeating: -1, count: segment.rows) } else {
                    blocks += Array(repeating: Double(picture), count: segment.rows)
                    picture += 1
                }
            }
            return [names.blocks: HostTensor(element: "int32", shape: [p], real: blocks),
                    names.positions: HostTensor(element: "int32", shape: [p, 3],
                                                         real: positions.prefix(p).flatMap { [Double($0.0), Double($0.1), Double($0.2)] }),
                    names.frame: HostTensor(element: "int32", shape: [1], real: [Double(positions[p].0)])]
        }

        /// **What a render writes once** (`GraphDenoiser.Prompt`) for `kind`'s DiT: `text` the text's rows in order
        /// `[textRows, width]`, `references` each reference's tokens `[R, channels]`, each at its rows of the prefix (the
        /// palier's rest zeros); the layout the CPU's tables read; the time of the part run once, zero.
        package func prompt(_ kind: Kind, text: [Float], references: [Float]) throws -> GraphDenoiser.Prompt {
            guard let names = kind.dit.prefix else { throw Failure("\(kind.name): no prefix in its manifest") }
            let graph = try kind.graph
            guard let inputs = graph.variants.first?.inputs else { throw Failure("\(kind.dit.graph): no variant") }
            func width(_ name: String) throws -> Int {
                guard let t = inputs.first(where: { $0.name == name }), case .fixed(let n)? = t.shape.last else {
                    throw Failure("\(kind.dit.graph): no input \(name) of a fixed width")
                }
                return n
            }
            let times = inputs.filter { graph.roles[$0.name] == "time" }
            guard times.count == 1 else { throw Failure("\(kind.dit.graph): \(times.count) inputs of role time, not one") }
            let (c, ch) = (try width(try kind.textInput), try width(names.pictures))
            guard text.count == textRows * c, references.count == referenceRows * ch else {
                throw Failure("\(kind.name): \(text.count / c) text rows and \(references.count / ch) reference tokens for a prefix of \(textRows) and \(referenceRows)")
            }
            var rows = [Float](repeating: 0, count: self.rows * c), pictures = [Float](repeating: 0, count: self.rows * ch)
            var row = 0, textAt = 0, pictureAt = 0
            for segment in segments {
                for _ in 0..<segment.rows {
                    if case .text = segment {
                        rows.replaceSubrange(row * c..<(row + 1) * c, with: text[textAt * c..<(textAt + 1) * c])
                        textAt += 1
                    } else {
                        pictures.replaceSubrange(row * ch..<(row + 1) * ch, with: references[pictureAt * ch..<(pictureAt + 1) * ch])
                        pictureAt += 1
                    }
                    row += 1
                }
            }
            return GraphDenoiser.Prompt([rows], also: [names.pictures: pictures], given: layout(names),
                                        step: [times[0].name: HostTensor(shape: [1], floats: [0])])
        }

        /// **The rows the DiT's text input reads**: the encoder's rows that are not a picture's slots, in order (the
        /// encoder's rows at the slots never reach the DiT: the references' tokens stand there).
        package static func spoken(_ states: FloatTensor, slots: [Bool]) -> FloatTensor {
            guard slots.contains(true) else { return states }
            let width = states.shape[1], all = states.floats
            var rows: [Float] = []
            for (i, slot) in slots.enumerated() where !slot { rows += all[(i * width)..<((i + 1) * width)] }
            return FloatTensor([rows.count / width, width], floats: rows)
        }
    }
}
