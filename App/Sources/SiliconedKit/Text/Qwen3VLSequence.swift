import Foundation
import SiliCore

/// **A Qwen3-VL sequence with pictures**, as its language model reads it: which rows are each picture's, the vision
/// tower's rows for them, the three-axis RoPE table; and the paliers that bound every sequence the encoders read.
package enum Qwen3VLSequence {
    /// **The pictures a sequence reads** (Qwen3-VL): which rows are theirs, the tower's rows for them, and the
    /// three-axis RoPE table of the whole sequence.
    package struct Pictures {
        /// Each picture's rows in the sequence.
        package let runs: [Range<Int>]
        /// The tower's merged rows, `[slots, width]`, the pictures' one after the other.
        package let merged: [Float]
        /// Its deepstack rows, each `[slots, width]`: the j-th added after layer j.
        package let deepstack: [[Float]]
        /// `Qwen3VLImages.rotaryTable` of the sequence's positions, `[length, headDim]` each.
        package let cos: [Float], sin: [Float]

        package init(runs: [Range<Int>], merged: [Float], deepstack: [[Float]], cos: [Float], sin: [Float]) {
            (self.runs, self.merged, self.deepstack, self.cos, self.sin) = (runs, merged, deepstack, cos, sin)
        }

        /// **What a program over the sequence reads beside its ids** (`qwen3vl_text.*_pictures`), `length` rows: the
        /// rotation's tables `[1, length, headDim]`, the tower's merged rows and each deepstack's at the pictures' rows,
        /// zeros elsewhere, `[1, length, width]`.
        package func given(length: Int, width: Int) -> [String: FloatTensor] {
            func laid(_ rows: [Float]) -> FloatTensor {
                var all = [Float](repeating: 0, count: length * width), at = 0
                for run in runs {
                    let n = run.count * width
                    all.replaceSubrange((run.lowerBound * width)..<(run.upperBound * width), with: rows[at..<(at + n)])
                    at += n
                }
                return FloatTensor([1, length, width], floats: all)
            }
            let head = cos.count / length
            var given = ["cos": FloatTensor([1, length, head], floats: cos), "sin": FloatTensor([1, length, head], floats: sin),
                         "pictures": laid(merged)]
            for (j, rows) in deepstack.enumerated() { given["deepstack\(j)"] = laid(rows) }
            return given
        }
    }

    /// The paliers a sequence is padded to: one function each, specialized once. The longest prompt (1024 tokens of its
    /// own and the template's) holds in 1088; an edit's pictures take about 1024 rows each (a ~1 MP picture), and the
    /// published pipelines bound their count by nothing: 16384 rows hold some fifteen, and memmax refuses before.
    static let paliers = [64, 128, 256, 512, 1088, 2048, 4096, 8192, 16384]

    /// **What the language model reads of a sequence's pictures**: each picture's rows, the tower's rows (`GraphVision`:
    /// `tokens`, `deepstack<j>`, the tower merging `merge × merge` patches a row), the three-axis RoPE table (`headDim`,
    /// `theta`: the language model's); nil without a picture.
    package static func sequence(slots: [Bool], pictures: [Qwen3VLImages.Pixels], rows: [String: [Float]],
                                 headDim: Int, theta: Double, merge: Int) throws -> Pictures? {
        guard !pictures.isEmpty else { return nil }
        let grids = pictures.map { (height: $0.gridHeight, width: $0.gridWidth) }
        let table = Qwen3VLImages.rotaryTable(try Qwen3VLImages.rotaryPositions(slots: slots, grids: grids, merge: merge),
                                              headDim: headDim, theta: theta)
        var runs: [Range<Int>] = [], at = 0
        for g in grids {
            guard let start = slots[at...].firstIndex(of: true) else { throw ProgramError("a picture without its slots") }
            at = start + g.height * g.width / (merge * merge)
            runs.append(start..<at)
        }
        let deepstack = rows.keys.filter { $0.hasPrefix("deepstack") }.count
        return Pictures(runs: runs, merged: rows["tokens"] ?? [],
                        deepstack: (0..<deepstack).map { rows["deepstack\($0)"] ?? [] }, cos: table.cos, sin: table.sin)
    }
}
