import Foundation
import SiliCore

/// **The modulation of MiniMax-H3-Image's DiT, step by step, from the pruned file's curve form** (ComfyUI's
/// `comfy/ldm/minimax/model.py`, the one reference that reads that form: `MiniMaxH3Model._time_embedding` and
/// `AdalnProj` with `adaln_curve_grid`).
///
///     t = 1 − σ    e(t) = lerp of `adaln_t_table` [1025, 8] at t · 1024          (no time embedder, no SiLU)
///     block b      rows = W_b · e(t) + c_b     W_b [96768, 8] f16, c_b bf16      → [3 modalities, 6 parts, 5376]
///     final layer  rows = W · e(t) + c         W [10752, 8]                       → [shift, scale] × 5376
///
/// The Comfy-Org file replaces the publisher's time embedder and full-width AdaLN weights (13 GB of them) by the curve
/// they draw in t, sampled on 1025 points, and a basis of rank 8 for each block: what the DiT reads of the time is these
/// rows, in float32 as Comfy declares them, rounded to bf16 where a block applies them (`_mod_row(...).to(h.dtype)`).
/// The schedule is fixed (the six PDD steps): the rows are computed once a render on the CPU — 50 · 64 512 · 8
/// multiply-adds a step, the image's and the text's modalities (0 and 1; 2 is the audio's) — and written once.
package enum H3ImageTables {
    package static let width = 5376, parts = 6, rank = 8, blocks = 50
    /// The modalities a row of an image reads: 0 the image's, 1 the text's.
    package static let modalities = 2

    /// t = 1 − σ for each step, as diffusers' `row_timestep_plan` writes it: the difference in double, rounded once to f32.
    package static func times(_ sigmas: [Float]) -> [Float] { sigmas.dropLast().map { Float(1.0 - Double($0)) } }

    /// **The curve's point at each step's t** (`_time_embedding`): t clamped to [0, 1] times the table's last index, the
    /// two rows around it blended by torch's `lerp` (its two forms, by the weight's side of ½), `[steps][8]`.
    package static func curve(_ file: SafeTensors, sigmas: [Float]) throws -> [[Float]] {
        let table = try file.floats("adaln_t_table"), n = table.count / rank
        precondition(table.count == n * rank && n > 1, "adaln_t_table: \(table.count) values")
        return times(sigmas).map { t in
            let pos = min(max(t, 0), 1) * Float(n - 1)
            let i = min(Int(pos.rounded(.down)), n - 2), w = pos - Float(i)
            return (0..<rank).map { k in
                let start = table[i * rank + k], end = table[(i + 1) * rank + k], diff = end - start
                return w < 0.5 ? start + w * diff : end - diff * (1 - w)
            }
        }
    }

    /// **Block `b`'s rows at every step**, f32 `[steps, 2 modalities, 6 parts, 5376]`, the parts in `AdalnProj`'s order:
    /// shift, scale and gate of the attention, then of the feed-forward.
    package static func block(_ b: Int, curve: [[Float]], file: SafeTensors) throws -> [Float] {
        try rows("blocks.\(b).adaln_proj.linear.", count: modalities * parts * width, curve: curve, file: file)
    }

    /// **The final layer's rows at every step**, f32 `[steps, 2, 5376]`: its shift, then its scale.
    package static func final(curve: [[Float]], file: SafeTensors) throws -> [Float] {
        try rows("final_layer.adaln_proj.linear.", count: 2 * width, curve: curve, file: file)
    }

    /// The first `count` outputs of the projection under `p` (`weight` `[out, 8]`, f16 in the file, read widened: exact;
    /// `bias` bf16), at each step's point: an output's eight weights read once for every step.
    static func rows(_ p: String, count: Int, curve: [[Float]], file: SafeTensors) throws -> [Float] {
        let weight = try file.floats(p + "weight"), bias = try file.floats(p + "bias")
        guard weight.count >= count * rank, bias.count >= count else {
            throw ProgramError("\(p): \(weight.count) weights and \(bias.count) biases, not [≥ \(count), \(rank)]")
        }
        let steps = curve.count
        var out = [Float](repeating: 0, count: steps * count)
        for j in 0..<count {
            let w = weight[(j * rank)..<((j + 1) * rank)].map { $0 }
            for s in 0..<steps {
                var acc: Float = 0
                for k in 0..<rank { acc += w[k] * curve[s][k] }
                out[s * count + j] = acc + bias[j]
            }
        }
        return out
    }
}
