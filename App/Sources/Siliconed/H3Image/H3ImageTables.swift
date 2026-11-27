import Foundation
import SiliCore

/// **The time of MiniMax-H3-Image's DiT, step by step, from the pruned file's curve form** (ComfyUI's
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
/// The six points on the curve are read here, once a render; the rows themselves are computed on the GPU, in each
/// block's modulation (`H3ImageShared`).
package enum H3ImageTables {
    package static let parts = 6, rank = 8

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
}
