import Foundation
import SiliCore

/// **The time of a MiniMax-H3 DiT, step by step, from a pruned file's curve form** (ComfyUI's
/// `comfy/ldm/minimax/model.py`, the one reference that reads that form: `MiniMaxH3Model._time_embedding` and
/// `AdalnProj` with `adaln_curve_grid`).
///
///     t                the step's timestep, a stream's own (the video's and the audio's are two)
///     e(t)             lerp of `adaln_t_table` [1025, rank] at t · 1024                 (no time embedder, no SiLU)
///     block b          rows = W_b · e(t) + c_b     W_b [96768, rank]   → [3 modalities, 6 parts, 5376]
///     final layer      rows = W · e(t) + c         W [10752, rank]     → [shift, scale] × 5376
///
/// The Comfy-Org files replace the publisher's time embedder and full-width AdaLN weights (13 GB of them) by the curve
/// they draw in t, sampled on 1025 points, and a basis of low rank for each block: rank 8 in H3-Image's; 25 in sandpies'
/// conversion of Wuli's turbo (8 columns of the official base, 17 « hats » that carry the turbo's tables learned per
/// step exactly). What the DiT reads of the time is these rows, in float32 as Comfy declares them, rounded where a block
/// applies them (`_mod_row(...).to(h.dtype)`). The steps' points on the curve are read here, once a render; the rows
/// themselves are computed on the GPU, in each block's modulation (`MiniMaxH3Block`).
package enum MiniMaxH3Curve {
    /// t = 1 − σ for each step, as diffusers' `row_timestep_plan` writes it: the difference in double, rounded once to f32.
    package static func times(_ sigmas: [Float]) -> [Float] { sigmas.dropLast().map { Float(1.0 - Double($0)) } }

    /// The curve's rank: `adaln_t_table`'s columns.
    package static func rank(_ file: SafeTensors) throws -> Int {
        guard let shape = file.tensors["adaln_t_table"]?.shape, shape.count == 2, shape[0] > 1 else {
            throw ProgramError("MiniMax-H3: no adaln_t_table [points, rank] in \(file.path)")
        }
        return shape[1]
    }

    /// **The curve's point at each t** (`_time_embedding`): t clamped to [0, 1] times the table's last index, the two
    /// rows around it blended by torch's `lerp` (its two forms, by the weight's side of ½), `[times][rank]`.
    package static func curve(_ file: SafeTensors, times: [Float]) throws -> [[Float]] {
        let rank = try rank(file), table = try file.floats("adaln_t_table"), n = table.count / rank
        precondition(table.count == n * rank, "adaln_t_table: \(table.count) values")
        return times.map { t in
            let pos = min(max(t, 0), 1) * Float(n - 1)
            let i = min(Int(pos.rounded(.down)), n - 2), w = pos - Float(i)
            return (0..<rank).map { k in
                let start = table[i * rank + k], end = table[(i + 1) * rank + k], diff = end - start
                return w < 0.5 ? start + w * diff : end - diff * (1 - w)
            }
        }
    }
}
