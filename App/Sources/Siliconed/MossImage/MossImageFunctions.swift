import Foundation
import SiliCore

/// **MOSS-Image's DiT, what its block and its edges share** (both written in Flow, `MossImageBlock`; `MossImageTransformer.swift`
/// declares them to the engine and holds the loop): the reference's dimensions (`pipeline_moss_image.py`,
/// `MossImageDiTProgram`'s notes), the products a LoRA reaches, the weights by their file's keys.
enum MossFunctions {
    static let d = 3072, heads = 24, hd = 128, hidden = 8192, timeDim = 256, textDim = 4096, channels = 128
    static let eps = 1e-6

    // MARK: - The low-rank path (`LoRA.swift`)

    /// Each adapted product's key in the published file, block i's.
    static func key(_ product: String, _ i: Int) -> String {
        "layers.\(i).proj." + ["qkv": "qkv", "o": "o", "up_gate": "ffn_up_gate", "down": "ffn_down"][product]!
    }
    /// The 42 blocks' products a LoRA may adapt, block i's: its argument, its in, its out.
    static func loraProducts(_ i: Int) -> [LoRAProduct] {
        [("qkv", d, 3 * d), ("o", d, d), ("up_gate", d, 2 * hidden), ("down", hidden, d)].map {
            LoRAProduct(name: $0.0, key: key($0.0, i), inn: $0.1, out: $0.2)
        }
    }

    // MARK: - The weights

    /// **One of the 42 blocks'**: its steps' products and gains by their file's keys, whose recipes the steps tell the
    /// engine by their use (`Recipe.used`).
    static func layer(_ i: Int) -> [Weights.Entry] {
        let p = "layers.\(i)."
        return [("qkv", "proj.qkv"), ("o", "proj.o"), ("up_gate", "proj.ffn_up_gate"), ("down", "proj.ffn_down")].map { ($0.0, p + $0.1 + ".weight", Recipe.used) }
            + ["norm1", "norm2", "q_norm", "k_norm"].map { ($0, p + $0 + ".weight", Recipe.used) }
    }

    /// **A text block's**, by its steps' names for them, their recipes by their use (`Recipe.used`).
    static func textBlock(_ i: Int) -> [Weights.Entry] {
        let p = "text_embedder.blocks.\(i)."
        var all: [Weights.Entry] = []
        for (name, key) in [("qkv", "qkv"), ("proj", "proj"), ("up", "ffn_up"), ("gate", "ffn_gate"), ("down", "ffn_down")] {
            all.append((name, p + key + ".weight", .used))
            all.append((name + "_bias", p + key + ".bias", .used))
        }
        return all + ["norm1", "norm2", "q_norm", "k_norm"].map { ($0, p + $0 + ".weight", Recipe.used) }
    }

    /// Everything but the blocks, resident: the time path's, the embedders', the head's, by their file's keys, whose recipes
    /// the edges tell the engine by their use (`Recipe.used`).
    static let others: [Weights.Entry] = [
        ("t0", "time_embedding.0.weight"), ("t0_bias", "time_embedding.0.bias"), ("t2", "time_embedding.2.weight"),
        ("t2_bias", "time_embedding.2.bias"), ("mod", "shared_block_modulation.weight"), ("mod_bias", "shared_block_modulation.bias"),
        ("head", "video_head_modulation.weight"), ("head_bias", "video_head_modulation.bias"), ("video", "video_embedder.weight"),
        ("video_bias", "video_embedder.bias"), ("text_proj", "text_embedder.proj.weight"), ("text_proj_bias", "text_embedder.proj.bias"),
        ("final_linear", "final_linear_video.weight"), ("norm", "final_norm_video.weight")].map { ($0.0, $0.1, Recipe.used) }
}
