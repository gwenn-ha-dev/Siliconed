import Foundation
import SiliCore

/// **A Qwen3 language model under llama.cpp's names** (`blk.0.attn_q.weight`), how a text encoder is mostly published in GGUF:
/// the table to the names the text encoders are published under for ComfyUI, which the families read (`gguf-py`'s `TensorNameMap`, `convert_hf_to_gguf.py`'s
/// `Qwen3Model`: names alone, no matrix turned nor permuted). Qwen3 and Qwen3-VL, which only the file's architecture tells
/// apart; Qwen3.5's converter reorders its linear attention's heads, so that its file is not one of names and is not read here.
enum LlamaNames {
    private static let within = [
        "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
        "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
        "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
        "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
    ]
    private static let around = ["token_embd": "model.embed_tokens", "output_norm": "model.norm", "output": "lm_head"]
    /// The architectures whose converter only renames.
    private static let read: Set<String> = ["qwen3", "qwen3vl"]

    private static func architecture(_ header: [String: Any]) -> String? {
        (header["__metadata__"] as? [String: Any])?["general.architecture"] as? String
    }

    /// The published name of each tensor of `header`, by the file's; empty for a file not named so.
    static func renaming(_ header: [String: Any]) -> [String: String] {
        guard header["token_embd.weight"] != nil, let said = architecture(header), read.contains(said) else { return [:] }
        var names: [String: String] = [:]
        for key in header.keys {
            let parts = key.split(separator: ".").map(String.init)
            if parts.count == 2, let name = around[parts[0]] { names[key] = name + "." + parts[1] }
            if parts.count == 4, parts[0] == "blk", Int(parts[1]) != nil, let name = within[parts[2]] { names[key] = "model.layers.\(parts[1])." + name + "." + parts[3] }
        }
        return names
    }

    static func renaming(_ paths: [String]) -> [String: String] {
        paths.reduce(into: [:]) { all, path in all.merge(renaming(SafeTensors.header(path) ?? [:])) { a, _ in a } }
    }

    /// Whether `paths` hold a vision model's language half, its tower in a file of its own (`mmproj`).
    static func apartFromItsTower(_ paths: [String]) -> Bool {
        paths.contains { SafeTensors.header($0).map { architecture($0) == "qwen3vl" && !renaming($0).isEmpty } ?? false }
    }
}
