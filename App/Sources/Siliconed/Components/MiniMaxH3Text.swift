import Foundation

/// **The MiniMax H3 text**, the image's and the video's (H3-Image and H3 read the same encoder file): the prompt alone,
/// as `MiniMaxH3ImageTextEncoderStep` and `MiniMaxH3TextEncoderStep` (t2va) of diffusers 0.43 prepare it.
///
///     prompt ─ tokenizer (no special token, no template) ─ Qwen3-VL-32B ─ hidden_states[50]
///
/// No chat template, no system turn, no padding, a full mask: what the encoder reads is the prompt's own tokens. The
/// image's pipeline cuts them at 4 096, the video's not at all: a render refuses a longer prompt (`admitted`), so neither
/// cut is ever reached. The publisher expects a detailed English description; the prompt is still used as given.
package enum MiniMaxH3Text {
    /// `max_sequence_length` of the image's modular pipeline: the prompt's tokens kept.
    package static let length = 4096

    /// The identifiers the encoder receives: the prompt's tokens, cut at `length` as the reference cuts them.
    package static func identifiers(_ prompt: String, tokenizer: Tokenizer) -> [Int] {
        Array(tokenizer.encode(prompt).prefix(length))
    }

    /// `identifiers` for a render: the whole prompt, **refused past `Request.maximumPromptTokens`**, never truncated.
    package static func admitted(_ prompt: String, tokenizer: Tokenizer) throws -> [Int] {
        let ids = tokenizer.encode(prompt)
        try Request.admitPrompt(tokens: ids.count, max: Request.maximumPromptTokens)
        return ids
    }
}

extension Qwen3Encoder.Config {
    /// **Qwen3-VL-32B's text model as MiniMax H3 reads it** (`text_encoder/config.json`'s `text_config`): the state
    /// drawn is `hidden_states[50]`, the output of layer 49 before the final norm — 50 of its 64 layers, the ones Comfy-Org's
    /// file keeps (`unnormalized_hidden_after_layer_50`). Text alone, the three-axis RoPE is the one-axis RoPE; θ is 5·10⁶.
    package static let miniMaxH3 = Qwen3Encoder.Config(width: 5120, heads: 64, kvHeads: 8, headDim: 128, hidden: 25600,
                                                     layers: 50, theta: 5e6, finalNorm: false, prefix: "model.")
}
