import Foundation

/// **The MiniMax-H3-Image text**, as `MiniMaxH3ImageTextEncoderStep` (diffusers 0.43) prepares it: the prompt alone.
///
///     prompt ─ tokenizer (no special token, no template) ─ the first 4 096 ─ Qwen3-VL-32B ─ hidden_states[50]
///
/// No chat template, no system turn, no padding, a full mask: what the encoder reads is the prompt's own tokens. The
/// publisher expects a detailed English description of the whole image (its README, "Full Workflow"); the prompt is
/// still used as given.
package enum H3ImageText {
    /// `max_sequence_length` of the modular pipeline: the prompt's tokens kept.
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
    /// **Qwen3-VL-32B's text model as MiniMax-H3-Image reads it** (`text_encoder/config.json`'s `text_config`): the state
    /// drawn is `hidden_states[50]`, the output of layer 49 before the final norm — 50 of its 64 layers, the ones Comfy-Org's
    /// file keeps (`unnormalized_hidden_after_layer_50`). Text alone, the three-axis RoPE is the one-axis RoPE; θ is 5·10⁶.
    package static let h3Image = Qwen3Encoder.Config(width: 5120, heads: 64, kvHeads: 8, headDim: 128, hidden: 25600,
                                                     layers: 50, theta: 5e6, finalNorm: false, prefix: "model.")
}
