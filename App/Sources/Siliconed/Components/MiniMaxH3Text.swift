import Foundation

/// **The MiniMax H3 text**, the image's and the video's (H3-Image and H3 read the same encoder file): the prompt alone,
/// as `MiniMaxH3ImageTextEncoderStep` and `MiniMaxH3TextEncoderStep` (t2va) of diffusers 0.43 prepare it.
///
///     prompt ─ tokenizer (no special token, no template) ─ Qwen3-VL-32B ─ hidden_states[50]
///
/// No chat template, no system turn, no padding, a full mask: what the encoder reads is the prompt's own tokens. The
/// image's pipeline cuts them at 4 096, the video's not at all: a render refuses a prompt past 1 024 (`admitted`), so the
/// cut is never reached. The publisher expects a detailed English description; the prompt is still used as given.
package enum MiniMaxH3Text {
    /// **The text alone**: Qwen3-VL-32B's hidden_states[50] (the output of layer 49, no final norm) over the prompt's
    /// tokens, `[T, 5120]` — the image's and the video's without a keyframe.
    package static func hidden(_ ids: [Int], map path: String) async throws -> HostTensor {
        guard let hidden = try await Qwen3Encoder(config: .miniMaxH3, path: path).states(ids)["hidden"] else {
            throw ProgramError("MiniMax H3: the encoder gave no hidden state")
        }
        return hidden
    }

    /// The identifiers a render's encoder receives: the whole prompt, **refused past `Request.maximumPromptTokens`**,
    /// never truncated.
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

extension MiniMaxH3Text {
    /// **A presentation with pictures** (`MiniMaxH3FL2VATextEncoderStep`, fl2va's; `MiniMaxH3ImageEditTextEncoderStep`,
    /// an edit's): each picture's label (`Label`) and its vision block (`<|vision_start|>`, one `<|image_pad|>` a merged
    /// token, `<|vision_end|>`), then the prompt verbatim, no special token added. `slots`: the rows the tower's merged rows take; `blocks`: each
    /// vision block's rows, the ones the DiT tags visual and not text — "what the transformer's AdaLN modulation keys off".
    /// **How a picture is announced** before its vision block: H3's keyframe as `<Picture i>: `, H3-Image's reference as
    /// `Picture i: ` — "the label of a reference carries no angle brackets here, unlike the `<Picture i>` the prompt refers
    /// to it by" (diffusers 0.43, `minimax_h3_image/encoders.py`).
    package enum Label: Sendable {
        case bracketed, bare
        func text(_ i: Int) -> String { self == .bracketed ? "<Picture \(i)>: " : "Picture \(i): " }
    }

    package struct Presentation: Equatable, Sendable {
        package let ids: [Int]
        package let slots: [Bool]
        package let blocks: [Range<Int>]
    }

    /// `grids`: each picture's grid in patches (`Qwen3VLImages.Pixels`), merged 2 × 2. The prompt's own tokens are
    /// refused past `Request.maximumPromptTokens`, never cut; the labels and the vision blocks are not the user's to
    /// shorten (two keyframes at 1024 × 512 take 1 028 rows before a word).
    package static func presented(_ prompt: String, grids: [(height: Int, width: Int)], label: Label, tokenizer: Tokenizer,
                                  merge: Int = Qwen3VLImages.merge) throws -> Presentation {
        func token(_ text: String) throws -> Int {
            let ids = tokenizer.encode(text)
            guard ids.count == 1 else { throw ProgramError("the tokenizer has no \(text) token") }
            return ids[0]
        }
        let (start, pad, end) = (try token("<|vision_start|>"), try token(Qwen3VLChat.imagePad), try token("<|vision_end|>"))
        var ids: [Int] = [], slots: [Bool] = [], blocks: [Range<Int>] = []
        for (i, g) in grids.enumerated() {
            let announced = tokenizer.encode(label.text(i + 1)), merged = g.height * g.width / (merge * merge)
            ids += announced + [start] + [Int](repeating: pad, count: merged) + [end]
            slots += [Bool](repeating: false, count: announced.count + 1) + [Bool](repeating: true, count: merged) + [false]
            blocks.append((ids.count - merged - 2)..<ids.count)
        }
        let spoken = tokenizer.encode(prompt)
        ids += spoken
        slots += [Bool](repeating: false, count: spoken.count)
        try Request.admitPrompt(tokens: spoken.count, max: Request.maximumPromptTokens)
        // The whole sequence, past the encoder's longest: refused, never cut (the pipeline's 4 096).
        _ = try Qwen3Encoder.palier(ids.count)
        return Presentation(ids: ids, slots: slots, blocks: blocks)
    }

    /// **The encoder's states on a presentation with pictures**: each picture through the tower (`Qwen3VLVision`, the
    /// 32B's, its `visual.` tensors of the same file), then the language model over the whole sequence — the merged rows
    /// at the slots, the deepstack rows added there after layers 0, 1 and 2, the positions on three axes. `taps`: as
    /// `Qwen3Encoder.states`; `tower`: the tower's own outputs too (`merged`, `deepstack<j>`), a check's.
    package static func states(_ p: Presentation, pictures: [Qwen3VLImages.Pixels], map path: String, taps: Set<Int> = [],
                               tower: Bool = false) async throws -> [String: HostTensor] {
        let rows = try await Qwen3VLVision.rows(pictures, config: .thirtyTwoB, prefix: "visual.", map: path)
        let read = try Qwen3VLGenerator.sequence(slots: p.slots, pictures: pictures, rows: rows, config: .miniMaxH3, tower: .thirtyTwoB)
        var states = try await Qwen3Encoder(config: .miniMaxH3, path: path).states(p.ids, pictures: read, taps: taps)
        if tower {
            let width = Qwen3VLVision.Config.thirtyTwoB.output
            for (name, values) in rows { states[name] = HostTensor([values.count / width, width], floats: values) }
        }
        return states
    }
}

extension Qwen3VLVision.Config {
    /// `vision_config` of Qwen3-VL-32B (MiniMax H3's `text_encoder/config.json`): the 8B's tower, its outputs 5120 wide,
    /// the language model's width.
    package static let thirtyTwoB = Qwen3VLVision.Config(width: 1152, heads: 16, hidden: 4304, depth: 27, output: 5120, patch: 16, merge: 2,
                                                         temporal: 2, tableSide: 48, deepstack: [8, 16, 24], theta: 10_000, eps: 1e-6)
}
