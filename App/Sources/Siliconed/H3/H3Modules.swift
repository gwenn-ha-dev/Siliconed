// MiniMax H3 (the video) as the app reads it: its published files, its sheet, its traits.
//
// The port goes stage by stage (the video VAE's decoder, the audio VAE's, the movie, then the DiT's audio and video
// sequence over the trunk H3-Image shares, the eight steps); until the chain exists, the family is installed and
// recognized, and a render says so (`EngineError.notOnEngine`).

import Foundation

extension LatentSpace {
    /// The H3 video VAE as the DiT sees it: 24 channels at ×16 a frame, 4 frames a latent frame, patched 1×2×2 into
    /// **96**, a cell of 32 pixels. The preview's projection is not fitted on this space: a step's preview is grey.
    package static let h3 = LatentSpace(name: "VAE MiniMax H3", channels: 96, factor: 32,
                                        preview: PreviewProjection(weights: [Float](repeating: 0, count: 96 * 3), bias: [0, 0, 0]))
}

extension TextFormat {
    package static let h3 = TextFormat("qwen3-vl-32b · prompt alone · hidden_states[50]")
}

/// Qwen3-VL-32B to layer 50, the prompt alone: the Compact's int8 file, Comfy-Org's, the one H3-Image reads.
package struct H3TextModule: TextModule {
    package var map: String
    package var tokenizer: String
    package var output: TextFormat { .h3 }
    package var name: String { "Qwen3-VL-32B" }

    package init(map: String, tokenizer: String) { self.map = map; self.tokenizer = tokenizer }
}

/// The video VAE's decoder, Comfy-Org's fp16, cut in clips and tiled (`H3VAEDecoder`), and the audio VAE's beside it,
/// Comfy-Org's fp32 (`H3AudioDecoder`): the video's latent and the sound's leave the same DiT.
package struct H3DecodingModule: DecodingModule {
    package var path: String
    package var audio: String
    package var space: LatentSpace { .h3 }
    package var name: String { "VAE MiniMax H3" }
    package init(path: String, audio: String) { (self.path, self.audio) = (path, audio) }
}

/// The MiniMax H3 DiT under Wuli's eight steps, without guidance. The turbo's AdaLN tables are learned per step (the
/// curve's extra columns of sandpies' file), so the step count is its own: 8 (its README: "the selected step count must
/// match the checkpoint").
package struct H3DenoisingModule: DenoisingModule {
    package var map: String
    package var model: String { "h3" }
    package var name: String { "DiT MiniMax H3 (Wuli 8 steps)" }
    package var entry: TextFormat { .h3 }
    package var space: LatentSpace { .h3 }
    package var defaultSteps: Int { 8 }

    package init(map: String) { self.map = map }

    /// The video's σ as the published scheduler gives them for the turbo's eight steps (`MiniMaxH3Scheduler`, shift 12,
    /// `set_timesteps(9)`: the same at every size and length), in f32 — the file's `sigmas_video` prints them to six
    /// digits; each step's t = 1 − σ is the file's `video_timesteps_t` to the bit (`MiniMaxH3Curve.times`), the point
    /// the turbo's table was learned at.
    package static let schedule: [Float] = [1.0, 0.9882352948188782, 0.9729729890823364, 0.9523809552192688, 0.9230769276618958,
                                    0.8780487775802612, 0.800000011920929, 0.6315789222717285, 0]
    /// The audio's own σ, the audio scheduler's (shift 3): its t, the file's `audio_timesteps_t` to the bit.
    package static let audioSchedule: [Float] = [1.0, 0.9545454382896423, 0.8999999761581421, 0.8333333134651184, 0.75,
                                         0.6428571343421936, 0.5, 0.30000001192092896, 0]

    /// The turbo's schedule. An unsupported count gives it too: `check(steps:)` has refused that count before.
    package func sigmas(steps: Int) -> [Float] { Self.schedule }

    /// The recipe as it stands: one evaluation per step, from the start to the end.
    package func plan(height: Int, width: Int, steps: Int, start: Int) -> DenoisingPlan {
        DenoisingPlan(startStep: start, startSigma: sigmas(steps: steps)[start], evaluations: steps - start)
    }

    /// Eight steps, no other count; text to video alone (the first and last frames are not ported).
    package func check(steps: Int, startImage: Bool) throws {
        guard steps == defaultSteps else { throw EngineError.invalidSteps(steps: steps, allowed: [defaultSteps]) }
        if startImage { throw EngineError.imageToImageUnsupported(model: model) }
    }

    package var acceptsStartImage: Bool { false }
    package var detailBell: Detail.Bell? { nil }
}

// ── What the app reads ──────────────────────────────────────────────────────────────────────

/// Where MiniMax H3 is published, at the commits an installation takes. **The Compact alone**, as H3-Image's: the DiT
/// is Wuli's 8-step turbo (a whole DiT of the publisher's form) in sandpies' int8 conversion; the encoder is the one
/// H3-Image installs, the same bytes at the same place (`Installation`'s shared files).
package enum H3Published {
    /// The publisher's repository: the tokenizer, the license.
    package static let publisher = Repository("MiniMaxAI/MiniMax-H3", "1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317")
    /// Comfy-Org's files: the two VAEs (the video's in fp16, the audio's in fp32, the original keys) and Qwen3-VL-32B cut
    /// after layer 50 in int8 `convrot`.
    package static let comfy = Repository("Comfy-Org/MiniMax-H3", "4b53a35191437de05370da548e59aeabe2a5a09a")
    /// Wuli's 8-step turbo (`Wuli-art/MiniMax-H3-Turbo`, `turbo-8step/`) in ComfyUI's layout, its per-step AdaLN tables in
    /// the curve's extra columns, its block products in int8 `convrot` (its `NOTICE`).
    package static let turbo = Repository("sandpies/Wuli-MiniMax-H3-Turbo-ComfyUI", "bce1c1965a3d06dd14e81814e8c1fc6b2f931f8c")

    /// The license, the model's card, and the turbo's notice of its modifications, pinned.
    package static let licenses = [publisher.page("LICENSE"), publisher.page("README.md"), turbo.page("NOTICE")]

    package static let files: [Variant: [PublishedFile]] = [
        .compact: [
            // Not an LFS object: the Hub knows it by its git blob (the same as H3-Image's).
            PublishedFile(publisher, "tokenizer/tokenizer.json", at: "composants/h3/tokenizer/tokenizer.json",
                          bytes: 7_032_403, gitBlob: "c6cc1014128b19d1fc46b1d30a23e3b1d35db421"),
            PublishedFile(comfy, "vae/minimax_h3_video_vae_fp16.safetensors", at: "composants/h3/video-vae.safetensors",
                          bytes: 5_207_808_496, sha256: "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"),
            PublishedFile(comfy, "vae/minimax_h3_audio_vae_fp32.safetensors", at: "composants/h3/audio-vae.safetensors",
                          bytes: 605_254_808, sha256: "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"),
            PublishedFile(turbo, "8step/wuli_h3_turbo_8step_v1_comfyui_int8_convrot.safetensors",
                          at: "wuli_h3_turbo_8step_v1_comfyui_int8_convrot.safetensors",
                          bytes: 21_387_480_044, sha256: "6d81c5d4975b47de69e6854cb2c9664ac875beed25ce2ebe0f65b7081d0c737b"),
            PublishedFile(comfy, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                          at: "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                          bytes: 27_141_342_152, sha256: "bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923"),
        ],
    ]
}

extension ModelCard {
    /// ⚖️ MiniMax H3 Community License: commercial under $20M annual revenue (IV.1), "MiniMax H3" on the interface (IV.2),
    /// safeguards for whoever makes generation available (V.5), and no use outside its territory (I.3, V.4).
    package static let h3 = ModelCard(
        id: "h3", name: "MiniMax H3", family: .h3, map: nil,
        license: License(text: "MiniMax H3 Community (commercial < $20M, outside its excluded territories)",
                         commercial: true, requiredFilter: true, urls: H3Published.licenses),
        // 5 s at 24 frames a second (124 frames): 896 × 512, the minimum decided on 27/11, after the publisher's canvas
        // (1344 × 768) measured at 153 s a step on the mini, the attention three quarters of it; 1024 × 512, the bench
        // that counts for H3 (27/11).
        defaultSteps: 8, space: .h3, formats: [RecommendedFormat(896, 512), RecommendedFormat(1024, 512)])
}

extension FamilyTraits {
    package static let h3 = FamilyTraits(
        name: "MiniMax H3",
        ditMaps: [.compact: "wuli_h3_turbo_8step_v1_comfyui_int8_convrot.safetensors"],
        encoderMaps: [.compact: "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"],
        files: H3Published.files,
        card: .h3,
        presentation: .h3,
        writerStyle: .h3,
        // A token is 32 × 32 px: the VAE's 16 times the DiT's 2 × 2 patch (`canvas_short_edge`: multiples of 32).
        sideMultiple: 32,
        isBeta: true,
        agreement: Agreement(notice: H3License.notice, text: H3License.text),
        video: true,
        model: { try Model.h3(in: $0, card: $1, dit: $2) },
        render: { request, admitted, seeds, model, cancellation, emit in
            try H3Render.run(request, admitted, seeds: seeds, model: model, cancellation: cancellation, emit: emit) },
        prepare: { _, _, _ in [] })
}

extension Model {
    /// MiniMax H3, the Compact. ⚖️ MiniMax H3 Community License (`ModelCard.h3`).
    package static func h3(in b: Library, card: ModelCard, dit: String) throws -> Model {
        Model(card: card, library: b, chain: try Chain(
                   text: H3TextModule(map: try map(b.encoderMap(.h3), b), tokenizer: try b.component(.h3, "tokenizer")),
                   denoising: H3DenoisingModule(map: try map(dit, b)),
                   decoding: H3DecodingModule(path: try b.component(.h3, "video-vae.safetensors"),
                                              audio: try b.component(.h3, "audio-vae.safetensors"))))
    }
}
