// MiniMax H3 (the video) as the app reads it: its published files, its sheet, its traits.

import Foundation

extension LatentSpace {
    /// The H3 video VAE as the DiT sees it: 24 channels at ×16 a frame, 4 frames a latent frame, patched 1×2×2 into
    /// **96**, a cell of 32 pixels. A step's preview is its first latent frame, H3-Image's projection (the same encoder,
    /// the same normalization: `PreviewProjection.miniMaxH3`).
    package static let h3 = LatentSpace(name: "VAE MiniMax H3", channels: 96, factor: 32, preview: .miniMaxH3)
}

extension TextFormat {
    package static let h3 = TextFormat("qwen3-vl-32b · prompt and keyframes · hidden_states[50]")
}

/// Qwen3-VL-32B to layer 50, the prompt and its keyframes' vision blocks (`MiniMaxH3Text.presented`): the Compact's int8
/// file, Comfy-Org's, the one H3-Image reads.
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

/// **The keyframes' encoder** (fl2va, a first and/or a last frame): the video VAE's encoder on each one (`MiniMaxH3VAEEncoder`),
/// the same file as the decoder's. The frames are held, not started from (`H3DenoisingModule.holdsStartImage`).
package struct H3KeyframeModule: ImageEncodingModule {
    package var path: String
    package var space: LatentSpace { .h3 }
    package var name: String { "VAE MiniMax H3 (encoder)" }
    package init(path: String) { self.path = path }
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

    /// Eight steps, no other count.
    package func check(steps: Int, startImage: Bool) throws {
        guard steps == defaultSteps else { throw EngineError.invalidSteps(steps: steps, allowed: [defaultSteps]) }
    }

    /// **The starting image is the video's first frame, the last image its last** (fl2va, `MiniMaxH3FL2VACoreDenoiseStep`):
    /// each encoded once, its latent frame held at t = 0.999 before the generated ones at every step, every step run.
    package var holdsStartImage: Bool { true }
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
        // that counts for H3 (27/11). The portraits are the same sizes turned, the squares the nearest area in
        // multiples of 32: 672² is 441 tokens a latent frame for 896 × 512's 448, 704² 484 for 1024 × 512's 512. The
        // publisher takes 1:4 to 4:1 (`MiniMaxH3ModularPipeline`), and nothing of the DiT or the VAE's tiles is oriented.
        defaultSteps: 8, space: .h3, formats: [
            RecommendedFormat(896, 512), RecommendedFormat(1024, 512),
            RecommendedFormat(512, 896), RecommendedFormat(512, 1024),
            RecommendedFormat(672, 672), RecommendedFormat(704, 704),
        ])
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
        // The recipe's canvas (`resolve_canvas_size`, diffusers 0.43): `canvas_max_pixels` 768 × 1344, from 1:4 to 4:1.
        maximumArea: 768 * 1344,
        maximumRatio: 4,
        // The 8 steps are Wuli's distillation of the publisher's DiT.
        beta: .communityRecipe,
        agreement: Agreement(notice: H3License.notice, text: H3License.text),
        // The blocks' and the refiner's products, the same as H3-Image's (`MiniMaxH3Block`, `MiniMaxH3Refiner`): told apart by
        // the file's base, musubi-tuner's `ss_base_model_version` `minimax_h3`, the model spec's `MiniMax-H3/lora` (read
        // 28/11; a Ref2VA LoRA names `minimax_h3_ref2va`, a DiT the app does not have).
        loraModules: { MiniMaxH3Block.loraModules().merging(MiniMaxH3Refiner.loraModules()) { a, _ in a } },
        loraBases: ["minimaxh3"],
        video: true,
        model: { try Model.h3(in: $0, card: $1, dit: $2) },
        admit: RenderLoop.admission(H3Render.Parts.self),
        render: RenderLoop.render(H3Render.Parts.self),
        prepare: RenderLoop.preparation(H3Render.Parts.self))
}

extension Model {
    /// MiniMax H3, the Compact. ⚖️ MiniMax H3 Community License (`ModelCard.h3`).
    package static func h3(in b: Library, card: ModelCard, dit: String) throws -> Model {
        Model(card: card, library: b, chain: try Chain(
                   text: H3TextModule(map: try map(b.encoderMap(.h3), b), tokenizer: try b.component(.h3, "tokenizer")),
                   denoising: H3DenoisingModule(map: try map(dit, b)),
                   decoding: H3DecodingModule(path: try b.component(.h3, "video-vae.safetensors"),
                                              audio: try b.component(.h3, "audio-vae.safetensors")),
                   encoding: H3KeyframeModule(path: try b.component(.h3, "video-vae.safetensors"))))
    }
}
