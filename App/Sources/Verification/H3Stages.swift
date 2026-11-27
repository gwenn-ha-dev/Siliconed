import Foundation
import SiliCore
import Siliconed

// **MiniMax H3 (the video), stage by stage** — `siliconed check h3 <stage>`.
//
//     vae, audio
//
// The goldens are written by `tools/oracle/h3-video.py` under `h3/` in the goldens folder, in H3-Image's environment
// (diffusers 0.43, `tools/oracle/requirements-h3.txt`).

enum H3Stages {
    static let all: [Stage] = [vae, audio]

    static let model = "h3"

    // MARK: - The video VAE

    /// **The decoder against diffusers' video decoder step**: H3-Image's 512² final latent panned one latent a frame,
    /// over 12 latent frames (two clips: the cross-fade between them) of 32 × 48 (4 × 3 tiles: both blends, and h ≠ w).
    static let vae = Stage(
        model: model, name: "vae",
        proves: "the video VAE's ViT decoder cut in clips of 7 latent frames and tiled as published (tiles of 256 px, overlaps of at least 64 blended linearly, the RoPE on (t, h, w) relative to the tile; 3 leading frames of each half dropped, 5 frames cross-faded between clips) on H3-Image's 512² final latent panned one latent a frame: the 39 frames in [0, 1] before the 8-bit truncation, plane by plane; the orientation counter-test",
        sizes: ["768x512"],
        oracle: "tools/oracle/h3-video.py vae --size {size}; vae-witness --size {size}; vae-bf16 --size {size}", weights: ["video VAE"],
        rule: "per plane, at the fp64 witness: no further from it than diffusers decoding in bf16, + 25 %; the transposed frames must deviate"
    ) { invocation in
        let report = Report(title: "\(model) vae \(invocation.size)")
        let name = "\(invocation.size)-39"
        let goldens = try invocation.goldens.open("h3/goldens-h3-vae-\(name).safetensors")
        let witness = try invocation.goldens.open("h3/witness-h3-vae-f64-\(name).safetensors")
        let half = try invocation.goldens.half("h3/witness-bf16-h3-vae-\(name).safetensors",
                                               script: "tools/oracle/h3-video.py vae-bf16 --size \(invocation.size)")
        guard let entry = goldens.entries["latent"], let latent = goldens.float32("latent"), let expected = goldens.float32("video") else {
            throw Skip("\(goldens.path): latent or video missing")
        }
        let (count, h, w) = (entry.shape[1], entry.shape[2], entry.shape[3])
        let path = try component("video-vae.safetensors"), values = Array(latent)
        let video = try blocking { () async throws -> [Float] in
            let decoder = try await H3VAEDecoder.open(path: path, latentHeight: h, latentWidth: w, budget: MemoryBudget.machineCeiling())
            defer { decoder.close() }
            print("h3 vae: " + decoder.described)
            // The frames laid as the golden's `[3, F, H, W]`.
            let frames = H3VAEDecoder.frames(latentFrames: count), plane = 256 * h * w
            var out = [Float](repeating: .nan, count: 3 * frames * plane)
            try await decoder.frames(values, count: count) { f, frame in
                for c in 0..<3 { for i in 0..<plane { out[(c * frames + f) * plane + i] = frame[c * plane + i] } }
            }
            return out
        }
        report.add(Judge.planes("video RGB", engine: video, oracle: expected, witness: witness.float32("video"),
                                reference: half.float32("video").map(Array.init), planes: 3))
        if let m = Judge.orientation(video, expected, height: 16 * h, width: 16 * w) { report.add(m) }
        return report
    }

    // MARK: - The audio VAE

    /// **The decoder against diffusers' audio decode step**, at the render's own length: 124 frames (5 s), 207 latents a
    /// channel, both channels at once (no `--size`: the length is the case). The latent is what the VAE's own encoder
    /// makes of a synthetic stereo clip.
    static let audio = Stage(
        model: model, name: "audio",
        proves: "the audio VAE's BigVGAN decoder as published (dec_in_proj, conv_pre, 7 transposed upsamplers written as phased convolutions, 3 AMP blocks a stage with their anti-aliased SnakeBeta, conv_post, the clamp) in f32 on the encoder's latent of a synthetic stereo clip, at 124 frames (5 s): the two channels' 165 600 samples",
        oracle: "tools/oracle/h3-video.py audio; audio-witness", weights: ["audio VAE"],
        rule: "per channel, at the fp64 witness: no further from it than diffusers' own float32 (the audio VAE is f32 in every pipeline), + 25 %"
    ) { invocation in
        let report = Report(title: "\(model) audio 124")
        let goldens = try invocation.goldens.open("h3/goldens-h3-audio-124.safetensors")
        let witness = try invocation.goldens.open("h3/witness-h3-audio-f64-124.safetensors")
        guard let entry = goldens.entries["latent"], let latent = goldens.float32("latent"), let expected = goldens.float32("audio") else {
            throw Skip("\(goldens.path): latent or audio missing")
        }
        let path = try component("audio-vae.safetensors"), values = Array(latent), latents = entry.shape[2]
        let audio = try blocking { () async throws -> [Float] in
            let decoder = try await H3AudioDecoder.open(path: path, latents: latents, budget: MemoryBudget.machineCeiling())
            defer { decoder.close() }
            print("h3 audio: " + decoder.described)
            var out: [Float] = []
            try await decoder.waveforms(values) { out = Array($0) }
            return out
        }
        report.add(Judge.planes("waveforms", engine: audio, oracle: expected, witness: witness.float32("audio"), planes: H3AudioDecoder.channels))
        return report
    }

    // MARK: -

    /// A published file of the installed family, under `composants/h3/`.
    static func component(_ relative: String) throws -> String {
        do { return try Library.processWide.component(.h3, relative) } catch {
            throw Skip("\(relative) missing: siliconed install h3")
        }
    }
}
