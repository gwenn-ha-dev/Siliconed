import AVFoundation
import Foundation
import SiliCore
import Siliconed

// **MiniMax H3 (the video), stage by stage** — `siliconed check h3 <stage>`.
//
//     vae, audio, movie, dit, pace
//
// The goldens are written by `tools/oracle/h3-video.py` under `h3/` in the goldens folder, in H3-Image's environment
// (diffusers 0.43, `tools/oracle/requirements-h3.txt`).

enum H3Stages {
    static let all: [Stage] = [vae, audio, movie, dit, pace]

    static let model = "h3"

    // MARK: - The video VAE

    /// **The decoder against diffusers' video decoder step**: the latent the publisher's encoder makes of a pan,
    /// over 12 latent frames (two clips: the cross-fade between them) of 32 × 48 (4 × 3 tiles: both blends, and h ≠ w).
    static let vae = Stage(
        model: model, name: "vae",
        proves: "the video VAE's ViT decoder cut in clips of 7 latent frames and tiled as published (tiles of 256 px, overlaps of at least 64 blended linearly, the RoPE on (t, h, w) relative to the tile; 3 leading frames of each half dropped, 5 frames cross-faded between clips) on the latent the publisher's encoder makes of a pan over H3-Image's 2048² render (4 px a frame): the 39 frames in [0, 1] before the 8-bit truncation, plane by plane; the orientation counter-test",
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

    // MARK: - The movie

    /// **The MP4 as the render writes it**, from the vae golden's latent through the decoder, the frames one at a time into
    /// the movie. Silent: the sound is set aside until the picture is right. The file is for the eye, what a player reads of
    /// it is checked, its pixels are judged by `MovieTests`.
    static let movie = Stage(
        model: model, name: "movie",
        proves: "the MP4 the render writes (Movie: HEVC 4:2:0 tagged BT.709 at 24 frames a second, the index at the front, no sound) from the vae golden's latent through the decoder: what a player reads back",
        sizes: ["768x512"], options: ["--mp4"],
        oracle: "tools/oracle/h3-video.py vae --size {size}", weights: ["video VAE"],
        rule: "the file reads back with every frame at its size and 24 a second, and no audio track; the picture judged by eye (`--mp4 <path>` keeps the file)"
    ) { invocation in
        let report = Report(title: "\(model) movie \(invocation.size)")
        let video = try invocation.goldens.open("h3/goldens-h3-vae-\(invocation.size)-39.safetensors")
        guard let entry = video.entries["latent"], let latent = video.float32("latent") else {
            throw Skip("the vae golden's latent is missing")
        }
        let (count, h, w) = (entry.shape[1], entry.shape[2], entry.shape[3])
        let videoPath = try component("video-vae.safetensors")
        let path = invocation.extras["--mp4"] ?? FileManager.default.temporaryDirectory.appendingPathComponent("h3-movie-\(invocation.size).mp4").path
        let (frames, values) = (H3VAEDecoder.frames(latentFrames: count), Array(latent))
        try blocking { () async throws in
            let movie = try Movie(path: path, width: 16 * w, height: 16 * h, framesPerSecond: 24, sound: nil)
            do {
                let decoder = try await H3VAEDecoder.open(path: videoPath, latentHeight: h, latentWidth: w, budget: MemoryBudget.machineCeiling())
                defer { decoder.close() }
                try await decoder.frames(values, count: count) { _, frame in try await movie.append(frame) }
                try await movie.finish()
            } catch { movie.cancel(); throw error }
        }
        print("h3 movie: " + path)
        let asset = AVURLAsset(url: URL(fileURLWithPath: path))
        let read = try blocking { () async throws -> (frames: Int, size: CGSize, fps: Float, audio: Int) in
            let videoTrack = try await asset.loadTracks(withMediaType: .video).first!
            let audio = try await asset.loadTracks(withMediaType: .audio).count
            let (size, fps) = try await videoTrack.load(.naturalSize, .nominalFrameRate)
            let reader = try AVAssetReader(asset: asset)
            let output = reader.outputProvider(for: AVAssetReaderTrackOutput(track: videoTrack, outputSettings: nil))
            try reader.start()
            var n = 0
            while let buffer = try await output.next() { n += buffer.withUnsafeSampleBuffer { CMSampleBufferGetNumSamples($0) } }
            return (n, size, fps, audio)
        }
        report.add(Judge.holds("frames", read.frames == frames, note: "\(read.frames) of \(frames)"))
        report.add(Judge.holds("size and rate", read.size == CGSize(width: 16 * w, height: 16 * h) && abs(read.fps - 24) < 0.01,
                               note: "\(Int(read.size.width)) × \(Int(read.size.height)) at \(read.fps)"))
        report.add(Judge.holds("no sound", read.audio == 0, note: "\(read.audio) audio tracks"))
        return report
    }

    // MARK: - The DiT

    /// **One evaluation against diffusers'**, past step 0 so that the two streams read two points of the curve: 7
    /// latent frames (22 frames: the rotary clock's 1, 4, 4, 4, 4 and its wrap), 32 × 48 (h ≠ w), 37 audio latents a
    /// channel, H3-Image's reference prompt (the same encoder).
    static let dit = Stage(
        model: model, name: "dit",
        proves: "one evaluation of the Compact's DiT (Wuli's 8-step turbo, sandpies' int8 file) at step 3, the video and the text at the video's t, the audio at its own, boundary by boundary: the refined text, both embeddings, block 0 inside out (attention, feed-forward), blocks 0, 1, 25 and 49, block 49's modulation rows (three modalities), the video's velocity per latent plane and the audio's per channel; the orientation counter-test",
        sizes: ["768x512"],
        oracle: "tools/oracle/h3-video.py dit --size {size}; dit-w8a8 --size {size}", weights: ["DiT"],
        rule: "the rule against diffusers in float32 on the dequantized int8 weights (the curve form's recipe, ComfyUI's), with the W8A8 run beside it; model_out per latent plane, audio_out per channel; the orientation counter-test"
    ) { invocation in
        let report = Report(title: "\(model) dit compact \(invocation.size)", half: "W8A8")
        let name = "\(invocation.size)-22"
        let path = try MapCheck.use(Library.processWide.map(Family.h3.ditMap(.compact)), golden: .eightBit)
        let goldens = try invocation.goldens.open("h3/goldens-h3-dit-compact-\(name).safetensors")
        let manifest = try invocation.goldens.manifest("h3/goldens-h3-dit-compact-\(name)")
        let half = try invocation.goldens.int8("h3/witness-w8a8-h3-dit-compact-\(name).safetensors",
                                               script: "tools/oracle/h3-video.py dit-w8a8 --size \(invocation.size)")
        let text = try invocation.goldens.open("h3-image/goldens-h3-image-text-compact.safetensors")
        guard let latentEntry = goldens.entries["latent_in"], let latent = goldens.float32("latent_in"), let audio = goldens.float32("audio_in"),
              let audioEntry = goldens.entries["audio_in"], let step = manifest["step"] as? Int,
              let hiddenEntry = text.entries["hidden"], let hidden = text.float32("hidden") else {
            throw Skip("\(goldens.path): the evaluation's inputs are missing")
        }
        let (frames, h, w, a) = (latentEntry.shape[1], latentEntry.shape[2], latentEntry.shape[3], audioEntry.shape[0] / 2)
        // The boundaries' buffers, made before the DiT is planned, so that its floor counts them (Krea 2's).
        let buffers = H3Denoiser.tapCounts(frames: frames, latentHeight: h, latentWidth: w, audio: a, text: hiddenEntry.shape[0]).mapValues { n in
            let b = UnsafeMutableBufferPointer<Float>.allocate(capacity: n)
            b.initialize(repeating: .nan)
            return b
        }
        defer { buffers.values.forEach { $0.deallocate() } }
        let (velocity, refined): ((video: [Float], audio: [Float]), [Float]) = try {
            let denoiser = try H3Denoiser(map: path, hidden: HostTensor(hiddenEntry.shape, floats: Array(hidden)), frames: frames,
                                          latentHeight: h, latentWidth: w, audio: a, boundaries: true)
            defer { denoiser.close() }
            print("h3 dit: " + denoiser.described)
            return (try denoiser.velocity(Array(latent), audio: Array(audio), step: step, taps: buffers), denoiser.text!)
        }()
        var out = Dictionary(uniqueKeysWithValues: buffers.map { ($0.key.rawValue, Array($0.value)) })
        out["text_in"] = refined
        for name in ["text_in"] + H3Tap.allCases.map(\.rawValue) {
            report.add(goldens, name, out[name], half: half.float32(name).map(Array.init), columns: MiniMaxH3Refiner.width)
        }
        report.add(goldens, "audio_out", velocity.audio, half: half.float32("audio_out").map(Array.init), columns: 32)
        if let expected = goldens.float32("model_out") {
            report.add(goldens, "model_out", velocity.video, half: half.float32("model_out").map(Array.init), columns: h * w)
            if let m = Judge.orientation(velocity.video, expected, height: h, width: w) { report.add(m) }
        }
        return report
    }

    // MARK: - The DiT's pace

    /// The DiT as a render opens it, alone, at the minimum decided on 27/11 (896 × 512, 5 s: 124 frames, 37 latent
    /// frames, 207 audio latents a channel; the publisher's 1344 × 768 beside): the refiner on seeded rows of 48 tokens (a palier of 512), then the
    /// evaluations, each the step its index says (`e mod 8`).
    static let pace = Stage(
        model: model, name: "pace", proves: Pace.proves, sizes: ["896x512", "1344x768", "768x512"], options: ["--renders", "--evaluations"],
        oracle: nil, weights: ["DiT"], rule: Pace.rule
    ) { invocation in
        let path = try MapCheck.use(Library.processWide.map(Family.h3.ditMap(.compact)), golden: .eightBit)
        let (frames, h, w, audio, rows) = (37, invocation.height / 16, invocation.width / 16, 207, 48)
        let hidden = HostTensor([rows, 5120], floats: Pace.noise(rows * 5120, seed: 1))
        return try Pace.run(invocation, title: "\(model) pace compact \(invocation.size)") {
            let d = try H3Denoiser(map: path, hidden: hidden, frames: frames, latentHeight: h, latentWidth: w, audio: audio)
            print("h3 pace: " + d.described)
            return d
        } evaluate: { d, e, _ in
            let v = try d.velocity(Pace.noise(24 * frames * h * w, seed: UInt64(e + 2)), audio: Pace.noise(2 * audio * 32, seed: UInt64(e + 100)),
                                   step: e % 8)
            return v.video + v.audio
        }
    }

    // MARK: -

    /// A published file of the installed family, under `composants/h3/`.
    static func component(_ relative: String) throws -> String {
        do { return try Library.processWide.component(.h3, relative) } catch {
            throw Skip("\(relative) missing: siliconed install h3")
        }
    }
}
