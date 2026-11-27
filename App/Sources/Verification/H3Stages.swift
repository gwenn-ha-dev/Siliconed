import AVFoundation
import Foundation
import SiliCore
import Siliconed

// **MiniMax H3 (the video), stage by stage** — `siliconed check h3 <stage>`.
//
//     vae, audio, movie
//
// The goldens are written by `tools/oracle/h3-video.py` under `h3/` in the goldens folder, in H3-Image's environment
// (diffusers 0.43, `tools/oracle/requirements-h3.txt`).

enum H3Stages {
    static let all: [Stage] = [vae, audio, movie]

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

    // MARK: - The movie

    /// **The MP4 as the render writes it**, from the two goldens' latents through both decoders in the render's order:
    /// the sound first (whole, 1.3 MB), then the frames one at a time into the movie, the sound alongside. The latents are
    /// the stages' own, so the picture lasts 39 frames (1.6 s) and the sound its 5 s: the file is for the eye and the ear,
    /// what a player reads of it is checked, its pixels are judged by `MovieTests`.
    static let movie = Stage(
        model: model, name: "movie",
        proves: "the MP4 the render writes (Movie: HEVC 4:2:0 tagged BT.709 at 24 frames a second, AAC stereo at 32 kHz, the index at the front) from the vae and audio goldens' latents through both decoders, the sound decoded first and written alongside the frames: what a player reads back",
        sizes: ["768x512"], options: ["--mp4"],
        oracle: "tools/oracle/h3-video.py vae --size {size}; audio", weights: ["video VAE", "audio VAE"],
        rule: "the file reads back with every frame at its size and 24 a second, two channels at 32 kHz, the sound's length; the picture and the sound judged by eye and ear (`--mp4 <path>` keeps the file)"
    ) { invocation in
        let report = Report(title: "\(model) movie \(invocation.size)")
        let video = try invocation.goldens.open("h3/goldens-h3-vae-\(invocation.size)-39.safetensors")
        let sound = try invocation.goldens.open("h3/goldens-h3-audio-124.safetensors")
        guard let entry = video.entries["latent"], let latent = video.float32("latent"),
              let soundEntry = sound.entries["latent"], let soundLatent = sound.float32("latent") else {
            throw Skip("the vae or audio golden's latent is missing")
        }
        let (count, h, w) = (entry.shape[1], entry.shape[2], entry.shape[3])
        let videoPath = try component("video-vae.safetensors"), audioPath = try component("audio-vae.safetensors")
        let path = invocation.extras["--mp4"] ?? FileManager.default.temporaryDirectory.appendingPathComponent("h3-movie-\(invocation.size).mp4").path
        let (frames, latents, values, soundValues) = (H3VAEDecoder.frames(latentFrames: count), soundEntry.shape[2], Array(latent), Array(soundLatent))
        let samples = try blocking { () async throws -> [Float] in
            let decoder = try await H3AudioDecoder.open(path: audioPath, latents: latents, budget: MemoryBudget.machineCeiling())
            defer { decoder.close() }
            var out: [Float] = []
            try await decoder.waveforms(soundValues) { out = Array($0) }
            return out
        }
        try blocking { () async throws in
            let movie = try Movie(path: path, width: 16 * w, height: 16 * h, framesPerSecond: 24,
                                  sound: Movie.Sound(samples: samples, channels: H3AudioDecoder.channels, rate: H3AudioDecoder.sampleRate))
            do {
                let decoder = try await H3VAEDecoder.open(path: videoPath, latentHeight: h, latentWidth: w, budget: MemoryBudget.machineCeiling())
                defer { decoder.close() }
                try await decoder.frames(values, count: count) { _, frame in try await movie.append(frame) }
                try await movie.finish()
            } catch { movie.cancel(); throw error }
        }
        print("h3 movie: " + path)
        let asset = AVURLAsset(url: URL(fileURLWithPath: path))
        let read = try blocking { () async throws -> (frames: Int, size: CGSize, fps: Float, rate: Double, channels: UInt32, seconds: Double) in
            let videoTrack = try await asset.loadTracks(withMediaType: .video).first!, audioTrack = try await asset.loadTracks(withMediaType: .audio).first!
            let (size, fps) = try await videoTrack.load(.naturalSize, .nominalFrameRate)
            let stream = CMAudioFormatDescriptionGetStreamBasicDescription(try await audioTrack.load(.formatDescriptions).first!)!.pointee
            let seconds = try await audioTrack.load(.timeRange).duration.seconds
            let reader = try AVAssetReader(asset: asset)
            let output = reader.outputProvider(for: AVAssetReaderTrackOutput(track: videoTrack, outputSettings: nil))
            try reader.start()
            var n = 0
            while let buffer = try await output.next() { n += buffer.withUnsafeSampleBuffer { CMSampleBufferGetNumSamples($0) } }
            return (n, size, fps, stream.mSampleRate, stream.mChannelsPerFrame, seconds)
        }
        let given = Double(samples.count / H3AudioDecoder.channels) / Double(H3AudioDecoder.sampleRate)
        report.add(Judge.holds("frames", read.frames == frames, note: "\(read.frames) of \(frames)"))
        report.add(Judge.holds("size and rate", read.size == CGSize(width: 16 * w, height: 16 * h) && abs(read.fps - 24) < 0.01,
                               note: "\(Int(read.size.width)) × \(Int(read.size.height)) at \(read.fps)"))
        report.add(Judge.holds("sound", read.rate == Double(H3AudioDecoder.sampleRate) && read.channels == 2,
                               note: "\(read.channels) channels at \(Int(read.rate)) Hz"))
        report.add(Judge.bound("sound's length", abs(read.seconds - given), 1024 / Double(H3AudioDecoder.sampleRate), unit: "s",
                               note: String(format: "%.3f s of %.3f", read.seconds, given)))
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
