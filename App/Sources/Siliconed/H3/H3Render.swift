import Foundation
import SiliCore

/// **MiniMax H3's render, text to video and sound** (t2va): the modular pipeline of diffusers 0.43 (`MiniMaxH3`
/// blocks, the turbo's DiT in it as Wuli's `run_fl2va.py` sets it) in four stages, one after the other under B.
///
///     prompt ─ tokenizer, no template ─ ids [T] ─▶ ┌ encoder (Qwen3-VL-32B to layer 50) ┐ ─ hidden [T, 5120]
///     hidden ─▶ ┌ refiner ┐ ─▶ ┌ DiT session ┐ ─ two velocities ─ two Euler steps (CPU) ─▶ ×8
///     video latent [24, F, h, w] ─▶ ┌ video VAE's decoder, clips of 7, tiles of 256 px ┐ ─ frames [3, H, W], one at a time
///     audio rows [2A, 32] ─▶ [2, 32, A] ─▶ ┌ audio VAE's decoder, f32 ┐ ─ waveforms [2, 800 A]
///
/// What a port by analogy would miss:
///
///   - **Two schedules, one loop**: the video's σ (shift 12) and the audio's (shift 3) step together, each stream
///     updated by its own (`MiniMaxH3LoopSchedulerStep`); the DiT reads each stream's t at its point of the curve.
///   - **The update is the scheduler's blend**, not H3-Image's velocity form: `x0 = x + (1 − t) · v` with the t the DiT
///     read (in f32, `1 − (1 − σ)` is not σ under ½), then `x' = r · x + (1 − r) · x0`, r = σ next / σ.
///   - **The noise is one generator's**: `randn(1, 24, F, h, w)`, then `randn(2A, 32)` (`MiniMaxH3PrepareLatentsStep`).
///   - **The frames leave one at a time** (`H3VAEDecoder.frames`), never the whole video: 124 frames of 896 × 512 are
///     680 MB of floats.
package enum H3Render {
    /// A request's latent sizes: `frames` = 17n + 5 at 24 a second, `latentFrames` = 5n + 2, the latent's 16 px a cell,
    /// `audio` latents a channel (`audio_latent_num_frames`: 40 a second, rounded).
    package struct Shape: Equatable, Sendable {
        package let frames, latentFrames, latentHeight, latentWidth, audio: Int

        package init(width: Int, height: Int, frames: Int) throws {
            guard frames >= 22, (frames - 5) % 17 == 0 else { throw ProgramError("h3: \(frames) frames, the pipeline takes 17n + 5 (124 for 5 s)") }
            guard width % 32 == 0, height % 32 == 0 else { throw ProgramError("h3: \(width) × \(height), the sides are multiples of 32") }
            (self.frames, latentFrames, latentHeight, latentWidth) = (frames, 5 * ((frames - 5) / 17) + 2, height / 16, width / 16)
            // F · 5/3 is never a half: Python's rounding to even and this one agree.
            audio = Int((Double(frames) / 24 * 40).rounded())
        }

        var videoValues: Int { H3Session.channels * latentFrames * latentHeight * latentWidth }
        var audioValues: Int { 2 * audio * H3Session.audioChannels }
    }

    /// **The seed's noise as the pipeline draws it**: the video's `[24, F, h, w]` (planar, the VAE's), then from the same
    /// generator the audio's rows `[2A, 32]`.
    package static func noise(seed: UInt64, _ shape: Shape) -> (video: [Float], audio: [Float]) {
        var generator = TorchNoise(seed: seed)
        var video = [Float](repeating: 0, count: shape.videoValues), audio = [Float](repeating: 0, count: shape.audioValues)
        video.withUnsafeMutableBufferPointer { generator.fill($0.baseAddress!, count: $0.count) }
        audio.withUnsafeMutableBufferPointer { generator.fill($0.baseAddress!, count: $0.count) }
        return (video, audio)
    }

    /// **One step of the published scheduler** (`MiniMaxH3Scheduler.step`, `euler_update_form` "blend", eta 0) from σ to
    /// `next`, in f32 as torch evaluates it, one op after the other.
    package static func step(_ x: inout [Float], velocity v: [Float], sigma: Float, next: Float) {
        precondition(x.count == v.count)
        let t: Float = 1 - sigma, back: Float = 1 - t, ratio = next / sigma, keep: Float = 1 - ratio
        for i in x.indices {
            let x0 = x[i] + back * v[i]
            x[i] = ratio * x[i] + keep * x0
        }
    }

    /// What a render made beside its frames: the eight steps' final latents (a check's), the sound, its timings.
    package struct Made: Sendable {
        package let video, audioRows: [Float]
        package let sound: Movie.Sound
        package let tokens: Int
        package let timings: Engine.Timings
    }

    /// **The render of `prompt`** at `width × height`, `frames` long, from `seed`, with `model`'s files: each frame handed
    /// to `sink` in order, `[3, H, W]` in [0, 1] before the 8-bit truncation; the sound handed to `sound` before the
    /// first frame (a movie takes it whole before its first frame), and returned. `emit`: a render's events from the
    /// text's stage on (`Engine.Event`), `image` its index in the batch.
    package static func render(_ prompt: String, width: Int, height: Int, frames: Int, seed: UInt64, model: Model, image: Int = 0,
                               cancellation: Cancellation? = nil, emit: (Engine.Event) -> Void = { _ in },
                               sound: (Movie.Sound) throws -> Void = { _ in },
                               sink: (Int, [Float]) async throws -> Void) throws -> Made {
        guard let text = model.chain.text as? H3TextModule, let denoising = model.chain.denoising as? H3DenoisingModule,
              let decoding = model.chain.decoding as? H3DecodingModule else { throw EngineError.notOnEngine(model: model.identifier) }
        let shape = try Shape(width: width, height: height, frames: frames), budget = MemoryBudget.machineCeiling()
        var timings = Engine.Timings()
        let begun = Date()

        try cancellation.check()
        emit(.stage(.text, image: image))
        var clock = Date()
        let ids = try MiniMaxH3Text.admitted(prompt, tokenizer: try Tokenizer(directory: text.tokenizer))
        timings.tokenizer = Date().timeIntervalSince(clock)
        clock = Date()
        guard let hidden = try Qwen3Encoder(config: .miniMaxH3, path: text.map).states(ids)["hidden"] else {
            throw ProgramError("h3: the encoder gave no hidden state")
        }
        timings.encoder = Date().timeIntervalSince(clock)
        timings.text = timings.tokenizer + timings.encoder
        emit(.text(tokens: ids.count, tokenizer: timings.tokenizer, encoder: timings.encoder))

        try cancellation.check()
        emit(.stage(.denoising, image: image))
        clock = Date()
        var (video, audio) = noise(seed: seed, shape)
        let sigmas = H3DenoisingModule.schedule, audioSigmas = H3DenoisingModule.audioSchedule, steps = sigmas.count - 1
        do {
            let denoiser = try H3Denoiser(map: denoising.map, hidden: hidden, frames: shape.latentFrames, latentHeight: shape.latentHeight,
                                          latentWidth: shape.latentWidth, audio: shape.audio)
            defer { denoiser.close() }
            print("h3 render: " + denoiser.described)
            denoiser.expect(evaluations: steps)
            for i in 0..<steps {
                try cancellation.check()
                let stepStart = Date()
                let v = try denoiser.velocity(video, audio: audio, step: i)
                step(&video, velocity: v.video, sigma: sigmas[i], next: sigmas[i + 1])
                step(&audio, velocity: v.audio, sigma: audioSigmas[i], next: audioSigmas[i + 1])
                emit(.step(image: image, index: i + 1, total: steps, sigma: sigmas[i], seconds: Date().timeIntervalSince(stepStart),
                           latentGridHeight: shape.latentHeight / 2, latentGridWidth: shape.latentWidth / 2))
            }
        }
        timings.denoising = Date().timeIntervalSince(clock)
        guard FiniteImage.isFinite(video), FiniteImage.isFinite(audio) else { throw EngineError.nonFiniteImage(stage: .denoising) }

        try cancellation.check()
        emit(.stage(.decoding, image: image))
        clock = Date()
        // `MiniMaxH3UnpackLatentsStep`: the audio's rows channel-major `[2, A, 32]`, each channel transposed to `[32, A]`.
        let (a, c) = (shape.audio, H3Session.audioChannels)
        var latent = [Float](repeating: 0, count: audio.count)
        for ch in 0..<2 { for i in 0..<a { for k in 0..<c { latent[(ch * c + k) * a + i] = audio[(ch * a + i) * c + k] } } }
        let (videoPath, audioPath, values) = (decoding.path, decoding.audio, video)
        let samples = try blocking { () async throws -> [Float] in
            let decoder = try await H3AudioDecoder.open(path: audioPath, latents: a, budget: budget)
            defer { decoder.close() }
            var out: [Float] = []
            try await decoder.waveforms(latent) { out = Array($0) }
            return out
        }
        let made = Movie.Sound(samples: samples, channels: H3AudioDecoder.channels, rate: H3AudioDecoder.sampleRate)
        try sound(made)
        // `blocking` waits for its task: the sink never outlives this call.
        try withoutActuallyEscaping(sink) { sink in
            try blocking { () async throws in
                let decoder = try await H3VAEDecoder.open(path: videoPath, latentHeight: shape.latentHeight, latentWidth: shape.latentWidth, budget: budget)
                defer { decoder.close() }
                print("h3 render: " + decoder.described)
                try await decoder.frames(values, count: shape.latentFrames, sink: sink)
            }
        }
        timings.decoding = Date().timeIntervalSince(clock)
        timings.total = Date().timeIntervalSince(begun)
        emit(.decoding(seconds: timings.decoding))
        return Made(video: video, audioRows: audio, sound: made, tokens: ids.count, timings: timings)
    }

    /// **5 s at 24 frames a second**, the shortest the pipeline takes and the one length of the minimum (27/11).
    package static let frames = 124, framesPerSecond = 24

    /// **The family's render** (`FamilyTraits.render`): each seed's video in turn, its frames written as they leave the
    /// decoder into an MP4 with its sound (`Movie`), in a folder of its own that is removed after: the movie's bytes go
    /// back in the render (`Engine.Render.movie`), its first frame as the image.
    package static func run(_ request: Request, _ admitted: Admission, seeds: [UInt64], model: Model, cancellation: Cancellation?,
                            emit: (Engine.Event) -> Void) throws -> [Engine.Render] {
        let (width, height) = (request.width, request.height)
        emit(.start(Engine.Plan(denoising: admitted.plan, seeds: seeds, stages: [.text, .denoising, .decoding])))
        var renders: [Engine.Render] = []
        for (n, seed) in seeds.enumerated() {
            let folder = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-movie-\(UUID().uuidString)")
            try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: folder) }
            let path = folder.appendingPathComponent("movie.mp4").path
            // The movie opened on the sound, decoded first, its frames then appended as they leave the decoder.
            var movie: Movie?, poster: [Float]?
            let made: Made
            do {
                made = try render(request.prompt, width: width, height: height, frames: frames, seed: seed, model: model, image: n,
                                  cancellation: cancellation, emit: emit,
                                  sound: { movie = try Movie(path: path, width: width, height: height, framesPerSecond: framesPerSecond, sound: $0) }
                ) { f, frame in
                    if f == 0 { poster = frame }
                    try await movie!.append(frame)
                }
                try blocking { [movie] () async throws in try await movie!.finish() }
            } catch { movie?.cancel(); throw error }
            guard let data = FileManager.default.contents(atPath: path), let poster else { throw EngineError.videoWriteFailed(file: path) }
            var render = Engine.Render(
                model: model.chain.denoising.model, prompt: request.prompt, seed: seed, steps: admitted.steps, loras: [],
                image: ImageRGB(pixels: poster.map { 2 * $0 - 1 }, height: height, width: width),
                evaluations: admitted.plan.evaluations, startStep: 0, startSigma: 1, timings: made.timings,
                footprints: Engine.Footprints(), tokens: made.tokens, modelName: model.card.name, isImportedModel: model.card.isImported)
            render.movie = Movie.File(data: data, frames: frames, framesPerSecond: framesPerSecond)
            emit(.image(index: n, render))
            renders.append(render)
        }
        return renders
    }
}
