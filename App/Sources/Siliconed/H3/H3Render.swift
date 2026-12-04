import Foundation
import SiliCore

/// **MiniMax H3's render, text to video and sound** (t2va), **or from a first and/or a last frame** (fl2va): the modular pipeline of
/// diffusers 0.43 (`MiniMaxH3` blocks, the turbo's DiT in it as Wuli's `run_fl2va.py` sets it) in four stages, the
/// sampler Siliconed's own (`RenderLoop`).
///
///     prompt ─ tokenizer, no template ─ ids [T] ─▶ ┌ encoder (Qwen3-VL-32B to layer 50) ┐ ─ hidden [T, 5120]  once a batch
///     keyframes ─ `<Picture i>: ` + vision block each, before the prompt ─▶ ┌ tower (32B) ┐ ─ rows at the slots ─ the encoder
///     keyframes ─▶ ┌ video VAE's encoder, one frame each ┐ ─ conditions [24, 1, h, w] ─ noised by each seed ─ held by the DiT
///     hidden ─▶ ┌ refiner ┐ ─▶ ┌ DiT session ┐ ─ two velocities ─ two Euler walks (CPU) ─▶ ×8                   per video
///     audio rows [2A, 32] ─▶ [2, 32, A] ─▶ ┌ audio VAE's decoder, f32 ┐ ─ waveforms [2, 800 A] ─ the movie's sound
///     video latent [24, F, h, w] ─▶ ┌ video VAE's decoder, clips of 7, tiles of 256 px ┐ ─ frames, one at a time ─ the movie
///
/// What a port by analogy would miss:
///
///   - **Two streams, two schedules, one evaluation** (`RenderParts.streams`): the video's σ (shift 12) and the audio's
///     (shift 3) step together, each stream walked on its own; the DiT reads each stream's t at its point of the curve.
///   - **The scheduler's blend is the Euler step**: `r · x + (1 − r)(x + σ · v)` with r = σ' / σ is `x + (σ − σ') · v`,
///     the solver's `x += (σ' − σ) · d` for `d = −v` — not to the bit: on the reference's own velocities (768 × 512, 22
///     frames) 4.8e-7 at worst on the video, 2.4e-7 on the sound, where the blend as torch rounds it gives 0 (27/11).
///   - **The noise is one generator's**: each keyframe's `randn(1, 24, 1, h, w)` first, in packed order
///     (`MiniMaxH3PrepareConditionLatentsStep`), then `randn(1, 24, F, h, w)`, then `randn(2A, 32)`
///     (`MiniMaxH3PrepareLatentsStep`): the frames' rows are noised by each seed (`RenderParts.begin`), the walk never
///     touches them.
///   - **The keyframes are the request's starting and last images, fitted to the canvas** (`Request.image`,
///     `Request.lastImage`: filled and centred, then scaled). The pipeline stretches the first it is given
///     (`VaeImageProcessor.resize`) and cover-crops a second as the request does (rounded, centred by `(src − w) // 2`):
///     the same where the image has the canvas's proportions. The filter differs too: vImage's high-quality resampling
///     (`ImageRGB.fitted`), not PIL's Lanczos — a fraction of a level on a picture, not judged.
///   - **A last frame alone is `<Picture 1>`**, anchored last; with a first frame, `<Picture 2>` (`MiniMaxH3ResizeStep`).
///   - **The render's grid is the DiT's, a cell of 32 px** (`LatentSpace.h3`); the latent is the VAE's `[24, F, H/16,
///     W/16]` then the audio's rows, in that order, as the DiT reads them.
///   - **The frames leave one at a time** (`H3VAEDecoder.frames`), never the whole video: 124 frames of 896 × 512 are
///     680 MB of floats.
package enum H3Render {
    /// A request's latent sizes: `frames` = 17n + 5 at 24 a second, `latentFrames` = 5n + 2, the latent's 16 px a cell,
    /// `audio` latents a channel (`H3AudioDecoder.latents`).
    package struct Shape: Equatable, Sendable {
        package let frames, latentFrames, latentHeight, latentWidth, audio: Int

        package init(width: Int, height: Int, frames: Int) throws {
            guard frames >= 22, (frames - 5) % 17 == 0 else { throw ProgramError("h3: \(frames) frames, the pipeline takes 17n + 5 (124 for 5 s)") }
            guard width % 32 == 0, height % 32 == 0 else { throw ProgramError("h3: \(width) × \(height), the sides are multiples of 32") }
            (self.frames, latentFrames, latentHeight, latentWidth) = (frames, 5 * ((frames - 5) / 17) + 2, height / 16, width / 16)
            audio = H3AudioDecoder.latents(frames: frames)
        }

        package var videoValues: Int { H3Session.channels * latentFrames * latentHeight * latentWidth }
        package var audioValues: Int { 2 * audio * H3Session.audioChannels }
    }

    /// **The seed's noise as the pipeline draws it**: each keyframe's condition noise `[24, 1, h, w]` first, one draw a
    /// keyframe in packed order (`MiniMaxH3PrepareConditionLatentsStep`, before the generated rows'), then the video's
    /// `[24, F, h, w]` (planar, the VAE's), then from the same generator the audio's rows `[2A, 32]`.
    package static func noise(seed: UInt64, _ shape: Shape, keyframes: Int = 0) -> (conditions: [[Float]], video: [Float], audio: [Float]) {
        var generator = TorchNoise(seed: seed)
        var conditions = [[Float]](repeating: [Float](repeating: 0, count: H3Session.channels * shape.latentHeight * shape.latentWidth), count: keyframes)
        var video = [Float](repeating: 0, count: shape.videoValues), audio = [Float](repeating: 0, count: shape.audioValues)
        for k in conditions.indices { conditions[k].withUnsafeMutableBufferPointer { generator.fill($0.baseAddress!, count: $0.count) } }
        video.withUnsafeMutableBufferPointer { generator.fill($0.baseAddress!, count: $0.count) }
        audio.withUnsafeMutableBufferPointer { generator.fill($0.baseAddress!, count: $0.count) }
        return (conditions, video, audio)
    }

    /// **5 s at 24 frames a second**, the shortest the pipeline takes and the one length of the minimum (27/11).
    package static let frames = 124, framesPerSecond = 24

    /// **MiniMax H3's part of the render** (`RenderLoop`): the prompt's tokens, Qwen3-VL-32B's hidden_states[50] (kept by
    /// `RenderCache`), the DiT on its two streams, the movie's decoder.
    struct Parts: RenderParts {
        typealias Decoder = H3Decoder
        typealias Inputs = RenderInputs<H3TextModule, H3DenoisingModule, H3KeyframeModule, H3DecodingModule>
        private let inputs: Inputs
        private let shape: Shape
        /// The keyframes in packed order, `[first?, last?]`, and their anchors.
        private let keyframes: [(image: ImageRGB, encoding: H3KeyframeModule)]
        private let anchors: [H3Anchor]
        private var ids: [Int] = [], hidden: HostTensor?
        /// The keyframes' presentation to the encoder, and their condition latents `[24, 1, h, w]` (`MiniMaxH3VAEEncoder`).
        private var presentation: MiniMaxH3Text.Presentation?, conditions: [[Float]] = []

        init(_ request: Request, _ admitted: Admission, model: Model) throws {
            inputs = try RenderInputs(request, admitted, model: model)
            shape = try Shape(width: request.width, height: request.height, frames: H3Render.frames)
            let held = [(H3Anchor.first, inputs.start), (.last, inputs.last)].compactMap { a, k in k.map { (a, $0) } }
            (anchors, keyframes) = (held.map(\.0), held.map(\.1))
        }

        var encodes: Bool { !keyframes.isEmpty }
        var decoderPath: String { inputs.decoding.path }

        /// The prompt's tokens, after each keyframe's label and vision block (`text`).
        mutating func tokens() throws -> Int {
            (ids, presentation) = try Self.text(inputs.request.prompt, keyframes: keyframes.count, width: inputs.request.width,
                                                height: inputs.request.height, tokenizer: try Tokenizer(directory: inputs.text.tokenizer))
            return ids.count
        }

        static func admit(_ outline: RequestOutline, model: Model) throws {
            _ = try text(outline.prompt, keyframes: [outline.start, outline.last].compactMap { $0 }.count, width: outline.width,
                         height: outline.height, tokenizer: try Tokenizer(directory: Inputs.text(of: model).tokenizer))
        }

        /// The identifiers, and the keyframes' presentation when there are some: each keyframe is on the canvas already
        /// (`Request.image`), its grid the canvas's in patches of 16, as `pixels` will count it.
        static func text(_ prompt: String, keyframes: Int, width: Int, height: Int,
                         tokenizer: Tokenizer) throws -> (ids: [Int], presentation: MiniMaxH3Text.Presentation?) {
            guard keyframes > 0 else { return (try MiniMaxH3Text.admitted(prompt, tokenizer: tokenizer), nil) }
            let grid = Qwen3VLImages.grid(height: height, width: width)
            let p = try MiniMaxH3Text.presented(prompt, grids: [(height: Int, width: Int)](repeating: grid, count: keyframes),
                                                label: .bracketed, tokenizer: tokenizer)
            return (p.ids, p)
        }

        mutating func encode(ahead: Stage.Ahead?) async throws -> Bool {
            let (ids, map, presentation) = (ids, inputs.text.map, presentation)
            let pictures = try keyframes.map { try Qwen3VLImages.pixels($0.image.rgb8) }
            var key = RenderCache.Key("H3Render.encode")
            try key.file(map)
            key.integers(ids)
            for picture in pictures {
                key.integers([picture.gridHeight, picture.gridWidth])
                key.floats(picture.values)
            }
            let (hidden, cached) = try await RenderCache.conditioning(key, of: inputs.model) {
                guard let presentation else { return try await MiniMaxH3Text.hidden(ids, map: map) }
                guard let hidden = try await MiniMaxH3Text.states(presentation, pictures: pictures, map: map)["hidden"] else {
                    throw ProgramError("h3: the encoder gave no hidden state")
                }
                return hidden
            }
            self.hidden = hidden
            return cached
        }

        /// The keyframes' condition latents, kept for the DiT (`begin`): no latent to start from.
        mutating func image(ahead: Stage.Ahead?) async throws -> Latent? {
            guard let path = keyframes.first?.encoding.path else { return nil }
            ahead?.next()
            let (rgb, height, width) = (keyframes.map(\.image.rgb8.bytes), inputs.request.height, inputs.request.width)
            conditions = try await MiniMaxH3VAEEncoder.conditions(rgb: rgb, height: height, width: width, path: path, budget: MemoryBudget.machineCeiling())
            return nil
        }

        /// An image's keyframes noised by its seed's first draws, before the video's noise (`H3Render.noise`).
        func begin(_ dit: any RenderDenoiser, seed: UInt64) async throws {
            guard !conditions.isEmpty else { return }
            // The DiT `denoiser` opened: H3's own, never another's — its conditions would go unwritten without a word.
            guard let denoiser = dit as? H3Denoiser else { preconditionFailure("h3: the keyframes for another DiT") }
            let noise = H3Render.noise(seed: seed, shape, keyframes: conditions.count).conditions
            try await denoiser.hold(zip(conditions, noise).map { MiniMaxH3Block.noised($0, noise: $1) })
        }

        /// Its text refined before its DiT opens, their stages one after the other.
        var opensAhead: Bool { false }

        func admitDenoiser(height: Int, width: Int, pending: Int) async throws -> Arithmetic.Admitted {
            let geometry = H3Session.Geometry(frames: shape.latentFrames, latentHeight: shape.latentHeight, latentWidth: shape.latentWidth,
                                              audio: shape.audio, text: ids.count, anchors: anchors, pictures: presentation?.blocks ?? [])
            return try await H3Session.admit(file: try MapWeights.dit(inputs.denoising.map, marker: H3Session.marker), geometry: geometry,
                                       loras: inputs.loras, budget: MemoryBudget.machineCeiling(), pending: pending)
        }

        func denoiser(_ judged: Arithmetic.Admitted, height: Int, width: Int, pending: Int) async throws -> any RenderDenoiser {
            guard let hidden else { preconditionFailure("the text before the DiT") }
            return try await H3Denoiser(map: inputs.denoising.map, hidden: hidden, frames: shape.latentFrames, latentHeight: shape.latentHeight,
                                  latentWidth: shape.latentWidth, audio: shape.audio, anchors: anchors, pictures: presentation?.blocks ?? [],
                                  loras: inputs.loras, pending: pending, admitted: judged)
        }

        /// The refined text given as the DiT opened (`H3Denoiser`).
        func give(_ dit: any RenderDenoiser) throws {}

        /// The video's latent on its σ, then the audio's rows on theirs.
        func streams(_ space: LatentSpace, height: Int, width: Int, schedule: [Float]) -> [LatentStream] {
            [LatentStream(count: shape.videoValues, schedule: H3DenoisingModule.schedule),
             LatentStream(count: shape.audioValues, schedule: H3DenoisingModule.audioSchedule)]
        }

        func noise(_ space: LatentSpace, height: Int, width: Int, seed: UInt64) -> [Float] {
            let noise = H3Render.noise(seed: seed, shape, keyframes: keyframes.count)
            return noise.video + noise.audio
        }

        func prepare(height: Int, width: Int) throws -> [Preparation] {
            let file = try MapWeights.dit(inputs.denoising.map, marker: H3Session.marker)
            let geometry = H3Session.Geometry(frames: shape.latentFrames, latentHeight: shape.latentHeight, latentWidth: shape.latentWidth,
                                              audio: shape.audio, text: ids.count, anchors: anchors, pictures: presentation?.blocks ?? [])
            // The keyframes' tower on each one's grid, as `encode` gives it its pixels.
            let towers = keyframes.map { Qwen3VLImages.fittedGrid(height: $0.image.height, width: $0.image.width) }
            return try Qwen3VLVision.prepare(grids: towers, config: .thirtyTwoB, prefix: "visual.", map: inputs.text.map)
                + Qwen3Encoder(config: .miniMaxH3, path: inputs.text.map).prepare(tokens: ids.count)
                + (keyframes.first.map { try MiniMaxH3VAEEncoder.prepare(path: $0.encoding.path, budget: MemoryBudget.machineCeiling()) } ?? [])
                + MiniMaxH3Refiner.prepare(rows: ids.count, file: file, loras: inputs.loras, on: .h3)
                + H3Session.prepare(file: file, geometry: geometry, loras: inputs.loras, budget: MemoryBudget.machineCeiling())
        }

        /// Judged before the text, as the VAEs are: the keyframes' encoder too, which opens after the 32B encoder — a refusal
        /// of it there would come minutes late on a small Mac.
        func admitDecoder(height: Int, width: Int, budget: Int) throws -> H3Decoder.Admitted {
            if let path = keyframes.first?.encoding.path { try MiniMaxH3VAEEncoder.admit(path: path, budget: budget) }
            return try H3Decoder.admit(video: inputs.decoding.path, audio: inputs.decoding.audio, shape: shape,
                                       format: inputs.request.videoFormat, budget: budget)
        }

        func prepareDecoder(height: Int, width: Int, budget: Int) throws -> [Preparation] {
            try H3Decoder.prepare(video: inputs.decoding.path, audio: inputs.decoding.audio, shape: shape, budget: budget)
        }
    }
}

extension H3Denoiser: BlockDenoiser {
    /// **`−v` on both streams**, the step that σ is in the video's published schedule (the audio's step is the same
    /// index): the solver's `x += (σᵢ₊₁ − σᵢ) · d` is the scheduler's blend (`H3Render`). No Detail, Euler alone.
    package func derivative(_ latent: [Float], sigma: Float, solver: Solver, first: Bool) async throws -> [Float] {
        guard let step = H3DenoisingModule.schedule.dropLast().firstIndex(of: sigma) else {
            throw ProgramError("h3: σ \(sigma) is not a step of the published schedule")
        }
        // The latent read where it is, the velocities negated in their own storage: no copy of a step's latent outside the plan.
        try await evaluate(latent, step: step, taps: nil)
        return negated()
    }
}

/// **MiniMax H3's decoder as a render opens it** (`RenderLoop`): judged before the DiT, both VAEs; the sound decoded
/// first (a movie takes it whole before its first frame), then the frames, each appended to the movie as it leaves the
/// video's decoder. **One VAE at a time**, as each was judged alone over the floor the render gives back: the audio's
/// (P ≈ 504 MiB) opened beside the DiT's last evaluation where B holds both, let go before the video's opens.
package final class H3Decoder: RenderDecoder {
    package struct Admitted: Sendable {
        let video, audio: String
        let shape: H3Render.Shape
        let format: Movie.Format
        let budget: Int
    }

    /// **A check's tap**: each frame as the video's decoder gives it, `[3, H, W]` in [0, 1] before the movie's 8-bit
    /// encoding — what `check h3 render` judges. Set by the check alone, before its render.
    nonisolated(unsafe) package static var frames: ((Int, [Float]) -> Void)?

    private let admitted: Admitted
    /// The audio's decoder opened with the session, taken by the first movie; the next ones open their own.
    private var audio: H3AudioDecoder?

    private init(_ admitted: Admitted, audio: H3AudioDecoder) { (self.admitted, self.audio) = (admitted, audio) }
    /// The audio's decoder no movie took (the render failed or stopped before its decoding): closed all the same, by a
    /// task of its own — a `deinit` does not wait.
    deinit { if let audio { let held = UncheckedSendable(audio); Task { await held.value.close() } } }

    /// Whether both VAEs hold under `budget`, each alone over the floor the render gives back.
    static func admit(video: String, audio: String, shape: H3Render.Shape, format: Movie.Format, budget: Int) throws -> Admitted {
        try H3AudioDecoder.admit(path: audio, latents: shape.audio, budget: budget)
        try H3VAEDecoder.admit(path: video, latentHeight: shape.latentHeight, latentWidth: shape.latentWidth, budget: budget,
                               pending: Movie.held(width: 16 * shape.latentWidth, height: 16 * shape.latentHeight))
        return Admitted(video: video, audio: audio, shape: shape, format: format, budget: budget)
    }

    static func prepare(video: String, audio: String, shape: H3Render.Shape, budget: Int) throws -> [Preparation] {
        try H3AudioDecoder.prepare(path: audio, latents: shape.audio, budget: budget) + H3VAEDecoder.prepare(path: video, latentHeight: shape.latentHeight, latentWidth: shape.latentWidth, budget: budget)
    }

    package static func open(_ a: Admitted) async throws -> H3Decoder {
        H3Decoder(a, audio: try await H3AudioDecoder.open(path: a.audio, latents: a.shape.audio, budget: a.budget))
    }

    /// **The DiT's latent — the video's `[24, F, h, w]`, then the audio's rows `[2A, 32]` — to its movie**, the first
    /// frame as the picture.
    package func decoded(_ latent: [Float], cancellation: Cancellation?) async throws -> Decoded {
        let (shape, a) = (admitted.shape, admitted)
        precondition(latent.count == shape.videoValues + shape.audioValues, "h3: \(latent.count) values for the video and its sound")
        // `MiniMaxH3AfterDenoiseStep`: the audio's rows channel-major `[2, A, 32]`, each channel transposed to `[32, A]`.
        let (n, c, at) = (shape.audio, H3Session.audioChannels, shape.videoValues)
        var rows = [Float](repeating: 0, count: shape.audioValues)
        for ch in 0..<2 { for i in 0..<n { for k in 0..<c { rows[(ch * c + k) * n + i] = latent[at + (ch * n + i) * c + k] } } }
        let decoder: H3AudioDecoder
        if let held = audio { decoder = held; audio = nil } else {
            decoder = try await H3AudioDecoder.open(path: a.audio, latents: n, budget: a.budget)
        }
        var samples: [Float] = []
        do {
            defer { await decoder.close() }
            try await decoder.waveforms(rows) { samples = Array($0) }
        }
        let sound = Movie.Sound(samples: samples, channels: H3AudioDecoder.channels, rate: H3AudioDecoder.sampleRate)
        try cancellation.check()

        // The movie in a folder of its own, removed after: its bytes go back in the render.
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-movie-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let path = folder.appendingPathComponent("movie." + a.format.fileExtension).path
        let (width, height) = (16 * shape.latentWidth, 16 * shape.latentHeight)
        var poster: [Float]?
        do {
            // The movie made once the decoder's plan counted it whole (`Movie.held`), its buffers born as frames go in.
            let video = try await H3VAEDecoder.open(path: a.video, latentHeight: shape.latentHeight, latentWidth: shape.latentWidth, budget: a.budget,
                                                    pending: Movie.held(width: width, height: height))
            defer { await video.close() }
            let movie = try Movie(path: path, width: width, height: height, framesPerSecond: H3Render.framesPerSecond,
                                  format: a.format, sound: sound)
            do {
                let tap = Self.frames
                try await video.frames(Array(latent[..<at]), count: shape.latentFrames) { f, frame in
                    try cancellation.check()
                    tap?(f, frame)
                    if f == 0 { poster = frame }
                    try await movie.append(frame)
                }
                try await movie.finish()
            } catch { movie.cancel(); throw error }
        }
        guard let data = FileManager.default.contents(atPath: path), let poster else { throw EngineError.videoWriteFailed(file: path) }
        return Decoded(pixels: poster.map { 2 * $0 - 1 }, movie: Movie.File(data: data, frames: shape.frames, framesPerSecond: H3Render.framesPerSecond,
                                                                              format: a.format, sound: sound.wav))
    }
}
