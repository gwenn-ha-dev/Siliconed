import Foundation
import Measurement
import SiliCore

/// **A video and its sound, from the DiT's latents to the movie**, drawn from the model's manifest and its pipeline: how
/// long it is (`ModelManifest.Video`), the latents that make it, its two decoders (`GraphSound`, `GraphClips`) and the
/// file they are written in (`Movie`). Nothing in it names a model.
///
///     latent ─┬─ the sound's rows [channels · n, C] ─ laid [channels, C, n] ─▶ ┌ the sound's decoder ┐ ─ waveforms ─┐
///             └─ the video [C, F, h, w] ─▶ ┌ the video's decoder, clip by clip ┐ ─ frame by frame ──────────────────┴▶ Movie
///
/// **One decoder held at a time**, the sound's first: a movie takes its sound whole before its first frame, and the
/// video's decoder, the larger, then opens on what the sound's gave back.
package struct GraphFilm: Sendable {
    package let vae: GraphVAE, sound: GraphSound
    /// The frames, and how many a second.
    package let frames: Int, rate: Int
    /// The latent frames that decode to `frames`, and the sound's latents a channel for as long, rounded half to even
    /// (`audio_latent_num_frames`).
    package let latentFrames: Int, latents: Int

    package init(_ video: VideoLength, _ manifest: ModelManifest, pipeline: PublishedPipeline, vae: GraphVAE) throws {
        let sound = try GraphSound(manifest, pipeline: pipeline)
        guard let latentFrames = vae.geometry.latentFrames(of: video.frames) else {
            throw ProgramError("\(manifest.family): \(video.frames) frames, no length its VAE decodes")
        }
        let latents = Double(video.frames) / Double(video.rate) * (Double(sound.sound.rate) / Double(sound.hop))
        (self.vae, self.sound, frames, rate) = (vae, sound, video.frames, video.rate)
        (self.latentFrames, self.latents) = (latentFrames, Int(latents.rounded(.toNearestOrEven)))
    }

    /// The video's values for a latent of `height` × `width` cells of its space, and the sound's.
    package func values(height: Int, width: Int) -> (video: Int, sound: Int) {
        (vae.space.channels * latentFrames * height * width, sound.sound.channels * latents * sound.sound.mean.count)
    }

    /// The files of its two decoders, and the format its movie is written in.
    package struct Source: Sendable {
        package let video: String, sound: String, format: Movie.Format
        package init(video: String, sound: String, format: Movie.Format) { (self.video, self.sound, self.format) = (video, sound, format) }
    }

    /// What a render judged: both decoders, the picture's sides in pixels.
    package struct Admitted: Sendable {
        let film: GraphFilm, source: Source, clips: GraphClips.Admitted
        let height: Int, width: Int, budget: Int
    }

    /// **Whether both decoders hold under `budget`**, each alone, for a latent of `latentHeight` × `latentWidth` cells,
    /// nothing allocated: `OverBudget` otherwise. The video's over what its movie and the sound hold beside it.
    package func admit(_ source: Source, latentHeight: Int, latentWidth: Int, budget: Int) throws -> Admitted {
        let (h, w) = (latentHeight * vae.space.factor, latentWidth * vae.space.factor)
        try sound.admit(path: source.sound, latents: latents, budget: budget)
        let samples = 4 * sound.sound.channels * latents * sound.hop
        let clips = try vae.admitClips(path: source.video, height: h, width: w, budget: budget, pending: Movie.held(width: w, height: h) + samples)
        return Admitted(film: self, source: source, clips: clips, height: h, width: w, budget: budget)
    }

    /// What both decoders would specialize, nothing allocated.
    package func prepare(_ source: Source, latentHeight: Int, latentWidth: Int, budget: Int) throws -> [Preparation] {
        try sound.prepare(path: source.sound, latents: latents, budget: budget)
            + vae.prepareClips(path: source.video, height: latentHeight * vae.space.factor, width: latentWidth * vae.space.factor, budget: budget)
    }

    /// **The sound's rows `[channels · n, C]`, channel after channel, as its decoder reads them**: `[channels, C, n]`.
    package static func laid(_ rows: ArraySlice<Float>, channels: Int, width: Int) -> [Float] {
        let part = rows.count / channels
        return (0..<channels).flatMap { c in
            let at = rows.startIndex + c * part
            return Latent.planes(tokens: Array(rows[at..<(at + part)]), channels: width)
        }
    }
}

/// **A video's decoder as a render runs it** (`GraphFilm`): opened with its sound's decoder, the video's opened once the
/// sound is made; both again for a batch's next video.
package final class GraphFilmDecoder {
    private let admitted: GraphFilm.Admitted
    private var sound: GraphSoundDecoder?

    private init(_ admitted: GraphFilm.Admitted, sound: GraphSoundDecoder) { (self.admitted, self.sound) = (admitted, sound) }

    package static func open(_ a: GraphFilm.Admitted) async throws -> GraphFilmDecoder {
        GraphFilmDecoder(a, sound: try await soundDecoder(a))
    }

    private static func soundDecoder(_ a: GraphFilm.Admitted) async throws -> GraphSoundDecoder {
        try await a.film.sound.open(path: a.source.sound, latents: a.film.latents, budget: a.budget)
    }

    /// **The latents to the movie**: its poster (the first frame, in [−1, 1]) and its file. `cancellation` read at every
    /// frame. `FiniteImage.Lost` where a frame or the sound is not finite, before it is written.
    package func decoded(_ latent: [Float], cancellation: Cancellation?) async throws -> Decoded {
        let a = admitted, film = a.film, cell = film.vae.space.factor
        let count = film.values(height: a.height / cell, width: a.width / cell)
        precondition(latent.count == count.video + count.sound, "a film's latents: \(latent.count) values for \(count)")
        let heard = try await waveforms(latent[count.video...])
        try cancellation.check()
        return try await written(Array(latent[..<count.video]), sound: heard, cancellation: cancellation)
    }

    /// The sound's rows to its waveforms, its decoder let go.
    private func waveforms(_ rows: ArraySlice<Float>) async throws -> Movie.Sound {
        let film = admitted.film, track = film.sound.sound
        let decoder: GraphSoundDecoder
        if let sound { decoder = sound } else { decoder = try await Self.soundDecoder(admitted) }
        sound = nil
        var samples: [Float] = []
        do {
            try await decoder.waveforms(GraphFilm.laid(rows, channels: track.channels, width: track.mean.count)) { samples = Array($0) }
        } catch {
            await decoder.close()
            throw error
        }
        await decoder.close()
        try FiniteImage.judge(samples)
        return Movie.Sound(samples: samples, channels: track.channels, rate: track.rate)
    }

    /// The video's frames, each into the movie as it is final. Its decoder opens after what is still closing (the DiT's
    /// session, closed by a task of its own: `RenderLoop`).
    private func written(_ latent: [Float], sound: Movie.Sound, cancellation: Cancellation?) async throws -> Decoded {
        let a = admitted, film = a.film, format = a.source.format
        let ahead = SiliCore.Stage.Ahead()
        ahead.open()
        let clips = try await SiliCore.Stage.$ahead.withValue(ahead) { try await GraphClips.open(a.clips) }
        let file = Scratch.file(format.fileExtension)
        defer { try? FileManager.default.removeItem(at: file) }
        var movie: Movie?, poster: [Float] = []
        do {
            let m = try Movie(path: file.path, width: a.width, height: a.height, framesPerSecond: film.rate, format: format, sound: sound)
            movie = m
            try await clips.frames(latent, count: film.latentFrames) { index, frame in
                try cancellation.check()
                if index == 0 { poster = frame.map { 2 * $0 - 1 } }
                try await m.append(frame)
            }
            await clips.close()
            try await m.finish()
        } catch {
            movie?.cancel()
            await clips.close()
            throw error
        }
        let data = try Data(contentsOf: file)
        return Decoded(pixels: poster, movie: Movie.File(data: data, frames: film.frames, framesPerSecond: film.rate, format: format, sound: sound.wav))
    }
}

/// **The decoder of a render drawn from its manifest**: a picture's, or a video's with its sound.
package enum ManifestDecoder: RenderDecoder {
    case picture(GraphVAEDecoder), film(GraphFilmDecoder)

    package enum Admitted: Sendable { case picture(GraphVAEDecoder.Admitted), film(GraphFilm.Admitted) }

    package static func open(_ admitted: Admitted) async throws -> ManifestDecoder {
        switch admitted {
        case .picture(let a): .picture(try await GraphVAEDecoder.open(a))
        case .film(let a): .film(try await GraphFilmDecoder.open(a))
        }
    }

    package var narrowed: Bool { if case .picture(let d) = self { d.narrowed } else { false } }

    package func decoded(_ latent: [Float], cancellation: Cancellation?) async throws -> Decoded {
        switch self {
        case .picture(let d): try await d.decoded(latent, cancellation: cancellation)
        case .film(let d): try await d.decoded(latent, cancellation: cancellation)
        }
    }
}
