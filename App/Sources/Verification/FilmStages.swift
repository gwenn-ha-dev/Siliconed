import Foundation
import SiliCore
import SiliconedKit

// **A video's sound and its movie, from its manifest and its graphs** — `silicheck <family> audio|movie`. Its
// frames are the VAE's check (`GraphStages.vae`), whose latent the movie is made from.

extension GraphStages {
    // MARK: - The sound

    static func audio(_ family: Family) -> CheckedStage? {
        guard let check = family.traits.manifest.checks?.audio else { return nil }
        return CheckedStage(
            model: family.rawValue, name: "audio",
            proves: "the soundtrack's decoder drawn from its graph, normalized as its pipeline does, on the reference's latent of a whole clip: every sample of each channel",
            oracle: check.oracle, weights: ["audio VAE"],
            rule: "per channel, at the fp64 witness: no further from it than the publisher's own fp32 (its pipelines decode the sound in f32), + 25 %"
        ) { invocation in
            let report = Report(title: "\(family.rawValue) audio")
            let manifest = family.traits.manifest
            let (latent, reference) = try soundLatent(check, invocation)
            let witness = try invocation.goldens.open(check.witness + ".safetensors")
            guard let expected = reference.float32(check.waveforms) else { throw Skip("\(reference.path): no \(check.waveforms)") }
            let sound = try GraphSound(manifest, pipeline: PublishedPipeline.shipped(manifest.pipeline))
            let decoder = try await sound.open(path: try soundFile(manifest), latents: latent.shape[2], budget: MemoryBudget.machineCeiling())
            print("\(family.rawValue) audio: " + decoder.described)
            var heard: [Float] = []
            do { try await decoder.waveforms(latent.values) { heard = Array($0) } } catch { await decoder.close(); throw error }
            await decoder.close()
            report.add(Judge.planes("waveforms", engine: heard, oracle: expected, witness: witness.float32(check.waveforms), planes: sound.sound.channels))
            return report
        }
    }

    // MARK: - The movie

    static func movie(_ family: Family) -> CheckedStage? {
        let manifest = family.traits.manifest
        guard let check = manifest.checks?.movie, let video = manifest.checks?.vae, let audio = manifest.checks?.audio else { return nil }
        return CheckedStage(
            model: family.rawValue, name: "movie",
            proves: "the movie a render writes (GraphFilm: the sound decoded, then the video's frames one at a time into the file) from the references' own latents, the sound's cut to the frames' length: what a player reads back",
            sizes: video.sizes, options: ["--movie"], oracle: check.oracle, weights: ["VAE", "audio VAE"],
            rule: "every frame at its size and rate and its whole sound in its file, the sound finite and not silent; the frames' PSNR against the reference's said and not judged (`vae` judges them); `--movie <path>` keeps the file"
        ) { invocation in
            let report = Report(title: "\(family.rawValue) movie \(invocation.size)")
            let reference = try invocation.goldens.open(sized(video.reference, invocation) + ".safetensors")
            guard let entry = reference.tensors[video.latent], let latent = reference.float32(video.latent),
                  let frames = reference.tensors[video.image], let expected = reference.float32(video.image) else {
                throw Skip("\(reference.path): \(video.latent) or \(video.image) missing")
            }
            guard let rate = manifest.interface.video?.rate else { throw ProgramError("\(family.rawValue) movie: no video in its manifest") }
            let pipeline = PublishedPipeline.shipped(manifest.pipeline), vae = try GraphVAE(manifest, pipeline: pipeline)
            let film = try GraphFilm(.init(frames: frames.shape[1], rate: rate), manifest, pipeline: pipeline, vae: vae)
            let (heard, _) = try soundLatent(audio, invocation)
            // The sound's latents the frames last, as the DiT's rows `[channels · n, C]`.
            let (channels, width, held) = (heard.shape[0], heard.shape[1], heard.shape[2])
            guard film.latentFrames == entry.shape[1], film.latents <= held else {
                throw Skip("\(film.latentFrames) latent frames and \(film.latents) latents of sound for \(entry.shape[1]) and \(held)")
            }
            var rows: [Float] = []
            for c in 0..<channels { for n in 0..<film.latents { for i in 0..<width { rows.append(heard.values[(c * width + i) * held + n]) } } }
            let source = GraphFilm.Source(video: try Library.processWide.map(family.judged(.vae, in: family.stacks[0])), sound: try soundFile(manifest), format: .hevc)
            let admitted = try film.admit(source, latentHeight: entry.shape[2] / vae.grid, latentWidth: entry.shape[3] / vae.grid, budget: MemoryBudget.machineCeiling())
            let decoded = try await GraphFilmDecoder.open(admitted).decoded(Array(latent) + rows, cancellation: nil)
            if let path = invocation.extras["--movie"], let movie = decoded.movie { try movie.data.write(to: URL(fileURLWithPath: path)) }
            // The reference's frames are in [0, 1].
            try await FilmReading.judge(decoded.movie, expected.map { 2 * $0 - 1 }, width: invocation.width, height: invocation.height,
                                        sound: [channels, film.latents * film.sound.hop], report)
            return report
        }
    }

    /// The reference's latent of the sound, `[channels, C, n]`, and its file.
    private static func soundLatent(_ check: ModelManifest.SoundCheck, _ invocation: Invocation) throws -> (latent: (shape: [Int], values: [Float]), SafeTensors) {
        let reference = try invocation.goldens.open(check.reference + ".safetensors")
        guard let entry = reference.tensors[check.latent], entry.shape.count == 3, let values = reference.float32(check.latent) else {
            throw Skip("\(reference.path): no \(check.latent) of a sound")
        }
        return ((entry.shape, Array(values)), reference)
    }

    /// The sound's weights in the installed library.
    private static func soundFile(_ manifest: ModelManifest) throws -> String {
        guard let sound = manifest.sound else { throw ProgramError("\(manifest.family): no sound in its manifest") }
        return Library.processWide.map(sound.at)
    }
}

/// **A video's latent `[C, count, h, w]` through its VAE in clips** (`GraphClips`), as its film decodes it: its frames
/// `[3, frames, H, W]` in [0, 1] before the 8-bit rounding, judged under the machine's B.
func graphFrames(_ latent: [Float], count: Int, height h: Int, width w: Int, vae: GraphVAE, path: String) async throws -> [Float] {
    let (height, width) = (h * vae.cell, w * vae.cell), area = height * width
    guard let frames = vae.geometry.frames(latentFrames: count) else { throw Skip("\(count) latent frames: no length of clips") }
    let decoder = try await GraphClips.open(try vae.admitClips(path: path, height: height, width: width, budget: MemoryBudget.machineCeiling()))
    print("vae: " + decoder.described)
    var out = [Float](repeating: .nan, count: 3 * frames * area)
    do {
        try await decoder.frames(latent, count: count) { f, frame in
            for c in 0..<3 { for i in 0..<area { out[(c * frames + f) * area + i] = frame[c * area + i] } }
        }
    } catch {
        await decoder.close()
        throw error
    }
    await decoder.close()
    return out
}
