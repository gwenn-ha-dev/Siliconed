import Foundation
import Metal
import SiliCore

/// **A soundtrack's decoder drawn from its manifest and its pipeline** (a video's sound): the manifest's graph
/// (`ModelManifest.Sound`), run by the engine as it is traced (`GraphTraced`), the whole clip in one call at its latents;
/// its latent's normalization, its channels and its rate the pipeline's (`PublishedPipeline.Sound`). The graph takes the
/// latent `[channels, C, latents]` and gives the waveforms `[channels, 1, hop · latents]`, a channel of the sound a
/// row of its batch. Nothing in it names a model.
package struct GraphSound: Sendable {
    package let program: String
    package let name: String
    package let sound: PublishedPipeline.Sound
    /// The samples a latent gives, the graph's: its output's length over its input's.
    package let hop: Int

    package init(_ manifest: ModelManifest, pipeline: PublishedPipeline) throws {
        guard let decoder = manifest.sound else { throw ProgramError("\(manifest.family)'s manifest says no sound") }
        guard let sound = pipeline.sound else { throw ProgramError("\(pipeline.repo)'s pipeline was not traced to its sound") }
        (program, name, self.sound) = (decoder.decoder, decoder.name, sound)
        let latents = 4, traced = try GraphTraced(try PublishedGraph.named(program), sizes: Self.sizes(sound, latents: latents))
        let input = try traced.shape(traced.inputs[0]), output = try traced.shape(traced.outputs[0].value)
        guard input == [sound.channels, sound.mean.count, latents], output.count == 3, output[0] == sound.channels, output[1] == 1,
              output[2] % latents == 0 else {
            throw ProgramError("\(program): a sound of \(input) to \(output), its pipeline's \(sound.channels) channels of \(sound.mean.count)")
        }
        hop = output[2] / latents
    }

    private static func sizes(_ sound: PublishedPipeline.Sound, latents: Int) -> [String: Int] {
        ["channels": sound.channels, "latents": latents]
    }

    /// The graph at `latents` latents a channel, the weights at `path`.
    func traced(path: String, latents: Int) throws -> (GraphTraced, SafeTensors) {
        let file = try SafeTensors(path)
        return (try GraphTraced(try PublishedGraph.named(program), sizes: Self.sizes(sound, latents: latents), files: [file]), file)
    }

    /// **Whether the decoder of `latents` latents a channel holds under `budget`**, over the floor the process comes back
    /// to, nothing allocated: `OverBudget` otherwise.
    package func admit(path: String, latents: Int, budget: Int) throws {
        let (traced, file) = try traced(path: path, latents: latents)
        try SiliCore.Stage.admit(try traced.declaration(name), files: [file], budget: budget)
    }

    /// What `open` would specialize, nothing allocated.
    package func prepare(path: String, latents: Int, budget: Int) throws -> [Preparation] {
        let (traced, file) = try traced(path: path, latents: latents)
        return try SiliCore.Stage.prepare(try traced.declaration(name), files: [file], budget: budget)
    }

    /// **The decoder of `latents` latents a channel** from the file at `path`, its stage planned under `budget`.
    package func open(path: String, latents: Int, budget: Int) async throws -> GraphSoundDecoder {
        guard let device = MTLCreateSystemDefaultDevice() else { throw ProgramError("no Metal device") }
        let (traced, file) = try traced(path: path, latents: latents)
        let stage = try await SiliCore.Stage.open(device, try traced.declaration(name), files: [file], budget: budget)
        return GraphSoundDecoder(self, traced: traced, file: file, stage: stage, latents: latents)
    }
}

/// **A soundtrack's decoder, its stage open** (`GraphSound.open`): run once on the clip's final latent.
package final class GraphSoundDecoder: @unchecked Sendable {
    private let sound: GraphSound
    private let traced: GraphTraced
    private let file: SafeTensors
    package let stage: SiliCore.Stage
    private let latents: Int

    fileprivate init(_ sound: GraphSound, traced: GraphTraced, file: SafeTensors, stage: SiliCore.Stage, latents: Int) {
        (self.sound, self.traced, self.file, self.stage, self.latents) = (sound, traced, file, stage, latents)
    }

    package var described: String { stage.plan.line }

    /// **The final latent `[channels, C, n]`, as the pipeline lays it out for the decoder, to the channels' waveforms
    /// `[channels, hop · n]`**, handed to `sink`: normalized as the pipeline does (`PublishedPipeline.Sound.decoded`), then
    /// the graph.
    package func waveforms(_ latent: [Float], sink: (UnsafeBufferPointer<Float>) throws -> Void) async throws {
        let p = sound.sound, shape = [p.channels, p.mean.count, latents]
        precondition(latent.count == shape.reduce(1, *), "\(sound.program): \(latent.count) values for \(shape)")
        let z = HostTensor(element: "float32", shape: shape, real: p.decoded(latent).map(Double.init))
        let values = try await traced.run(stage, given: [traced.inputs[0]: z], files: [file])
        guard let y = values[traced.outputs[0].name] else { throw ProgramError("\(sound.program): no output") }
        try y.withUnsafeBufferPointer { try sink($0) }
    }

    /// Everything let go.
    package func close() async { await stage.close() }
}
