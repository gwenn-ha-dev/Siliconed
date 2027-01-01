import Foundation
import SiliCore

/// **A stage read from one file of the installation** (a DiT's map, a VAE's file): what a render drawn from its manifest
/// opens it by (`ManifestParts`).
package protocol FileModule: Sendable {
    var path: String { get }
}

/// **A render drawn from its model's manifest** (`RenderLoop`), the same for every model whose manifest says its text,
/// its VAE and its DiT, and whose pipeline its graphs were traced from:
///
///     prompt ─ the manifest's text (GraphText: its tokenizers, then its graphs in their order) ─ text [rows, width]   once a batch
///       (a graph beside the DiT, a fusion: after the cache, under the request's LoRAs, the DiT opened after it)
///     image ─ the VAE's encoder (GraphVAE, by the manifest) ─ latent                                                     once a batch
///     seed ─ noise ─ latent f32 ─▶ ┌ DiT (GraphDenoiser, by the manifest's graph) ┐ ─ velocity ─ step (CPU) ─▶ ×N      per image
///     latent ─ the pipeline's normalization, traced (CPU) ─▶ ┌ the VAE's decoder ┐ ─ pixels [3, H, W]                    per image
///
/// Guided (`Admission.guidance`), the pipeline's negative prompt (`Template.empty`) goes through the same text beside the
/// prompt, and the DiT runs both sides of a step (`GraphDenoiser`).
///
/// **An edit** (`Request.references`, or its workaround's black, where the manifest says the model reads them) adds, once
/// a batch:
///
///     references ─ the denoiser's copies (`ManifestDenoisingModule.copies`) ─┬─ the vision copy's patches ─▶ the text's
///                                                                            │   pictures, read with the prompt at their slots
///                                                                            └─ the VAE's copy, cut to its whole cells ─ the
///                                                                                VAE's encoder ─ tokens, or moments
///
/// A DiT whose manifest lays out a prefix (`GraphDiT.Prefix`) reads the text's rows that are not a picture's slots and
/// each reference's tokens at its slots, the target last; the prefix computed once a render, as the reference's K/V
/// cache does (`GraphDenoiser.Prompt.step`). One whose manifest lays its images on frames (`GraphDiT.Frames`) reads the
/// text's rows as they are, the image on its frame after them, and each reference on a frame of its own: its moments
/// sampled by each image's seed before the image's noise, cut to whole patches, noised to the pipeline's point and held
/// there every step (`PublishedPipeline.References`, `drawn`).
///
/// **A video** (`ModelManifest.Interface.video`): its latent and its sound's are two streams on one clock after the text
/// (`GraphDiT.Clock`), stepped together, each on its own schedule, then decoded into a movie (`GraphFilm`). Its first and
/// last images (`ModelManifest.Keyframes`) are read with the prompt as an edit's references are, and through the VAE's
/// encoder: each one's posterior sampled under the pipeline's own seed, once a batch, then noised by the seed's draws
/// before the video's (`GraphDiT.Clock.drawn`) and held there every step.
///
/// What the pipeline says, the render reads there: the σ of each walk, the time the DiT is told
/// (`PublishedPipeline.Schedule.told`), the velocity's sign (`PublishedPipeline.Guidance`), the latent's normalization
/// before the decoder (`PublishedPipeline.Latent`). A picture is one latent, one stream, the noise of `Latent.noise` (an
/// edit's on frames: drawn after its references' samples); the DiT opened beside the text's last stage, or the references' last
/// encoder, where memmax holds both (`RenderLoop`).
package struct ManifestParts: GraphParts {
    package typealias Decoder = ManifestDecoder

    private let request: Request, model: Model, admitted: Admission
    private let textModule: GraphTextModule, kind: GraphDiT.Kind, ditPath: String, space: LatentSpace
    package let vae: GraphVAE
    private let decoderPath: String
    /// The image to start from, beside its encoder's file.
    private let start: (image: ImageRGB, path: String)?
    /// An edit's references, each one's two copies (`ManifestDenoisingModule.copies`, the VAE's cut to its whole cells),
    /// and their encoder's file.
    private let references: [(vae: ImageRGB, vision: Qwen3VLImages.RGB8)], encoderPath: String?
    /// Each reference's latent grid, the DiT's (cut to whole patches where it lays them on frames).
    private let grids: [(height: Int, width: Int)]
    /// The pictures the text reads, the references' or the keyframes', and each one's vision grid, the text's slots.
    private let visions: [Qwen3VLImages.RGB8], visionGrids: [(height: Int, width: Int)]
    /// A video's length and decoders, and its files (`GraphFilm`).
    private let film: (GraphFilm, GraphFilm.Source)?
    /// A video's first and last images, in packed order, and what fixes their latents.
    private let keyframes: [(anchor: GraphDiT.Clock.Anchor, image: ImageRGB)], keyframe: (traced: PublishedPipeline.Keyframes, said: ModelManifest.Keyframes)?
    /// Where the references are their posterior's samples (`ModelManifest.References.Posterior`), and the t the pipeline
    /// holds them at.
    private let posterior: (said: ModelManifest.References.Posterior, traced: PublishedPipeline.References)?
    private let loras: LoRAStack
    private var text: GraphText?, context: FloatTensor?
    /// Guided, the negative prompt's text, and its encoding.
    private var negative: GraphText?, negativeContext: FloatTensor?
    /// The references' tokens, row-major, one after the other.
    private var referenceTokens: [Float] = []
    /// The references' moments `[2C, h, w]` (`GraphVAE.encoded`), sampled again for each seed (`drawn`).
    private var moments: [[Float]] = []
    /// The keyframes' clean latents, the same for every seed.
    private var clean: [[Float]] = []
    /// The noise `begin` drew with its conditions, for the `noise` asked next.
    private let handed = HandedNoise()

    package init(_ request: Request, _ admitted: Admission, model: Model) throws {
        let chain = model.chain
        guard let text = chain.text as? GraphTextModule, let dit = chain.denoising as? any FileModule,
              let decoding = chain.decoding as? any FileModule else { throw EngineError.notOnEngine(model: model.identifier) }
        let manifest = text.manifest, pipeline = chain.denoising.pipeline
        let encoderPath = (chain.encoding as? any FileModule)?.path
        let holds = chain.denoising.holdsStartImage
        if let image = request.image, !holds {
            guard let encoderPath else { throw EngineError.notOnEngine(model: model.identifier) }
            start = (image, encoderPath)
        } else {
            start = nil
        }
        kind = GraphDiT.Kind(manifest, pipeline: pipeline)
        let vae = try GraphVAE(manifest, pipeline: pipeline)
        let pictures = manifest.pictures(request.references, workaround: request.workaround)
        if pictures.isEmpty {
            (references, posterior) = ([], nil)
        } else {
            guard let d = chain.denoising as? ManifestDenoisingModule, d.readsReferences, encoderPath != nil else { throw EngineError.notOnEngine(model: model.identifier) }
            if let said = manifest.interface.references?.posterior {
                guard let traced = pipeline.references else { throw EngineError.notOnEngine(model: model.identifier) }
                posterior = (said, traced)
            } else {
                posterior = nil
            }
            guard kind.dit.prefix != nil || (kind.dit.frames != nil && posterior != nil) else { throw EngineError.notOnEngine(model: model.identifier) }
            references = try d.copies(pictures).map { (vae.cells($0.vae), $0.vision) }
        }
        let cell = vae.cell, patch = kind.dit.frames?.patch ?? 1
        grids = references.map { (height: $0.vae.height / cell / patch * patch, width: $0.vae.width / cell / patch * patch) }
        if let video = try manifest.videoLength(request.videoFrames, model: model.identifier) {
            guard kind.dit.clock != nil, let sound = (chain.decoding as? GraphDecodingModule)?.sound else { throw EngineError.notOnEngine(model: model.identifier) }
            film = (try GraphFilm(video, manifest, pipeline: pipeline, vae: vae), .init(video: decoding.path, sound: sound, format: request.videoFormat))
        } else {
            guard kind.dit.clock == nil else { throw EngineError.notOnEngine(model: model.identifier) }
            film = nil
        }
        keyframes = holds ? [(.first, request.image), (.last, request.lastImage)].compactMap { anchor, image in image.map { (anchor, $0) } } : []
        if keyframes.isEmpty {
            keyframe = nil
        } else {
            guard film != nil, encoderPath != nil, let traced = pipeline.keyframes, let said = manifest.interface.keyframes else {
                throw EngineError.notOnEngine(model: model.identifier)
            }
            keyframe = (traced, said)
        }
        visions = references.map(\.vision) + keyframes.map(\.image.rgb8)
        visionGrids = visions.map { Qwen3VLImages.fittedGrid(height: $0.height, width: $0.width) }
        self.encoderPath = encoderPath
        loras = try LoRAStack(request.loras, on: model.card.family)
        self.vae = vae
        (self.request, self.model, self.admitted, textModule, ditPath, space, decoderPath)
            = (request, model, admitted, text, dit.path, chain.denoising.space, decoding.path)
    }

    /// A video's length, the prompt past its encoder, a reference under the model's floor, each counted on its pictures' sides alone (the
    /// workaround's black among them): their vision copies' grids; a video's keyframes at its own sides, where they are put.
    package static func admit(_ outline: RequestOutline, model: Model) throws {
        guard let text = model.chain.text as? GraphTextModule else { throw EngineError.notOnEngine(model: model.identifier) }
        _ = try text.manifest.videoLength(outline.videoFrames, model: model.identifier)
        let sides = text.manifest.sides(outline)
        var grids: [(height: Int, width: Int)] = []
        if !sides.isEmpty {
            guard let d = model.chain.denoising as? ManifestDenoisingModule, d.readsReferences else { throw EngineError.notOnEngine(model: model.identifier) }
            grids = try sides.map { r in
                try d.check(width: r.width, height: r.height)
                return try d.visionGrid(width: r.width, height: r.height)
            }
        }
        if model.chain.denoising.holdsStartImage {
            grids += [outline.start, outline.last].compactMap { $0 }.map { _ in Qwen3VLImages.fittedGrid(height: outline.height, width: outline.width) }
        }
        _ = try GraphText(outline.prompt, text, grids: grids)
    }

    package var encodes: Bool { start != nil || !references.isEmpty || !keyframes.isEmpty }

    package mutating func tokens() throws -> Int {
        let text = try GraphText(request.prompt, textModule, grids: visionGrids)
        self.text = text
        if admitted.guidance != nil {
            guard kind.dit.prefix == nil else { throw ProgramError("\(model.identifier): a guided render of a DiT that reads a prefix") }
            guard let empty = model.chain.denoising.pipeline.template.empty else { throw ProgramError("\(model.identifier): a guided pipeline without its negative prompt") }
            negative = try GraphText(empty, textModule)
        }
        return text.tokens
    }

    /// The prompt's text, an edit's references or a video's keyframes read with it, then guided the negative prompt's: the DiT opens beside the
    /// last. A DiT that reads a prefix reads the text's rows that are not a picture's slots (`GraphDiT.Prefix.spoken`);
    /// a check's text (`RenderCache.given`) is already those rows.
    package mutating func encode(ahead: Stage.Ahead?) async throws -> Bool {
        guard let text else { preconditionFailure("the tokens before the text") }
        let pictures = try visions.map { try Qwen3VLImages.pixels($0) }
        let (context, cached) = try await text.encode(of: model, loras: loras, ahead: negative == nil ? ahead : nil, pictures: pictures)
        self.context = kind.dit.prefix == nil || RenderCache.given != nil ? context : GraphDiT.Prefix.spoken(context, slots: text.textSlots)
        guard let negative else { return cached }
        let (other, held) = try await negative.encode(of: model, loras: loras, ahead: ahead)
        negativeContext = other
        return cached && held
    }

    /// The DiT opens beside the text's last graph, not where that graph is beside it (a fusion the DiT's file holds, run
    /// under its LoRAs): its stage held and let go before the DiT's opens.
    package var opensAhead: Bool { !textModule.text.graphs.contains(where: textModule.adapted) }

    /// The image to start from through the VAE's encoder, the one stage before the DiT: `ahead` comes right before it.
    /// An edit's references through it instead: their tokens kept for the DiT's prefix (a check's own,
    /// `RenderCache.given`), `ahead` before the last one's; or their moments, kept for each seed's sample (`begin`), the
    /// encoder opened once for them all, `ahead` before it. A video's keyframes likewise, each sampled here.
    package mutating func image(ahead: Stage.Ahead?) async throws -> Latent? {
        if let encoderPath, !references.isEmpty {
            let (references, vae, channels) = (references, vae, space.channels)
            if posterior != nil {
                ahead?.next()
                moments = try await vae.encoded(references.map { (vae.planes(of: $0.vae), $0.vae.height, $0.vae.width) }, path: encoderPath)
                return nil
            }
            referenceTokens = try await RenderCache.pictures {
                var tokens: [Float] = []
                for (i, reference) in references.enumerated() {
                    if i == references.count - 1 { ahead?.next() }
                    await tokens += try Latent.tokens(planes: vae.latent(of: reference.vae, path: encoderPath), channels: channels)
                }
                return tokens
            }
            return nil
        }
        if let encoderPath, let keyframe {
            ahead?.next()
            let moments = try await vae.encoded(keyframes.map { (vae.planes(of: $0.image), $0.image.height, $0.image.width) }, path: encoderPath)
            clean = zip(moments, keyframes).map { m, k in
                // A generator of its own for each, never the request's.
                var noise = TorchNoise(seed: keyframe.traced.seed)
                return vae.sampled(m, width: k.image.width / vae.cell, rounded: keyframe.said.rounded, noise: &noise)
            }
            return nil
        }
        guard let start else { return nil }
        ahead?.next()
        return Latent(space: space, height: admitted.height, width: admitted.width, values: try await vae.latent(of: start.image, path: start.path))
    }

    /// **An image's draws where the references are their posterior's samples**, in the pipeline's order (its VAE's
    /// encoder step, then `prepare_latents`, then its references' latents step): each reference's sample off the
    /// request's generator (its moments' whole grid `[2C, height, width]`, then cut to patches of `patch`,
    /// `GraphVAE.sampled`), the image's noise, each reference's noise on its cut grid. `conditions`: each reference noised
    /// to the t they are `held` at, `t · x + (1 − t) · noise`, each operation in f32 (`scale_noise` on a float32 tensor) —
    /// what the DiT holds.
    package static func drawn(seed: UInt64, moments: [(values: [Float], height: Int, width: Int)], image count: Int, vae: GraphVAE,
                      posterior: ModelManifest.References.Posterior, held: Float, patch: Int) -> (conditions: [[Float]], image: [Float]) {
        var generator = TorchNoise(seed: seed)
        var clean: [[Float]] = []
        for m in moments {
            let sample = vae.sampled(m.values, width: m.width, rounded: posterior.rounded, noise: &generator)
            clean.append(GraphDiT.Frames.cut(sample, height: m.height, width: m.width, patch: patch).latent)
        }
        func draw(_ n: Int) -> [Float] {
            var v = [Float](repeating: 0, count: n)
            v.withUnsafeMutableBufferPointer { generator.fill($0.baseAddress!, count: $0.count) }
            return v
        }
        let image = draw(count)
        let (t, u) = (held, 1 - held)
        return (clean.map { c in
            let n = draw(c.count)
            return (0..<c.count).map { i in
                let (a, b) = (t * c[i], u * n[i])
                return a + b
            }
        }, image)
    }

    /// This render's draws for an image of `count` latent values (`drawn`).
    private func drawn(seed: UInt64, image count: Int) -> (conditions: [[Float]], image: [Float]) {
        guard let posterior, let patch = kind.dit.frames?.patch else { preconditionFailure("\(model.identifier): draws without a posterior") }
        let cell = vae.cell
        let sided = zip(moments, references).map { (values: $0, height: $1.vae.height / cell, width: $1.vae.width / cell) }
        return Self.drawn(seed: seed, moments: sided, image: count, vae: vae, posterior: posterior.said, held: posterior.traced.held, patch: patch)
    }

    /// This video's draws for a latent of `height` × `width` (`GraphDiT.Clock.drawn`).
    private func drawn(_ film: GraphFilm, seed: UInt64, height: Int, width: Int) -> (conditions: [[Float]], video: [Float], sound: [Float]) {
        let count = film.values(height: height, width: width)
        return GraphDiT.Clock.drawn(seed: seed, keyframes: clean, held: keyframe?.traced.held ?? 1, video: count.video, sound: count.sound)
    }

    /// The video's stream and its sound's (`GraphDiT.Clock.streams`); a picture's one.
    package func streams(_ space: LatentSpace, height: Int, width: Int, schedule: [Float]) throws -> [LatentStream] {
        guard let (film, _) = film, let clock = clock(text: 0) else { return [LatentStream("", count: space.channels * height * width, schedule: schedule)] }
        return try clock.streams(kind.pipeline, video: film.values(height: height, width: width).video, schedule: schedule,
                                 height: height * space.factor, width: width * space.factor)
    }

    /// The image's noise; an edit's on frames, drawn after its references' samples (`drawn`); a video's, then its sound's.
    package func noise(_ space: LatentSpace, height: Int, width: Int, seed: UInt64) -> [Float] {
        if let noise = handed.take(seed) { return noise }
        if let (film, _) = film {
            let d = drawn(film, seed: seed, height: height, width: width)
            return d.video + d.sound
        }
        guard posterior != nil, !references.isEmpty else { return Latent.noise(space, height: height, width: width, seed: seed).values }
        return drawn(seed: seed, image: space.channels * height * width).image
    }

    /// **An image's references**, where they are their posterior's samples: sampled and noised by its seed's draws
    /// around the image's noise (`drawn`), patched into the DiT's input of the references' rows, read by every
    /// evaluation until the next image's. A video's keyframes, noised by its seed, likewise.
    package func begin(_ dit: any RenderDenoiser, seed: UInt64) async throws {
        if let (film, _) = film, !keyframes.isEmpty {
            guard let dit = dit as? GraphDenoiser, let clock = clock(text: text!.rows) else { preconditionFailure("\(model.identifier): keyframes for a DiT drawn from another graph") }
            let d = drawn(film, seed: seed, height: admitted.height, width: admitted.width)
            handed.give(d.video + d.sound, seed: seed)
            for (name, values) in try clock.also(d.conditions, channels: space.channels / (kind.fineness * kind.fineness)) { try await dit.dit.fill(name, with: values) }
            return
        }
        guard posterior != nil, !references.isEmpty else { return }
        guard let dit = dit as? GraphDenoiser, let frames = try frames else { preconditionFailure("\(model.identifier): references on frames for a DiT drawn from another graph") }
        let d = drawn(seed: seed, image: space.channels * admitted.height * admitted.width)
        handed.give(d.image, seed: seed)
        try await dit.dit.fill(frames.names.pictures, with: try frames.patched(d.conditions))
    }

    package var opening: GraphDenoiser.Opening {
        get throws { .init(kind, file: try kind.file(ditPath), loras: loras, guidance: admitted.guidance, frames: try frames, clock: clock(text: text!.rows)) }
    }
    /// **The render's frames**, where the DiT's manifest lays its images on frames: the text's rows, an edit's
    /// references' latent grids, its pictures' vision blocks.
    private var frames: GraphDiT.Frames? {
        get throws {
            try kind.dit.frames.map { try GraphDiT.Frames($0, text: text!.rows, references: grids.map { .init(height: $0.height, width: $0.width) }, pictures: text!.blocks) }
        }
    }
    /// **The render's clock** after `rows` of text, where the DiT's manifest lays a video and its sound on one: its
    /// length, its keyframes and their vision blocks among the text's rows.
    private func clock(text rows: Int) -> GraphDiT.Clock? {
        guard let (film, _) = film, let names = kind.dit.clock else { return nil }
        return GraphDiT.Clock(names, text: rows, frames: film.latentFrames, sound: film.latents, keyframes: keyframes.map(\.anchor), pictures: text?.blocks ?? [])
    }
    /// Each side's rows of text; a prefix's rows where the DiT reads one: the text's past a picture's slots, and each
    /// reference's tokens.
    package var textRows: [Int] {
        guard kind.dit.prefix == nil else { return [text!.textSlots.filter { !$0 }.count + grids.reduce(0) { $0 + $1.height * $1.width }] }
        return [text!.rows] + (negative.map { [$0.rows] } ?? [])
    }
    package var texts: [FloatTensor]? { context.map { [$0] + (negativeContext.map { [$0] } ?? []) } }

    /// Each side's text; where the DiT reads a prefix, the prefix (`GraphDiT.Prefix.prompt`): the text's rows, an edit's
    /// reference tokens at their slots.
    package func prompt(_ texts: [FloatTensor], latentHeight: Int, latentWidth: Int) throws -> GraphDenoiser.Prompt {
        if let frames = try frames {
            let k = try kind.fineness
            return .init(texts.map(\.floats), given: try frames.given(.init(height: latentHeight * k, width: latentWidth * k)))
        }
        if let clock = clock(text: text!.rows) {
            let k = try kind.fineness
            return .init(texts.map(\.floats), given: try clock.given(.init(height: latentHeight * k, width: latentWidth * k)))
        }
        guard kind.dit.prefix != nil else { return .init(texts.map(\.floats)) }
        let prefix = try GraphDiT.Prefix(slots: text!.textSlots, references: grids, height: latentHeight, width: latentWidth)
        return try prefix.prompt(kind, text: texts[0].floats, references: referenceTokens)
    }

    package func prepare(height: Int, width: Int) throws -> [Preparation] {
        try text!.prepare(loras: loras) + (negative?.prepare(loras: loras) ?? [])
            + (start.map { try vae.prepareEncoder(height: $0.image.height, width: $0.image.width, path: $0.path) } ?? [])
            + (encoderPath.map { path in try encoded.flatMap { try vae.prepareEncoder(height: $0.height, width: $0.width, path: path) } } ?? [])
            + ditPlan(height: height, width: width).prepare(budget: MemoryBudget.machineCeiling())
    }

    /// The pictures the VAE's encoder reads past a starting image: an edit's references, a video's keyframes.
    private var encoded: [ImageRGB] { references.map(\.vae) + keyframes.map(\.image) }

    package func measureFormats() async throws {
        try await vae.measureFormats(decoding: film == nil ? decoderPath : nil, encoding: encodes ? encoderPath ?? start?.path : nil)
    }

    /// Judged before the text, as the decoder is: the encoder of an edit's references or of a video's keyframes too, which
    /// opens after the text's — a refusal of it there would come minutes late on a small Mac.
    package func admitDecoder(height: Int, width: Int, budget: Int) throws -> ManifestDecoder.Admitted {
        if let encoderPath {
            for p in encoded { try vae.admitEncoder(height: p.height, width: p.width, path: encoderPath, budget: budget) }
        }
        if let (film, source) = film { return .film(try film.admit(source, latentHeight: height, latentWidth: width, budget: budget)) }
        return .picture(try vae.admitDecoder(path: decoderPath, latentHeight: height, latentWidth: width, budget: budget))
    }

    package func prepareDecoder(height: Int, width: Int, budget: Int) throws -> [Preparation] {
        if let (film, source) = film { return try film.prepare(source, latentHeight: height, latentWidth: width, budget: budget) }
        return try vae.prepareDecoder(path: decoderPath, latentHeight: height, latentWidth: width, budget: budget)
    }
}

/// **A seed's noise drawn with its conditions** (`ManifestParts.begin`: one generator draws both, in the pipeline's
/// order), taken once by the draw asked for that seed (`ManifestParts.noise`): held no longer than the two calls.
final class HandedNoise {
    private var given: (seed: UInt64, values: [Float])?

    func give(_ values: [Float], seed: UInt64) { given = (seed, values) }

    /// The noise of `seed`, no longer held; `nil` where another seed's is, or none.
    func take(_ seed: UInt64) -> [Float]? {
        guard let found = given, found.seed == seed else { return nil }
        given = nil
        return found.values
    }
}
