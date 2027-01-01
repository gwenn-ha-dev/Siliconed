import Foundation
import SiliCore

/// **A model's VAE drawn from its manifest and its pipeline**: its decoder and its encoder are the manifest's graphs
/// (`ModelManifest.VAE`), run as stages of bands (`GraphPlanes`) at the sizes the latent's or the picture's sides give
/// their inputs, or, a VAE its manifest runs in tiles, on batches of tiles (`GraphTiles`); the latent's normalization is
/// the one the reader traced in its pipeline (`PublishedPipeline.Latent`). Nothing in it names a model.
package struct GraphVAE: Sendable {
    package let decoder: GraphPlanes
    package let encoder: GraphPlanes?
    /// **Its programs of tiles**, a VAE its manifest runs in tiles (`ModelManifest.VAE.tiles`); nil, in bands.
    package let tiled: (decoder: GraphTiles, encoder: GraphTiles?)?
    /// **The VAE's latent rows and columns a cell of the DiT's latent holds, already laid out as the VAE's grid**: the
    /// space's pixels a side over the tiled decoder's (MiniMax-H3-Image: 32 over 16, its 96 channels the VAE's 24 under a
    /// 2×2 patch); 1 otherwise, where a pipeline that lays them out again says so itself (`PublishedPipeline.Latent.cell`).
    package let grid: Int
    package let latent: PublishedPipeline.Latent
    /// The latent space its manifest says: its channels and pixels per cell.
    package let space: LatentSpace
    /// **The planes its encoder reads**, its graph's: 3, the picture's RGB; 4, its RGBA (`ImageRGB.planes`).
    package let encoderPlanes: Int
    /// **The clips a video's latent is decoded in** (`GraphClips`), its manifest's; nil, a picture's VAE.
    package let clips: ModelManifest.VAE.Clips?

    package init(_ manifest: ModelManifest, pipeline: PublishedPipeline) throws {
        guard let vae = manifest.vae else { throw ProgramError("\(manifest.family)'s manifest says no VAE") }
        guard let latent = pipeline.latent else { throw ProgramError("\(pipeline.repo)'s pipeline was not traced to its VAE") }
        let tiled = try vae.tiles.map { t in
            (decoder: try GraphTiles(program: vae.decoder, overlap: t.overlap, most: t.decoder),
             encoder: try vae.encoder.map { e in
                 guard let most = t.encoder else { throw ProgramError("\(manifest.family): its VAE's encoder in tiles, without its tiles a call") }
                 return try GraphTiles(program: e, overlap: t.overlap, most: most)
             })
        }
        let grid = tiled.map { vae.space.factor / $0.decoder.factor } ?? 1
        if let channels = latent.channels, channels * grid * grid != vae.space.channels {
            throw ProgramError("\(manifest.family): \(pipeline.repo)'s pipeline normalizes \(channels) channels, its VAE's space has \(vae.space.channels)")
        }
        if vae.clips != nil, tiled?.decoder.framesIn ?? 1 < 2 {
            throw ProgramError("\(manifest.family): a VAE in clips whose decoder reads no frames in tiles")
        }
        (self.tiled, self.grid, clips) = (tiled, grid, vae.clips)
        // The formats of bands are timed on a picture of 512², its latent's cells laid out as the decoder reads them.
        let side = 512, inBands = tiled == nil, (p, q) = latent.cell
        decoder = GraphPlanes(program: vae.decoder, name: vae.name + "-decoder", timed: inBands
            ? try Self.sizes(vae.decoder, height: p * side / vae.space.factor, width: q * side / vae.space.factor) : nil)
        encoder = try vae.encoder.map { GraphPlanes(program: $0, name: vae.name + "-encoder", timed: inBands ? try Self.sizes($0, height: side, width: side) : nil) }
        (self.latent, space) = (latent, vae.space)
        encoderPlanes = try tiled?.encoder?.planesIn ?? vae.encoder.map { try Self.planes(PublishedGraph.named($0)) } ?? 3
    }

    /// The planes a graph's picture input holds: its one axis of a fixed extent past 1, before the sides.
    private static func planes(_ graph: NeutralGraph) throws -> Int {
        guard let input = graph.variants.first?.inputs.first else { throw ProgramError("\(graph.name): no input") }
        let fixed = input.shape.compactMap { if case .fixed(let n) = $0, n > 1 { n } else { nil } }
        guard fixed.count == 1, [3, 4].contains(fixed[0]) else { throw ProgramError("\(graph.name): a picture of \(input.shape)") }
        return fixed[0]
    }

    /// **The tensors of the VAE's file at `path` its latent's normalization reads** (`PublishedPipeline.Latent.tensors`),
    /// by name, each a value by channel of its space.
    package static func tensors(_ latent: PublishedPipeline.Latent, channels: Int, path: String) throws -> [String: [Float]] {
        guard !latent.tensors.isEmpty else { return [:] }
        let file = try SafeTensors.vae(path)
        var found: [String: [Float]] = [:]
        for name in latent.tensors {
            let values = try file.floats(name)
            guard values.count == channels else { throw ProgramError("\(path): \(name) holds \(values.count) values, its latent space \(channels) channels") }
            found[name] = values
        }
        return found
    }

    /// **The VAE a family renders by**: its manifest's and its pipeline's, shipped with the app; one that does not
    /// read is a broken build.
    package static func shipped(_ manifest: ModelManifest, pipeline: PublishedPipeline) -> GraphVAE {
        do { return try GraphVAE(manifest, pipeline: pipeline) } catch { fatalError("\(error)") }
    }

    /// A graph's sizes from its input's last two axes: the rows and the columns it reads.
    private static func sizes(_ program: String, height: Int, width: Int) throws -> [String: Int] {
        let graph = try PublishedGraph.named(program)
        guard let input = graph.variants.first?.inputs.first?.name else { throw ProgramError("\(graph.name): no input") }
        return try GraphText.sizes(graph, given: [input: [height, width]])
    }

    // MARK: - The format

    /// `pieces` of a program of bands in the format this Mac gives it: at once, or after its two formats are measured.
    private func prepared(_ planes: GraphPlanes, path: String, _ pieces: @escaping @Sendable (Block.Format?) throws -> [Preparation]) throws -> [Preparation] {
        guard let formats = try planes.unmeasured(path: path) else { return try pieces(nil) }
        return [.bands(formats, then: pieces)]
    }

    /// **The formats of its bands measured where this Mac has none**, before a render judges them: the decoder's of the file
    /// at `decoding`, the encoder's at `encoding` where the render encodes. Nothing for a VAE in tiles.
    package func measureFormats(decoding: String?, encoding: String?) async throws {
        if let decoding { try await decoder.measure(path: decoding) }
        if let encoding { try await encoder?.measure(path: encoding) }
    }

    // MARK: - The decoder

    /// **The decoder's candidates** for a DiT's latent `latentHeight × latentWidth` of the VAE at `path` under `budget`
    /// (`positions`: that band alone), built once: what `admit` judges and `GraphVAEDecoder.open` opens. The decoder reads
    /// the latent's cells laid out again (`PublishedPipeline.Latent.cell`).
    package func decoderCandidates(path: String, latentHeight: Int, latentWidth: Int, budget: Int, positions: Int? = nil,
                                   in format: Block.Format? = nil) throws -> GraphVAEDecoder.Admitted {
        let (p, q) = latent.cell
        let sizes = try Self.sizes(decoder.program, height: p * latentHeight, width: q * latentWidth)
        return GraphVAEDecoder.Admitted(plan: .bands(decoder, try decoder.candidates(path: path, sizes: sizes, budget: budget, positions: positions, in: format)),
                                        path: path, latent: latent.beside(WeightFormat.read(at: path)), channels: space.channels, width: latentWidth, factor: space.factor)
    }

    /// **The tiled decoder's program** for a DiT's latent `latentHeight × latentWidth`: the picture's tiles, and the
    /// graph at the tiles a call they share.
    private func decoderTiles(_ tiles: GraphTiles, path: String, latentHeight: Int, latentWidth: Int) throws -> (GraphTiles.Traced, Tiling) {
        let tiling = tiles.tiling(height: latentHeight * space.factor, width: latentWidth * space.factor)
        return (try tiles.traced(path: path, batch: tiling.batch(tiles.most)), tiling)
    }

    /// **Whether the decoder holds under `budget`**, judged now, nothing allocated: `OverBudget` otherwise.
    package func admitDecoder(path: String, latentHeight: Int, latentWidth: Int, budget: Int) throws -> GraphVAEDecoder.Admitted {
        guard let tiles = tiled?.decoder else {
            let admitted = try decoderCandidates(path: path, latentHeight: latentHeight, latentWidth: latentWidth, budget: budget)
            if case .bands(let planes, let c) = admitted.plan { try planes.admit(c) }
            return admitted
        }
        let (traced, tiling) = try decoderTiles(tiles, path: path, latentHeight: latentHeight, latentWidth: latentWidth)
        try tiles.admit(traced, tiling, budget: budget)
        return GraphVAEDecoder.Admitted(plan: .tiles(traced, tiling, budget: budget), path: path, latent: latent.beside(WeightFormat.read(at: path)), channels: space.channels,
                                        width: latentWidth, factor: space.factor)
    }

    /// What the decoder would specialize under `budget`, nothing allocated.
    package func prepareDecoder(path: String, latentHeight: Int, latentWidth: Int, budget: Int) throws -> [Preparation] {
        guard let tiles = tiled?.decoder else {
            return try prepared(decoder, path: path) { format in
                guard case .bands(let planes, let c) = try decoderCandidates(path: path, latentHeight: latentHeight, latentWidth: latentWidth, budget: budget, in: format).plan
                else { preconditionFailure("bands") }
                return try planes.prepare(c)
            }
        }
        return try tiles.prepare(try decoderTiles(tiles, path: path, latentHeight: latentHeight, latentWidth: latentWidth).0, budget: budget)
    }

    // MARK: - The encoder

    private func encoderCandidates(height: Int, width: Int, path: String, budget: Int, in format: Block.Format? = nil) throws -> (GraphPlanes, GraphPlanes.Candidates) {
        guard let encoder else { throw ProgramError("\(decoder.name): a VAE without its encoder") }
        return (encoder, try encoder.candidates(path: path, sizes: try Self.sizes(encoder.program, height: height, width: width), budget: budget, in: format))
    }

    /// The tiled encoder, a VAE run in tiles that has one.
    private var tiledEncoder: GraphTiles? {
        get throws {
            guard let tiled else { return nil }
            guard let encoder = tiled.encoder else { throw ProgramError("\(decoder.name): a VAE without its encoder") }
            return encoder
        }
    }

    /// **The tiled encoder's program** for pictures of these sides: the graph at the most tiles a call any of them takes.
    private func encoderTiles(_ tiles: GraphTiles, sides: [(height: Int, width: Int)], path: String) throws -> GraphTiles.Traced {
        try tiles.traced(path: path, batch: sides.map { tiles.tiling(height: $0.height, width: $0.width).batch(tiles.most) }.max() ?? 1)
    }

    /// **What `latent(of:)` would specialize** for a picture `height × width`, nothing allocated.
    package func prepareEncoder(height: Int, width: Int, path: String) throws -> [Preparation] {
        if let tiles = try tiledEncoder {
            return try tiles.prepare(try encoderTiles(tiles, sides: [(height, width)], path: path), budget: MemoryBudget.machineCeiling())
        }
        guard let encoder else { throw ProgramError("\(decoder.name): a VAE without its encoder") }
        return try prepared(encoder, path: path) { format in
            try encoder.prepare(try encoderCandidates(height: height, width: width, path: path, budget: MemoryBudget.machineCeiling(), in: format).1)
        }
    }

    /// **Whether the encoder holds under `budget` for a picture `height × width`**, judged now, nothing allocated:
    /// `OverBudget` otherwise.
    package func admitEncoder(height: Int, width: Int, path: String, budget: Int) throws {
        if let tiles = try tiledEncoder {
            return try tiles.admit(try encoderTiles(tiles, sides: [(height, width)], path: path), tiles.tiling(height: height, width: width), budget: budget)
        }
        let (encoder, c) = try encoderCandidates(height: height, width: width, path: path, budget: budget)
        try encoder.admit(c)
    }

    /// **The encoder's output for each picture**, not yet normalized: the encoder from the VAE at `path` under the
    /// machine's B — run in tiles, its stage opened once for them all; in bands, once a picture —, let go. Each picture is
    /// its planes `[encoderPlanes, H, W]` in the scale the pipeline hands its encoder (`ImageRGB.planes`: [−1, 1]).
    package func encoded(_ pictures: [(planes: [Float], height: Int, width: Int)], path: String) async throws -> [[Float]] {
        let budget = MemoryBudget.machineCeiling()
        guard let tiles = try tiledEncoder, let first = pictures.first else {
            var all: [[Float]] = []
            for p in pictures {
                let (encoder, c) = try encoderCandidates(height: p.height, width: p.width, path: path, budget: budget)
                let (pass, _) = try await encoder.open(c)
                do { all.append(try await pass.run(p.planes)) } catch { await pass.stage.close(); throw error }
                await pass.stage.close()
            }
            return all
        }
        let traced = try encoderTiles(tiles, sides: pictures.map { ($0.height, $0.width) }, path: path)
        let pass = try await tiles.open(traced, tiles.tiling(height: first.height, width: first.width), budget: budget)
        var all: [[Float]] = []
        do {
            for p in pictures { all.append(try await pass.again(tiles.tiling(height: p.height, width: p.width)).run(p.planes)) }
        } catch {
            await pass.stage.close()
            throw error
        }
        await pass.stage.close()
        return all
    }

    /// **The encoder's output for `count` pictures of one size**, not yet normalized, its stage opened once for them all;
    /// `picture` gives each one's planes when its turn comes, so that one alone is held.
    package func encoded(_ count: Int, height: Int, width: Int, path: String, picture: (Int) async throws -> [Float]) async throws -> [[Float]] {
        guard try tiledEncoder == nil else { throw ProgramError("\(decoder.name): run in tiles, no pictures one by one") }
        let (encoder, c) = try encoderCandidates(height: height, width: width, path: path, budget: MemoryBudget.machineCeiling())
        let (pass, _) = try await encoder.open(c)
        var all: [[Float]] = []
        do { for i in 0..<count { all.append(try await pass.run(try await picture(i))) } } catch { await pass.stage.close(); throw error }
        await pass.stage.close()
        return all
    }

    /// **The encoder's output for a picture**, not yet normalized (`encoded(_:path:)`).
    package func encoded(_ image: [Float], height: Int, width: Int, path: String) async throws -> [Float] {
        try await encoded([(image, height, width)], path: path)[0]
    }

    /// **A picture's latent as the DiT reads it**: the encoder's output, normalized as the pipeline's (`Latent.encoded`).
    package func latent(of image: ImageRGB, path: String) async throws -> [Float] {
        let out = try await encoded(planes(of: image), height: image.height, width: image.width, path: path)
        return latent.beside(WeightFormat.read(at: path)).encoded(out, width: image.width * latent.cell.columns / space.factor,
                              tensors: try Self.tensors(latent, channels: space.channels, path: path))
    }

    /// **A picture's planes as the pipeline hands them to its encoder**: ImageNet's scale where its decoder gives it
    /// (`Latent.Picture.imageNet`: `x/255 − pixel_mean`, `/ pixel_std`, each in f32, from the bytes), `[−1, 1]` otherwise
    /// (`ImageRGB.planes`, its RGBA where the encoder reads four planes).
    package func planes(of image: ImageRGB) -> [Float] {
        guard latent.picture?.imageNetScale == true, let means = latent.pixelMean, let stds = latent.pixelStd else { return image.planes(encoderPlanes) }
        let bytes = image.rgb8.bytes, plane = image.height * image.width
        var planes = [Float](repeating: 0, count: 3 * plane)
        for ch in 0..<3 {
            let (m, s) = (means[ch], stds[ch])
            for i in 0..<plane { planes[ch * plane + i] = (Float(bytes[3 * i + ch]) / 255 - m) / s }
        }
        return planes
    }

    /// **The VAE's own cell**, in pixels: the space's over the DiT's latent grid (`grid`).
    package var cell: Int { space.factor / grid }

    /// **A picture cut at the top left to whole cells of the VAE** (an edit's reference that keeps its own size): itself
    /// where its sides are whole already.
    package func cells(_ image: ImageRGB) -> ImageRGB {
        let (h, w) = (image.height / cell * cell, image.width / cell * cell)
        if (h, w) == (image.height, image.width) { return image }
        precondition(image.rgba == nil, "a transparent picture cut to cells")
        var pixels = [Float](repeating: 0, count: 3 * h * w)
        for c in 0..<3 { for y in 0..<h { for x in 0..<w { pixels[(c * h + y) * w + x] = image.pixels[(c * image.height + y) * image.width + x] } } }
        return ImageRGB(pixels: pixels, height: h, width: w)
    }

    /// **The encoder's moments `[2C, h, w]` (mean, log-variance) sampled off `noise`** (its next `C · h · w` draws, as
    /// `randn` of the mean's shape takes them; `DiagonalGaussianDistribution`: the log-variance clamped to [−30, 20],
    /// σ = exp(½ · logvar), mean + σ · randn), `rounded` as the pipeline's recipe, then normalized as its latent
    /// (`Latent.encoded`, in f32 under `product32`): an edit's reference as its posterior's sample.
    package func sampled(_ moments: [Float], width: Int, rounded: ModelManifest.References.Posterior.Rounding?, noise: inout TorchNoise) -> [Float] {
        let count = moments.count / 2
        var draws = [Float](repeating: 0, count: count)
        draws.withUnsafeMutableBufferPointer { noise.fill($0.baseAddress!, count: $0.count) }
        let sample = (0..<count).map { i in
            let x = moments[i] + expf(0.5 * min(max(moments[count + i], -30), 20)) * draws[i]
            return rounded == .f16 ? Float(Float16(x)) : x
        }
        return latent.encoded(sample, width: width)
    }
}

/// **A VAE's decoder as a chain wires it**, drawn from its manifest: the latent space it reads is the
/// manifest's (`ModelManifest.VAE.space`), its file the one a render opens it from (`ManifestParts`).
package struct GraphDecodingModule: DecodingModule, FileModule {
    package let space: LatentSpace
    package let path: String
    /// Its soundtrack's decoder's file, a video's (`ModelManifest.Sound`).
    package let sound: String?
    package init(_ manifest: ModelManifest, path: String, sound: String? = nil) { (space, self.path, self.sound) = (manifest.latentSpace, path, sound) }
}

/// **A VAE's encoder as a chain wires it** (an image to start from), drawn from its manifest: a picture at the render's
/// format to a latent of the manifest's space, normalized as its pipeline (`GraphVAE.latent(of:path:)`).
package struct GraphEncodingModule: ImageEncodingModule, FileModule {
    package let space: LatentSpace
    package let path: String
    package init(_ manifest: ModelManifest, path: String) { (space, self.path) = (manifest.latentSpace, path) }
}

/// **A VAE's decoder drawn from its graph** (`GraphVAE`), as a render opens it: a final latent as the DiT leaves it,
/// normalized as the pipeline does (`PublishedPipeline.Latent.decoded`), to the picture's planes `[3, H, W]` as the
/// pipeline hands them to its postprocessing (`Latent.picture`): a decoder of four planes gives RGBA, its alpha dropped
/// without compositing (the picture's RGB, PIL's `convert("RGB")`).
package final class GraphVAEDecoder: RenderDecoder {
    /// What a render judged: the decoder's program — its candidates of bands, or its graph of tiles over the picture's
    /// tiling under B —, the VAE's file, the latent's normalization, its space's channels and pixels a side per cell, the
    /// DiT's latent's columns.
    package struct Admitted: Sendable {
        package enum Plan: Sendable {
            case bands(GraphPlanes, GraphPlanes.Candidates)
            case tiles(GraphTiles.Traced, Tiling, budget: Int)
        }
        package let plan: Plan
        package let path: String
        package let latent: PublishedPipeline.Latent
        package let channels: Int, width: Int, factor: Int
    }

    private enum Pass { case bands(GraphPlanes.Pass), tiles(GraphTiles.Pass) }
    private let pass: Pass
    package let narrowed: Bool
    private let latent: PublishedPipeline.Latent, width: Int, channels: Int, factor: Int, tensors: [String: [Float]]

    private init(_ pass: Pass, narrowed: Bool, _ a: Admitted, tensors: [String: [Float]]) {
        (self.pass, self.narrowed, latent, width, channels, factor, self.tensors) = (pass, narrowed, a.latent, a.width, a.channels, a.factor, tensors)
    }

    package static func open(_ admitted: Admitted) async throws -> GraphVAEDecoder {
        let tensors = try GraphVAE.tensors(admitted.latent, channels: admitted.channels, path: admitted.path)
        switch admitted.plan {
        case .bands(let planes, let candidates):
            let (pass, narrowed) = try await planes.open(candidates)
            return GraphVAEDecoder(.bands(pass), narrowed: narrowed, admitted, tensors: tensors)
        case .tiles(let traced, let tiling, let budget):
            return GraphVAEDecoder(.tiles(try await traced.tiles.open(traced, tiling, budget: budget)), narrowed: false, admitted, tensors: tensors)
        }
    }

    /// Its pass of bands (`vae-bands`), a decoder run in bands.
    package var bands: GraphPlanes.Pass? { if case .bands(let p) = pass { p } else { nil } }
    /// Its stage: its plan's P, and its close.
    package var stage: SiliCore.Stage {
        switch pass {
        case .bands(let p): p.stage
        case .tiles(let p): p.stage
        }
    }

    /// **A final latent `[C, h, w]` to the picture's planes in [−1, 1]**, as the pipeline hands them to its postprocessing.
    package func pixels(_ final: [Float]) async throws -> [Float] { try await picture(final, truncated: true) }

    /// **What the decoder answers its own input** `[C, h, w]`, no normalization before it, clamped to [−1, 1]: a pipeline whose
    /// latent is not the family's (`Restoration`).
    package func planes(_ input: [Float]) async throws -> [Float] {
        guard case .bands(let p) = pass else { throw ProgramError("a decoder run in tiles, asked its own input") }
        var out = try await p.run(input)
        try FiniteImage.judge(out)
        for i in out.indices { out[i] = min(max(out[i], -1), 1) }
        return out
    }

    /// **The picture before the pipeline's 8-bit truncation**, in [0, 1], a decoder that gives ImageNet's scale
    /// (`Latent.Picture.imageNet`): what its check judges.
    package func unit(_ final: [Float]) async throws -> [Float] {
        precondition(latent.picture?.imageNetScale == true, "a picture in [0, 1] of a decoder that gives [−1, 1]")
        return try await picture(final, truncated: false)
    }

    /// The decoder's picture, its planes as the pipeline's step after it leaves them, in place in the one picture the
    /// pass holds where it is run in tiles.
    private func picture(_ final: [Float], truncated: Bool) async throws -> [Float] {
        let input = latent.decoded(final, width: width, tensors: tensors)
        let finish = { (p: inout [Float]) in try Self.finish(&p, self.latent, truncated: truncated) }
        switch pass {
        case .tiles(let p):
            return try await p.run(input, finish: finish)
        case .bands(let p):
            let decoded = try await p.run(input)
            let area = final.count / channels * factor * factor
            var out: [Float]
            switch decoded.count / area {
            case 3: out = decoded
            case 4: out = Array(decoded.prefix(3 * area))
            default: throw ProgramError("a decoder of \(decoded.count) values for \(area) pixels")
            }
            try finish(&out)
            return out
        }
    }

    /// **What the pipeline does to the decoder's picture** (`Latent.picture`), in place: a clamp to [−1, 1]; or ImageNet's
    /// scale undone by plane in f32 and clamped to [0, 1], then (`truncated`) brought to [−1, 1], truncated to 8 bits
    /// first where the pipeline truncates (`imageNet`), so that the PNG's rounding (`ImagePNG`) gives back its bytes.
    /// Judged before: the clamp makes a white of an infinity, and the 8 bits of a NaN stop the process.
    static func finish(_ p: inout [Float], _ latent: PublishedPipeline.Latent, truncated: Bool) throws(FiniteImage.Lost) {
        try FiniteImage.judge(p)
        switch latent.picture {
        case nil: return
        case .clamp:
            for i in p.indices { p[i] = min(max(p[i], -1), 1) }
        case .imageNet, .imageNetUnrounded:
            let bytes = latent.picture == .imageNet
            let (mean, std) = (latent.pixelMean!, latent.pixelStd!), plane = p.count / 3
            p.withUnsafeMutableBufferPointer { v in
                for c in 0..<3 {
                    for i in c * plane..<(c + 1) * plane {
                        let x = min(max(v[i] * std[c] + mean[c], 0), 1)
                        v[i] = truncated ? 2 * (bytes ? Float(UInt8(x * 255)) / 255 : x) - 1 : x
                    }
                }
            }
        }
    }

    package func decoded(_ latent: [Float], cancellation: Cancellation?) async throws -> Decoded { Decoded(pixels: try await pixels(latent)) }
}
