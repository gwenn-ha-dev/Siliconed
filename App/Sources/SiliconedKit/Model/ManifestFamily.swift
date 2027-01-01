import Foundation

/// **A model's DiT as its manifest says it** (`ModelManifest.dit`): its file, its latent space, its steps and its solvers,
/// its pipeline; drawn and run by `GraphDenoiser` (`ManifestParts`), checked by its manifest's boundaries (`GraphStages`).
package struct ManifestDenoisingModule: DenoisingModule, FileModule {
    package let manifest: ModelManifest
    package let pipeline: PublishedPipeline
    package var map: String
    package var path: String { map }
    package var model: String { manifest.model.id }
    package var entry: TextFormat { manifest.textFormat }
    package var space: LatentSpace { manifest.latentSpace }
    /// What an imported file's name states of its steps (`StatedRecipe`), in place of its family's model's.
    package let stated: StatedRecipe?
    package var defaultSteps: Int { stated?.steps ?? manifest.model.steps }
    /// Every `Solver` where its manifest says its σ are walked by each (`Interface.everySolver`), Euler alone otherwise.
    package var solvers: [Solver] { manifest.interface.everySolver == true ? Solver.allCases : [.euler] }
    /// Both sides of a step where its manifest says it guides (`Published.guides`), at its pipeline's scale unless asked.
    package var guides: Bool { manifest.model.guides == true }
    package var defaultGuidance: Double? { guides ? stated?.guidance ?? pipeline.defaults.guidanceScale : nil }
    /// An edit's references where its manifest says it reads them (`ModelManifest.References`).
    package var readsReferences: Bool { manifest.interface.references != nil }
    /// Whether it starts from an encoded image: no where its manifest says its pipeline has no img2img (its image encoder
    /// serving the references).
    package var acceptsStartImage: Bool { manifest.interface.startImage ?? true }
    /// Its starting image is a frame it holds, where its manifest says it reads keyframes (`ModelManifest.Keyframes`).
    package var holdsStartImage: Bool { manifest.interface.keyframes != nil }
    /// **The references' side**: the manifest's (`ModelManifest.References.side`), or the one a check gives (its oracle's).
    package let side: Int?

    /// `side`: the references' side when not the manifest's (a check at its oracle's).
    package init(_ manifest: ModelManifest, pipeline: PublishedPipeline, map: String, side: Int? = nil, stated: StatedRecipe? = nil) {
        (self.manifest, self.pipeline, self.map, self.stated) = (manifest, pipeline, map, stated)
        self.side = side ?? manifest.interface.references?.side
    }
}

extension ManifestDenoisingModule {
    /// What its manifest says of an edit's references.
    private var said: ModelManifest.References? { manifest.interface.references }

    /// **The sizes of a reference's two copies**, from its sides alone: the VAE's and the vision tower's. One copy at about
    /// `side`² at its own ratio, the sides at 32 rounded half to even (`calculate_dimensions`); or each by its short edge
    /// (`ModelManifest.References.ShortEdge`). Whatever the output's size.
    package func copySizes(width: Int, height: Int) throws -> (vae: (width: Int, height: Int), vision: (width: Int, height: Int)) {
        if let side {
            let size = Qwen3VLImages.conditionSize(width: width, height: height, resolution: side)
            return (size, size)
        }
        guard let edges = said?.shortEdge else { throw ProgramError("\(manifest.family) reads no reference") }
        return (Self.bounded(width: width, height: height, edges.vae, multiple: edges.multiple),
                Self.bounded(width: width, height: height, edges.vision, multiple: edges.multiple))
    }

    /// **`bound_short_edge`**: a short edge within `bounds` keeps the sides as they are; outside them the nearer bound,
    /// both sides then to multiples of `multiple` by Python's `round` (half to even), never under one.
    package static func bounded(width: Int, height: Int, _ bounds: [Int], multiple: Int) -> (width: Int, height: Int) {
        let short = min(width, height)
        if (bounds[0]...bounds[1]).contains(short) { return (width, height) }
        let scale = Double(short < bounds[0] ? bounds[0] : bounds[1]) / Double(short)
        func side(_ v: Int) -> Int { max(multiple, Int((Double(v) * scale / Double(multiple)).rounded(.toNearestOrEven)) * multiple) }
        return (side(width), side(height))
    }

    /// **The floor of a reference**, where its manifest sizes it by its short edge: a short edge under a cell of the
    /// canvas is refused (`MiniMaxH3ImageEditResizeStep`).
    package func check(width: Int, height: Int) throws(EngineError) {
        guard let floor = said?.shortEdge?.multiple, min(width, height) < floor else { return }
        throw .imageTooSmall(side: min(width, height), minimum: floor)
    }

    /// **The vision copy's grid in patches**, from a reference's sides alone: its size (`copySizes`), then the processor's
    /// `smart_resize` (`Qwen3VLImages.fittedGrid`) — the grid `copies` then `Qwen3VLImages.pixels` give it.
    package func visionGrid(width: Int, height: Int) throws -> (height: Int, width: Int) {
        let copy = try copySizes(width: width, height: height).vision
        return Qwen3VLImages.fittedGrid(height: copy.height, width: copy.width)
    }

    /// **Each reference as the VAE and the vision tower read it**. One copy (`side`): Pillow's Lanczos to its size; opaque,
    /// RGB8 again (the `[-1, 1]` floats of an 8-bit picture round back to their bytes); with transparency
    /// (`ImageRGB.rgba`, every reference made RGBA by the pipeline): Pillow's Lanczos premultiplied (a transparent pixel
    /// keeps its RGB), `rgba` kept for the VAE, which reads the four channels as they are (`ImageRGB.planes`), the picture
    /// laid over white for the vision tower (`PillowAlpha`). Two copies (`shortEdge`): each Pillow's Lanczos to its size
    /// from the upright picture, or the picture itself where its size is the picture's.
    package func copies(_ images: [ImageRGB]) throws -> [(vae: ImageRGB, vision: Qwen3VLImages.RGB8)] {
        try images.map { image in
            try check(width: image.width, height: image.height)
            let size = try copySizes(width: image.width, height: image.height)
            guard side == nil else {
                guard let rgba = image.rgba else {
                    let copy = Self.image(PillowResample.lanczos(image.rgb8, width: size.vae.width, height: size.vae.height))
                    return (copy, copy.rgb8)
                }
                let (w, h) = size.vae
                let resized = PillowAlpha.lanczos(rgba, width: image.width, height: image.height, toWidth: w, toHeight: h)
                let white = Self.image(PillowAlpha.overWhite(resized, width: w, height: h))
                return (ImageRGB(pixels: white.pixels, height: h, width: w, rgba: resized), white.rgb8)
            }
            let picture = image.rgb8
            func resized(_ s: (width: Int, height: Int)) -> Qwen3VLImages.RGB8 {
                s == (picture.width, picture.height) ? picture : PillowResample.lanczos(picture, width: s.width, height: s.height)
            }
            return (Self.image(resized(size.vae)), resized(size.vision))
        }
    }

    /// **Each reference as the VAE reads it** (`copies`).
    package func preparedReferences(_ images: [ImageRGB]) throws -> [ImageRGB] { try copies(images).map(\.vae) }

    /// **The output of an edit without a size**: the first reference's ratio at about `side`² (the picture one edits,
    /// where the pipeline follows the last), then the product's bounds — each side ≥ `Format.minimumSide` (raised keeping
    /// the ratio), the area ≤ `Format.editSurface` (the long side cut). Without `side`, its ratio at the model's smallest
    /// area (`Interface.minimumArea`), each side to the multiple of the canvas above (the pipeline's default would squeeze
    /// a picture of another proportion into its square). Always a multiple of 32. Without references, the protocol's rule.
    package func editFormat(referenceWidth: Int, referenceHeight: Int) -> (width: Int, height: Int) {
        guard let side else {
            guard said != nil, let area = manifest.interface.minimumArea else {
                return Self.ownFormat(referenceWidth: referenceWidth, referenceHeight: referenceHeight)
            }
            let scale = (Double(area) / Double(referenceWidth * referenceHeight)).squareRoot(), multiple = manifest.interface.sideMultiple ?? 32
            func side(_ v: Int) -> Int { Int((Double(v) * scale / Double(multiple)).rounded(.up)) * multiple }
            return (side(referenceWidth), side(referenceHeight))
        }
        let ratio = Double(referenceWidth) / Double(referenceHeight)
        var (w, h) = Qwen3VLImages.conditionSize(width: referenceWidth, height: referenceHeight, resolution: side)
        let floor = (Format.minimumSide + 31) / 32 * 32
        if w < floor { w = floor; h = max(floor, Int((Double(w) / ratio / 32).rounded()) * 32) }
        if h < floor { h = floor; w = max(floor, Int((Double(h) * ratio / 32).rounded()) * 32) }
        if w * h > Format.editSurface {
            if w >= h { w = Format.editSurface / h / 32 * 32 } else { h = Format.editSurface / w / 32 * 32 }
        }
        return (w, h)
    }

    /// **The largest area the app edits at**: its manifest's (`ModelManifest.References.surface`), 1024² otherwise; a
    /// larger edit is the command line's.
    package var editingSurface: Int { said?.surface ?? 1024 * 1024 }

    /// 8-bit RGB → `[3, h, w]` in `[-1, 1]`, as `VaeImageProcessor` makes it (`x/255`, then `2x − 1`).
    package static func image(_ rgb: Qwen3VLImages.RGB8) -> ImageRGB {
        let plane = rgb.width * rgb.height
        var pixels = [Float](repeating: 0, count: 3 * plane)
        for p in 0..<plane { for c in 0..<3 { pixels[c * plane + p] = Float(rgb.bytes[p * 3 + c]) / 255 * 2 - 1 } }
        return ImageRGB(pixels: pixels, height: rgb.height, width: rgb.width)
    }
}

extension ModelManifest {
    /// **The pictures an edit reads**: the request's own, or its workaround's black where it asks for it and brings none
    /// (`Workaround.black`).
    package func pictures(_ references: [ImageRGB], workaround asked: Bool) -> [ImageRGB] {
        guard references.isEmpty, asked, let side = workaround?.black else { return references }
        return [ImageRGB(pixels: [Float](repeating: -1, count: 3 * side * side), height: side, width: side)]
    }

    /// Their sides, from a request's outline (`RequestOutline`).
    package func sides(_ outline: RequestOutline) -> [(width: Int, height: Int)] {
        guard outline.references.isEmpty, outline.workaround, let side = workaround?.black else { return outline.references.map { ($0.width, $0.height) } }
        return [(side, side)]
    }
}

extension FamilyTraits {
    /// **A model drawn from its family's manifest alone**, without a folder (`manifest` read for it, `ModelManifest.reading`): its card, its chain (`GraphTextModule`,
    /// `ManifestDenoisingModule`, `GraphDecodingModule`, `GraphEncodingModule`), its render (`ManifestParts`), its
    /// writer installed alone where its text encoder writes (`ModelManifest.Writer.language`) and its short prompt counted by its text's
    /// tokenizer (`ModelManifest.ShortPrompt`), each read there. Its pipeline is read once, here.
    package init(drawn family: Family, _ manifest: ModelManifest) {
        let pipeline = PublishedPipeline.shipped(manifest.pipeline)
        self.init(
            manifest: manifest,
            weights: Dictionary(uniqueKeysWithValues: Component.allCases.map { ($0, manifest.weights($0)) }),
            common: manifest.commonFiles,
            stacks: manifest.stackPlaces,
            card: manifest.modelCard(family),
            model: { try Model.drawn(manifest, pipeline: pipeline, in: $0, card: $1, places: $2) },
            admit: RenderLoop.admission(ManifestParts.self),
            render: RenderLoop.render(ManifestParts.self),
            prepare: RenderLoop.preparation(ManifestParts.self))
        if manifest.writer.language != nil, let text = manifest.text {
            writerAlone = WriterAlone(name: text.name, tokenizers: manifest.tokenizerFiles)
        }
        if let short = manifest.interface.shortPrompt {
            shortPrompt = .init(below: short.below, floor: short.floor) { prompt, model in
                guard let text = model.chain.text as? GraphTextModule, let folder = text.tokenizers.values.first else { return Int.max }
                return try GraphText.opened(folder).identifiers(prompt).count
            }
        }
    }
}

extension Model {
    /// The model of `card` over one file a component (`places`, in `store/` or absolute), its chain read in `manifest`;
    /// `side` the references' side when not the manifest's (a check at its oracle's).
    package static func drawn(_ manifest: ModelManifest, pipeline: PublishedPipeline, in b: Library, card: ModelCard,
                              places: [Component: String], side: Int? = nil) throws -> Model {
        func file(_ c: Component) throws -> String {
            guard let place = places[c] else { throw ProgramError("\(card.id): no \(c.rawValue) file named") }
            return try map(place, b)
        }
        let dit = try file(.dit), vae = try file(.vae), text = try file(.text)
        let tower = try places[.text].map { try b.path(b.tower(card.family, beside: $0)) }
        let sound = manifest.sound.map { b.map($0.at) }
        for path in sound.map({ [$0] }) ?? [] where !FileManager.default.fileExists(atPath: path) { throw MissingFile(path, .published) }
        return Model(card: card, library: b, chain: try Chain(
                   text: GraphTextModule(manifest, in: b, encoder: text, denoiser: dit, tower: tower),
                   denoising: ManifestDenoisingModule(manifest, pipeline: pipeline, map: dit, side: side,
                                                      stated: card.isImported ? StatedRecipe(name: card.name)?.walked(by: card.family) : nil),
                   decoding: GraphDecodingModule(manifest, path: vae, sound: sound),
                   encoding: GraphEncodingModule(manifest, path: vae)))
    }
}
