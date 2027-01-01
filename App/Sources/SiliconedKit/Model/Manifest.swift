import Foundation

/// **A family's manifest**: what the app knows of its published models as data, shipped with the app
/// (`Manifests/<family>.json`) — the models one after the other (`models`: each its name and sheet, its DiT, its steps, its guidance,
/// the published pipeline it follows), and once for them all the repositories and files they read, pinned, component by component,
/// what the interface offers and says of them, how the prompt writer writes for them, and the license the family
/// quotes whole (`Manifests/<family>.license.md`, beside it). It is read for one model at a time (`model`, `reading(_:)`):
/// whatever draws, renders or shows a model is given the manifest read for it. Nothing in it is code: a model the app has never seen
/// enters by its manifest, its graphs (`PublishedGraph`) and its pipeline (`PublishedPipeline`). Its `why`, by field,
/// says what a comment would say of the data — why that value — read by people, never by the app.
package struct ModelManifest: Sendable, Decodable {
    package static let schema = 1

    /// `z-image`: the family's identifier, the card's, the folder of its components in `store/`.
    package let family: String
    /// The family's name, as the interface says it (`Z-Image`).
    package let name: String
    /// **The models published of the family**, the first the one a request that names the family alone goes to, an imported
    /// DiT's settings, and what the family's checks judge.
    package let models: [Published]
    /// The index in `models` of the one it is read for: the first unless `reading(_:)` says another.
    private var read = 0
    /// What the interface says of it (`FamilyPresentation`).
    package let presentation: Presentation
    /// How the prompt writer writes for it, and tells an image for it.
    package let writer: Writer
    /// A workaround it offers for a defect of its published model (`FamilyTraits.Workaround`): what the interface says of it.
    package let workaround: Workaround?
    /// The license it quotes whole, where the license asks for a copy of itself (`FamilyTraits.agreement`).
    package internal(set) var agreement: Quoted?
    /// Each repository it reads, at the commit an installation takes.
    package let repositories: [String: String]
    /// By component every model of the family reads (`Component`: the text encoder, the VAE): the files published of it, one
    /// entry a format. A DiT is its model's (`Published.dit`).
    package let components: [String: [Weights]]
    /// The files it reads whatever its components' formats: its tokenizers, its soundtrack's decoder.
    package let common: [File]
    /// The files at the root of `store/` an earlier version of the app installed for it and that nothing reads any more:
    /// offered for removal (`Library.legacyFiles`).
    package let retired: [String]?
    /// By stack (`Stack`): the file of each of those components, by its `at` — with the model's DiT (`Published.stacks`), what is
    /// installed as a whole and judged.
    package let stacks: [String: [String: String]]
    package let interface: Interface
    /// The publisher's undistilled models of the architecture, refused at the import (`FamilyTraits.baseCheckpoints`).
    package let bases: [Base]
    /// Its checks against the reference implementation, as data (`silicheck <family> render`).
    package let checks: Checks?
    /// Its DiT drawn from its graph (`GraphDiT`); every family rendered has one.
    package let dit: Denoiser?
    /// Its text drawn from its graphs (`GraphText`); every family rendered has one.
    package let text: Text?
    /// Its VAE drawn from its graphs (`GraphVAE`); every family rendered has one.
    package let vae: VAE?
    /// Its soundtrack's decoder drawn from its graph (`GraphSound`); none, a model without sound.
    package let sound: Sound?

    private enum CodingKeys: String, CodingKey {
        case family, name, models, presentation, writer, workaround, agreement, repositories, components, common, retired, stacks, interface, bases, checks,
             dit, text, vae, sound
    }

    /// The model it is read for.
    package var model: Published { models[read] }
    /// The published pipeline that model follows, by repository (`PublishedPipeline.named`).
    package var pipeline: String { model.pipeline }

    /// The same manifest, read for its `index`-th model.
    package func reading(_ index: Int) -> ModelManifest {
        precondition(models.indices.contains(index), "\(family)'s manifest has no model \(index)")
        var other = self
        other.read = index
        return other
    }

    /// **A model published of the family**: what is its own. The graphs, the text encoder and the VAE are the family's.
    package struct Published: Sendable, Decodable {
        /// Its identifier (`moss-image-base`): its card's, what a command line and an image's metadata name it by. The first
        /// model's is the family's.
        package let id: String
        package let name: String
        /// What it does, in one sentence (`FamilyPresentation`), a key of the app's catalog.
        package let blurb: String
        /// The published pipeline it follows, by repository.
        package let pipeline: String
        package let steps: Int
        /// Whether its DiT runs the unconditional pass its pipeline's guidance combines, at the pipeline's scale unless
        /// asked (a model rendered at its published steps); absent, a single pass (a distilled one).
        package let guides: Bool?
        /// `[width, height]` each; absent, the app's recommended formats (`ModelCard.recommendedFormats`).
        package let formats: [[Int]]?
        package let license: Terms
        /// Its version on Civitai (`Infotext.civitaiModelVersion`).
        package let civitai: Int?
        /// The files published of its DiT, one entry a format.
        package let dit: [Weights]
        /// By stack, its DiT's file, by its `at`; none, a model whose DiT is not ported yet.
        package let stacks: [String: String]
        /// The LoRA the app offers to download to render it in fewer steps (`TurboLoRA`); none, a model already distilled.
        package let turbo: Turbo?

        /// **A turbo LoRA as data**: its file, pinned, its place among the family's LoRAs under a name that says its steps
        /// (`StatedRecipe`); who made it; the pages its license and its use are read on, `[repository, file]` each. Its license
        /// is its model's.
        package struct Turbo: Sendable, Decodable {
            package let file: File
            package let authors: String
            package let pages: [[String]]
        }
    }

    /// **A soundtrack's decoder as data** (`GraphSound`): its graph by its program, the name of its stage's line and
    /// assets, its weights' file in `store/` (`at`, one of its `common`). Its latent's normalization, its channels and its
    /// rate are the pipeline's (`PublishedPipeline.Sound`).
    package struct Sound: Sendable, Decodable {
        package let decoder: String
        package let at: String
        package let name: String
    }

    /// **A VAE as data** (`GraphVAE`): its decoder's graph and its encoder's by their programs, the name of its stages'
    /// lines and assets (`<name>-decoder`, `<name>-encoder`); the latent space it defines (`LatentSpace`:
    /// its name on the modules' boxes, its channels, its pixels per cell, its preview's projection). Its latent's
    /// normalization is the pipeline's (`PublishedPipeline.Latent`). Its weights' file is the library's (`Library.weights`),
    /// whose format says its arithmetic (`GraphPlanes.emission`).
    package struct VAE: Sendable, Decodable {
        package let decoder: String
        package let encoder: String?
        package let name: String
        package let space: LatentSpace
        /// **A VAE run in tiles** (`GraphTiles`): its graphs take a batch of tiles; none, a VAE run in bands.
        package let tiles: Tiles?
        /// **A video's VAE, its latent decoded in clips** (`GraphClips`): none, a picture's.
        package let clips: Clips?
        /// A few tensors of its file as another tool names them, where the app reads no file under those names, at their
        /// shapes there: what such a file is told by, to say why it is refused (`ModelImport`).
        package let unreadNames: [String: [Int]]?

        /// The least overlap of two tiles in pixels, and the most tiles a call of the decoder and of the encoder.
        package struct Tiles: Sendable, Decodable {
            package let overlap: Int, decoder: Int, encoder: Int?
        }

        /// **The clips a video's latent is decoded in** (diffusers' `_decode`): a clip every `step` latent frames
        /// (`tokens_chunk_size`), each its tiled decoder's latent frames (`GraphTiles.framesIn`, the next clip's first
        /// ones too); of a clip's pixel frames, each half of `step` latent frames drops its `leading` first
        /// (`frame_pre_padding`), the first half kept, the second the overlap cross-faded into the next clip.
        package struct Clips: Sendable, Decodable {
            package let step: Int, leading: Int
        }
    }

    /// **A model's text as data** (`GraphText`): its name on the module's box, its tokenizers in the order a prompt is
    /// admitted by them (the first refusal said is the first's), and its graphs in the order they run, each reading its
    /// file (`text`: the text encoder's file; `denoiser`: the DiT's file, which may carry a conditioner or a fusion) and
    /// given, by its inputs' names, a tokenizer's identifiers or an earlier graph's output (`output`: the one it carries
    /// on, where it has several). The last graph's output is the text the DiT reads. A graph `beside` the DiT (`Denoiser.beside`)
    /// takes the request's LoRAs, and runs at every batch after the text's cache.
    package struct Text: Sendable, Decodable {
        package let name: String
        package let tokenizers: [Tokenizer]
        package let graphs: [Graph]
        /// The pictures its encoder reads with the prompt (Qwen3-VL's tower); none, a text alone.
        package let vision: Vision?
        /// Its encoder's file holds a vision tower this text does not read: what tells a Qwen3-VL from the Qwen3 of the same
        /// names and shapes in a file the user brings (`ModelImport.families`).
        package let unreadTower: Bool?
        /// Its encoder's file holds a vision tower, read or not.
        package var hasTower: Bool { vision != nil || unreadTower == true }

        /// **The pictures a text reads** (`GraphText`): the graph of the vision tower that turns each into rows
        /// (`GraphVision`, its weights in the text encoder's file), the base of the language model's rotation on three axes
        /// (`Qwen3VLImages.rotaryTable`; its head's width is the graph's), and how a prompt names a picture. The pictures'
        /// places are the pipeline's (`PublishedPipeline.Template.places`); a graph that reads a sequence with pictures is
        /// its `pictured`.
        package struct Vision: Sendable, Decodable {
            package let graph: String
            package let theta: Double
            package let citation: ImageCitation
        }

        /// A tokenizer by its name in `graphs`' inputs, its folder (`tokenizer.json`) in `store/`.
        package struct Tokenizer: Sendable, Decodable {
            package let name: String
            package let at: String
        }

        /// `pictured`: the graph run in its place over a sequence that holds pictures (the same weights, the tower's rows
        /// at the pictures' places and the rotation on three axes given beside the identifiers). `length`: the graph's input
        /// told how many of its tokenizer's identifiers are the text's, the rest the pipeline's padding, which the DiT reads
        /// too (FLUX.2 [klein]); none, a graph that reads the text's alone.
        package struct Graph: Sendable, Decodable {
            package let graph: String
            package let file: String
            package let inputs: [String: String]
            package let output: String?
            package let pictured: String?
            package let length: String?

            /// The graph run over a sequence with pictures or without.
            package func program(pictured: Bool) -> String { pictured ? self.pictured ?? graph : graph }
        }
    }

    /// **A DiT as data** (`GraphDiT`): its graph by its program, its name in a plan's line, the product whose element
    /// says the int8 codes (and finds the DiT under a checkpoint's prefix, `MapWeights.dit`), its blocks' rows' palier, and the
    /// palier of each size of rows that varies with a prompt; the graphs of the other stages whose weights its file holds
    /// (`beside`: a text fusion, a text refiner), what a file and a LoRA are recognized by with its own
    /// (`FamilyTraits.ditTensors`, `loraModules`); `imported` false, no model brought is the family's; `prefix`, the
    /// inputs its prefix is laid out in (`GraphDiT.Prefix`); `frames`, those its images' frames are (`GraphDiT.Frames`).
    package struct Denoiser: Sendable, Decodable {
        package let graph: String
        package let name: String
        package let codes: String
        package let rows: Int?
        package let paliers: [String: Palier]?
        package let beside: [String]?
        package let imported: Bool?
        package let prefix: Prefix?
        package let frames: Frames?
        package let clock: Clock?

        /// **A DiT that reads its text and its references as one prefix ahead of the target** (`GraphDiT.Prefix`): the
        /// graph's inputs, by their names, that take each row's reference tokens (`pictures`), each row's picture (−1 a
        /// text row: `blocks`), each row's position on the frame, height and width axes (`positions`), and the frame the
        /// target's positions start at (`frame`). The text goes into its text input (`GraphDiT.Kind.textInput`).
        package struct Prefix: Sendable, Decodable {
            package let pictures: String
            package let blocks: String
            package let positions: String
            package let frame: String
        }

        /// **A DiT that lays each image on a frame of its own after the text** (`GraphDiT.Frames`): the graph's inputs,
        /// by their names, that take whether each text row is text (`tags`), the references' patches (`pictures`) and
        /// their positions (`places`), the generated image's frame (`frame`) and its grid's two axes (`lines`,
        /// `columns`); the size of the references' rows (`rows`); the latent's patch side (`patch`) and the scale of a
        /// grid's axes (`scale`).
        package struct Frames: Sendable, Decodable {
            package let tags: String
            package let pictures: String
            package let places: String
            package let frame: String
            package let lines: String
            package let columns: String
            package let rows: String
            package let patch: Int
            package let scale: Double
        }

        /// **A DiT that lays a video and its sound on one rotary clock after the text** (`GraphDiT.Clock`): the graph's
        /// inputs, by their names, that take whether each text row is text (`tags`), each latent frame's time (`frames`),
        /// a frame's two axes (`lines`, `columns`), the keyframes' latents (`pictures`) and each one's time (`anchors`); the sizes of the latent frames,
        /// the sound's latents a channel and the keyframes (`sizes`: `frames`, `sound`, `keyframes`, to the graph's names);
        /// the latent's patch side (`patch`), the scale of a frame's axes (`scale`), the time a latent frame spans
        /// (`rescale` times each of `spans` in turn).
        package struct Clock: Sendable, Decodable {
            package let tags: String
            package let frames: String
            package let lines: String
            package let columns: String
            package let pictures: String
            package let anchors: String
            package let sizes: Sizes
            package let patch: Int
            package let scale: Double
            package let rescale: Double
            package let spans: [Double]

            package struct Sizes: Sendable, Decodable {
                package let frames: String, sound: String, keyframes: String
            }
        }

        /// Its graph and those `beside` it, by their programs.
        package var graphs: [String] { [graph] + (beside ?? []) }
    }

    /// **A size's palier**: the first of `steps` it fits in, past them its multiple of `then`; none past them without
    /// `then`, the size refused.
    package struct Palier: Sendable, Decodable, Equatable {
        package let steps: [Int]?
        package let then: Int?

        package init(steps: [Int]? = nil, then: Int? = nil) { (self.steps, self.then) = (steps, then) }

        package func of(_ n: Int) -> Int? {
            if let s = steps?.first(where: { $0 >= n }) { return s }
            guard let then else { return nil }
            return (n + then - 1) / then * then
        }
    }

    /// **What the interface says of the family's models alike**: English sentences, the keys of the app's catalog (`tools/translations.sh`
    /// reads them here); a stack's by its name (`float`, `int8`).
    package struct Presentation: Sendable, Decodable {
        package let symbol: String
        package let summaries: [String: String]?
        package let details: [String: String]?
        package let licenseNotes: [String]?
        package let sources: [String: String]?
        package let licenseName: String?
    }

    /// `language`: **its text encoder writes** (`GraphWriter`), its file holding the final norm and the head; the writer
    /// is installed alone under the text's name, with the files its text reads (`writerFiles`). None: the
    /// family's encoder does not write.
    package struct Writer: Sendable, Decodable {
        package let rewrite: String
        /// The most words « Rewrite » may write: under what the model's text reads (512 tokens for half of them), a prompt past it being refused.
        package let words: Int
        /// The line the publisher puts ahead of a prompt whose render starts from a picture, written by the app, word for word.
        package let opening: String?
        /// The fields a prompt is written in, in their order, each as it opens: a name and its colon, then what always follows it.
        package let fields: [String]?
        package let describe: String
        /// How an edit's instruction is written out when the writer sees the references (`PromptWriterInstructions.edit`);
        /// none where the family's edits go as typed.
        package let edit: String?
        package let language: Language?
        /// What the assistant is told of it (`Assistant`).
        package let assistant: Assistant

        /// `for`: what the family is chosen for, among the others; `example`, a request that is plainly its own and the step it makes,
        /// where a rule alone was not followed.
        package struct Assistant: Sendable, Decodable {
            package let role: String
            package let example: Example?
            private enum CodingKeys: String, CodingKey { case role = "for", example }

            package struct Example: Sendable, Decodable { package let user, language, shape, english, say: String }
        }

        /// **The language model as its graphs**, run on the text encoder's file: the prompt's program (`prefill`, the
        /// last row's logits and each layer's keys and values; `pictured`, the same over a prompt with pictures, the
        /// tower's rows and the rotation on three axes given beside its identifiers) and the decoding step's (`decode`,
        /// one token, or a request after a kept instruction, on the keys and values the engine holds, `GraphState`), the step's count of rows held given under
        /// `counter`, at most `capacity` (the prompt and the answer); RoPE's `theta`, the cos and sin the programs read.
        package struct Language: Sendable, Decodable {
            package let prefill, pictured, decode, counter: String
            package let capacity: Int
            package let theta: Double
        }
    }

    package struct Workaround: Sendable, Decodable {
        package let symbol: String
        package let label: String
        package let note: String
        package let help: String
        /// **An edit of a black picture of `black` px a side**, read as any reference, where the render reads no picture.
        package let black: Int?
    }

    /// **A license quoted whole**: its notice, word for word, the SHA-256 of the published file its text is read from;
    /// the text is the resource beside the manifest (`<family>.license.md`).
    package struct Quoted: Sendable, Decodable {
        package let notice: String
        package let sha256: String
        /// The text, read from its resource by `named`.
        package internal(set) var text = ""

        private enum CodingKeys: String, CodingKey { case notice, sha256 }
    }

    package struct Terms: Sendable, Decodable {
        package let text: String
        package let commercial: Bool
        package let filter: Bool
        /// Where to read it: `[repository, path]` pairs, the repository one of `repositories`.
        package let pages: [[String]]
    }

    /// **A component's weights in one format**: the file a render opens (`at`, in `store/`: the weights themselves, or the
    /// index of their shards) and every file they are made of.
    package struct Weights: Sendable, Decodable {
        package let at: String
        /// **The user brings these files**, from a publisher that serves them to an account alone: no installation
        /// downloads them, the import knows each by its size and its sha256 (`BroughtFile`).
        package let brought: Bool?
        package let files: [File]
    }

    package struct File: Sendable, Decodable {
        package let repository: String
        package let path: String
        package let at: String
        package let bytes: Int
        package let sha256: String?
        package let git: String?
    }

    /// What the interface offers of the model (`FamilyTraits`'s fields of the same names); absent, the app's default.
    package struct Interface: Sendable, Decodable {
        package let sideMultiple: Int?
        package let maximumSide: Int?
        package let minimumArea: Int?
        package let maximumArea: Int?
        package let maximumRatio: Int?
        package let subtleVariation: Double?
        /// Why it is in beta (`Beta`): `new-port`.
        package let beta: String?
        package let commercialImages: Bool?
        package let startStrength: Double?
        package let everySolver: Bool?
        package let loraBases: [String]?
        package let loraBaseFiles: [String]?
        /// **Its render is a video with its sound** (`Video`); absent, a picture.
        package let video: Video?
        /// **An edit's references** (`References`); absent, the model reads none.
        package let references: References?
        /// **A video's keyframes** (`Keyframes`); absent, the model reads none.
        package let keyframes: Keyframes?
        /// Whether it starts from an encoded image (img2img); absent, yes.
        package let startImage: Bool?
        /// **A prompt too short for the model** (`FamilyTraits.shortPrompt`); absent, any prompt is read.
        package let shortPrompt: ShortPrompt?
    }

    /// Under `below` tokens of its text's tokenizer the model wants a detailed description written out; under `floor`,
    /// a prompt is refused.
    package struct ShortPrompt: Sendable, Decodable {
        package let below: Int
        package let floor: Int
    }

    /// **An edit's references, as its pipeline sizes them and hands them to its DiT** (`ManifestDenoisingModule.copies`):
    /// one copy for the VAE and the vision tower, each at about `side`² at its own ratio, the sides at 32
    /// (`calculate_dimensions(side², w/h)`, `Qwen3VLImages.conditionSize`), by Pillow's Lanczos; or two copies by their
    /// short edge (`shortEdge`). The VAE's latent of each its mean, or its posterior's sample (`posterior`). An edit
    /// without a size at the first one's ratio (`ManifestDenoisingModule.editFormat`), the app's edits up to `surface`
    /// (`DenoisingModule.editingSurface`; absent, 1024²).
    package struct References: Sendable, Decodable {
        package let side: Int?
        package let shortEdge: ShortEdge?
        package let posterior: Posterior?
        package let surface: Int?

        /// **Two copies by their short edge** (`bound_short_edge`): a short edge within a copy's bounds keeps the picture
        /// as it is, outside them the nearer bound, both sides then to multiples of `multiple` (half to even), by
        /// Pillow's Lanczos; the VAE's copy cut at the top left to whole cells of the VAE. A short edge under `multiple`
        /// is refused.
        package struct ShortEdge: Sendable, Decodable {
            package let vae: [Int], vision: [Int]
            package let multiple: Int
        }

        /// **The VAE's latent as its posterior's sample**, off the request's generator, each reference in turn before the
        /// image's noise (`DiagonalGaussianDistribution.sample`), `rounded` before it is normalized; then noised by
        /// the draws after the image's to the pipeline's t, and held at it every step (`PublishedPipeline.references`).
        package struct Posterior: Sendable, Decodable {
            package let rounded: Rounding?

            package enum Rounding: String, Sendable, Decodable { case f16 }
        }
    }

    /// **How long a video can be** (`GraphFilm`): its frames, each a length its VAE decodes, the shortest first — what is
    /// rendered when none is asked —, and how many a second.
    package struct Video: Sendable, Decodable {
        package let frames: [Int], rate: Int
        package var lengths: [VideoLength] { frames.map { VideoLength(frames: $0, rate: rate) } }
    }

    /// The length of a render asked for `frames` (`Request.videoFrames`; `nil`, the shortest), `nil` for a picture's. One the
    /// model does not make is refused: never another in its place.
    package func videoLength(_ frames: Int?, model: String) throws -> VideoLength? {
        let lengths = interface.video?.lengths ?? []
        guard let frames else { return lengths.first }
        guard let length = lengths.first(where: { $0.frames == frames }) else { throw Request.Failure.videoLength(frames, model: model) }
        return length
    }

    /// **A video's keyframes, its first and last frames given** (fl2va): each put on the canvas, the VAE's encoder on that
    /// one frame, its latent its posterior's sample, `rounded` before it is normalized. The sample's seed and the t the
    /// latent is held at are the pipeline's (`PublishedPipeline.keyframes`).
    package struct Keyframes: Sendable, Decodable {
        package let rounded: References.Posterior.Rounding?
    }

    package struct Base: Sendable, Decodable {
        package let source: String
        package let bytes: Int
        package let sha256: String
    }

    // MARK: - Read

    /// **The manifest of `family`**, from the app's resources; a manifest that does not read is a fault of the build.
    package static func shipped(_ family: String) -> ModelManifest {
        do { return try named(family) } catch { fatalError("\(error)") }
    }

    package static func named(_ family: String) throws -> ModelManifest {
        let bundle = try PublishedPipeline.resources()
        guard let url = bundle.url(forResource: family, withExtension: "json", subdirectory: "Manifests") else {
            throw ProgramError("no manifest of \(family) among the app's resources")
        }
        var manifest = try read(Data(contentsOf: url))
        if manifest.agreement != nil {
            // The license quoted whole, its text the resource beside the manifest, as published.
            guard let text = bundle.url(forResource: family + ".license", withExtension: "md", subdirectory: "Manifests") else {
                throw ProgramError("no license text of \(family) among the app's resources")
            }
            manifest.agreement?.text = try String(contentsOf: text, encoding: .utf8)
        }
        return manifest
    }

    package static func read(_ data: Data) throws -> ModelManifest {
        struct Head: Decodable { let schema: Int }
        let head = try JSONDecoder().decode(Head.self, from: data)
        guard head.schema == schema else { throw ProgramError("a manifest of schema \(head.schema), the app reads \(schema)") }
        return try JSONDecoder().decode(ModelManifest.self, from: data)
    }

    // MARK: - What the app makes of it

    package func repository(_ name: String) -> Repository {
        guard let revision = repositories[name] else { fatalError("\(family)'s manifest pins no \(name)") }
        return Repository(name, revision)
    }

    /// The weights published of `component`, in the manifest's order, a DiT's those of the model it is read for; none, a
    /// component not ported yet.
    package func weights(_ component: Component) -> [ComponentWeights] {
        (component == .dit ? model.dit : components[component.rawValue] ?? [])
            .map { w in
                ComponentWeights(place: w.at, files: w.files.map { f in
                    var file = publishedFile(f)
                    file.brought = w.brought ?? false
                    return file
                })
            }
    }
    package var commonFiles: [PublishedFile] { common.map(publishedFile) }
    /// The turbo LoRA of the model it is read for.
    package var turbo: TurboLoRA? {
        model.turbo.map { t in
            let file = publishedFile(t.file)
            guard let recipe = StatedRecipe(name: LoRACard.rawName(path: file.place)) else { fatalError("\(model.id)'s turbo LoRA: its name says no steps") }
            return TurboLoRA(file: file, recipe: recipe, authors: t.authors, pages: t.pages.map { repository($0[0]).page($0[1]) })
        }
    }
    /// Each stack of the model it is read for, its file of each component by its place.
    package var stackPlaces: [Stack: [Component: String]] {
        func key<K: RawRepresentable>(_ name: String, _: K.Type) -> K where K.RawValue == String {
            guard let k = K(rawValue: name) else { fatalError("\(family)'s manifest: no \(K.self) \(name)") }
            return k
        }
        return Dictionary(uniqueKeysWithValues: model.stacks.map { name, dit in
            guard let places = stacks[name] else { fatalError("\(family)'s manifest: no text encoder nor VAE for the stack \(name) of \(model.id)") }
            return (key(name, Stack.self),
                    Dictionary(uniqueKeysWithValues: places.map { (key($0.key, Component.self), $0.value) }).merging([.dit: dit]) { _, own in own })
        })
    }
    /// The files of its text's tokenizers: what its writer reads beside its text encoder.
    package var tokenizerFiles: [PublishedFile] {
        let folders = (text?.tokenizers ?? []).map { $0.at + "/" }
        return common.filter { f in folders.contains { f.at.hasPrefix($0) } }.map(publishedFile)
    }

    private func publishedFile(_ f: File) -> PublishedFile {
        if let git = f.git { return PublishedFile(repository(f.repository), f.path, at: f.at, bytes: f.bytes, gitBlob: git) }
        return PublishedFile(repository(f.repository), f.path, at: f.at, bytes: f.bytes, sha256: f.sha256!)
    }

    /// **Its latent space**, its VAE's (`VAE.space`); a shipped manifest that says no VAE has none, a broken build.
    package var latentSpace: LatentSpace {
        guard let vae else { fatalError("\(family)'s manifest says no VAE") }
        return vae.space
    }

    /// **What its text hands its DiT** (`TextFormat`): its text's name and the model's, which no other model's DiT reads.
    package var textFormat: TextFormat {
        guard let text else { fatalError("\(family)'s manifest says no text") }
        return TextFormat("\(text.name) · \(family)", readsImages: text.vision != nil, citation: text.vision?.citation ?? .tag)
    }

    /// The card of the model it is read for, `family` the case the manifest is of.
    package func modelCard(_ family: Family) -> ModelCard {
        return ModelCard(id: model.id, name: model.name, family: family, map: nil,
                         license: License(text: model.license.text, commercial: model.license.commercial, requiredFilter: model.license.filter,
                                          urls: model.license.pages.map { repository($0[0]).page($0[1]) }),
                         defaultSteps: model.steps, space: latentSpace,
                         formats: model.formats.map { $0.map { RecommendedFormat($0[0], $0[1]) } } ?? ModelCard.recommendedFormats)
    }

    package var baseCheckpoints: [BaseCheckpoint] { bases.map { BaseCheckpoint($0.source, $0.bytes, $0.sha256) } }

    package var betaReason: Beta? {
        switch interface.beta {
        case "new-port": .newPort
        case nil: nil
        case let other?: fatalError("\(family)'s manifest: beta \(other)")
        }
    }
}

/// **A video's length**: its frames, and how many a second.
package struct VideoLength: Codable, Hashable, Sendable {
    package let frames: Int, rate: Int
    package init(frames: Int, rate: Int) { (self.frames, self.rate) = (frames, rate) }
    /// As it is said and asked for: whole seconds, the fraction past them dropped (124 frames at 24 are 5.17 s).
    package var seconds: Int { frames / rate }
}
