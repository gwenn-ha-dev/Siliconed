import Foundation

/// **What a lending Mac publishes, and what a borrowing one asks**, once their session is joined
/// (`SessionMessage`). Plain values — strings, numbers, the engine's `Codable` enums — so that both ends
/// decode exactly what the other encoded; the app projects its `Job`, `Entry` and state into them and
/// back.
///
/// **Each Mac sees only its own**: the queue, the history, the preview and the series are published
/// per client — what the lender renders for itself or for another Mac is only a count (`others`).
///
///     lender → borrower
///                  catalog     the ready models, what each accepts, its LoRAs, B — whenever it changes
///                  queue       the job running and its progress, the jobs waiting — whenever it changes
///                  entry + PNG one history image, its PNG as the blob that follows; `removed` the reverse
///                  preview     the denoising's latent preview as a small PNG blob, once per step
///                  quoted      the answer to a `quote`; `answer` the one to a `render`
///                  ended       one of the borrower's jobs ended, after its images (what `silicontrol wait` reads)
///                  series      each of the borrower's series when it changes, without its images: its cells are
///                              history images, laid out by their job
///                  synced      at each join: the images and jobs the lender still knows of the borrower's, so that
///                              what was removed during a cut is removed here too
///                  statistics  what the Statistics window reads, for the borrower's renders only (`Statistics.swift`)
///                  licensing   the license a waiting job of the borrower's needs, accepted on the borrower's screen
///     borrower → lender
///                  render      one job from the borrower's form; the lender checks it again (B, steps) before
///                              queueing it — the borrower's judgment is never the last word; an edit's images
///                              go first as blobs, or by their history ordinal
///                  quote       what an edit's format and a need with images are: the denoiser's rule
///                              and the memory need come from maps only the lender holds
///                  grid        a series (or a grid) from the borrower's form: its cells made on the lender, each
///                              judged there as a render is; asked with a request number (`silicontrol grid`), it
///                              is answered by `gridQueued`. Its sheet is the borrower's to draw, from its images
///                  enlarge, crop  an image of the lender's history, made there; `enlargeNeedsDownload`
///                              asks the borrower's consent to Apple's model, `enlargeRefused` says why not
///                  cancel, removeJob, stopAll, clearQueue, deleteImages
///                  restoreImages  the images just deleted, asked back from the lender's session trash
///                  answerLicense  the click on that sheet, with the digest of the text shown (`Licensing.swift`)
///
/// **No `Date` crosses**: the two clocks differ. What remains of a render is a duration. **No sentence
/// crosses** where a code can: a refusal is `RemoteRefusal` (`Refusal.swift`), said in the reader's language.

package struct RemoteLoRA: Codable, Equatable, Sendable {
    package var path: String
    package var strength: Double
    package init(path: String, strength: Double) { self.path = path; self.strength = strength }
}

/// **An edit's image, or a starting image** (img2img), in a `render`: the lender decodes it to the pixels the borrower
/// would have rendered.
package struct RemoteReference: Codable, Equatable, Sendable {
    package enum Origin: Codable, Equatable, Sendable {
        /// An image of the lender's history, by its `i` ordinal: no byte crosses.
        case history(Int)
        /// A file's own bytes, the blob sent before the `render`, decoded as the file (`ImageRGB(data:)`).
        case file(blob: UInt32)
        /// An image held in memory on the borrower (pasted, a subject's picture), as a lossless PNG blob.
        case image(blob: UInt32)
        /// The `index`-th edit image a history image was rendered with (« Variations » of an edit): it
        /// stays on the lender, the borrower only names it.
        case ofImage(Int, index: Int)
        /// The starting image a history image was rendered from (« Variations » and « Redo » of an img2img): it stays on
        /// the lender too.
        case startOf(Int)
        /// The last image a history video ended on: it stays on the lender too.
        case endOf(Int)
        /// The image a history enlargement was made from, brought in for it: it stays on the lender too.
        case broughtTo(Int)
    }
    package var origin: Origin
    package var name: String
    package var width: Int, height: Int
    package init(origin: Origin, name: String, width: Int, height: Int) {
        self.origin = origin; self.name = name; self.width = width; self.height = height
    }

    package var blob: UInt32? {
        switch origin {
        case .history, .ofImage, .startOf, .endOf, .broughtTo: nil
        case .file(let b), .image(let b): b
        }
    }
}

/// **A question the borrower's form asks** — what it cannot compute without the maps' headers.
package struct RemoteQuote: Codable, Hashable, Sendable {
    package var model: String
    /// The format chosen; with `first`, ignored: an edit's format follows image 1.
    package var width: Int, height: Int
    /// Image 1's upright size, when editing.
    package var first: [Int]?
    /// The images the render reads (the edit's and the named subjects').
    package var images: Int
    package init(model: String, width: Int, height: Int, first: [Int]?, images: Int) {
        self.model = model; self.width = width; self.height = height; self.first = first; self.images = images
    }
}

extension RemoteQuote {
    /// **Whether a lender may compute this**: the numbers come from another Mac and reach products and sums
    /// that trap on overflow (`editFormat`). A side up to what any model draws, an image up to
    /// what a camera makes, a handful of images.
    package var isSane: Bool {
        let sides = 1...Format.maximumSide
        guard sides.contains(width), sides.contains(height), (0...32).contains(images) else { return false }
        guard let first else { return true }
        return first.count == 2 && first.allSatisfy { (1...(1 << 16)).contains($0) }
    }
}

/// The lender's answer: the format the render will have.
package struct RemoteQuoteAnswer: Codable, Equatable, Sendable {
    package var quote: RemoteQuote
    package var width: Int, height: Int
    package init(quote: RemoteQuote, width: Int, height: Int) {
        self.quote = quote; self.width = width; self.height = height
    }
}

/// A job, as the queue shows it and as the borrower asks for it.
package struct RemoteJob: Codable, Equatable, Sendable {
    /// The lender's `t` ordinal; in a `render` request, the borrower's request number, which the lender's
    /// `answer` carries back (the lender numbers the job).
    package var ordinal: Int
    package var model: String
    package var modelName: String
    @SharedText package var prompt: String
    /// 0 × 0 in an edit's `render`: the lender derives the format from image 1 (`silicontrol add --ref`).
    package var width: Int, height: Int
    package var steps: Int
    package var defaultSteps: Int?
    /// **The guidance scale** (`RenderSettings.guidance`): `nil` on a model that does not guide.
    package var guidance: Double?
    package var loras: [RemoteLoRA]
    package var seeds: [UInt64]
    package var solver: Solver
    package var previews: Bool
    /// An edit's images, image 1 first.
    package var references: [RemoteReference]
    /// « Variations »: applied in order over the seed's noise.
    package var variations: [Variation]
    /// **Named subjects**, which stay on the borrower (incognito): `prompt` is the one typed, `modelPrompt` the
    /// rewrite the model reads, and the last `subjectImages` of `references` are the subjects' framed
    /// pictures, sent as `.image` blobs after the edit's own. A `modelPrompt` alone is a short prompt already written
    /// out, by the render whose image is made again. `nil`: the model reads `prompt`.
    package var modelPrompt: String? {
        get { sharedModelPrompt?.wrappedValue }
        set { sharedModelPrompt = newValue.map(SharedText.init(wrappedValue:)) }
    }
    private var sharedModelPrompt: SharedText?
    package var subjectImages: Int?
    /// **img2img**: the image the render starts from, and its strength (`RenderSettings.strength`). The lender reads the
    /// start only with a strength, as this Mac's queue does (`AppState.execute`); a strength alone is what a series' cell or
    /// a history image published back says of itself.
    package var start: RemoteReference?
    package var strength: Double?
    /// **A video's last frame** (`Request.lastImage`): read only where the lender's model holds its frames.
    package var end: RemoteReference?
    /// **A video's codec** (`Request.videoFormat`); `nil`: HEVC.
    package var videoFormat: SiliconedMovie.Format?
    /// **A video's length** (`Request.videoFrames`); `nil`: its family's shortest.
    package var videoLength: VideoLength?
    /// **The family's workaround** (`Request.workaround`); `nil`: none.
    package var workaround: Bool?
    /// **The files it reads** (`Request.weights`), by their place on the lender; `nil`: the lender's choice.
    package var weights: [Component: String]?
    /// **Its seed was kept on purpose**, not drawn; `nil`: drawn.
    package var keepsSeed: Bool?
    /// **Its place among the borrower's own jobs** in the lender's queue, never before another Mac's; `nil`: behind them.
    package var place: Place?
    package struct Place: Codable, Equatable, Sendable {
        package var launch: GestureOrder.Launch
        /// The waiting job it takes the place of (`AppState.amend`), by the lender's ordinal.
        package var replacing: Int?
        package init?(_ launch: GestureOrder.Launch, replacing: Int?) {
            if launch == .last, replacing == nil { return nil }
            self.launch = launch; self.replacing = replacing
        }
    }
    /// **An enlargement by a restorer** (`Restorer`), a job of the queue like a render: the rest is then its image's.
    package var enlargement: Enlargement?
    package struct Enlargement: Codable, Equatable, Sendable {
        package var restorer: String
        /// What is enlarged. In a queue published back, an image that came with its request is `.file(blob: 0)`: named only.
        package var image: RemoteReference
        package var factor: Int, strength: Int
        package init(restorer: String, image: RemoteReference, factor: Int, strength: Int) {
            self.restorer = restorer; self.image = image; self.factor = factor; self.strength = strength
        }
    }

    package init(ordinal: Int, model: String, modelName: String, prompt: String, width: Int, height: Int, steps: Int,
                 defaultSteps: Int?, loras: [RemoteLoRA], seeds: [UInt64], solver: Solver,
                 previews: Bool, references: [RemoteReference] = [],
                 variations: [Variation] = [], modelPrompt: String? = nil, subjectImages: Int? = nil,
                 start: RemoteReference? = nil, strength: Double? = nil, end: RemoteReference? = nil,
                 videoFormat: SiliconedMovie.Format? = nil, videoLength: VideoLength? = nil, workaround: Bool? = nil, guidance: Double? = nil, weights: [Component: String]? = nil,
                 keepsSeed: Bool? = nil) {
        self.weights = weights; self.keepsSeed = keepsSeed
        self.guidance = guidance
        self.start = start; self.strength = strength; self.end = end; self.videoFormat = videoFormat; self.videoLength = videoLength
        self.workaround = workaround
        self.references = references; self.variations = variations
        sharedModelPrompt = modelPrompt.map(SharedText.init(wrappedValue:)); self.subjectImages = subjectImages
        self.ordinal = ordinal; self.model = model; self.modelName = modelName; self.prompt = prompt
        self.width = width; self.height = height; self.steps = steps; self.defaultSteps = defaultSteps
        self.loras = loras; self.seeds = seeds; self.solver = solver
        self.previews = previews
    }

    /// Every image the request carries, the start and the end last: what the lender waits for before judging it.
    package var images: [RemoteReference] { references + [start, end, enlargement?.image].compactMap { $0 } }
}

/// The queue and the render under way.
package struct RemoteQueue: Codable, Equatable, Sendable {
    package var current: RemoteJob?
    package var waiting: [RemoteJob] = []
    /// Jobs held until their model's license is accepted on the lender.
    package var awaitingLicense: [RemoteJob] = []
    package var fraction = 0.0
    /// `Engine.Stage.rawValue`.
    package var stage: String?
    /// The running render waits for another program's on the lender; absent from a lender that does not say it.
    package var held: Bool?
    package var currentStep = 0, totalSteps = 0
    package var batchImage = 0, batchSize = 1
    /// Seconds left in the render running, as the lender estimated them when it sent this.
    package var remaining: Double?
    /// The history image being enlarged (`i` ordinal).
    package var enlarging: Int?
    /// **What others asked of the lender**, never shown: its own renders and other Macs', as a count, and
    /// the time they take before it is free (`nil`: one of them never measured).
    package var others = 0
    package var othersSeconds: Double?
    package init() {}
}

/// One history image; its PNG is the blob `png` that follows the message — a video's movie in the same blob, after it,
/// as the worker sends it (`WorkerRender.Movie`).
package struct RemoteEntry: Codable, Equatable, Sendable {
    package var ordinal: Int
    package var job: RemoteJob
    package var width: Int, height: Int
    package var seed: UInt64
    package var timings: Engine.Timings
    package var footprints: Engine.Footprints
    package var evaluations: Int
    package var metadata: [String: String]
    package var png: UInt32
    /// An enlargement's factor; a crop's box in the image it was cut from.
    package var enlarged: Int?
    package var cropped: Crop.Box?
    /// An enlargement's source, by its history ordinal (`nil`: it left the history): the borrowing Mac lays
    /// it under the enlarged image, as the curtain does here — it has no original of its own.
    package var enlargedFrom: Int?
    /// Its source when it was an image brought in, which has no ordinal.
    package var brought: RemoteReference?
    /// A video's movie: its bytes after the PNG, then its sound's WAV (`sound` bytes, 0: none), its frames, their rate and
    /// its codec.
    package var movie: Movie?
    package struct Movie: Codable, Equatable, Sendable {
        package var bytes: Int, frames: Int, framesPerSecond: Int
        package var format: SiliconedMovie.Format, sound: Int
        package init(bytes: Int, frames: Int, framesPerSecond: Int, format: SiliconedMovie.Format, sound: Int) {
            (self.bytes, self.frames, self.framesPerSecond, self.format, self.sound) = (bytes, frames, framesPerSecond, format, sound)
        }
        package init(_ file: SiliconedMovie.File) {
            self.init(bytes: file.data.count, frames: file.frames, framesPerSecond: file.framesPerSecond, format: file.format, sound: file.sound?.count ?? 0)
        }
        /// The file again from the blob it came at the end of; `nil`: its counts do not fit it.
        package func file(in blob: Data) -> (png: Data, movie: SiliconedMovie.File)? {
            // Another Mac's numbers: their sum may pass every integer.
            let (tail, overflow) = bytes.addingReportingOverflow(sound)
            guard bytes >= 0, sound >= 0, !overflow, tail <= blob.count else { return nil }
            let rest = Data(blob.suffix(tail))
            return (Data(blob.prefix(blob.count - tail)),
                    SiliconedMovie.File(data: Data(rest.prefix(bytes)), frames: frames, framesPerSecond: framesPerSecond,
                                        format: format, sound: sound > 0 ? Data(rest.suffix(sound)) : nil))
        }
    }

    package init(ordinal: Int, job: RemoteJob, width: Int, height: Int, seed: UInt64, timings: Engine.Timings,
                 footprints: Engine.Footprints, evaluations: Int, metadata: [String: String], png: UInt32,
                 enlarged: Int? = nil, cropped: Crop.Box? = nil, enlargedFrom: Int? = nil, brought: RemoteReference? = nil, movie: Movie? = nil) {
        self.brought = brought
        self.enlarged = enlarged; self.cropped = cropped; self.enlargedFrom = enlargedFrom; self.movie = movie
        self.ordinal = ordinal; self.job = job; self.width = width; self.height = height; self.seed = seed
        self.timings = timings; self.footprints = footprints; self.evaluations = evaluations
        self.metadata = metadata; self.png = png
    }
}

/// What a ready model accepts — what the borrower's form reads from a chain it cannot build (`Model.named`
/// reads the maps' headers on the lender's disk).
package struct RemoteTraits: Codable, Equatable, Sendable {
    /// It edits by reference (`DenoisingModule.readsReferences`).
    package var readsReferences: Bool
    package var readsImages: Bool
    /// How its prompt names the images it reads (`TextFormat.citation`).
    package var citation: ImageCitation
    /// Whether its chain starts from an image (`Chain.acceptsStartImage`): the rack's starting image, img2img.
    package var startsFromImage: Bool
    /// Whether that image is a frame it holds (`DenoisingModule.holdsStartImage`): no strength.
    package var holdsStartImage: Bool
    /// Whether its render is a video (`FamilyTraits.video`): the rack's video format.
    package var video: Bool
    /// The largest area an edit renders at there (`DenoisingModule.editingSurface`): the rack's help and the form's cap.
    package var editingSurface: Int
    /// The step counts the denoiser has a schedule for, among 1…50.
    package var steps: [Int]
    /// The guidance scale it renders at when none is asked (`DenoisingModule.defaultGuidance`): `nil`, it does not guide.
    package var guidance: Double?
    /// The files this model may be read from on the lending Mac, and those it is: the rack's menus and labels.
    package var weights: WeightChoices
    package init(readsReferences: Bool, readsImages: Bool, citation: ImageCitation = .tag, startsFromImage: Bool, holdsStartImage: Bool = false,
                 video: Bool = false, editingSurface: Int = 1024 * 1024, steps: [Int], guidance: Double? = nil,
                 weights: WeightChoices) {
        self.weights = weights; self.guidance = guidance
        self.readsReferences = readsReferences; self.readsImages = readsImages; self.citation = citation; self.startsFromImage = startsFromImage
        self.holdsStartImage = holdsStartImage; self.video = video
        self.editingSurface = editingSurface
        self.steps = steps
    }
}

package struct MirrorCatalog: Codable, Equatable, Sendable {
    /// The ready models' ids (the publisher's cards: both apps are one build).
    package var ready: [String]
    package var traits: [String: RemoteTraits]
    /// The LoRAs installed there for the ready models, by family (`LoRACard.target`): each file's path on the lender.
    /// **Each said once** — one serves every model of its family, and its name is its file's —: the catalog is one
    /// message, bounded by `Frame.maximumPayload`.
    package var loras: [String: [String]]
    /// The lender's B, in bytes.
    package var ceiling: Int
    /// macOS's super-resolution is offered there (`SuperResolution.available`).
    package var enlarges: Bool
    /// A writer is installed there (`PromptWriter.family`).
    package var writes: Bool
    package init(ready: [String], traits: [String: RemoteTraits], loras: [String: [String]], ceiling: Int,
                 enlarges: Bool = false, writes: Bool = false) {
        self.enlarges = enlarges; self.writes = writes
        self.ready = ready; self.traits = traits; self.loras = loras
        self.ceiling = ceiling
    }

    /// Those `model` takes, as a list shows them; their ranks stay on the lender.
    package func loras(for model: String) -> [LoRACard] {
        LoRACard.filter(loras.flatMap { family, paths in
            paths.map { LoRACard(path: $0, rawName: LoRACard.rawName(path: $0), target: family, rank: 0, smallestRank: 0) }
        }, for: model)
    }
}

/// **An XY grid as it crosses**: its base and axes, rebuilt — and so checked again — by
/// `RenderGrid.init` on the other side.
package struct RemoteGridSpec: Codable, Equatable, Sendable {
    package var base: RenderGrid.Base
    package var x: RenderGrid.Axis
    package var y: RenderGrid.Axis?
    package init(_ g: RenderGrid) { base = g.base; x = g.x; y = g.y }
    package func grid() throws(EngineError) -> RenderGrid { try RenderGrid(base, x: x, y: y) }
}

/// A series asked from the borrower's form, or a grid from its `silicontrol grid`. `job`: what the cells share — the prompt
/// as typed, the format, the stack, the edit's images —; its seeds are none, the grid's are.
package struct RemoteGridRequest: Codable, Equatable, Sendable {
    package var spec: RemoteGridSpec
    package var job: RemoteJob
    /// The borrower's request number when it waits for the lender's word (`silicontrol grid`): answered by
    /// `RemoteAnswer.gridQueued`. `nil`: the window, which reads the series published.
    package var request: Int?
    package init(spec: RemoteGridSpec, job: RemoteJob, request: Int? = nil) {
        self.spec = spec; self.job = job; self.request = request
    }
}

/// How a cell's job ended, as the panel says it.
package enum RemoteIssue: Codable, Equatable, Sendable {
    case finished, stopped, removed
    case failed(RemoteRefusal)
}

/// **A series of the borrower's on the lender** — every one of the session, the window's and `silicontrol grid`'s —,
/// published whole at each change but its images, which are history images sent as any other (`entry`): the borrower
/// lays them in their cells by their job.
package struct RemoteSeries: Codable, Equatable, Sendable {
    package var ordinal: Int
    package var spec: RemoteGridSpec
    package var job: RemoteJob
    /// Each cell's job, in the grid's order: its ordinal, and its settings whole.
    package var cells: [RemoteJob]
    package var issues: [Int: RemoteIssue]
    package init(ordinal: Int, spec: RemoteGridSpec, job: RemoteJob, cells: [RemoteJob], issues: [Int: RemoteIssue]) {
        self.ordinal = ordinal; self.spec = spec; self.job = job; self.cells = cells; self.issues = issues
    }
}

/// **The lender's word on a `render`**, carried back with the borrower's request number.
package enum RemoteAnswer: Codable, Equatable, Sendable {
    /// Queued as this job, with what the lender estimates it takes (`nil`: never measured).
    case queued(ordinal: Int, estimate: Double?, width: Int, height: Int)
    case refused(RemoteRefusal)
    /// A grid queued as this grid, its cell jobs in the grid's order, whole (`RemoteGridRequest.request`).
    case gridQueued(grid: Int, cells: [RemoteJob], estimate: Double?)
}

/// **A job of the borrower's that ended** on the lender — sent after its images, so that whoever follows it
/// has them all when the verdict comes.
package struct RemoteEnded: Codable, Equatable, Sendable {
    package var ordinal: Int
    package var issue: RemoteIssue
    package var images: [Int]
    package var warnings: [String]
    package init(ordinal: Int, issue: RemoteIssue, images: [Int], warnings: [String]) {
        self.ordinal = ordinal; self.issue = issue; self.images = images; self.warnings = warnings
    }

    /// **The images this end can be told with**, once each has come: read (`received`) or found unreadable, which does not
    /// keep the end waiting for ever. `nil`: one has yet to come.
    package func shown(received: (Int) -> Bool, unreadable: Set<Int>) -> [Int]? {
        guard images.allSatisfy({ received($0) || unreadable.contains($0) }) else { return nil }
        return images.filter { !unreadable.contains($0) }
    }
}
