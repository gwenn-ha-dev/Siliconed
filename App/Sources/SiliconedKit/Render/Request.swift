import Foundation

// **The request: what a render is asked for** — the prompt, the format, the seed, the LoRA stack
// (`LoRAEntry`), the images — whatever the model. The chain that runs it is in `Chain.swift`.

// ── the request ──────────────────────────────────────────────────────────────────────────────

/// A LoRA of the stack: its file and its strength, applied to the DiT's products (`LoRAStack`).
///
/// **A strength is a `Double` everywhere in the API** (a LoRA's as well as img2img's).
package struct LoRAEntry: Sendable, Hashable, Codable {
    package var path: String
    package var strength: Double
    package init(_ path: String, strength: Double = 1) { self.path = path; self.strength = strength }
}

/// **A LoRA's strength, judged once** for the window and `silicontrol`. The slider's range is the hand's, not a bound:
/// "slider" LoRAs are used from −2 to +6. A figure typed is taken as it is when finite, below 0 only with Negative LoRA
/// Strengths (Beta).
package enum LoRAStrength {
    /// The slider's range: 0 to 1.5, −1.5 to 1.5 with negative strengths.
    package static func slider(negative: Bool) -> ClosedRange<Double> { negative ? -1.5...1.5 : 0...1.5 }

    /// The strengths taken, typed or bracketed: every finite figure, none below 0 without negative strengths.
    package static func taken(negative: Bool) -> ClosedRange<Double> {
        (negative ? -Double.greatestFiniteMagnitude : 0)...Double.greatestFiniteMagnitude
    }

    /// Whether a figure typed is taken (`taken`: NaN and the infinities are not).
    package static func accepts(_ strength: Double, negative: Bool) -> Bool { taken(negative: negative).contains(strength) }
}

/// **A request, and everything that distinguishes it from another — whatever the model.** What is
/// specific to a model (Qwen-Image-2.1's reference images, for instance) lives on its module.
///
/// **Building a request reads nothing** — neither the machine's profile nor a file: what depends
/// on them is resolved at render time. An app can therefore hold
/// one in its state before having chosen its library and loaded its profile.
package struct Request: Sendable, Equatable {
    package var prompt: String
    /// The image's format, in pixels. See `Format` for what is accepted. Changing it refits the
    /// input image — from the **already-fitted** image: to change format without losing edges,
    /// set the source image again (`image = …`) after the format.
    package var width: Int { didSet { fit() } }
    package var height: Int { didSet { fit() } }
    package var seed: UInt64
    /// `nil`: the denoiser's default (`ModelCard.defaultSteps`). At least 1, otherwise the render
    /// throws `EngineError.invalidSteps` before any computation.
    package var steps: Int?
    /// **The guidance scale** (`guidance_scale` of the published pipeline, its combination the pipeline's:
    /// `PublishedPipeline.Combination`). `nil`: the model's own (`DenoisingModule.defaultGuidance`); its neutral scale
    /// renders one call a step. A scale is refused by a model whose DiT runs no unconditional pass.
    package var guidance: Double? = nil
    package var loras: [LoRAEntry]
    /// **The img2img starting image.** Set at any size, it is **immediately** filled and
    /// center-cropped to the request's format (`ImageRGB.fitted`): a request never keeps a
    /// full-size photo (48 Mpx would weigh 576 MB of floats for the whole render). `nil`: txt2img
    /// — one way of doing things, not two APIs.
    package var image: ImageRGB? { didSet { fit() } }
    /// **The last frame a video ends on** (`last_image` of MiniMax H3's fl2va): held at the end as `image` is at the
    /// start, by a model that holds its frames (`DenoisingModule.holdsStartImage`), refused by any other. Filled and
    /// centre-cropped to the format at once, as `image`. With `image`, the video goes from one to the other; alone, it ends
    /// there.
    package var lastImage: ImageRGB? { didSet { fit() } }
    /// **The codec a video is written in** (`Movie.Format`): HEVC unless another is asked, chosen before the render since
    /// the frames go into it as the decoder makes them. Read only by a family whose render is a video
    /// (`FamilyTraits.video`).
    package var videoFormat: Movie.Format = .hevc
    /// **How many frames a video has**, one of its family's lengths (`FamilyTraits.videoLengths`); `nil`: the shortest.
    package var videoFrames: Int? = nil
    /// diffusers' `strength` (`Strength`), in `]0 ; 1]`. No effect without `image`.
    package var strength: Double
    /// **The editing reference images** ("change her jacket to red"): the denoiser re-reads them
    /// at each layer, and the generated image starts from noise — nothing to do with `image`,
    /// which is its starting point. Each keeps **its own** aspect ratio, at the size the denoiser
    /// gives it (`DenoisingModule.preparedReferences`): Qwen-Image-2.1 at ~1024² at multiples of 32
    /// (Pillow's Lanczos) — whatever the request's format.
    /// Qwen-Image-2.1's encoder also SEES them: the prompt names them `<image1>`, `<image2>`… in this
    /// order, and the first is the image being edited. Empty: no editing. Only the denoisers that
    /// announce it read them (`readsReferences`), as many as their pipeline takes.
    package var references: [ImageRGB] = []
    /// **A preview at each step** (`Event.preview`, `Engine.Preview`). False by default: nothing
    /// is then computed or copied.
    package var previews: Bool
    /// **The update rule of each step** (`Solver`): Euler, the one the Turbo models were distilled
    /// for, unless another is asked — the same steps, the same σ, another walk between them. Only the
    /// models whose `DenoisingModule.solvers` name it accept it; the app offers them in Developer Mode.
    package var solver: Solver = .euler
    /// **Variations** (`Variation`): the seed's starting noise turned towards other seeds', in order —
    /// cousins of the image `seed` gives, its composition kept in proportion to `strength`
    /// (`Variation.Amount`). Empty: the seed's noise, to the bit. Only the noise changes:
    /// the text, the images and the render cache's keys do not see it. In a batch, each seed is turned
    /// by the same variations.
    package var variations: [Variation] = []
    /// **The writer's instruction for a short prompt** (the system turn, `PromptWriterInstructions`): a family that reads
    /// only a detailed description of the whole image (`FamilyTraits.shortPrompt`) has a prompt under its threshold
    /// written out first, as the render's own first stage (`Engine.Stage.writing`), and renders that; an edit's (a request
    /// with references) is the family's edit instruction, the writer seeing the references. `nil`: the prompt as typed,
    /// whatever its length.
    package var rewrite: String? = nil
    /// **What the writer made of the prompt before this render was taken again** (`RenderLoop.keeping`): read in the prompt's
    /// place, nothing written twice. `nil` for a render from its start.
    package var written: String?
    /// **The family's workaround** (`FamilyTraits.workaround`), asked by its button: read only by a family that declares
    /// one, on a request that brings no picture — an edit already reads its own.
    package var workaround = false
    /// **The files it is rendered with**, by their place in the library (`Library.places(_:naming:)`), for the components
    /// named; the others, the library's choice at the render. A job of the queue names them all: a choice made while it waits
    /// is not its.
    package var weights: [Component: String] = [:]

    /// The most steps a request may ask for. The Turbo models are distilled for 6 to 8; the cap is
    /// there for what does not come from the stepper — a PNG's metadata, `silicontrol --steps`, the
    /// API — where 2·10⁹ steps would allocate the schedule (8 GB) before the first evaluation.
    package static let maximumSteps = 50

    /// What a request refuses, before any computation.
    package enum Failure: Error, CustomStringConvertible, Equatable {
        /// An empty or blank prompt: every model refuses it (Anima would have no token to
        /// encode; the others would render an image nothing asked for).
        case emptyPrompt
        /// A number of steps outside `1...maximumSteps`.
        case steps(Int)
        /// References given to a denoiser that reads none.
        case references(model: String)
        /// A solver the model's sampler does not walk.
        case solver(Solver, model: String)
        /// A last image given to a model that ends on none (`lastImage`).
        case lastImage(model: String)
        /// A length the model's videos do not come in.
        case videoLength(Int, model: String)
        /// A prompt longer than its encoder reads, counted without the template (`admitPrompt`).
        case promptTooLong(tokens: Int, max: Int)
        /// A prompt shorter than the model's text encoder is ever handed (`FamilyTraits.ShortPrompt.floor`).
        case promptTooShort(tokens: Int, min: Int)
        /// A guidance scale the model does not combine at: not finite, or asking an unconditional pass its DiT does not run.
        case guidance(Double, model: String)
        package var description: String {
            switch self {
            case .references(let model): return "\(model) does no reference editing"
            case .emptyPrompt: return "empty prompt: there is nothing to render"
            case .steps(let n): return "\(n) steps: a render takes between 1 and \(Request.maximumSteps)"
            case let .solver(solver, model): return "\(model) does not offer the \(solver.rawValue) solver"
            case .lastImage(let model): return "\(model) does not end on an image"
            case let .videoLength(frames, model): return "\(model) makes no video of \(frames) frames"
            case let .promptTooLong(tokens, max):
                return "the prompt is \(tokens) tokens long, this model reads at most \(max): shorten it"
            case let .promptTooShort(tokens, min):
                return "the prompt is \(tokens) tokens long, this model reads at least \(min): write it out"
            case let .guidance(g, model): return "\(model) does not render at a guidance of \(g)"
            }
        }
    }

    /// **The longest prompt any family renders: 1 024 tokens** of the prompt alone, the template's
    /// left out — per tokenizer when a family has two (Anima). diffusers cuts Z-Image, Anima and Krea 2
    /// at 512 (`max_sequence_length`, a pipeline default, not a bound of the models: their DiTs and
    /// RoPE take longer texts) and does not bound Qwen-Image-2.1; ComfyUI bounds none of them, and the
    /// long prompts users share are written there. 1 024 is Qwen-Image's own cut; past 512 the models
    /// read texts longer than diffusers ever hands them.
    package static let maximumPromptTokens = 1024

    /// **A seed drawn at random**: the rack's dice, a render whose seed is not Fixed, a variation's own, `silicontrol add`
    /// without `--seed` — every draw of the app, in this one range.
    package static func drawnSeed() -> UInt64 { UInt64.random(in: 0...UInt64(UInt32.max)) }

    /// **No prompt is ever cut in silence**: past its bound a prompt is refused, so an image always
    /// answers the whole prompt. `tokens` and `max` count the prompt's own tokens, the template's left
    /// out: what the user can shorten.
    package static func admitPrompt(tokens: Int, max: Int) throws {
        guard tokens <= max else { throw Failure.promptTooLong(tokens: tokens, max: max) }
    }

    package init(_ prompt: String, width: Int, height: Int, seed: UInt64 = 42, steps: Int? = nil,
                loras: [LoRAEntry] = [], image: ImageRGB? = nil, strength: Double = Strength.defaultValue,
                previews: Bool = false) {
        self.prompt = prompt; self.width = width; self.height = height; self.seed = seed
        self.steps = steps; self.loras = loras; self.image = image; self.strength = strength
        self.previews = previews
        fit()   // `didSet` does not run inside an `init`
    }

    /// The `resolution × resolution` square — the common case, written short.
    package init(_ prompt: String, resolution: Int = 1024, seed: UInt64 = 42, steps: Int? = nil,
                loras: [LoRAEntry] = [], image: ImageRGB? = nil, strength: Double = Strength.defaultValue,
                previews: Bool = false) {
        self.init(prompt, width: resolution, height: resolution, seed: seed, steps: steps,
                  loras: loras, image: image, strength: strength, previews: previews)
    }

    /// **An image of a call**: what may differ from one image of a render to the next while every stage stays open — the
    /// seed, the solver's walk, the starting image's strength (`Engine.renderBatch`). A lot is cells that differ by their
    /// seed; a series' train, cells that differ by any of these (`SiliconedApp`'s `Job.rendersAs`).
    package struct Cell: Sendable, Hashable, Codable {
        package var seed: UInt64
        package var solver: Solver
        package var strength: Double
        package init(seed: UInt64, solver: Solver = .euler, strength: Double = Strength.defaultValue) {
            (self.seed, self.solver, self.strength) = (seed, solver, strength)
        }
    }

    /// The request's own image: its seed, its solver, its strength.
    package var cell: Cell { Cell(seed: seed, solver: solver, strength: strength) }

    /// The request as it renders `cell`.
    package func rendering(_ cell: Cell) -> Request {
        var r = self
        (r.seed, r.solver, r.strength) = (cell.seed, cell.solver, cell.strength)
        return r
    }

    /// The image at the current format. A format refused by `Format` is not fitted (the render
    /// will throw on the format, not here); an image already at the format comes back as is, bit
    /// for bit.
    private mutating func fit() {
        guard (try? Format.check(width: width, height: height)) != nil else { return }
        if let source = image, source.width != width || source.height != height { image = source.fitted(width: width, height: height) }
        if let source = lastImage, source.width != width || source.height != height { lastImage = source.fitted(width: width, height: height) }
    }
}

extension Request {
    /// **The renders a form may take, to prepare ahead** (`EngineWorker.prepare`): this one, then the family's
    /// workaround where the form offers it (`FamilyTraits.workaround`, no picture read): its button's first click then
    /// compiles nothing, and the text to image keeps its preparation first.
    package func formRenders(offeringWorkaround: Bool) -> [Request] {
        guard offeringWorkaround else { return [self] }
        var w = self
        w.workaround = true
        return [self, w]
    }
}
