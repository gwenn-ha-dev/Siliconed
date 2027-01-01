import Foundation
import SiliCore

/// **The product, as a library: a prompt goes in, pixels come out.**
///
/// The engine knows no word of the image; this type is Siliconed's side of the seam. It holds what a render emits and
/// the queue renders go through (`Facade.swift`); a family's pipeline — text, [image encoding,] denoising,
/// decoding — is computed by the engine.
///
/// 1. **It prints nothing and writes nothing.** It renders pixels and a trace; the PNG, an index of the outputs and the
///    on-screen timings remain the caller's business.
/// 2. **Everything that varies from one request to the next is in `Request`**: two requests can differ within one process.
/// 3. **One render at a time, and it is enforced, not recommended** (`Engine.inTurn`).
///
/// **The naming rule**: what the engine *emits* is nested in `Engine` (`Render`, `Event`, `Plan`, `Stage`, `Preview`,
/// `Progress`, `Timings`, `Footprints`); what the caller *builds* is at the top level (`Request`, `Model`, `ImageRGB`,
/// `Library`, `Cancellation`). The one error that leaves the engine is `EngineError` (`EngineError.swift`); inside the
/// package, each reader keeps its `Failure`, folded at the door.
package final class Engine: Sendable {

    // ── what comes out ────────────────────────────────────────────────────────────────────

    /// What each phase cost. `text`, `encoding`, `denoising` and `decoding` partition
    /// `total`; `tokenizer` and `encoder` are indented within `text` — the lesson learned on
    /// decompositions that partition nothing. `encoding`: the img2img image, 0 without one.
    package struct Timings: Sendable, Codable, Equatable {
        package var tokenizer = 0.0, encoder = 0.0, text = 0.0
        package var encoding = 0.0, denoising = 0.0, decoding = 0.0, total = 0.0
        /// **A short prompt written out** (`Request.rewrite`), before the family's render: the batch's first image's, in its
        /// `total` — the seconds the image took at the wall. 0 when nothing was written.
        package var writing = 0.0
        package init() {}

        private enum CodingKeys: String, CodingKey { case tokenizer, encoder, text, encoding, denoising, decoding, total, writing }
        /// A file of kept latents written before `writing` existed reads as one with none.
        package init(from decoder: any Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            func read(_ k: CodingKeys) throws -> Double { try c.decodeIfPresent(Double.self, forKey: k) ?? 0 }
            (tokenizer, encoder, text) = (try read(.tokenizer), try read(.encoder), try read(.text))
            (encoding, denoising, decoding, total, writing) = (try read(.encoding), try read(.denoising), try read(.decoding),
                                                               try read(.total), try read(.writing))
        }
    }

    /// **What a stage of a render held**, as the engine's stages told it (`SiliCore.Stages`): the engine's stages opened
    /// while it was the one under way, never a sample of the family's own. A family announces a stage before it opens
    /// its engine's stages. A stage whose result came from `RenderCache` has none.
    package struct Held: Sendable, Codable, Equatable {
        package var stage: Stage
        /// What the footprint held at its most above the process's floor while the stage's engine stages lived, and
        /// what their plans counted for it above that floor (P − floor: the arena and Core AI's shares), under which B:
        /// the largest of its engine stages.
        package var held = 0, counted = 0, budget = 0
        /// The process's footprint at its most while the stage lived.
        package var process = 0
        /// What the Neural Engine held for the process at its most meanwhile, outside `process` and so under no limit
        /// (`SiliCore.Memory.neural`); `nil` in a render made before it was read.
        package var neuralMemory: Int?
        /// The ring's slots the largest of its plans read through; 0 when every group was kept.
        package var ring = 0
        /// The groups of weights of its largest engine stage, and those it kept in memory (from the start and in
        /// flight): the others were read from the disk at each use, through the ring.
        package var groups = 0, kept = 0
        /// What Core AI compiled for it, in seconds (functions its cache did not hold), and whether it compiles now.
        package var compilation = 0.0
        package var compiling = false
        /// The share of the stage's work the Neural Engine computed (as the family counts it); `nil` when it ran none.
        package var neuralEngine: Double?
        /// **Its block's cycles as they ran** (a DiT's evaluations, every image of a batch in turn: one block for the
        /// batch), in every render; empty for a stage without a block.
        package var cycles: [Cycle] = []
        /// **What its engine stages' calls executed, over their spans** (`SiliCore.Stages.Work`), in every render: a text
        /// encoder's, a decoder's each image, the DiT's whole.
        package var work: [Work] = []
        /// **The operations that weigh, which its calls executed** (`SiliCore.Stages.Work.operations`), the most FLOP first,
        /// in every render; `nil` in a render told by a version that did not list them.
        package var operations: [Executed]?
        /// **What the trace recorded** (`SiliCore.Stages.tracing`, the debug live switch): each engine stage's opening and
        /// close piece by piece, and its runs of calls outside a block's cycles; empty when it was off.
        package var traces: [StageTrace] = []
        package init(stage: Stage) { self.stage = stage }

        /// **The Neural Engine's share of its block's shareable rows**, 0 to 1: over its cycles so far, or its last one's (`now`).
        /// The block says its own (`neuralEngine`) only when it closes: until a cycle ended, `nil`, which is not a share of none.
        package func neuralShare(now: Bool = false) -> Double? {
            let cycles = now ? cycles.suffix(1) : cycles[...]
            let shareable = cycles.reduce(0) { $0 + $1.shareable }
            return shareable > 0 ? Double(cycles.reduce(0) { $0 + $1.rows }) / Double(shareable) : neuralEngine
        }
    }

    /// **An operation a stage's calls executed, and how many times** (`SiliCore.Ceiling.Operation`).
    package struct Executed: Sendable, Codable, Equatable {
        package let operation: Ceiling.Operation
        package let runs: Int
        package init(_ operation: Ceiling.Operation, runs: Int) { (self.operation, self.runs) = (operation, runs) }
        /// What the arithmetic asked for it, where the model did not, as the terminal names it: `rotation`, `low_rank`.
        package var added: String? { operation.added.map { $0 == .rotation ? "rotation" : "low_rank" } }

        /// Those of `all`, the same operation's runs summed, the most FLOP first (then by name: one order).
        package static func summed(_ all: [Executed]) -> [Executed] {
            Dictionary(all.map { ($0.operation, $0.runs) }, uniquingKeysWith: +).map { Executed($0, runs: $1) }
                .sorted { ($1.operation.flops * $1.runs, $0.operation.key) < ($0.operation.flops * $0.runs, $1.operation.key) }
        }
    }

    /// **What an engine stage's calls executed, over their span**: its TFLOP/s, its seconds, where it ended on the
    /// machine series' clock (`MachineSeries`), the fraction of its FLOP the Neural Engine executed.
    package struct Work: Sendable, Codable, Equatable {
        package var tflops, seconds: Double
        package var end: Double?
        package var aneFraction: Double
        /// Under the debug live switch, a block's work at every share the Neural Engine could take (`SiliCore.Stages.Split`).
        package var split: Stages.Split?
        package init(tflops: Double, seconds: Double, end: Double? = nil, aneFraction: Double = 0, split: Stages.Split? = nil) {
            (self.tflops, self.seconds, self.end, self.aneFraction, self.split) = (tflops, seconds, end, aneFraction, split)
        }
    }

    /// **Where a run's seconds went, unit by unit** (`SiliCore.Stages.Occupancy`, the debug live switch): its seconds,
    /// each unit's busy seconds, where each stood idle — between two of its calls with a step of the GPU alone between
    /// them, at the start of a group, between two calls of one stretch, inside a call, before its first call and after its last —,
    /// what the Neural Engine's calls waited for their copies of the weights past the rest, what the GPU stood idle while
    /// the ring's weights were waited for, each step's calls on each unit, the calls whose end was not read.
    package struct Occupancy: Sendable, Codable, Equatable {
        package struct Idle: Sendable, Codable, Equatable {
            package var acrossAlone = 0.0, atGroups = 0.0, between = 0.0, outside = 0.0
            /// Between two command buffers of one call; `nil` in a render made before they were read.
            package var inside: Double?
            package init() {}
        }
        package struct Step: Sendable, Codable, Equatable {
            /// `ane`, `beside` (the GPU past the Neural Engine's rows), `alone` (the GPU's own step), `edge`,
            /// `copy` (the CPU's copies of the Neural Engine's weights), `ring` (the waits for the ring's weights).
            package var unit, name: String
            package var calls, rows: Int
            package var seconds, tflops: Double
        }
        package var seconds, ane, gpu: Double
        package var aneIdle = Idle(), gpuIdle = Idle()
        package var copyWait = 0.0
        /// `nil` in a render made before it was read.
        package var ringWait: Double?
        package var steps: [Step] = []
        package var unread = 0
        package init(seconds: Double, ane: Double, gpu: Double) { (self.seconds, self.ane, self.gpu) = (seconds, ane, gpu) }
    }

    /// **An engine stage under the trace** (the debug live switch): its name; its opening and its close, piece by piece
    /// (seconds), from when each began on the memory series' clock; its runs of calls outside a block's cycles (groups run
    /// once, a decoder's bands).
    package struct StageTrace: Sendable, Codable, Equatable {
        package struct Piece: Sendable, Codable, Equatable {
            package var name: String
            package var seconds: Double
        }
        package var name: String
        package var opened: Double?, closed: Double?
        package var opening: [Piece] = [], closing: [Piece] = []
        package var runs: [Occupancy] = []
        package init(name: String) { self.name = name }
    }

    /// **A cycle of a block, as it ran** (`SiliCore.Stages.Cycle`): one DiT evaluation. The Neural Engine's rows of those
    /// it could take, by its unit (0: the GPU alone); whether it visits the share of none (`Block.zero`: this Mac's κ
    /// unknown, or the share predicted the fastest); its seconds; and **its rates, in TFLOP/s**: the block's — what its
    /// calls executed over its own seconds, what its start loaded for a move left out —, and each unit's over its own
    /// calls (nil: not timed — the GPU alone, a block's last cycle). **Where it lies in the render**: its end, in seconds
    /// on the machine series' clock (`MachineSeries`, from the render's start) — where the Machine window marks a move of
    /// the share and reads its rows.
    package struct Cycle: Sendable, Codable, Equatable {
        package var rows, shareable, unit: Int
        package var zero: Bool
        package var seconds: Double
        package var tflops: Double
        package var neuralEngine: Double?, gpu: Double?
        package var end: Double?
        /// Where its seconds went, unit by unit: under the debug live switch only.
        package var occupancy: Occupancy?
        package init(rows: Int, shareable: Int, unit: Int, zero: Bool = false, seconds: Double, tflops: Double = 0,
                     neuralEngine: Double? = nil, gpu: Double? = nil, end: Double? = nil,
                     occupancy: Occupancy? = nil) {
            (self.rows, self.shareable, self.unit, self.zero, self.seconds) = (rows, shareable, unit, zero, seconds)
            (self.tflops, self.neuralEngine, self.gpu) = (tflops, neuralEngine, gpu)
            (self.end, self.occupancy) = (end, occupancy)
        }
    }

    /// **What a render held**, stage by stage, and what the Neural Engine took of it.
    package struct Footprints: Sendable, Codable, Equatable {
        /// In the order of the render's stages; a stage that opened no engine stage is absent.
        package var stages: [Held] = []
        /// **The Neural Engine's share** of the render's work, 0 to 1: each stage's share weighted by the seconds its
        /// engine stages lived. `nil` for a render whose stages ran none.
        package var neuralEngine: Double?
        package init() {}
    }

    /// An image and what it took to get it. **No file has been written.**
    ///
    /// In a batch, each image has its own `Render`; the text (and the input image) are paid for only
    /// once, so `timings.text` and `timings.encoding` hold only for the first, and the `total`s
    /// of a batch's images partition the batch's time.
    package struct Render: Sendable {
        /// What requested it — for the PNG metadata and an app's history.
        package let model: String
        package let prompt: String
        package let seed: UInt64
        package let steps: Int
        package let loras: [LoRAEntry]
        /// The image, planar `[3, height, width]`, fp32 around `[-1, 1]` (not clamped); a video's first frame, its poster.
        package let image: ImageRGB
        /// **A video's movie** (a family of `FamilyTraits.video`): the MP4 with its sound; `nil` for an image.
        package var movie: Movie.File? = nil
        /// The evaluations done.
        package let evaluations: Int
        /// The img2img strength; `nil` in txt2img. Stamped as the render hands the image over (`renderBatchInTurn`).
        package var strength: Double? = nil
        /// The first step executed and its σ (0 and 1 in txt2img).
        package let startStep: Int
        package let startSigma: Float
        package var timings: Timings
        package var footprints: Footprints
        /// The prompt's own tokens, its template's left out.
        package let tokens: Int
        /// **The prompt as typed**, when the render wrote it out (`Request.rewrite`): `prompt` is then the writer's, the one
        /// the model read. The image's metadata says the typed one (`prompt`, `parameters`: what a recipe gives back, and the
        /// writer, greedy, writes the same again) and the model's beside it (`model_prompt`), as a named subject's rewrite.
        package var typed: String? = nil
        /// **The update rule** (`Request.solver`); `euler` writes nothing in the metadata.
        package var solver: Solver = .euler
        /// **The guidance scale it was rendered at**, the request's or the model's own (`DenoisingModule.defaultGuidance`),
        /// its neutral scale included: what a recipe asks again. `nil`: a model without guidance; nothing written.
        package var guidance: Double? = nil
        /// **Rendered by the family's workaround** (`FamilyTraits.runsWorkaround`): written in the metadata, read back by
        /// a recipe. Stamped as the render hands the image over (`renderBatchInTurn`).
        package var workaround = false
        /// **The variations its noise was turned by** (`Request.variations`), those of null
        /// strength left out; empty for an ordinary render.
        package var variations: [Variation] = []
        /// **The model's displayed name** (`ModelCard.name`): `Z-Image Turbo`, or an imported fine-tune's
        /// own. `nil`: the family identifier `model` stands for it.
        package var modelName: String? = nil
        /// Rendered with an imported DiT rather than the publisher's — then no Civitai page is claimed
        /// for the model (`Infotext.civitaiModelVersion`).
        package var isImportedModel = false
        /// Per LoRA of `loras`, in order: its name and the sha256 of its file (`LoRAOrigin(_:)`), stamped on each
        /// image as the render hands it over (`renderBatchInTurn`); empty for a `Render` made otherwise (a test's).
        package var loraOrigins: [LoRAOrigin] = []
        /// **The file each component was read from, and its format** (`Model.files`), stamped as the render hands the image over.
        package var weights: [WeightsFile] = []

        /// The PNG key that keeps the model's prompt, beside `prompt`.
        package static let modelPromptKey = "model_prompt"

        /// **The generation metadata**, as `png()` writes it (`iTXt` chunks). ASCII keys, readable
        /// values; **no date** — two identical renders must remain two identical files.
        ///
        /// Enough to redo a **txt2img** on the same machine and the same version. **Not an img2img**: the source image is not included
        /// (the `image` key says so), and a LoRA appears only by its file name. `parameters` says the
        /// same render again for Civitai (`Infotext`), with the app's version: identical renders of
        /// one version stay identical files.
        package var metadata: [String: String] {
            var m = ["prompt": typed ?? prompt, "seed": "\(seed)", "model": model, "steps": "\(steps)",
                     "format": "\(image.width)x\(image.height)",
                     "Software": "Siliconed"]
            if let strength {
                m["strength"] = String(format: "%.2f", strength)
                m["image"] = "source not included"
            }
            if typed != nil { m[Self.modelPromptKey] = prompt }
            if solver != .euler { m["solver"] = solver.rawValue }
            if let guidance { m["guidance"] = "\(guidance)" }
            if workaround { m["workaround"] = "yes" }
            if let movie { m["frames"] = "\(movie.frames)" }
            // `seed` stays the origin's: the variations turn its noise, in order (`Variation.text`).
            if !variations.isEmpty { m["variation"] = Variation.text(variations) }
            if !loras.isEmpty {
                m["lora"] = loras.map { "\((($0.path as NSString).lastPathComponent)):\(String(format: "%.2f", $0.strength))" }
                    .joined(separator: ",")
            }
            for file in weights { m[file.component.key] = file.text }
            // Beside the keys above, which the app reads back (`Recipe`): Civitai reads this one only.
            m["parameters"] = parameters()
            return m
        }

        /// **The strength a render of `request` is recorded with**: the starting image's, `nil` without one — an edit's
        /// references are not a starting image, nor is a frame the model holds (`DenoisingModule.holdsStartImage`): no
        /// step of it is skipped, whatever the request's strength field holds.
        package static func strength(of request: Request, holdsStart: Bool) -> Double? {
            request.image != nil && !holdsStart ? request.strength : nil
        }

        /// What a LoRA is known by outside the app: its name and the sha256 of the
        /// `.safetensors` it was imported from, `nil` when it is not known.
        package struct LoRAOrigin: Sendable, Equatable {
            package let name: String
            package let sha256: String?
            package init(name: String, sha256: String?) { self.name = name; self.sha256 = sha256 }
        }

        /// **The `parameters` chunk** — the same render in A1111's text, the format Civitai reads
        /// (`Infotext`). `version`: the app's, `Infotext.appVersion` by default.
        package func parameters(version: String? = Infotext.appVersion) -> String {
            let lora = loras.enumerated().map { i, entry in
                let origin = i < loraOrigins.count ? loraOrigins[i] : nil
                return Infotext.LoRA(name: origin?.name ?? (entry.path as NSString).lastPathComponent,
                                     strength: entry.strength, sha256: origin?.sha256)
            }
            return Infotext.text(prompt: typed ?? prompt, steps: steps, sampler: solver, guidance: guidance ?? 1, seed: seed,
                                 width: image.width, height: image.height, model: modelName ?? model,
                                 strength: strength, loras: lora, weights: weights,
                                 civitaiModelVersion: isImportedModel ? nil : Infotext.civitaiModelVersion(model: model),
                                 version: version)
        }

        /// The sRGB PNG, metadata included.
        package func png() throws(EngineError) -> Data { try image.png(metadata: metadata) }

        /// **`metadata` read back**: what a Siliconed PNG says about its render (`PNG.text`, then
        /// this). Pure: no library is consulted, so nothing here says whether the model or a LoRA is
        /// installed — that is the caller's to resolve, and to say.
        ///
        /// What it cannot give back, by construction of `metadata`:
        /// - **the model card**, only its family (`z-image`): an imported fine-tune writes the
        ///   family's name, not its own;
        /// - **a LoRA's path**, only its file name (`flat.safetensors`);
        /// - **an img2img's source image** (`image = source not included`), nor an edit's references:
        ///   an edit writes nothing that tells it from a txt2img.
        ///
        /// Each field is `nil` when its key is absent **or unreadable**; `unreadable` lists the keys
        /// that were there but did not parse, so the caller can say so instead of guessing.
        package struct Recipe: Sendable, Equatable {
            /// The family, as `Render.model` writes it (`z-image`, `qwen-image-2.1`…).
            package var model: String?
            package var prompt: String?
            package var seed: UInt64?
            package var steps: Int?
            package var width: Int?, height: Int?
            /// The stack in its order; `path` is **the file name only**, as written.
            package var loras: [LoRAEntry] = []
            /// The img2img strength; `nil` in txt2img.
            package var strength: Double?
            /// An img2img: the image it started from is not in the file.
            package var sourceImageMissing = false
            /// `Request.solver`; `euler` when the key is absent (every render before it).
            package var solver: Solver = .euler
            /// `Request.guidance`; `nil` when the key is absent (a model without guidance, every render before it).
            package var guidance: Double?
            /// `Request.workaround`; false when the key is absent.
            package var workaround = false
            /// A video's frames (`Request.videoFrames`); `nil` for a picture, and a video made before they were written.
            package var frames: Int?
            /// The variations its noise was turned by, in order (`Request.variations`); empty for an
            /// ordinary render.
            package var variations: [Variation] = []
            /// The file each component was read from: its name and its format; empty in an image made before they were written.
            package var weights: [Component: File] = [:]
            package struct File: Sendable, Equatable {
                package let name: String
                package let format: WeightFormat?
            }
            /// Keys present whose value did not parse, sorted.
            package var unreadable: [String] = []

            /// `nil` unless `Software` is `Siliconed`: another program's keys (ComfyUI's `prompt`
            /// is a JSON graph) are not interpreted.
            package init?(metadata m: [String: String]) {
                guard m["Software"] == "Siliconed" else { return nil }
                var bad: [String] = []
                func read<T>(_ key: String, _ parse: (String) -> T?) -> T? {
                    guard let raw = m[key] else { return nil }
                    if let v = parse(raw.trimmingCharacters(in: .whitespaces)) { return v }
                    bad.append(key)
                    return nil
                }
                model = read("model") { $0.isEmpty ? nil : $0 }
                prompt = m["prompt"]
                seed = read("seed") { UInt64($0) }
                steps = read("steps") { Int($0).flatMap { (1...Request.maximumSteps).contains($0) ? $0 : nil } }
                if let f = read("format", { Format.parse($0).flatMap { $0.width > 0 && $0.height > 0 ? $0 : nil } }) {
                    width = f.width; height = f.height
                }
                strength = read("strength") { Double($0).flatMap { $0 > 0 && $0 <= 1 ? $0 : nil } }
                sourceImageMissing = strength != nil || m["image"] != nil
                solver = read("solver") { Solver(rawValue: $0) } ?? .euler
                guidance = read("guidance") { Double($0).flatMap { $0.isFinite ? $0 : nil } }
                workaround = read("workaround") { $0 == "yes" ? true : nil } ?? false
                frames = read("frames") { Int($0).flatMap { $0 > 0 ? $0 : nil } }
                variations = read("variation") { Variation.parse($0) } ?? []
                for c in Component.allCases {
                    weights[c] = read(c.key) { WeightsFile.parse($0).map { File(name: $0.name, format: $0.format) } }
                }
                if let raw = m["lora"] {
                    // `name:0.80,…`. A file's name may hold colons and commas: an entry ends at the comma after a strength,
                    // always written with its two decimals, and what comes before belongs to the name.
                    var name = ""
                    for piece in raw.split(separator: ",", omittingEmptySubsequences: false) {
                        guard let end = piece.firstMatch(of: /:(-?\d+\.\d\d)\s*$/), let s = Double(end.1),
                              !piece[..<end.range.lowerBound].allSatisfy(\.isWhitespace) else { name += piece + ","; continue }
                        loras.append(LoRAEntry((name + piece[..<end.range.lowerBound]).trimmingCharacters(in: .whitespaces), strength: s))
                        name = ""
                    }
                    if name.contains(where: { $0 != "," && !$0.isWhitespace }) { bad.append("lora") }
                }
                unreadable = bad.sorted()
            }
        }
    }

    /// **What is about to be paid for**, announced before any computation (`Event.start`).
    package struct Plan: Sendable {
        /// The denoiser's plan of each image, in image order (one outside a batch): its evaluations (the last `total` of
        /// its `step` events), starting step and σ — its cell's strength sets them (`Request.Cell`).
        package let images: [DenoisingPlan]
        /// The stages that will run, in order — `image` only in img2img. The text and the input
        /// image run only once per batch; denoising and decoding, per image.
        package let stages: [Stage]
    }

    /// A render's stages, as `Event.stage` announces them.
    package enum Stage: String, Sendable, Codable, CaseIterable {
        /// A short prompt written out by the writer (`Request.rewrite`), before the render's plan: announced only when it runs.
        case writing
        case text, image, denoising, decoding
    }

    /// **Progress, for whoever wants to display it.** The engine emits, it does not format.
    ///
    /// The order of a successful render: [`stage(.writing)` … `written`, when a short prompt is written out], `start`, then `stage(.text)` … `text`, [`stage(.image)`
    /// … `encoding`], then for each image of the batch `stage(.denoising)` and its `step`s (and
    /// `preview`s if requested), then for each `stage(.decoding)`, `decoding`, `image`; an image lost
    /// ends in `unusable` instead (one whose latent is not finite, right after its steps, never decoded). A stage is
    /// announced before its sessions are planned: what a plan takes is its stage's. The `warning`s
    /// can fall anywhere. The closure is called **on the render thread**, synchronously: it must
    /// return quickly (the engine's process writes each event to the app's pipe there, `WorkerServer`).
    package enum Event: Sendable {
        case start(Plan)
        /// **The start of a stage** — emitted BEFORE it begins, so the bar moves during the text
        /// encoder and the decoder. `image`: the index in the batch (0 for the text and the input
        /// image, which run only once).
        case stage(Stage, image: Int)
        /// **The prompt the render reads**, written by the writer from the one typed (`Stage.writing`, `Request.rewrite`):
        /// before `start`, once a batch.
        case written(String)
        /// `tokens`: the prompt's own, its template's left out (`Render.tokens`).
        /// `cached`: the conditioning was read back from `RenderCache` — its seconds are the cache's, not
        /// the encoder's, and say nothing of the next prompt.
        case text(tokens: Int, tokenizer: Double, encoder: Double, cached: Bool = false)
        /// The img2img image is encoded and mixed with the noise.
        case encoding(seconds: Double)
        /// **One denoiser evaluation**, numbered the same way for every model: `index` from
        /// 1 to `total`, `total` = the evaluations actually paid for (`Plan.evaluations`).
        /// `sigma`: the σ evaluated. The grid is the one this step evaluated, in latent cells.
        case step(image: Int, index: Int, total: Int, sigma: Float, seconds: Double,
                 latentGridHeight: Int, latentGridWidth: Int)
        /// The x̂₀ prediction of the step that just finished, projected (`Request.previews`).
        case preview(Preview)
        case decoding(seconds: Double)
        /// **An image of the batch is ready** — the last event of each image.
        case image(index: Int, Render)
        /// **An image of the batch is lost** — the last event of that image, in place of `image`: a non-finite value
        /// in its latent (`stage` `.denoising`, said before any decoding is announced) or in its pixels (`.decoding`).
        /// A batch that loses them all ends in `EngineError.nonFiniteImage`: `.denoising` when no latent was finite,
        /// `.decoding` otherwise.
        case unusable(image: Int, stage: Stage)
        /// What the library would otherwise write to standard error: a fallback, a non-finite value…
        case warning(String)
        /// **What the stages held so far**, read in the engine's ledger: after each stage's start, each step and each
        /// result, so that a display follows the memory as it is taken.
        case held([Held])
        /// **The footprint's and the calls' buckets since the last of these** (`MachineSeries`, a delta), sent with each
        /// `held`; the app
        /// keeps the series whole.
        case series(MachineSeries)
    }

    /// **An honest progress fraction, and the time remaining**, drawn from the events alone.
    ///
    /// The unit is **the DiT evaluation**, which dominates everything: a render is worth
    /// `text + [image] + Σ evaluations + images × decoding` units. The non-DiT stages weigh what
    /// they weighed in measured 512² renders, rounded up: text 0.5 evaluation (Z-Image 0.54 · Anima
    /// 0.22 · Krea 2 0.25), input image 0.15 (0.06 to 0.14), decoding 0.2 (0.05 to 0.17). The
    /// fraction never goes backwards and is 1 once the last image is delivered or lost.
    ///
    /// The time remaining comes **from the steps already done**, never from a constant: the speed
    /// depends on the machine, the heat and the page cache. The time remaining therefore exists only
    /// **after the first step**; decoding counts what it cost in this render, or 0.2 of a step before
    /// the first. An image lost at the DiT (`unusable` at `denoising`) is never decoded: its decoding counts as done.
    package struct Progress: Sendable {
        package static let textWeights = 0.5, imageWeights = 0.15, decodingWeights = 0.2

        private var total = 1.0, done = 0.0
        /// The images, and the evaluations of them all.
        private var images = 0, evaluations = 0
        private var secondsSteps = 0.0, firstStep = 0.0, stepsDone = 0
        private var decoding: Double?, decodingsDone = 0

        package init() {}

        /// `[0, 1]`.
        package var fraction: Double { min(1, done / total) }

        /// In seconds; `nil` before the first step.
        package var estimatedRemaining: Double? {
            guard stepsDone > 0 else { return nil }
            // The first step also pays what the call pays once — its compilations, its weights read —: it stands for the others
            // only while it is alone.
            let step = stepsDone > 1 ? (secondsSteps - firstStep) / Double(stepsDone - 1) : firstStep
            let remainingSteps = max(0, evaluations - stepsDone)
            let remainingDecodings = max(0, images - decodingsDone)
            return Double(remainingSteps) * step
                + Double(remainingDecodings) * (decoding ?? Progress.decodingWeights * step)
        }

        package mutating func receive(_ event: Event) {
            switch event {
            case .start(let plan):
                // A single `Progress` for an app's whole life: a render's time remaining is drawn
                // only from ITS steps, not from the previous render's (another model, another format).
                self = Progress()
                images = plan.images.count
                evaluations = plan.images.reduce(0) { $0 + $1.evaluations }
                total = Progress.textWeights + (plan.stages.contains(.image) ? Progress.imageWeights : 0)
                    + Double(evaluations) + Double(images) * Progress.decodingWeights
            case .text: done += Progress.textWeights
            case .encoding: done += Progress.imageWeights
            case let .step(_, _, _, _, seconds, _, _):
                done += 1
                if stepsDone == 0 { firstStep = seconds }
                secondsSteps += seconds; stepsDone += 1
            case .decoding(let seconds):
                done += Progress.decodingWeights
                decoding = seconds; decodingsDone += 1
            case .unusable(_, .denoising):
                // Lost after its steps, never decoded: its decoding counts as done, so that the fraction still reaches 1
                // and the time remaining no longer counts it.
                done += Progress.decodingWeights
                decodingsDone += 1
            case .stage, .written, .preview, .image, .unusable, .warning, .held, .series: break
            }
        }
    }

    // ── the engine ─────────────────────────────────────────────────────────────────────────

    /// **"One render at a time"**: two renders would not share a machine, they would fight over it, and the memory peak
    /// would double, which B forbids. One turn for the whole process, however many `Engine`s are created: a render, a
    /// preparation, a writing each takes it (`inTurn`), in the order asked, the others suspended meanwhile.
    static let turns = Turns()

    /// **Whether the current task holds the engine's turn**: what runs inside a render (its writing) runs in its turn, and
    /// a turn asked from inside one would wait for itself for ever.
    @TaskLocal static var holding = false

    /// `work` alone in the process's engine, once every turn asked before it is done.
    static func inTurn<T>(_ work: () async throws -> T) async rethrows -> T {
        precondition(!holding, "the engine's turn asked from inside one: it would wait for itself")
        await turns.take()
        defer { Task { await turns.give() } }
        return try await $holding.withValue(true) { try await work() }
    }

    /// The turn, given in the order asked.
    actor Turns {
        private var taken = false
        private var waiting: [CheckedContinuation<Void, Never>] = []

        func take() async {
            guard taken else { taken = true; return }
            await withCheckedContinuation { waiting.append($0) }
        }

        func give() {
            if waiting.isEmpty { taken = false } else { waiting.removeFirst().resume() }
        }
    }

    package init() {}
}
