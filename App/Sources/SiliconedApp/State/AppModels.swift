// **The app's value types**: what `AppState` keeps and the views read — the LoRA stack's slots, the settings that redo an
// image, the history's entries, the jobs, how they end and what they signal. The edit's references are in
// `ReferenceImage.swift`, the render's figures in `Measures.swift`, how a figure is written in `Figures.swift`; the state
// itself is in `AppState.swift`.

import AppKit
import ImageIO
import SiliconedKit
import SwiftUI
import UniformTypeIdentifiers

/// A LoRA of the stack: empty until one is chosen (the row is added, then chosen).
struct LoRASlot: Identifiable, Equatable {
    let id = UUID()
    var path = ""
    var strength = 0.8
    /// Off: kept in the stack with its strength, out of the render — to see the image without it, and back.
    var on = true
}

extension LoRASlot {
    /// The strength a LoRA enters the stack at: 1 for one distilled to the steps its name states (`StatedRecipe`), whose
    /// authors ask for it whole; 0.8 for any other.
    static func entering(_ path: String) -> Double { StatedRecipe(name: LoRACard.rawName(path: path)) == nil ? 0.8 : 1 }
    /// The LoRA at `path`, as its box, an import and `set lora NAME on` put it in the stack.
    init(entering path: String) { self.init(path: path, strength: Self.entering(path)) }
}

extension AppState {
    /// **One LoRA of the stack, as its row reads and sets it**, found by what it is and not by its rank: SwiftUI reads a row's field once more
    /// after the stack has changed under it, and `$app.loras`' own binding then read past the end of a shorter one — the app went down (26/12).
    func loraBinding(_ slot: LoRASlot) -> Binding<LoRASlot> {
        Binding(get: { self.loras.first { $0.id == slot.id } ?? slot },
                set: { new in if let i = self.loras.firstIndex(where: { $0.id == slot.id }) { self.loras[i] = new } })
    }
}

extension Movie.Format {
    /// The rack's and the legend's name: a codec's own, said the same in every language.
    var label: String {
        switch self {
        case .hevc: "HEVC"
        case .h264: "H.264"
        case .proRes: "ProRes 422 HQ"
        }
    }
    var type: UTType { self == .proRes ? .quickTimeMovie : .mpeg4Movie }
}

/// What redoes an image: taken at launch, kept with each history image.
struct RenderSettings: Equatable {
    var identifier: String
    var modelName: String
    var prompt: String
    var format: RecommendedFormat
    var steps: Int
    /// **The guidance scale** (`Request.guidance`): the one the job asks, the model's own unless chosen; `nil` on a model
    /// that does not guide.
    var guidance: Double? = nil
    var loras: [LoRASlot]
    /// How many references the render read — the edit's and the named subjects' (0: none).
    var references = 0
    /// **The prompt the model read**, when it is not `prompt`: the named subjects' rewrite
    /// (`NamedSubjects.rewrite`). `prompt` stays the one typed — what the line shows of the image.
    var modelPrompt: String? = nil
    /// Of `references`, those that are named subjects' pictures, after the edit's own.
    var subjectImages = 0
    /// **The variations its noise was turned by** (`Request.variations`), in order: empty for an
    /// ordinary image. The seed stays the origin's.
    var variations: [Variation] = []
    /// An edit: images of its own, not only subjects.
    var editing: Bool { references - subjectImages > 0 }
    /// **The solver** (`Request.solver`): Euler unless picked.
    var solver: Solver = .euler
    /// **img2img's strength** (`Request.strength`, diffusers'): set when the render starts from an image (`Job.start`), `nil` for
    /// any other. What the PNG writes and « Redo » gives back with the image.
    var strength: Double? = nil
    /// **A video's codec** (`Request.videoFormat`): HEVC on any other render.
    var videoFormat: Movie.Format = .hevc
    /// **A video's length** (`Request.videoFrames`), when it is not its family's shortest.
    var videoLength: VideoLength? = nil
    /// **The family's workaround** (`Request.workaround`), asked by its button for this render alone: « Redo » and
    /// « Variations » render it again, the rack keeps no switch of it.
    var workaround = false
    /// **The file each component is read from** (`Request.weights`), by its place in the library: a job of the queue names
    /// them all (`AppState.enqueue`), so that a choice made while it waits is not its, and « Redo » reads them again.
    var weights: [Component: String] = [:]
    /// **Its seed was kept on purpose**, not drawn: the line keeps it for the next image too (`LineRecipe.seedChoice`).
    var keepsSeed = false
    var isVariation: Bool { !variations.isEmpty }
    /// Whether its evaluations run the unconditional pass (`guides`).
    var guided: Bool { Self.guides(guidance) }
    /// Whether a scale runs the unconditional pass: one above the rack's lowest, which combines nothing (`AddOrder.guidances`).
    static func guides(_ guidance: Double?) -> Bool { guidance.map { $0 > AddOrder.guidances.lowerBound } ?? false }
}

/// **A history image**: the PNG (8-bit sRGB, with its metadata) and a thumbnail. No full-size
/// `CGImage` per image: at 1024², it cost 4 MB more each, next to a
/// model of 8 to 12 GB. The chosen image is decoded from its PNG (`AppState.selectedImage`).
struct Entry: Identifiable {
    let id = UUID()
    /// `i7`: the short name the remote control gives and receives (`RemoteControl.swift`).
    var ordinal: Int
    /// The job that rendered it (`t3`).
    var job: Int
    let png: Data
    let vignette: CGImage
    let width: Int, height: Int
    let seed: UInt64
    let timings: Engine.Timings
    let footprints: Engine.Footprints
    let evaluations: Int
    let settings: RenderSettings
    let metadata: [String: String]
    /// The edit's references it was rendered with — what « Variations » renders again. Shared with
    /// its job's other images (the same sources), never decoded here.
    var references: [ReferenceImage] = []
    /// **The edit's own images**, in their numbers: its references without the named subjects' pictures that follow them
    /// (`NamedSubjects.editImages`), which come back with the text that cites them.
    var editImages: [ReferenceImage] { NamedSubjects.editImages(references, subjectImages: settings.subjectImages) }
    /// **The image it started from** (img2img, `RenderSettings.strength`): what « Variations » and « Redo » render again.
    var start: ReferenceImage? = nil
    /// **The image a video ended on** (`Request.lastImage`), rendered again with the start.
    var end: ReferenceImage? = nil
    /// **An enlargement** (`Enlarge.swift`): its factor. Its settings stay the render's — what the
    /// line and « Redo » bring back is the image it was made from.
    var enlarged: Int? = nil
    /// The image it was enlarged from, as its PNG — what the curtain lays under it, even once that
    /// image has left the history.
    var enlargedFrom: Data? = nil
    /// **Made from an image brought into the line**, not from a render: it has no recipe, no seed, nothing to redo. Its settings
    /// name the restorer alone.
    var brought: ReferenceImage? = nil
    /// **A crop** (`CropEditor.swift`): the pixels of the image it was cut from. Its settings stay the render's,
    /// like an enlargement's; it was not rendered, so it has no time.
    var cropped: Crop.Box? = nil
    /// **Who asked for it**: another Mac's identity (`MirrorServer`), `nil` for this Mac. A client sees
    /// only its own; what is made from an image (crop, enlargement) keeps its owner.
    var owner: Data? = nil
    /// **A video's movie** (`Engine.Render.movie`): the MP4 with its sound, kept in memory as `png` is — `png` is then its
    /// first frame, the poster the strip and the bar read. Saved, copied, dragged: the movie (`file`).
    var movie: Movie.File? = nil

    /// **What the entry leaves as**: a video's MP4, an image's PNG; its extension.
    var file: Data { movie?.data ?? png }
    var fileExtension: String { movie?.format.fileExtension ?? "png" }
    var fileType: UTType { movie?.format.type ?? .png }

    var seconds: Double { timings.total }
    var name: String { "i\(ordinal)" }
    /// About what it holds in memory, its references left out: they are shared.
    var weight: Int {
        png.count + (movie?.data.count ?? 0) + (movie?.sound?.count ?? 0) + (enlargedFrom?.count ?? 0) + vignette.bytesPerRow * vignette.height
    }

    /// **Held by this window alone**: an image of another Mac that was started again since, which numbers its own from 1
    /// (`AppState.keepImages`). Nothing can be asked of that Mac about it.
    var isHereAlone: Bool { ordinal < 1 }
    /// Its Mac was started again: its numbers, and those of the images it was made from, are another image's there now.
    mutating func leaveItsMac() {
        ordinal = 0; job = 0
        for k in references.indices { references[k].forgetTheOtherMac() }
        start?.forgetTheOtherMac()
        end?.forgetTheOtherMac()
    }

    func image() -> CGImage? { Self.decode(png) }

    /// `image()` off the main thread — what the canvas, the comparison and the large cells wait for:
    /// a 1024² PNG takes tens of milliseconds to decode, enough to stutter the strip under ← →.
    /// Decoded there for good (`kCGImageSourceShouldCacheImmediately`): an image ImageIO decodes lazily would be decoded at
    /// its first drawing, on the main thread.
    static func decoded(_ png: Data) async -> Decoded {
        await Task.detached(priority: .userInitiated) { Decoded(decode(png, now: true)) }.value
    }

    static func decode(_ png: Data, now: Bool = false) -> CGImage? {
        guard let source = CGImageSourceCreateWithData(png as CFData, nil) else { return nil }
        return CGImageSourceCreateImageAtIndex(source, 0, now ? [kCGImageSourceShouldCacheImmediately: true] as CFDictionary : nil)
    }

    var legend: String {
        if brought != nil {
            return ([settings.modelName, Figures.size(width, height)] + (cropped == nil ? [Figures.duration(seconds)] : [])
                + (enlarged.map { [String(localized: "enlarged ×\(String($0))")] } ?? [])).joined(separator: " · ")
        }
        if cropped != nil {
            return String(localized: "\(settings.modelName) · \(Figures.size(width, height)) · seed \(String(seed)) · cropped")
        }
        let base = settings.isVariation
            ? String(localized: "\(settings.modelName) · \(Figures.size(width, height)) · seed \(String(seed)) · variation · \(Figures.duration(seconds))")
            : String(localized: "\(settings.modelName) · \(Figures.size(width, height)) · seed \(String(seed)) · \(Figures.duration(seconds))")
        // Only when it changes the image: Euler is every render's, it says nothing.
        return base + (settings.strength.map { " · " + StartWords.legend($0) } ?? "")
            + (settings.solver == .euler ? "" : " · " + settings.solver.label)
            + (settings.videoFormat == .hevc ? "" : " · " + settings.videoFormat.label)
            + (settings.videoLength.map { " · " + String(localized: "\(Figures.duration(Double($0.seconds))) of video", comment: "The history caption of a video longer than the shortest: its length") } ?? "")
            + (settings.workaround ? " · " + String(localized: "workaround", comment: "The history caption of an image rendered by its family's workaround") : "")
            + (enlarged.map { " · " + String(localized: "enlarged ×\(String($0))") } ?? "")
    }
}

extension Solver {
    /// The rack's menu item: the names samplers go by everywhere, not translated.
    var choice: String {
        switch self {
        case .euler: "Euler"
        case .eulerAncestral: "Euler a"
        case .dpmpp2m: "DPM++ 2M"
        case .unipc: "UniPC"
        }
    }
    /// The history caption's « Solver: UniPC ».
    var label: String { String(localized: "Solver: \(choice)") }
}

/// An image decoded by a detached task, handed back to the main thread. `@unchecked Sendable`: a
/// `CGImage` is immutable.
struct Decoded: @unchecked Sendable {
    let image: CGImage?
    init(_ image: CGImage?) { self.image = image }
}

/// What the detached task makes of a `Render`: the PNG, the image for immediate display, the
/// thumbnail. `@unchecked Sendable`: three immutable values, built then only read.
struct FinishedImage: @unchecked Sendable {
    let png: Data
    let image: CGImage
    let vignette: CGImage

    /// `metadata`: the render's own unless named subjects rewrote its prompt (`NamedSubjects.metadata`).
    init(_ renderResult: Engine.Render, metadata: [String: String]? = nil) throws {
        png = try metadata.map { try renderResult.image.png(metadata: $0) } ?? renderResult.png()
        image = renderResult.image.cgImage()
        vignette = Self.reduce(image, side: FinishedImage.tile) ?? image
    }

    /// A gallery tile's longest side in pixels, about its size there on a Retina screen: 0.6 to 0.9 MB an image.
    static let tile = 480
    /// Reduced to `side` pixels on its longest side.
    static func reduce(_ image: CGImage, side: Int) -> CGImage? {
        let scale = min(1, Double(side) / Double(max(image.width, image.height)))
        let l = max(1, Int(Double(image.width) * scale)), h = max(1, Int(Double(image.height) * scale))
        guard let c = CGContext(data: nil, width: l, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                                space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                // The window server's own order: taken as it is, not converted as a layer first shows it.
                                bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue) else { return nil }
        c.interpolationQuality = .high
        c.draw(image, in: CGRect(x: 0, y: 0, width: l, height: h))
        return c.makeImage()
    }
}

/// **A requested render**: everything needed to make it, taken at the moment of the click —
/// changing the prompt or the model afterwards does not affect it. It waits in the queue, in memory.
struct Job: Identifiable {
    let id = UUID()
    /// `t3`: numbered in the session, whether it comes from a click or from the remote control.
    let ordinal: Int
    var settings: RenderSettings
    let seeds: [UInt64]
    /// The edit's references, in order — image 1 is the one edited: re-read, not re-noised.
    var references: [ReferenceImage]
    /// **The image it starts from** (img2img): re-noised to `settings.strength`, then denoised. `nil`: from noise.
    var start: ReferenceImage? = nil
    /// **The image a video ends on** (`Request.lastImage`): held as its last frame. `nil`: none.
    var end: ReferenceImage? = nil
    let previews: Bool
    /// The model's default number of steps: `nil` in the request if it was not changed.
    let defaultSteps: Int?
    /// The denoiser's plan for one image (its evaluations) — `nil` if the model is not installed. What, with the learned speed, estimates
    /// its duration before it runs.
    let plan: DenoisingPlan?
    /// Who asked for it (`Entry.owner`).
    var owner: Data? = nil
    /// **An image to enlarge** (`DetailedEnlarge.swift`), in place of a render: `settings` are then that image's.
    var enlargement: DetailedEnlargement? = nil

    /// **What is kept of it once it ended** (`AppState.completed`): who asked for it, its settings, none of its pictures.
    var ended: Job {
        var job = self
        (job.references, job.start, job.end, job.enlargement) = ([], nil, nil, nil)
        return job
    }

    /// The model that computes it.
    var modelName: String { enlargement?.restorer.name ?? settings.modelName }

    /// The key of the learned speed: same model, same format, same number of references (each one
    /// lengthens the sequence and every evaluation with it), with or without LoRA (the LoRA weighs on
    /// every evaluation).
    var speedKey: String {
        Speed.key(settings.identifier, settings.format, references: references.count + (start == nil ? 0 : 1), lora: !settings.loras.isEmpty,
                  guided: settings.guided, frames: settings.videoLength?.frames)
    }

    var name: String { "t\(ordinal)" }

    /// **The steps the engine is asked for**: `nil` at the model's own count, which the engine resolves.
    var requestedSteps: Int? { settings.steps == defaultSteps ? nil : settings.steps }

    /// **Its images as the engine renders them** (`Request.Cell`): a seed each, its solver, its strength.
    var cells: [Request.Cell] {
        seeds.map { Request.Cell(seed: $0, solver: settings.solver, strength: settings.strength ?? Strength.defaultValue) }
    }

    /// **The same render under another cell**: one image each, everything else the engine reads equal — the seed, the
    /// solver and the starting image's strength may differ, each image's own in the call (`Request.Cell`). What lets the
    /// queue render cells of a series in one pass (`AppState.train`).
    func rendersAs(_ other: Job) -> Bool {
        var mine = settings
        (mine.solver, mine.strength) = (other.settings.solver, other.settings.strength)
        return seeds.count == 1 && other.seeds.count == 1 && mine == other.settings
            && references.map(\.id) == other.references.map(\.id) && start?.id == other.start?.id
            && previews == other.previews && defaultSteps == other.defaultSteps
    }

    var legend: String {
        if let e = enlargement { return "\(modelName) · \(Figures.size(e.width, e.height))" }
        let n = seeds.count > 1 ? " ×\(seeds.count)" : ""
        return "\(settings.modelName) · \(Figures.size(settings.format.width, settings.format.height))\(n)"
    }
}

/// **How a job ended** — what `wait` returns to the remote control.
enum Issue {
    case finished
    /// Stopped while it was running ("Stop", `cancel`): the images already made remain.
    case stopped
    /// Removed from the queue before having run.
    case removed
    /// The engine refused or failed: its translated sentence, and its `EngineError.code`.
    case failed(Problem)
}

/// **The license to accept before a render** — the engine refused it (`licenseNotAccepted`): the jobs
/// of that model wait, the sheet shows the license, and accepting puts them back at the head of the queue.
struct LicenseRequest: Identifiable {
    let card: ModelCard
    var id: String { card.id }
}

/// **What the remote control listens to**: the lifecycle of each job, rendered by it or not.
enum Signal {
    case started(Job)
    case stage(Job, Engine.Stage, image: Int)
    case step(Job, image: Int, index: Int, total: Int, seconds: Double)
    case image(Job, Entry)
    case finished(Job, Issue)
    /// A series' last cell ended.
    case gridEnded(GridRun)
}
