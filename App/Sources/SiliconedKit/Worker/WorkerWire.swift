import Foundation
import SiliCore

// **What travels between the app and its engine's process** (`silicore-worker`), over two pipes: the worker's standard
// input carries the app's calls, its standard output the replies. The frames are the ones two Macs exchange
// (`Frames.swift`): a message is JSON, a blob goes in 64 KiB pieces. **On a pipe a blob goes before the message that
// names it**, written in that order by one writer (`WorkerPipe`): when the message arrives, its blobs are whole.
//
//     both ways      hello(protocol), first: an app and a worker of two builds refuse each other there
//     app → worker   render(id, order) · write(id, order) · enlarge(id, order) · prepare(id, order, background) · erase(id) ·
//                    ceilings(id, operations, again) · cancel(id)
//                    the images: blobs, before their call
//     worker → app   event(id, …) · written(id, …) · enlarged(id, …) · erased(id, bytes) · timed(id, …) · finished(id) · failed(id, error)
//                    preparing(what it compiles, or nil) · prepared(model, version), outside any call
//                    an image or a preview: a blob, before its event (a video's movie in its image's blob, after it)
//
// **One piece of work at a time**: the worker runs its calls in their order, a call waiting for the one before it. A
// cancelled call still ends with `finished` or `failed`: until then the worker computes, and the app's fuse watches.
// **A preparation's specializations run between the calls**, one at a time while no call is in hand.

/// **The first message each way: the protocol its writer speaks** (`version`). The app refuses a worker of another
/// version (`EngineError.engineMismatch`), the worker an app of another by exiting (status 66), before any call.
/// `version` goes up with any change to what crosses below; the hello's own shape never changes — every build reads it
/// first.
package struct WorkerHello: Codable, Sendable, Equatable {
    package static let version = 26
    package var protocolVersion: Int

    package init(protocolVersion: Int = WorkerHello.version) { self.protocolVersion = protocolVersion }

    /// The version a first message says, `nil` when it is not a hello (a build from before the hello).
    package static func version(of message: Data) -> Int? {
        (try? JSONDecoder().decode(WorkerHello.self, from: message))?.protocolVersion
    }
}

/// **A call of the app's.**
package enum WorkerCall: Codable, Sendable, Equatable {
    case render(id: UInt32, RenderOrder)
    case write(id: UInt32, WriteOrder)
    /// **A picture enlarged by a restorer** (`Restoration`): work as a render is, in the calls' order.
    case enlarge(id: UInt32, EnlargeOrder)
    /// **What renders of the orders would specialize, compiled ahead** (`Engine.prepare`): ended once their
    /// specializations are queued, order after order; they run one at a time while no call is in hand. The form's
    /// (`background` false) — the renders its form may take: its own, then its family's workaround where offered —
    /// replace what the form's before it left and go first; the others (an installation's, an update's) are added after.
    case prepare(id: UInt32, [RenderOrder], background: Bool)
    /// The compilations erased (`CoreAI.erase`), in the order of the calls: after the work before it, before the work after.
    case erase(id: UInt32)
    /// **Each operation timed alone on this Mac** (`Ceiling.measure`), those it has not timed yet, in their order: work as
    /// a render is, and gives way to one — a render or a writer's call asked meanwhile stops it at its next operation.
    /// `again`: all of them timed, those it keeps too, and what it keeps left as it was (`Engine.Witness`).
    case ceilings(id: UInt32, [Ceiling.Operation], again: Bool, library: WorkerLibrary)
    case cancel(id: UInt32)
}

/// **A reply of the worker's.**
package enum WorkerReply: Codable, Sendable {
    /// One of a render's events, as the engine emitted it.
    case event(id: UInt32, WorkerEvent)
    /// One of the writer's events.
    case written(id: UInt32, PromptWriter.Event)
    /// One of an enlargement's events.
    case enlarged(id: UInt32, EnlargeEvent)
    /// What an erasure freed, in bytes, before its `finished`.
    case erased(id: UInt32, bytes: Int)
    /// What a measure of operations knew before it began, then each one as it is timed.
    case timed(id: UInt32, CeilingEvent)
    /// The call is over, its last event sent.
    case finished(id: UInt32)
    case failed(id: UInt32, WorkerFailure)
    /// A preparation's compilation begins — what it compiles for — or ends (`nil`), outside any call; a format measured
    /// is told as a compilation.
    case preparing(WorkerPreparation?)
    /// **The last piece of a model's preparation in the background done**, outside any call: none of its pieces is left
    /// to run, those that failed compiled by its render (`CoreAI.markPrepared`); `version`, the one prepared.
    case prepared(model: String, version: String)
}

/// **What a measure of operations tells** (`WorkerCall.ceilings`).
package enum CeilingEvent: Codable, Sendable, Equatable {
    /// The seconds this Mac already had for some, by their key, and how many it times now.
    case known([String: Double], missing: Int)
    /// One timed, or refused.
    case timed(Ceiling.Operation, Ceiling.Outcome)
}

/// **What a preparation compiles now** (`WorkerCall.prepare`): the model and the size its specializations are for, the
/// one under way (from 1: those ended, and one) of those queued for that key, and the models queued after it, in their
/// order — counted from the list the engine planned (`Engine.prepare`) —, and how far the whole burst is, in time
/// (`PreparationProgress`).
package struct WorkerPreparation: Codable, Sendable, Equatable {
    package var model: String
    package var width, height: Int
    package var at, of: Int
    package var next: [String]
    package var fraction: Double
    package init(model: String, width: Int, height: Int, at: Int, of: Int, next: [String] = [], fraction: Double = 0) {
        (self.model, self.width, self.height, self.at, self.of, self.next, self.fraction) = (model, width, height, at, of, next, fraction)
    }
}

/// What a call fails with: the engine's one error, or the writer's own refusals.
package enum WorkerFailure: Codable, Sendable, Equatable {
    case engine(EngineError)
    case writer(PromptWriter.Failure)

    package init(_ error: any Error) {
        if let w = error as? PromptWriter.Failure { self = .writer(w) } else { self = .engine(EngineError(error)) }
    }

    /// The error a consumer of the stream receives.
    package var error: any Error {
        switch self {
        case .engine(let e): e
        case .writer(let w): w
        }
    }
}

/// An image carried by a blob: `ImageRGB`'s floats, little-endian, then its RGBA bytes when it has them.
package struct WorkerImage: Codable, Sendable, Equatable {
    package var blob: UInt32
    package var width: Int, height: Int
    package var alpha: Bool

    /// `image` named by blob `blob`, its bytes `bytes(image)`.
    package static func of(_ image: ImageRGB, blob: UInt32) -> WorkerImage {
        WorkerImage(blob: blob, width: image.width, height: image.height, alpha: image.rgba != nil)
    }

    /// The blob's bytes: the floats as they are in memory (an image goes back bit for bit, and its PNG with it).
    package static func bytes(_ image: ImageRGB) -> Data {
        var d = image.pixels.withUnsafeBufferPointer { Data(buffer: $0) }
        if let rgba = image.rgba { d.append(contentsOf: rgba) }
        return d
    }

    package func image(_ data: Data) throws -> ImageRGB {
        let values = 3 * width * height
        guard width > 0, height > 0, data.count == values * 4 + (alpha ? 4 * width * height : 0) else {
            throw EngineError.internalFailure(component: "worker", detail: "an image of \(data.count) bytes for \(width)×\(height)")
        }
        let pixels = [Float](unsafeUninitializedCapacity: values) { buffer, count in
            _ = data.prefix(values * 4).copyBytes(to: buffer)
            count = values
        }
        let rgba = alpha ? [UInt8](data.suffix(4 * width * height)) : nil
        return ImageRGB(pixels: pixels, height: height, width: width, rgba: rgba)
    }
}

/// **A render, asked of the worker**: a `Request` and its cells (`Request.Cell`), the model by its identifier in a library, the
/// Neural Engine switch the app plans under.
package struct RenderOrder: Codable, Sendable, Equatable {
    package var prompt: String
    package var width: Int, height: Int
    package var seed: UInt64
    package var steps: Int?
    /// `Request.guidance`.
    package var guidance: Double?
    package var loras: [LoRAEntry]
    package var strength: Double
    package var previews: Bool
    package var solver: Solver
    package var variations: [Variation]
    package var rewrite: String?
    /// The prompt the worker before wrote (`Request.written`).
    package var written: String?
    /// A video's codec (`Request.videoFormat`).
    package var videoFormat: Movie.Format
    /// Its frames (`Request.videoFrames`): they stay in `preparationKey`, its functions being theirs.
    package var videoFrames: Int?
    /// The family's workaround asked (`Request.workaround`).
    package var workaround = false
    /// The files it reads (`Request.weights`).
    package var weights: [Component: String] = [:]
    /// The starting image and a video's last, already fitted to the format (`Request.image`, `Request.lastImage`); the
    /// references, as they are.
    package var image: WorkerImage?
    package var lastImage: WorkerImage?
    package var references: [WorkerImage]
    package var cells: [Request.Cell]
    package var model: String
    package var library: WorkerLibrary
    /// The app's Neural Engine switch (`CoreAI.neuralEngine`), the process's in the worker: every render plans under it.
    package var neuralEngine: Bool
    /// **Where the render keeps its latents between its DiT and its decoder** (`RenderLoop.keeping`): the app's file for
    /// this call, which a worker handed the call again after the fuse stopped the one before finds and decodes alone.
    package var keeping: String?
    /// The app's debug live switch (`CoreAI.debugLive`): the render's engine stages record their trace
    /// (`SiliCore.Stages.tracing`).
    package var trace = false

    /// How many blobs `request` takes: what the next call's numbers start after.
    package static func blobCount(_ request: Request) -> UInt32 {
        UInt32([request.image, request.lastImage].compactMap { $0 }.count + request.references.count)
    }

    /// The order of `request`, its images numbered from `firstBlob`; the blobs to send before it, in order.
    package static func of(_ request: Request, cells: [Request.Cell], model: String, library: Library, neuralEngine: Bool,
                           trace: Bool = false, keeping: URL? = nil, firstBlob: UInt32) -> (order: RenderOrder, blobs: [(UInt32, Data)]) {
        var blobs: [(UInt32, Data)] = []
        func carried(_ image: ImageRGB) -> WorkerImage {
            let id = firstBlob &+ UInt32(blobs.count)
            blobs.append((id, WorkerImage.bytes(image)))
            return .of(image, blob: id)
        }
        let order = RenderOrder(prompt: request.prompt, width: request.width, height: request.height, seed: request.seed,
                                steps: request.steps, loras: request.loras, strength: request.strength,
                                previews: request.previews, solver: request.solver,
                                variations: request.variations, rewrite: request.rewrite, videoFormat: request.videoFormat,
                                image: request.image.map(carried), lastImage: request.lastImage.map(carried),
                                references: request.references.map(carried),
                                cells: cells, model: model, library: WorkerLibrary(library), neuralEngine: neuralEngine,
                                keeping: keeping?.path, trace: trace)
        var o = order
        o.workaround = request.workaround
        o.videoFrames = request.videoFrames
        o.guidance = request.guidance
        o.weights = request.weights
        return (o, blobs)
    }

    /// The request again, its images read from `blobs`.
    package func request(_ blobs: [UInt32: Data]) throws -> Request {
        func read(_ w: WorkerImage) throws -> ImageRGB {
            guard let data = blobs[w.blob] else {
                throw EngineError.internalFailure(component: "worker", detail: "the image of blob \(w.blob) never came")
            }
            return try w.image(data)
        }
        // The format first: the starting image is already at it, and comes back bit for bit (`Request.fit`).
        var r = Request(prompt, width: width, height: height, seed: seed, steps: steps, loras: loras,
                        image: try image.map(read), strength: strength, previews: previews)
        r.lastImage = try lastImage.map(read)
        r.references = try references.map(read)
        r.solver = solver
        r.variations = variations
        r.rewrite = rewrite
        r.written = written
        r.videoFormat = videoFormat
        r.videoFrames = videoFrames
        r.workaround = workaround
        r.guidance = guidance
        r.weights = weights
        return r
    }

    /// The blobs it names.
    package var blobs: [UInt32] { [image, lastImage].compactMap { $0?.blob } + references.map(\.blob) }
}

/// **A writing of the prompt writer** (`silicontrol rewrite|describe`, a short prompt written at a render's first stage),
/// asked of the worker. Describe's image goes as the file's bytes, read there as the writer reads it (`PromptWriterImage`);
/// an edit's references as a render's (`WorkerImage`), so that the writer is shown what the render's would be.
package struct WriteOrder: Codable, Sendable, Equatable {
    package enum Input: Codable, Sendable, Equatable {
        case rewrite(text: String)
        /// The assistant's (`Assistant`): what is wanted, answered with a plan.
        case plan(text: String, form: AnswerForm?)
        case describe(imageBlob: UInt32)
        /// An edit's instruction, the references in view, in their order, cited as `citation`.
        case edit(text: String, references: [WorkerImage], citation: ImageCitation)
    }
    package var input: Input
    package var instruction: String
    package var library: WorkerLibrary
    package var neuralEngine: Bool

    package var blobs: [UInt32] {
        switch input {
        case .rewrite, .plan: []
        case .describe(let b): [b]
        case .edit(_, let references, _): references.map(\.blob)
        }
    }
}

/// **An enlargement, asked of the worker**: the restorer by its id, its DiT's file and its VAE's, the picture and what is
/// asked of it.
package struct EnlargeOrder: Codable, Sendable, Equatable {
    package var restorer: String
    package var dit: String, vae: String
    package var factor: Int, strength: Int
    package var image: WorkerImage
    package var library: WorkerLibrary
    package var neuralEngine: Bool
}

/// **What an enlargement tells**: a tile of a phase begun, of how many; the picture at last, its 8-bit RGBA in a blob before
/// it (a 4096² picture is 67 MB so, 201 in floats).
package enum EnlargeEvent: Codable, Sendable, Equatable {
    case tile(Restoration.Phase, Int, of: Int)
    /// Core AI compiles, or measures this Mac's numbers for a stage; it no longer does.
    case compiling(Bool)
    case picture(width: Int, height: Int, blob: UInt32)
}

extension RenderOrder {
    /// **What a render's compilations depend on** (`WorkerServer`'s prepared keys): the order without what changes no
    /// function's shape — the seeds, the steps, the solver, the strength and the variations (a preparation reads the grid,
    /// the prompt's tokens, the LoRAs and the images: `RenderLoop.preparation`), the previews, the video's codec, the
    /// trace, the latents' file, the images' blob numbers, the files' names —, and the weights' formats the model reads now: another version
    /// of a model is another key. The form's preparation and its render thus share a key. The prompt whole: its palier is
    /// the family's to say.
    package func preparationKey(_ formats: WeightFormats) -> String {
        var o = self
        (o.seed, o.cells, o.steps, o.solver, o.strength, o.variations) = (0, [], nil, .euler, 0, [])
        (o.previews, o.videoFormat, o.keeping, o.trace) = (false, .hevc, nil, false)
        o.weights = [:]
        o.written = nil
        func plain(_ i: WorkerImage) -> WorkerImage { WorkerImage(blob: 0, width: i.width, height: i.height, alpha: i.alpha) }
        (o.image, o.lastImage, o.references) = (o.image.map(plain), o.lastImage.map(plain), o.references.map(plain))
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        func text(_ v: some Encodable) -> String { (try? encoder.encode(v)).map { String(decoding: $0, as: UTF8.self) } ?? "" }
        return text(o) + text(formats)
    }
}

/// A library by its two folders (`Library.root`, `Library.local`).
package struct WorkerLibrary: Codable, Sendable, Equatable {
    package var root: String, local: String
    package init(_ library: Library) { root = library.root.path; local = library.local.path }
    package var library: Library { Library(root: URL(fileURLWithPath: root), local: URL(fileURLWithPath: local)) }
}

// MARK: - The events

/// **`Engine.Event` on the wire**: the same cases, an image and a preview's pixels carried by a blob.
package enum WorkerEvent: Codable, Sendable {
    case start(images: [DenoisingPlan], stages: [Engine.Stage])
    case stage(Engine.Stage, image: Int)
    case written(String)
    case text(tokens: Int, tokenizer: Double, encoder: Double, cached: Bool)
    case encoding(seconds: Double)
    case step(image: Int, index: Int, total: Int, sigma: Float, seconds: Double, latentGridHeight: Int, latentGridWidth: Int)
    case preview(image: Int, index: Int, total: Int, height: Int, width: Int, blob: UInt32)
    case decoding(seconds: Double)
    case image(index: Int, WorkerRender)
    case unusable(image: Int, stage: Engine.Stage)
    case warning(String)
    case held([Engine.Held])
    case series(Engine.MachineSeries)

    /// The event on the wire, and the blob that goes before it.
    package static func of(_ event: Engine.Event, blob id: UInt32) -> (event: WorkerEvent, blob: Data?) {
        switch event {
        case .start(let p):
            return (.start(images: p.images, stages: p.stages), nil)
        case let .stage(s, image): return (.stage(s, image: image), nil)
        case .written(let w): return (.written(w), nil)
        case let .text(tokens, tokenizer, encoder, cached):
            return (.text(tokens: tokens, tokenizer: tokenizer, encoder: encoder, cached: cached), nil)
        case .encoding(let s): return (.encoding(seconds: s), nil)
        case let .step(image, index, total, sigma, seconds, h, w):
            return (.step(image: image, index: index, total: total, sigma: sigma, seconds: seconds,
                          latentGridHeight: h, latentGridWidth: w), nil)
        case .preview(let p):
            return (.preview(image: p.image, index: p.index, total: p.total, height: p.height, width: p.width, blob: id),
                    Data(p.rgba))
        case .decoding(let s): return (.decoding(seconds: s), nil)
        case let .image(index, r):
            var bytes = WorkerImage.bytes(r.image)
            if let movie = r.movie { bytes.append(movie.data); if let sound = movie.sound { bytes.append(sound) } }
            return (.image(index: index, WorkerRender(r, blob: id)), bytes)
        case let .unusable(image, stage): return (.unusable(image: image, stage: stage), nil)
        case .warning(let w): return (.warning(w), nil)
        case .held(let h): return (.held(h), nil)
        case .series(let m): return (.series(m), nil)
        }
    }

    /// The engine's event again; `blobs`: those received, by id.
    package func event(_ blobs: [UInt32: Data]) throws -> Engine.Event {
        func blob(_ id: UInt32) throws -> Data {
            guard let d = blobs[id] else {
                throw EngineError.internalFailure(component: "worker", detail: "the pixels of blob \(id) never came")
            }
            return d
        }
        switch self {
        case let .start(images, stages):
            return .start(Engine.Plan(images: images, stages: stages))
        case let .stage(s, image): return .stage(s, image: image)
        case .written(let w): return .written(w)
        case let .text(tokens, tokenizer, encoder, cached):
            return .text(tokens: tokens, tokenizer: tokenizer, encoder: encoder, cached: cached)
        case .encoding(let s): return .encoding(seconds: s)
        case let .step(image, index, total, sigma, seconds, h, w):
            return .step(image: image, index: index, total: total, sigma: sigma, seconds: seconds, latentGridHeight: h, latentGridWidth: w)
        case let .preview(image, index, total, height, width, id):
            let rgba = [UInt8](try blob(id))
            guard rgba.count == 4 * height * width else {
                throw EngineError.internalFailure(component: "worker", detail: "a preview of \(rgba.count) bytes for \(width)×\(height)")
            }
            return .preview(Engine.Preview(image: image, index: index, total: total, height: height, width: width, rgba: rgba))
        case .decoding(let s): return .decoding(seconds: s)
        case let .image(index, r): return .image(index: index, try r.render(try blob(r.image.blob)))
        case let .unusable(image, stage): return .unusable(image: image, stage: stage)
        case .warning(let w): return .warning(w)
        case .held(let h): return .held(h)
        case .series(let m): return .series(m)
        }
    }

    /// The blob it names, if any.
    package var blob: UInt32? {
        switch self {
        case .preview(_, _, _, _, _, let id): id
        case .image(_, let r): r.image.blob
        default: nil
        }
    }
}

/// **`Engine.Render` on the wire**, every field of it; the image by its blob, a video's movie in the same blob after it.
package struct WorkerRender: Codable, Sendable {
    package struct Origin: Codable, Sendable {
        package var name: String
        package var sha256: String?
    }
    /// A movie's bytes counted at the blob's end, after the image's, then its sound's WAV (`sound` bytes, 0: none).
    package struct Movie: Codable, Sendable {
        package var bytes: Int, frames: Int, framesPerSecond: Int
        package var format: SiliconedMovie.Format, sound: Int
    }
    package var model: String, prompt: String
    package var seed: UInt64
    package var steps: Int
    package var loras: [LoRAEntry]
    package var image: WorkerImage
    package var evaluations: Int
    package var strength: Double?
    package var startStep: Int
    package var startSigma: Float
    package var timings: Engine.Timings
    package var footprints: Engine.Footprints
    package var tokens: Int
    package var typed: String?
    package var solver: Solver
    package var guidance: Double?
    package var workaround: Bool
    package var variations: [Variation]
    package var modelName: String?
    package var isImportedModel: Bool
    package var loraOrigins: [Origin]
    package var weights: [WeightsFile]
    package var movie: Movie?

    init(_ r: Engine.Render, blob: UInt32) {
        model = r.model; prompt = r.prompt; seed = r.seed; steps = r.steps; loras = r.loras
        image = WorkerImage(blob: blob, width: r.image.width, height: r.image.height, alpha: r.image.rgba != nil)
        evaluations = r.evaluations; strength = r.strength; startStep = r.startStep; startSigma = r.startSigma
        timings = r.timings; footprints = r.footprints; tokens = r.tokens; typed = r.typed; solver = r.solver
        workaround = r.workaround; variations = r.variations; modelName = r.modelName; isImportedModel = r.isImportedModel
        guidance = r.guidance
        loraOrigins = r.loraOrigins.map { Origin(name: $0.name, sha256: $0.sha256) }
        weights = r.weights
        movie = r.movie.map { Movie(bytes: $0.data.count, frames: $0.frames, framesPerSecond: $0.framesPerSecond,
                                    format: $0.format, sound: $0.sound?.count ?? 0) }
    }

    func render(_ blob: Data) throws -> Engine.Render {
        let (film, sound) = (movie?.bytes ?? 0, movie?.sound ?? 0), tail = film + sound
        guard film >= 0, sound >= 0, tail <= blob.count else {
            throw EngineError.internalFailure(component: "worker", detail: "a movie of \(film) + \(sound) bytes in a blob of \(blob.count)")
        }
        let pixels = blob.prefix(blob.count - tail), rest = Data(blob.suffix(tail))
        var render = Engine.Render(model: model, prompt: prompt, seed: seed, steps: steps, loras: loras, image: try image.image(Data(pixels)),
                      movie: movie.map { SiliconedMovie.File(data: Data(rest.prefix(film)), frames: $0.frames, framesPerSecond: $0.framesPerSecond,
                                                             format: $0.format, sound: sound > 0 ? Data(rest.suffix(sound)) : nil) },
                      evaluations: evaluations, strength: strength, startStep: startStep, startSigma: startSigma,
                      timings: timings, footprints: footprints, tokens: tokens, typed: typed, solver: solver,
                      workaround: workaround, variations: variations, modelName: modelName, isImportedModel: isImportedModel,
                      loraOrigins: loraOrigins.map { Engine.Render.LoRAOrigin(name: $0.name, sha256: $0.sha256) })
        render.guidance = guidance
        render.weights = weights
        return render
    }
}

// MARK: - The pipe

/// **One end of a pipe, written in order**: each send writes its blobs' pieces, then its message, under one lock — a
/// message never goes before the blobs it names, nor between another send's frames.
package final class WorkerPipe: @unchecked Sendable {
    private let fd: Int32
    private let lock = NSLock()
    private var broken = false

    /// **The longest message**, past what two Macs exchange (`Frame.maximumPayload`): the other end is trusted, a prompt
    /// goes whole to the tokenizer that counts it and says its bound, and a long batch's last image carries every
    /// evaluation's cycle.
    package static let maximumMessage = 64 << 20

    package enum Sent: Equatable {
        case whole
        /// The other end is gone (`EPIPE`): nothing more is written.
        case gone
        /// A message the other end would not read: nothing of it was written, only its call fails.
        case refused(EngineError)
    }

    package init(fd: Int32) { self.fd = fd }

    @discardableResult
    package func send<M: Encodable>(_ message: M, blobs: [(UInt32, Data)] = []) -> Sent {
        let json: Data
        do { json = try WireJSON.encode(message) } catch {
            return .refused(.internalFailure(component: "worker", detail: "a message that cannot be written: \(error)"))
        }
        guard json.count <= Self.maximumMessage else {
            return .refused(.internalFailure(component: "worker", detail: "a message of \(json.count) bytes, \(Self.maximumMessage) at most"))
        }
        var bytes = Data()
        for (id, data) in blobs {
            var offset = 0
            repeat {
                let end = min(offset + Outbox.pieceSize, data.count)
                var payload = Data(Frame.bigEndian(id))
                payload.append(data[(data.startIndex + offset)..<(data.startIndex + end)])
                bytes.append(Frame(kind: .piece, flags: end == data.count ? 1 : 0, payload: payload).bytes)
                offset = end
            } while offset < data.count
        }
        bytes.append(Frame(kind: .message, payload: json).bytes)
        return lock.withLock { () -> Sent in
            guard !broken else { return .gone }
            let ok = bytes.withUnsafeBytes { raw -> Bool in
                var done = 0
                while done < raw.count {
                    let n = Darwin.write(fd, raw.baseAddress! + done, raw.count - done)
                    if n < 0 { if errno == EINTR { continue }; return false }
                    done += n
                }
                return true
            }
            if !ok { broken = true }
            return ok ? .whole : .gone
        }
    }
}

/// **The other end, read as it comes**: frames, blobs put back together, each message handed with the blobs it names.
package struct WorkerInbox {
    private var reader = FrameReader(maximumPayload: WorkerPipe.maximumMessage)
    /// Trusted, but bounded: an image of 4096² is 201 MB of floats; a few may wait for one call.
    private var assembler = BlobAssembler(maximumSize: 1 << 30, maximumOpen: 16)
    private var blobs: [UInt32: Data] = [:]

    package init() {}

    /// The messages the bytes complete, in order. A blob is kept until a message takes it (`take`).
    package mutating func receive(_ bytes: Data) throws -> [Data] {
        reader.append(bytes)
        var messages: [Data] = []
        while let f = try reader.next() {
            switch f.kind {
            case .message: messages.append(f.payload)
            case .piece: if let (id, data) = try assembler.receive(f) { blobs[id] = data }
            case .stream: throw FrameFailure.unknownKind(f.kind.rawValue)
            }
        }
        return messages
    }

    /// The blobs a message names, taken out: none outlives its message.
    package mutating func take(_ ids: [UInt32]) -> [UInt32: Data] {
        var taken: [UInt32: Data] = [:]
        for id in ids { taken[id] = blobs.removeValue(forKey: id) }
        return taken
    }
}

/// The app's `Movie`, named apart from `WorkerRender.Movie`.
package typealias SiliconedMovie = Movie
