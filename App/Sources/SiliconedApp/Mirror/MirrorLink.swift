// The borrowing side's link to the other Mac (`MirrorLink`), and the projection of a job onto what crosses (`MirrorProjection`).

import AppKit
import Foundation
import ImageIO
import SiliconedKit

/// What the mirror sends through, and what it remembers between two snapshots.
@MainActor
final class MirrorLink {
    let macName: String
    private let sender: (SessionMessage) -> Void
    /// Jobs and images already built here, by ordinal: their `UUID` stays. A job stays once gone from the
    /// queue: its end (`ended`) comes after.
    var jobs: [Int: Job] = [:]
    private(set) var nextRequest = 1
    /// Who waits for the lender's word on a render (`silicontrol add`), by request number.
    var waiters: [Int: (RemoteAnswer) -> Void] = [:]
    /// The job each request asked for, until the lender numbers it.
    var requested: [Int: Job] = [:]
    var entries: [Int: Entry] = [:] {
        didSet { held.set(Set(entries.keys)) }
    }
    /// The ordinals of `entries`, for the link's next join: the lender does not send those again.
    let held = HeldImages()
    /// **Why a request would be lost**: the link is not joined (`AppState.linkBlocker`). Then `render` and
    /// `explore` answer a refusal at once, so that nothing waits for ever for a word that cannot come.
    var down: String?
    /// The lender's launch (`Hello.launch`) as its last `welcome` said it, and whether it changed since the jobs were
    /// numbered: its ordinals start again (`keepImages` renumbers the images at once, `settle` forgets the old jobs).
    var launch: UInt64?
    var restarted = false
    /// How many times it did: an image still being decoded across one is of the launch before.
    var restarts = 0
    /// An entry waits for its PNG, the blob that follows it.
    var pending: [UInt32: RemoteEntry] = [:]
    /// Ends told before their images' PNGs came (messages never wait for blobs): held until they all have.
    var endings: [RemoteEnded] = []
    /// The images the other Mac sent that could not be read here: their end is told without them.
    var unreadable: Set<Int> = []
    var previewBlob: UInt32?
    private let blobSender: (Data, UInt32) -> Void
    private var nextBlob: UInt32 = 1
    /// The quotes asked and not yet answered: each is asked once.
    var asked: Set<RemoteQuote> = []
    /// The edit's images the last series was asked with (the window's or `silicontrol grid`'s): its cells' own, as the canvas
    /// says them — and whether
    /// that series, not yet published back, opens on the canvas when it is.
    var exploreReferences: [ReferenceImage] = []
    var opensNextSeries = false
    /// The files the other Mac renders with of the family whose license is asked: their links.
    var licensePlaces: [Component: String]?
    /// **What was in flight when the link was cut**: the jobs not ended, the renders not answered. The next
    /// `synced` settles them — those it does not know will never end (`settle`).
    var cut: (jobs: Set<Int>, requests: Set<Int>)?
    /// Crops asked and not yet seen back: the one that comes registers its « Undo » (`cropped`).
    var cropsAsked = 0
    /// The last crop refused, by its image's ordinal: what `silicontrol crop` answers instead of waiting for an image that
    /// will not come.
    var cropRefused: (ordinal: Int, text: String)?
    /// **Who waits for an enlargement** (`silicontrol enlarge`), by the ordinal of the image enlarged — the other
    /// Mac's word names it —, first come first served. Without one, that word goes to the window (the consent
    /// alert, the flash). A cut answers them all: their word will not come.
    var enlargeWaiters: [Int: [(Enlarged) -> Void]] = [:]
    enum Enlarged { case done(Entry), downloadRequired, refused(String) }

    /// The first who waits for the enlargement of image `source`, taken off the list; `nil`: nobody does.
    func enlargementWaiter(of source: Int) -> ((Enlarged) -> Void)? {
        guard var waiting = enlargeWaiters[source], !waiting.isEmpty else { return nil }
        let first = waiting.removeFirst()
        enlargeWaiters[source] = waiting.isEmpty ? nil : waiting
        return first
    }

    /// The link is cut: every enlargement waited for is refused, `why`.
    func failEnlargements(_ why: String) {
        let all = enlargeWaiters.values.flatMap { $0 }
        enlargeWaiters = [:]
        for w in all { w(.refused(why)) }
    }
    /// The writes asked of the other Mac's writer, by number, until their end.
    private var writes: [Int: WriterGesture.Events.Continuation] = [:]
    private var nextWrite = 1

    /// **What this Mac's own writer would be given, given to the other Mac's** (`Writing.swift`): the same events, a
    /// `WriterRefusal` for what it refuses. The stream dropped stops the writing there.
    func write(_ order: WriterGesture.Order, pictures: [ReferenceImage], instruction: String) throws -> WriterGesture.Events {
        if let down { throw WriterRefusal.link(down) }
        let input: RemoteWrite.Input = if let picture = order.picture { .describe(try remote(picture)) }
            else if pictures.isEmpty { .rewrite(order.text ?? "") }
            else { .edit(order.text ?? "", pictures: try remote(pictures)) }
        let id = nextWrite
        nextWrite += 1
        let (stream, continuation) = WriterGesture.Events.makeStream()
        writes[id] = continuation
        continuation.onTermination = { [weak self] _ in
            Task { @MainActor in
                guard let self, self.writes.removeValue(forKey: id) != nil else { return }
                self.sender(.stopWriting(id))
            }
        }
        sender(.write(RemoteWrite(id: id, family: order.family, input: input, instruction: instruction)))
        return stream
    }

    func wrote(_ id: Int, _ w: RemoteWriting) {
        // Out of the list before its stream ends: the lender has nothing left to stop.
        guard let to = w.ends ? writes.removeValue(forKey: id) : writes[id] else { return }
        switch w {
        case .event(let e):
            to.yield(e)
            if w.ends { to.finish() }
        case .failed(let f): to.finish(throwing: WriterRefusal(f, on: macName))
        }
    }

    /// The link is cut: no word of a write will come.
    func failWrites(_ why: String) {
        let all = writes.values
        writes = [:]
        for w in all { w.finish(throwing: WriterRefusal.link(why)) }
    }

    /// Who waits for the other Mac's timings, by number, until their end; and for its word on a prompt, the last one asked alone.
    private var measures: [Int: (RemoteMeasured?, String?) -> Void] = [:]
    private var short: (id: Int, answer: CheckedContinuation<Bool, Never>)?
    private var nextAsk = 1

    /// `heard`: each word of the other Mac, or `nil` and why none will come. Returns the number `stopMeasuring` takes.
    func measure(_ kind: RemoteMeasure, heard: @escaping (RemoteMeasured?, String?) -> Void) -> Int {
        let id = nextAsk
        nextAsk += 1
        measures[id] = heard
        sender(.measure(id, kind))
        return id
    }

    func stopMeasuring(_ id: Int) {
        if measures.removeValue(forKey: id) != nil { sender(.stopMeasuring(id)) }
    }

    func measured(_ id: Int, _ m: RemoteMeasured) {
        (m.ends ? measures.removeValue(forKey: id) : measures[id])?(m, nil)
    }

    func writesOut(_ prompt: String, model: String, editing: Bool) async -> Bool {
        guard down == nil, prompt.utf8.count <= RemoteShortPrompt.longest else { return false }
        return await withCheckedContinuation { c in
            short?.answer.resume(returning: false)
            short = (nextAsk, c)
            sender(.shortPrompt(RemoteShortPrompt(id: nextAsk, model: model, prompt: prompt, editing: editing)))
            nextAsk += 1
        }
    }

    func saidOfShort(_ id: Int, _ writes: Bool) {
        guard let s = short, s.id == id else { return }
        short = nil
        s.answer.resume(returning: writes)
    }

    /// The link is cut: none of these words will come.
    func failMeasures(_ why: String) {
        let all = measures.values
        measures = [:]
        for heard in all { heard(nil, why) }
        if let s = short { saidOfShort(s.id, false) }
    }

    /// **The images being read off the main thread** (`AppState.receive(blob:)`), one after the other: each waits for the
    /// one before, so that they enter the history, and are signalled, in the order they came.
    var receiving: Task<Void, Never>?
    /// The grids the other Mac made for `silicontrol grid`: their cell jobs in order.
    var grids: [Int: [Int]] = [:]
    /// The files this Mac offers to import there (`MirrorUpload.swift`).
    let uploads: UploadBorrower

    init(macName: String, send: @escaping (SessionMessage) -> Void, sendBlob: @escaping (Data, UInt32) -> Void,
         uploadPort: UploadPort? = nil) {
        self.macName = macName; self.sender = send; self.blobSender = sendBlob
        uploads = UploadBorrower(port: uploadPort)
    }

    func send(_ m: SessionMessage) { sender(m) }

    func ask(_ q: RemoteQuote) {
        guard asked.insert(q).inserted else { return }
        sender(.quote(q))
    }

    /// The job, its images sent first — its starting image too (`AppState.execute`'s rule: the job carries one only where it
    /// renders from it). A file
    /// that can no longer be read refuses it here. `format: false`: the lender derives an edit's format from image 1.
    /// `place`: among this Mac's own there. `answered`: the lender's word, when it comes.
    func render(_ job: Job, format: Bool = true, place: RemoteJob.Place? = nil, answered: ((RemoteAnswer) -> Void)? = nil) throws(EngineError) {
        if let down { answered?(.refused(.text(down))); return }
        var r = MirrorProjection.remote(job)
        if let e = job.enlargement {
            // The image alone crosses: what it was rendered with, the lender knows.
            if let image = e.source.brought, e.source.entry == nil { r.enlargement?.image = try remote(image) }
        } else {
            r.references = try remote(job.references)
            r.start = try job.start.map { ref throws(EngineError) in try remote(ref) }
            r.end = try job.end.map { ref throws(EngineError) in try remote(ref) }
        }
        r.place = place
        if !format { r.width = 0; r.height = 0 }
        r.ordinal = nextRequest
        nextRequest += 1
        if let answered { waiters[r.ordinal] = answered }
        requested[r.ordinal] = job
        sender(.render(r))
    }

    /// A series, or a grid: the cells are made there (`enqueueGrid`), each judged as a render is, and the series
    /// published back (`series`), which opens on the canvas once published — the window's series and `silicontrol grid`'s
    /// alike, as on this Mac. `answered` (`silicontrol grid`): the other Mac's word on the grid, its cell jobs numbered.
    /// `format: false`: the lender derives an edit's format from image 1, as `render`'s.
    /// `start`: the image every cell starts from, at `settings.strength` or a start strength axis's; `end`, a video's last.
    func explore(_ grid: RenderGrid, settings: RenderSettings, format: Bool = true, references: [ReferenceImage], start: ReferenceImage? = nil,
                 end: ReferenceImage? = nil, previews: Bool = true, place: RemoteJob.Place? = nil, answered: ((RemoteAnswer) -> Void)? = nil) throws(EngineError) {
        if let down { answered?(.refused(.text(down))); return }
        var job = MirrorProjection.remote(settings, ordinal: 0, seeds: [], previews: previews, defaultSteps: nil)
        job.place = place
        if !format { job.width = 0; job.height = 0 }
        job.references = try remote(references)
        job.start = try start.map { ref throws(EngineError) in try remote(ref) }
        job.end = try end.map { ref throws(EngineError) in try remote(ref) }
        var request: Int?
        if let answered {
            request = nextRequest
            nextRequest += 1
            waiters[request!] = answered
        }
        exploreReferences = references
        opensNextSeries = true
        sender(.grid(RemoteGridRequest(spec: RemoteGridSpec(grid), job: job, request: request)))
    }

    /// A grid answered: its cells are known, to follow.
    func made(_ grid: Int, cells: [Int]) { grids[grid] = cells }

    /// The word of the other Mac on every request numbered from `first` (those a gesture of the window,
    /// `vary`, has just sent): `answered` gets the request's rank among them.
    func awaiting(from first: Int, _ answered: @escaping (Int, RemoteAnswer) -> Void) {
        for r in first..<nextRequest { waiters[r] = { answered(r - first, $0) } }
    }

    private func remote(_ references: [ReferenceImage]) throws(EngineError) -> [RemoteReference] {
        try references.map { ref throws(EngineError) in try remote(ref) }
    }

    private func remote(_ ref: ReferenceImage) throws(EngineError) -> RemoteReference {
        RemoteReference(origin: try origin(ref), name: ref.name, width: ref.width, height: ref.height)
    }

    private func origin(_ ref: ReferenceImage) throws(EngineError) -> RemoteReference.Origin {
        if let o = ref.ordinal { return .history(o) }
        let data: Data?, file: Bool
        switch ref.source {
        case .remote(let o): return o
        case .file(let url): data = try? Data(contentsOf: url); file = true
        case .bytes(let d): data = d; file = true
        case .image(let cg), .subject(let cg?, _): data = MirrorServer.png(cg); file = false
        case .subject(nil, _), .lost: data = nil; file = false
        }
        guard let data else { throw .imageUnreadable(file: ref.name) }
        let id = send(blob: data)
        return file ? .file(blob: id) : .image(blob: id)
    }

    /// The bytes go out as a blob, under a number of their own (never 0).
    private func send(blob data: Data) -> UInt32 {
        let id = nextBlob
        nextBlob = nextBlob &+ 1 == 0 ? 1 : nextBlob &+ 1
        blobSender(data, id)
        return id
    }
}

/// Between the app's types and what crosses (`Mirror.swift`), both ways.
enum MirrorProjection {
    static func remote(_ j: Job) -> RemoteJob {
        var r = remote(j.settings, ordinal: j.ordinal, seeds: j.seeds, previews: j.previews, defaultSteps: j.defaultSteps)
        r.enlargement = j.enlargement.map { e in
            .init(restorer: e.restorer.id,
                  image: RemoteReference(origin: e.source.entry.map { .history($0.ordinal) } ?? .file(blob: 0), name: e.source.name,
                                         width: e.source.width, height: e.source.height),
                  factor: e.factor, strength: e.strength)
        }
        return r
    }

    static func remote(_ s: RenderSettings, ordinal: Int, seeds: [UInt64], previews: Bool, defaultSteps: Int?) -> RemoteJob {
        RemoteJob(ordinal: ordinal, model: s.identifier, modelName: s.modelName, prompt: s.prompt,
                  width: s.format.width, height: s.format.height, steps: s.steps, defaultSteps: defaultSteps,
                  loras: s.loras.map { RemoteLoRA(path: $0.path, strength: $0.strength) }, seeds: seeds,
                  solver: s.solver, previews: previews,
                  variations: s.variations, modelPrompt: s.modelPrompt, subjectImages: s.subjectImages > 0 ? s.subjectImages : nil,
                  strength: s.strength, videoFormat: s.videoFormat == .hevc ? nil : s.videoFormat, videoLength: s.videoLength,
                  workaround: s.workaround ? true : nil, guidance: s.guidance, weights: s.weights.isEmpty ? nil : s.weights,
                  keepsSeed: s.keepsSeed ? true : nil)
    }

    static func settings(_ r: RemoteJob) -> RenderSettings {
        var s = RenderSettings(identifier: r.model, modelName: r.modelName, prompt: r.prompt,
                               format: RecommendedFormat(r.width, r.height), steps: r.steps, guidance: r.guidance,
                               loras: r.loras.map { LoRASlot(path: $0.path, strength: $0.strength) },
                               solver: r.solver)
        s.variations = r.variations
        s.modelPrompt = r.modelPrompt
        s.subjectImages = r.subjectImages ?? 0
        s.references = r.references.count
        s.strength = r.strength
        s.videoFormat = r.videoFormat ?? .hevc
        s.videoLength = r.videoLength
        s.workaround = r.workaround ?? false
        s.weights = r.weights ?? [:]
        s.keepsSeed = r.keepsSeed ?? false
        return s
    }

    /// A job of the other Mac's: its starting image named, which stays there (`ReferenceImage.remote`).
    static func job(_ r: RemoteJob, ordinal: Int, plan: DenoisingPlan? = nil) -> Job {
        var j = Job(ordinal: ordinal, settings: settings(r), seeds: r.seeds, references: [], previews: r.previews,
                    defaultSteps: r.defaultSteps, plan: plan)
        j.start = r.start.map(ReferenceImage.remote)
        j.end = r.end.map(ReferenceImage.remote)
        if let e = r.enlargement, let restorer = Restorer.all.first(where: { $0.id == e.restorer }) {
            j.enlargement = DetailedEnlargement(restorer: restorer, source: .brought(.remote(e.image)), factor: e.factor, strength: e.strength)
        }
        return j
    }
}
