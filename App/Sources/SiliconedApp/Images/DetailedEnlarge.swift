import AppKit
import SiliconedKit
import SwiftUI

// **« Detailed »: an image enlarged by a restorer** (`Restorer`: Kandinsky ImageSR 2.0), beside macOS's « Fast ×4 »
// (`Enlarge.swift`): one of the history, or one brought into the line, which stays there and never enters the history itself. It computes for minutes under B, so it is a job of the queue like a render: it waits its turn, says
// where it is, stops. Its settings are its image's — what « Redo » and the line bring back is the render it was made from; an
// image brought in has none: its enlargement is not redone, and the line shows it as an image beside an empty prompt.

/// What a job enlarges, and how far from its image it may go.
struct DetailedEnlargement {
    /// An image of the history, or one brought into the line (`ReferenceImage`): a file, read when its turn comes.
    enum Source {
        case entry(Entry), brought(ReferenceImage)

        var width: Int { switch self { case .entry(let e): e.width; case .brought(let r): r.width } }
        var height: Int { switch self { case .entry(let e): e.height; case .brought(let r): r.height } }
        var name: String { switch self { case .entry(let e): e.name; case .brought(let r): r.name } }
        var entry: Entry? { if case .entry(let e) = self { e } else { nil } }
        var brought: ReferenceImage? { switch self { case .entry(let e): e.brought; case .brought(let r): r } }
    }

    let restorer: Restorer
    let source: Source
    let factor: Int, strength: Int

    var width: Int { source.width * factor }
    var height: Int { source.height * factor }
    /// What its PNG says under `enlarged`.
    var words: String { "\(factor)x \(restorer.name), creativity \(strength), from \(source.width)x\(source.height)" }

    /// The restorer that made an image, by its PNG's words — a mirror's too, which receives them.
    static func maker(_ e: Entry) -> Restorer? { maker(e.metadata) }
    static func maker(_ metadata: [String: String]) -> Restorer? {
        guard let words = metadata["enlarged"] else { return nil }
        return Restorer.all.first { words.contains($0.name) }
    }
}

extension AppState {
    static let creativityKey = "enlargeCreativity"

    /// The factors and the creativities a restorer takes.
    static func factors(_ r: Restorer) -> [Int] { r.times.keys.compactMap(Int.init).sorted() }
    static func creativities(_ r: Restorer) -> Range<Int> { 0..<(r.times.values.map(\.count).min() ?? 1) }

    /// Why « Detailed » cannot take this image, in a sentence; `nil` when it can. The queue running is no reason: it waits.
    func detailedRefusal(_ source: DetailedEnlargement.Source) -> String? {
        if let refusal = linkBlocker ?? source.entry.flatMap(hereAloneRefusal) { return refusal }
        if source.entry?.movie != nil { return String(localized: "A video can’t be enlarged") }
        if source.entry?.enlarged != nil { return String(localized: "This image is already enlarged") }
        if queued >= Self.maxQueueLength { return String(localized: "the queue is full (\(Self.maxQueueLength) jobs)") }
        return nil
    }

    /// Its files are whole, and its license accepted on this Mac: a library another Mac filled has the files alone.
    func enlarges(with r: Restorer) -> Bool {
        toolStack(.restorer(r.id)) != nil && (mirror != nil ? remoteLibrary?.tool(.restorer(r.id))?.accepted ?? false : library.isLicenseAccepted(r))
    }

    /// **« Detailed ×2 »**: queued, or its model offered where it is not installed.
    func enlarge(_ source: DetailedEnlargement.Source, by r: Restorer, factor: Int) {
        if let refusal = detailedRefusal(source) { flash(refusal); return }
        guard enlarges(with: r) else { offerInstall(r); return }
        followsRender = true
        enqueue(source, by: r, factor: factor, strength: creativity)
    }

    /// An image of the line, as « Detailed » takes it: the history's own when it came from there.
    func enlargeable(_ image: ReferenceImage) -> DetailedEnlargement.Source {
        image.ordinal.flatMap { n in history.first { $0.ordinal == n } }.map { .entry($0) } ?? .brought(image)
    }

    /// The job, in the queue of the Mac that computes: this one's, or asked of the one the window follows.
    @discardableResult
    func enqueue(_ source: DetailedEnlargement.Source, by r: Restorer, factor: Int, strength: Int) -> Job {
        let job = enlargementJob(source, by: r, factor: factor, strength: strength)
        if let mirror {
            do { try mirror.render(job) } catch { say(error) }
        } else { enqueue(enlargement: job) }
        return job
    }

    /// Its files are what `execute` judges: nothing for the renders' door (`admit`).
    func enqueue(enlargement job: Job) {
        judging.append(job)
        enter([job], .last)
    }

    func enlargementJob(_ source: DetailedEnlargement.Source, by r: Restorer, factor: Int, strength: Int) -> Job {
        let entry = source.entry
        // Nothing rendered an image brought in: its maker is the restorer, which has no prompt, no steps, no seed.
        let settings = entry?.settings ?? RenderSettings(identifier: r.id, modelName: r.name, prompt: "",
                                                         format: RecommendedFormat(source.width * factor, source.height * factor), steps: 1, loras: [])
        var job = Job(ordinal: nextJobNumber(), settings: settings, seeds: [entry?.seed ?? 0], references: entry?.references ?? [],
                      previews: false, defaultSteps: nil, plan: nil, owner: entry?.owner)
        job.enlargement = DetailedEnlargement(restorer: r, source: source, factor: factor, strength: strength)
        return job
    }

    /// The job's run: the worker enlarges, its picture joins the history beside its original.
    func execute(_ e: DetailedEnlargement, of job: Job) async -> Issue {
        do {
            try library.checkReachable()
            let installer = Installer(library: library)
            guard let paths = installer.paths(e.restorer), enlarges(with: e.restorer) else { throw EngineError.unknownModel(model: e.restorer.id) }
            let begin = Date(), from = e.source.entry
            let read: @Sendable () throws -> (ImageRGB, Decoded, Data)
            switch e.source {
            case .entry(let entry):
                let png = entry.png
                read = { (try ImageRGB(data: png, name: "image"), Decoded(Entry.decode(png, now: true)), png) }
            case .brought(let image):
                // Upright, as a PNG: what the curtain lays under its enlargement, the file moved or gone.
                read = {
                    guard let upright = image.displayed(width: image.width, height: image.height) else { throw EngineError.imageUnreadable(file: image.name) }
                    return (try image.imageRGB(), Decoded(upright), try PNG.data(upright))
                }
            }
            let (source, shown, png) = try await Task.detached(priority: .userInitiated, operation: read).value
            // The canvas shows the image being enlarged until its result comes.
            prerenders[job.ordinal] = shown.image
            var progress = RestorationProgress(), picture: CGImage?
            var burst: Task<Void, Never>?
            defer { burst?.cancel(); enlargementCompiles = false }
            for try await item in EngineWorker.shared.enlarge(source, by: e.restorer, dit: paths.dit, vae: paths.vae, factor: e.factor,
                                                             strength: e.strength, library: library) {
                switch item {
                case .tile(let phase, let i, let n):
                    progress.begins(phase, i, of: n, at: Date())
                    stage = switch phase { case .encoding: .image; case .restoring: .denoising; case .decoding: .decoding }
                    (currentStep, totalSteps, fraction) = (progress.tile, n, progress.fraction)
                    (estimatedRemaining, remainingInstant) = (progress.remaining, Date())
                    signal(.stage(job, stage!, image: 0))
                case .compiling(true):
                    burst?.cancel()
                    enlargementCompiles = true
                case .compiling(false):
                    burst = Task {
                        try? await Task.sleep(for: .seconds(Measures.burst))
                        if !Task.isCancelled { enlargementCompiles = false }
                    }
                case .picture(let p): picture = p
                }
            }
            if Task.isCancelled { throw EngineError.cancelled }
            guard let picture else { throw EngineError.internalFailure(component: "engine", detail: "the enlargement ended without its picture") }
            var metadata = from?.metadata ?? [:]
            metadata["enlarged"] = e.words
            let finished = try await Task.detached(priority: .userInitiated) { [metadata] in
                (try PNG.data(picture, metadata: metadata), Decoded(FinishedImage.reduce(picture, side: FinishedImage.tile) ?? picture))
            }.value
            var timings = Engine.Timings()
            timings.total = Date().timeIntervalSince(begin)
            lastImage += 1
            let entry = Entry(ordinal: lastImage, job: job.ordinal, png: finished.0, vignette: finished.1.image ?? picture,
                              width: picture.width, height: picture.height, seed: job.seeds[0], timings: timings,
                              footprints: Engine.Footprints(), evaluations: 0, settings: job.settings, metadata: metadata,
                              references: job.references, start: from?.start, end: from?.end,
                              enlarged: e.factor, enlargedFrom: png, brought: e.source.brought, owner: job.owner)
            admit(entry, image: picture, shows: followsRender)
            prerenders[job.ordinal] = nil
            jobImages.append(entry.ordinal)
            signal(.image(job, entry))
            return .finished
        } catch {
            let e = EngineError(error)
            if e == .cancelled {
                flash(String(localized: "Render stopped"))
                return .stopped
            }
            let p = Problem(e)
            fail(job, p)
            return .failed(p)
        }
    }

    // MARK: Its model

    struct RestorerOffer: Equatable { let id: String; var stack: Stack }

    /// The Models sheet opens on it, its license and its place on disk shown; nothing is downloaded before « Accept and Install ».
    func offerInstall(_ r: Restorer, stack: Stack? = nil) {
        installOffer = nil
        restorerOffer = RestorerOffer(id: r.id, stack: stack ?? r.preselectedStack)
        managementOpen = true
    }
}

/// **« Enlarge »**: macOS's, then each restorer's factors with its creativity.
struct EnlargeMenu: View {
    let app: AppState
    let entry: Entry

    var body: some View {
        Menu("Enlarge") {
            let fast = app.enlargeRefusal(entry)
            Button { app.enlarge(entry) } label: {
                Text("Fast ×4 (Apple)")
                if let fast { Text(verbatim: fast) }
            }
            .disabled(fast != nil)
            Divider()
            DetailedItems(app: app, source: .entry(entry))
        }
    }
}

/// Each restorer's factors, then its creativity.
struct DetailedItems: View {
    let app: AppState
    let source: DetailedEnlargement.Source

    var body: some View {
        ForEach(Restorer.all, id: \.id) { r in
            let refusal = app.detailedRefusal(source), short = r.name.split(separator: " ").first.map(String.init) ?? r.name
            ForEach(AppState.factors(r), id: \.self) { factor in
                Button { app.enlarge(source, by: r, factor: factor) } label: {
                    Text("Detailed ×\(factor) (\(short))")
                    Text(verbatim: refusal ?? Figures.size(source.width * factor, source.height * factor))
                }
                .disabled(refusal != nil)
            }
            Picker("Creativity", selection: Binding(get: { app.creativity }, set: { app.creativity = $0 })) {
                ForEach(AppState.creativities(r), id: \.self) { n in
                    switch n {
                    case 0: Text("0 · closest to the image")
                    case AppState.creativities(r).upperBound - 1: Text("\(n) · adds the most detail")
                    default: Text(verbatim: "\(n)")
                    }
                }
            }
            .pickerStyle(.menu)
        }
    }
}
