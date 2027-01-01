// `AppState`: a job run on the engine, and what each of its events moves.

import AppKit
import ImageIO
import SiliconedKit
import SwiftUI
import UniformTypeIdentifiers

extension AppState {
    /// **`job` run once the machine is free**: another program that renders holds the lock the engine takes, and its refusal
    /// comes before any computation. The job stays the running one meanwhile, so that « Stop » stops it and the queue behind
    /// it keeps its order; failed instead, a whole queue emptied itself in a second.
    func executeWhenFree(_ job: Job, lock: String = RenderLock.machine, run: (Job) async -> Issue) async -> Issue {
        let said = problem
        while true {
            let issue = await run(job)
            guard case .failed(let p) = issue, p.code == EngineError.renderAlreadyRunning.code else { return issue }
            problem = said; stage = nil
            heldJobs.insert(job.ordinal)
            machineHeld = true
            defer { machineHeld = false }
            do { try await RenderLock.released(lock) } catch {
                flash(String(localized: "Render stopped"))
                return .stopped
            }
            // Its time runs from here: counted from the wait, its estimate was spent before its first step.
            measurements.beginJob(job)
        }
    }

    func execute(_ job: Job) async -> Issue {
        if let e = job.enlargement { return await execute(e, of: job) }
        let settings = job.settings
        let loraEntries = settings.loras.map { LoRAEntry($0.path, strength: $0.strength) }
        do {
            try library.checkReachable()
            // The references are decoded off the main thread (3072 px at most), in their order; the
            // engine then brings each to its size: the full-size photos do not live during the render.
            let sources = job.references
            let references = try await Task.detached(priority: .userInitiated) {
                try sources.map { try $0.imageRGB() }
            }.value
            // The starting image (img2img, or a video's first frame), decoded off the main thread
            // too; the request fills and crops it to the format at once (`Request.image`).
            let (startSource, endSource) = (job.start, job.end)
            let (start, end) = try await Task.detached(priority: .userInitiated) {
                (try startSource?.imageRGB(), try endSource?.imageRGB())
            }.value
            var request = Request(settings.modelPrompt ?? settings.prompt, width: settings.format.width,
                                  height: settings.format.height, seed: job.seeds[0],
                                  steps: job.requestedSteps,
                                  loras: loraEntries, image: start, strength: settings.strength ?? Strength.defaultValue,
                                  previews: job.previews)
            request.lastImage = end
            request.references = references
            request.solver = settings.solver
            request.guidance = settings.guidance
            request.videoFormat = settings.videoFormat
            request.videoFrames = settings.videoLength?.frames
            request.workaround = settings.workaround
            request.weights = settings.weights
            request.variations = settings.variations
            request.rewrite = shortPromptInstruction(settings.identifier, editing: !references.isEmpty, length: settings.videoLength)

            var progress = Engine.Progress()
            // A train: its jobs' cells, one image each, in order.
            let together = train.count > 1
            // The engine renders in its own process (`EngineWorker`): the model is read there, under B.
            for try await item in EngineWorker.shared.render(request, cells: (together ? train : [job]).flatMap(\.cells),
                                                            model: settings.identifier, library: library) {
                progress.receive(item)
                measurements.receive(item)
                if progress.fraction != fraction { fraction = progress.fraction }
                if progress.estimatedRemaining != estimatedRemaining {
                    estimatedRemaining = progress.estimatedRemaining
                    remainingInstant = Date()
                }
                switch item {
                case .stage(let e, let image):
                    stage = e
                    batchImage = image
                    if let rider = turn(to: image) { signal(.stage(rider, e, image: together ? 0 : image)) }
                case let .step(image, index, total, _, seconds, _, _):
                    batchImage = image; currentStep = index; totalSteps = total
                    if let rider = turn(to: image) {
                        signal(.step(rider, image: together ? 0 : image, index: index, total: total, seconds: seconds))
                    }
                case .preview(let a):
                    // The image's own job: in a train, the cell it is of, whichever the running one is now.
                    let of = together && train.indices.contains(a.image) ? train[a.image] : job
                    prerenders[of.ordinal] = a.cgImage()
                case .image(let image, let renderResult):
                    guard let job = turn(to: image) else { break }
                    // The PNG and the thumbnail are made off the main thread; the engine has already
                    // moved on to the next image of the batch.
                    // A job `silicontrol add "@name"` translated: the PNG keeps the prompt typed, the model's beside it.
                    // Any other job (the rack's, which reads what it holds): the engine's metadata, untouched.
                    // The image's own job's: in a train, its cell's solver and strength.
                    var settings = job.settings
                    let named = settings.modelPrompt.map {
                        NamedSubjects.metadata(renderResult.metadata, typed: settings.prompt, modelPrompt: $0)
                    }
                    // A short prompt the render wrote out: the model's prompt beside the typed one, as a named subject's.
                    if renderResult.typed != nil { settings.modelPrompt = renderResult.prompt }
                    let finished = try await Task.detached(priority: .userInitiated) {
                        try FinishedImage(renderResult, metadata: named)
                    }.value
                    lastImage += 1
                    let entry = Entry(ordinal: lastImage, job: job.ordinal, png: finished.png, vignette: finished.vignette,
                                        width: renderResult.image.width, height: renderResult.image.height,
                                        seed: renderResult.seed, timings: renderResult.timings, footprints: renderResult.footprints,
                                        evaluations: renderResult.evaluations,
                                        settings: settings,
                                        metadata: named ?? renderResult.metadata, references: job.references,
                                        start: start == nil ? nil : job.start, end: job.end, owner: job.owner, movie: renderResult.movie)
                    admit(entry, image: finished.image, shows: followsRender)
                    prerenders[job.ordinal] = nil
                    jobImages.append(entry.ordinal)
                    signal(.image(job, entry))
                    // In a train, a job ends with its image: the call goes on for the others.
                    if together {
                        delivered.insert(job.id)
                        complete(job, .finished, images: [entry.ordinal], warnings: journal)
                    }
                case let .unusable(image, lost):
                    let p = Problem(EngineError.nonFiniteImage(stage: lost))
                    if together {
                        // In a train, a job whose image is lost ends with it: the call goes on for the others.
                        guard let job = turn(to: image) else { break }
                        delivered.insert(job.id)
                        fail(job, p)
                        complete(job, .failed(p), warnings: journal)
                    } else if job.seeds.indices.contains(image) {
                        // Alone, a job of several seeds keeps the images that come and says the one lost (`LostImage`):
                        // never "done" in silence with an image fewer. All lost, its call ends in `nonFiniteImage`, below.
                        fail(job, p)
                        journal.append(LostImage.warning(seed: job.seeds[image], stage: lost))
                    }
                case .warning(let message):
                    journal.append(message)
                default:
                    break
                }
            }
            // What this render teaches about speed: its own pace (the first render on a Mac finds the Neural Engine's share
            // in flight, its pace within 3 % of the next, measured on the mini).
            if var v = measurements.speed {
                // A cached prompt teaches nothing about the encoder: the cost learned before stays.
                if v.text == nil { v.text = speeds[job.speedKey]?.text }
                speeds[job.speedKey] = v
            }
            // Cancelled, the `Task` leaves the loop WITHOUT an error (AsyncThrowingStream).
            if Task.isCancelled {
                flash(String(localized: "Render stopped"))
                return .stopped
            }
            return .finished
        } catch {
            // Every refusal of the engine is one `EngineError` case (`EngineError(_:)` folds the rest).
            let e = EngineError(error)
            if e == .cancelled {
                flash(String(localized: "Render stopped"))
                return .stopped
            }
            let p = Problem(e)
            fail(currentJob ?? job, p)
            return .failed(p)
        }
    }
}
