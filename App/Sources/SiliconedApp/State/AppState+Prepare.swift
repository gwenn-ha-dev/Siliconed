// **`AppState`: the compilations made ahead** (`EngineWorker.prepare`) — what Core AI would compile at a render, compiled
// before it comes. The engine specializes between its calls, one function at a time: a render asked meanwhile waits for
// the one under way, then the rest waits for the render.
//
// - **The form's key** (the model, the size, the LoRA, the Neural Engine, a start image, an edit's images, B, the
//   catalog's reading — another version of a model, its other functions —, the DiT's files a series compares): chosen, it
//   is prepared at once, a memory limit dragged once it rests (`rest`); its render's specializations replace what the form's last key left, first in line, then those of its
//   family's workaround where the form offers it (`Request.formRenders`). The prompt is the form's (a stand-in while it
//   is empty): it sets only the text's palier.
// - **In the background**, after the form's: the default key (1024², no LoRA) of a model that becomes ready — an
//   installation, an import, another library —, and at launch of every installed model whose preparation did not end
//   under this app and this macOS (`CoreAI.unprepared`, marked as each ends: `CoreAI.markPrepared`): an update compiles
//   again, on battery too, and an app quit meanwhile takes it up where it was; shown as any compilation
//   (`compilingCoreAI`): Core AI's light in the line says what, and how far (`CoreAIMark`).

import Foundation
import SiliconedKit

/// What a render compiles for, as the form sets it.
struct PreparationKey: Equatable {
    let identifier: String
    let width, height: Int
    let loras: [String]
    let neuralEngine, start, end: Bool
    let references: [[Int]]
    let budget: Int?
    let catalog: Int
    /// The DiT's file the form reads, and the files bracketed (`SeriesKey.weights`): a format's functions are its own.
    let file: String?
    let files: [String]
    /// A video's frames (`AppState.effectiveVideoLength`): its functions are theirs.
    let frames: Int?
    /// The LoRAs compared (`SeriesKey.comparedLoRAs`), each cell's functions its own.
    let compared: [String]

    /// Every shape its render takes (`PreparationShape`), the form's own first.
    var shapes: [PreparationShape] {
        PreparationShape(model: identifier, width: width, height: height, loras: loras, neuralEngine: neuralEngine, start: start,
                         end: end, references: references, budget: budget, catalog: catalog, file: file, frames: frames)
            .series(comparedLoRAs: compared, files: files)
    }
}

extension AppState {
    /// **The rest before the form's key is prepared**: a choice begins to compile as it is made, the time for what one gesture
    /// changes together (a model, and the size and LoRAs kept for it) to settle; the memory limit is a slider, prepared
    /// where it stops. A key changed meanwhile is the one prepared.
    static func rest(from last: PreparationKey?, to key: PreparationKey) -> Duration {
        last.map { $0.budget != key.budget } == true ? .seconds(1.5) : .milliseconds(200)
    }
    /// The prompt prepared while the form's is empty.
    static let standInPrompt = "a photograph"
    /// How often a preparation's count moves on screen (`preparationTold`).
    /// Under the worker's own beat (`WorkerServer.beat`): each of its beats is shown.
    static let countEvery: TimeInterval = 0.4

    /// The form's key, `nil` when this Mac does not render it (another Mac's, a model not installed, no library), and for the
    /// recipe of an image only looked at.
    var preparationKey: PreparationKey? {
        guard mirror == nil, !lineState.untouched, libraryReachable, readySet.contains(identifier) else { return nil }
        let f = outputFormat
        return PreparationKey(identifier: identifier, width: f.width, height: f.height, loras: activeLoRAs.map(\.path),
                              neuralEngine: neuralEngine, start: usedStart != nil, end: usedEnd != nil,
                              references: renderReferences.map { [$0.width, $0.height] }, budget: memoryBudget, catalog: libraryRead,
                              file: weightChoices.read[.dit], files: bracket(.weights)?.files ?? [],
                              frames: effectiveVideoLength?.frames,
                              compared: bracket(.comparedLoRAs)?.loras ?? [])
    }

    /// The shape a queued job renders, under this Mac's settings of now.
    func shape(of job: Job) -> PreparationShape {
        let s = job.settings
        return PreparationShape(model: s.identifier, width: s.format.width, height: s.format.height, loras: s.loras.map(\.path),
                                neuralEngine: neuralEngine, start: job.start != nil, end: job.end != nil,
                                references: job.references.map { [$0.width, $0.height] }, budget: memoryBudget, catalog: libraryRead,
                                file: s.weights[.dit], frames: s.videoLength?.frames)
    }

    /// **What the form asks for will be prepared after the render under way**, `nil` when nothing waits: the line, the
    /// queue's time and `silicontrol status` say it.
    var preparationWait: PreparationWait? {
        guard let key = preparationKey else { return nil }
        return PreparationWait.of(key.shapes, known: preparedShapes, rendering: inProgress, queued: file.count)
    }

    /// **At launch, after the compilations of another installation are erased** (`compiledAtLaunch`, the engine's calls
    /// in their order): every installed model not yet prepared in the background, then the form's key for as long as the
    /// app lives.
    func prepareAtLaunch() {
        guard mirror == nil else { return }
        EngineWorker.shared.preparing = { what in
            DispatchQueue.main.async { MainActor.assumeIsolated { MainWindow.shared.local.preparationTold(what) } }
        }
        EngineWorker.shared.prepared = { model, version in DispatchQueue.main.async { CoreAI.markPrepared(model, version: version) } }
        if libraryReachable {
            let installed = cards.filter { readySet.contains($0.id) }.map { ($0.id, WeightFormats.read(card: $0, in: library).version) }
            prepareInBackground(CoreAI.unprepared(installed))
        }
        watchPreparation()
        keyChanged()
    }

    /// **A preparation's compilations said as one burst** (`Measures.burst`, as a render's): shown at the first, hidden
    /// `burst` seconds past the last. Said function by function, the word came and went several times a second, and every
    /// view that reads `compilingCoreAI` with it, while the machine compiled. Its count moves at most every `countEvery`:
    /// a function by itself ends and the next begins up to 15 times a second; a new model or size is said at once.
    func preparationTold(_ what: WorkerPreparation?) {
        preparationEnd?.cancel()
        if let what {
            let now = Date()
            let other = compilingAhead.map { $0.model != what.model || $0.width != what.width || $0.height != what.height } ?? true
            if compilingAhead != what, other || now.timeIntervalSince(aheadSaid) >= Self.countEvery {
                compilingAhead = what
                aheadSaid = now
            }
            return
        }
        preparationEnd = Task { [weak self] in
            try? await Task.sleep(for: .seconds(Measures.burst))
            guard !Task.isCancelled, let self, self.compilingAhead != nil else { return }
            self.compilingAhead = nil
        }
    }

    /// **How far the preparation under way is**, 0 to 1, in time (`PreparationProgress`). `nil` outside a preparation: what
    /// a render compiles as it runs has no known end.
    var preparationFraction: Double? { compilingAhead?.fraction }

    /// **The default key of each of `models`, after the form's** (its card's first size, no LoRA, the Neural Engine as
    /// chosen): at 1024² for every model, H3-Image's preparation compiled nothing and its first render at 2048² compiled
    /// its stages (the mini's full pass: 439 specializations written during it).
    func prepareInBackground(_ models: [String]) {
        guard mirror == nil, libraryReachable else { return }
        for model in models {
            let format = ModelCard.firstFormat(of: cards.first { $0.id == model })
            let request = Request(preparedPrompt, width: format.width, height: format.height)
            EngineWorker.shared.prepare([request], model: model, library: library, background: true)
        }
    }

    private var preparedPrompt: String {
        let typed = (try? alternatives.get().prompts.first) ?? prompt
        return typed.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? Self.standInPrompt : typed
    }

    private func watchPreparation() {
        withObservationTracking { _ = preparationKey } onChange: { [weak self] in
            Task { @MainActor in
                self?.keyChanged()
                self?.watchPreparation()
            }
        }
    }

    /// The form's key changed: prepared once it rests.
    private func keyChanged() {
        preparation?.cancel()
        guard let key = preparationKey, key != preparedKey else { return }
        let rest = Self.rest(from: preparedKey, to: key)
        preparation = Task { [weak self] in
            try? await Task.sleep(for: rest)
            guard !Task.isCancelled, let self, self.preparationKey == key else { return }
            await self.prepare(key)
        }
    }

    /// **The form's render at `key`** sent to the engine, its images decoded off the main thread as `execute` decodes them.
    private func prepare(_ key: PreparationKey) async {
        let start = usedStart, end = usedEnd, references = renderReferences, strength = startStrength
        let loras = activeLoRAs.map { LoRAEntry($0.path, strength: $0.strength) }
        let prompt = preparedPrompt
        guard let images = try? await Task.detached(priority: .utility, operation: {
            (try start?.imageRGB(), try end?.imageRGB(), try references.map { try $0.imageRGB() })
        }).value, !Task.isCancelled, preparationKey == key else { return }
        var request = Request(prompt, width: key.width, height: key.height, loras: loras, image: images.0,
                              strength: start == nil ? Strength.defaultValue : strength)
        request.lastImage = images.1
        request.references = images.2
        request.videoFrames = key.frames
        preparedKey = key
        // The form's own render first, then what its series adds: each LoRA compared, each file.
        let comparedStrength = bracket(.comparedLoRAs)?.strength ?? 1
        let stacks = [request] + PreparationShape.added(key.compared, to: key.loras).map { path in
            var r = request
            r.loras.append(LoRAEntry(path, strength: comparedStrength))
            return r
        }
        let renders = stacks.enumerated().flatMap { n, stack in
            (n == 0 ? stack.formRenders(offeringWorkaround: offersWorkaround) : [stack]) + key.files.filter { $0 != key.file }.map { file in
                var r = stack
                r.weights[.dit] = file
                return r
            }
        }
        EngineWorker.shared.prepare(renders, model: key.identifier, library: library)
        // Sent while nothing renders, it is compiled now; else it waits, and counts as known once the queue is through.
        if !inProgress { preparedShapes.formUnion(key.shapes) }
    }
}
