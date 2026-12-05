// **`AppState`: the compilations made ahead** (`EngineWorker.prepare`) — what Core AI would compile at a render, compiled
// before it comes. The engine specializes between its calls, one function at a time: a render asked meanwhile waits for
// the one under way, then the rest waits for the render.
//
// - **The form's key** (the model, the size, the LoRA, the Neural Engine, a start image, an edit's images, B, the
//   catalog's reading — another version of a model, its other functions): once it rests
//   (`pause`), its render's specializations replace what the form's last key left, first in line, then those of its
//   family's workaround where the form offers it (`Request.formRenders`). The prompt is the form's (a stand-in while it
//   is empty): it sets only the text's palier.
// - **In the background**, after the form's: the default key (1024², no LoRA) of a model that becomes ready — an
//   installation, an import, another library —, and at launch of every installed model whose preparation did not end
//   under this app and this macOS (`CoreAI.unprepared`, marked as each ends: `CoreAI.markPrepared`): an update compiles
//   again, on battery too, and an app quit meanwhile takes it up where it was; shown as any compilation
//   (`compilingCoreAI`): Core AI's light at the foot of the column says what, and how far (`CoreAIMark`).

import Foundation
import Siliconed

/// What a render compiles for, as the form sets it.
struct PreparationKey: Equatable {
    let identifier: String
    let width, height: Int
    let loras: [String]
    let neuralEngine, start, end: Bool
    let references: [[Int]]
    let budget: Int?
    let catalog: Int
}

extension AppState {
    /// The rest before the form's key is prepared: a key changed meanwhile is the one prepared.
    static let pause = Duration.seconds(1.5)
    /// The prompt prepared while the form's is empty.
    static let standInPrompt = "a photograph"
    /// How often a preparation's count moves on screen (`preparationTold`).
    static let countEvery: TimeInterval = 0.5

    /// The form's key, `nil` when this Mac does not render it (another Mac's, a model not installed, no library).
    var preparationKey: PreparationKey? {
        guard mirror == nil, libraryReachable, readySet.contains(identifier) else { return nil }
        let f = outputFormat
        return PreparationKey(identifier: identifier, width: f.width, height: f.height, loras: activeLoRAs.map(\.path),
                              neuralEngine: neuralEngine, start: usedStart != nil, end: usedEnd != nil,
                              references: renderReferences.map { [$0.width, $0.height] }, budget: memoryBudget, catalog: libraryRead)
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
    /// a key's specializations come up to 15 a second (Anima at 1024², 133 in 9.3 s); a new model or size is said at once.
    func preparationTold(_ what: WorkerPreparation?) {
        preparationEnd?.cancel()
        if let what {
            let now = Date()
            let other = compilingAhead.map { $0.model != what.model || $0.width != what.width || $0.height != what.height } ?? true
            if other, compilingAhead != nil { aheadDone += 1 }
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
            self.aheadDone = 0
        }
    }

    /// **How far the preparation under way is**, 0 to 1, over the keys of its burst: those done, then the one under way at
    /// its specialization of its key's, of those done, it and those after it (`WorkerPreparation.next`). `nil` outside a
    /// preparation: a render's own compilation does not know its count.
    var preparationFraction: Double? {
        guard let p = compilingAhead else { return nil }
        let keys = Double(aheadDone + 1 + p.next.count)
        return min(1, (Double(aheadDone) + Double(p.at) / Double(max(p.of, 1))) / keys)
    }

    /// **The default key of each of `models`, after the form's** (its card's first size, no LoRA, the Neural Engine as
    /// chosen): at 1024² for every model, H3-Image's preparation compiled nothing and its first render at 2048² compiled
    /// its stages (05/12/2026, the mini's full pass: 439 specializations written during it).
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
        preparation = Task { [weak self] in
            try? await Task.sleep(for: Self.pause)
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
        preparedKey = key
        EngineWorker.shared.prepare(request.formRenders(offeringWorkaround: offersWorkaround), model: key.identifier, library: library)
    }
}
