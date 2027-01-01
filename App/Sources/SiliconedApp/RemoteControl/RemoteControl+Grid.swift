// `grid`: its axes read and checked by the library, then one job per cell.

import AppKit
import Foundation
import Measurement
import Observation
import SiliconedKit
import SilicontrolHelp

extension RemoteControl {
    /// **`grid`**: the request `add` checked, its axes read and the grid checked by the library
    /// (`RenderGrid`), every step count of it checked by the denoiser, the queue's room — then one job
    /// per cell; with `--wait --out D`, the sheet written into D when the last one ends.
    func addGrid(_ d: AddOrder, prompt: String, model: Model, card: ModelCard?, format: RecommendedFormat,
                         steps: Int, guidance: Double?, stack: [LoRASlot], weights: [Component: String], references: [ReferenceImage], start: ReferenceImage?, end: ReferenceImage? = nil,
                         strength: Double?,
                         seed: UInt64,
                         defaultSteps: Int, folder: String?, cwd: String, _ c: Connection) async throws {
        // A LoRA axis names its LoRAs as `--lora` does (a name, else a path from the client's folder).
        // A frame the model holds has no strength to vary (`DenoisingModule.holdsStartImage`).
        let g = try readGrid(d, prompt: prompt, seed: seed, steps: steps, stack: stack, images: references.count,
                             start: start != nil && !model.chain.denoising.holdsStartImage,
                             files: card.map { app.library.choices($0) } ?? WeightChoices(), model: card?.name ?? model.name) { name in
            (app.library.lora(name, for: model.identifier) ?? app.library.lora(absolute(name, cwd), for: model.identifier))?.path
        }
        try checkSolverAxis(g, family: card?.family, name: card?.name ?? model.name)
        // Each cell's step count against its own model's schedules (a model axis: each model's).
        for cell in g.cells {
            guard let n = cell.steps else { continue }
            let denoising = cell.model.flatMap { try? Model.named($0, in: app.library).chain.denoising } ?? model.chain.denoising
            try checkSteps(n, scheduled: denoising.scheduledSteps, defaultSteps: nil)
        }
        guard app.queued + g.count <= AppState.maxQueueLength else {
            let n = g.count, max = AppState.maxQueueLength, room = max - app.queued
            throw Refusal("queue_full", String(localized: "\(n) jobs for the grid: the queue has room for \(room) (\(max) jobs)"),
                          help: "silicontrol wait, then retry")
        }
        var settings = RenderSettings(identifier: model.identifier, modelName: card?.name ?? model.name, prompt: prompt,
                                      format: format, steps: steps, guidance: guidance, loras: stack,
                                      references: references.count, solver: d.solver)
        settings.strength = strength
        settings.videoFormat = d.videoFormat
        settings.videoLength = try videoLength(d.seconds, family: model.family, name: card?.name ?? model.name)
        settings.workaround = d.workaround
        settings.weights = weights
        settings.keepsSeed = d.seed != nil
        // The canvas shows it filling in, and the line is its recipe, as « Generate » does.
        let (run, jobs) = try await app.enqueueGrid(g, settings: settings, references: references, previews: d.previews ?? app.previews,
                                          start: start, end: end)
        let added = jobs.map(queued)
        if d.wait {
            for var o in added { o["type"] = "added"; emit(c, o) }
            followGrid(run.ordinal, folder: folder, sheet: d.sheet, c)
        } else {
            finish(c, ["ok": true, "grid": run.name, "columns": g.columns, "rows": g.rows, "jobs": added,
                       "estimate_s": estimate(jobs)])
        }
    }

    /// **The grid of `grid`**: its axes read, a LoRA axis's names turned into paths by `lora` (`nil`: no such LoRA),
    /// a DiT axis's words into the places `files` holds them at,
    /// and the grid checked by the library (`RenderGrid`) — and by the rack's rule on negative strengths.
    func readGrid(_ d: AddOrder, prompt: String, seed: UInt64, steps: Int, stack: [LoRASlot], images: Int, start: Bool,
                  files: WeightChoices, model: String, lora: (String) -> String?) throws -> RenderGrid {
        do {
            let names = d.loras.map(\.name)
            func resolved(_ a: RenderGrid.Axis) throws -> RenderGrid.Axis {
                if case .weights(let words) = a { return .weights(try words.map { try Self.file($0, .dit, among: files, model: model).place }) }
                guard case let .addedLoRAs(l, f) = a else { return a }
                var paths: [String] = []
                for name in l {
                    if name.isEmpty { paths.append(""); continue }
                    guard let path = lora(name) else { throw EngineError.gridRefused(reason: .noSuchLoRA) }
                    paths.append(path)
                }
                return .addedLoRAs(paths, strength: f)
            }
            let x = try resolved(RenderGrid.axis(d.x ?? "", loras: names))
            let y = try d.y.map { try resolved(RenderGrid.axis($0, loras: names)) }
            let g = try RenderGrid(.init(prompt: prompt, seed: seed, steps: steps, loraStrengths: stack.map(\.strength),
                                         images: images, start: start), x: x, y: y)
            guard !app.refusesNegativeStrength(g) else { throw EngineError.gridRefused(reason: .invalidValue) }
            return g
        } catch let refusal as Refusal {
            throw refusal
        } catch {
            let p = Problem(error)
            throw Refusal("grid", p.title, help: p.suggestion ?? "silicontrol help grid")
        }
    }
}
