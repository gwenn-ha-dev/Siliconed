import Foundation
import SiliCore

/// **A picture enlarged by a one-step restorer** (`GraphRestorer`), over the tiles of `RestorationTiles`: every tile encoded,
/// then restored, then decoded and added to the result — one stage in memory at a time, each opened once, whatever the
/// number of tiles.
///
///     picture ─ tile, bicubic to 1024² ─ encoder · scaling = x ─ DiT: x − t · v ─ decoder(· / scaling) ─ Σ weights · tile
///
/// The latent keeps the encoder's mean: the pipeline scales it and never shifts it, both ways, where Flux's own does.
package struct Restoration: Sendable {
    /// **What a restorer asks of a picture**: its DiT, its latent's scaling, and the times of its strengths by factor, weakest
    /// first (the pipeline's `CREATIVITY_TIMESTEPS`).
    package struct Recipe: Sendable {
        package let dit: GraphRestorer.Kind, scaling: Float, times: [Int: [Float]]
        package init(dit: GraphRestorer.Kind, scaling: Float, times: [Int: [Float]]) { (self.dit, self.scaling, self.times) = (dit, scaling, times) }

        package func time(factor: Int, strength: Int) throws -> Float {
            guard let t = times[factor] else { throw ProgramError("\(dit.name): no factor ×\(factor)") }
            guard t.indices.contains(strength) else { throw ProgramError("\(dit.name): no strength \(strength)") }
            return t[strength]
        }
    }

    package enum Phase: String, Sendable, Codable { case encoding, restoring, decoding }

    package let recipe: Recipe, vae: GraphVAE
    package let ditPath: String, vaePath: String

    package init(_ recipe: Recipe, vae: GraphVAE, ditPath: String, vaePath: String) {
        (self.recipe, self.vae, self.ditPath, self.vaePath) = (recipe, vae, ditPath, vaePath)
    }

    /// The bytes held beside a stage: the result, and two latents a tile.
    static func held(_ tiles: RestorationTiles, latent: Int) -> (result: Int, latents: Int) {
        let (w, h) = tiles.result
        return (3 * w * h * MemoryLayout<Float>.stride, 2 * tiles.count * latent * MemoryLayout<Float>.stride)
    }

    /// **`image` enlarged `factor` times at `strength`**, `told` as each tile of each phase begins. Every stage is judged under B
    /// before the first computes (`OverBudget`), beside what the loop holds then.
    package func enlarged(_ image: ImageRGB, factor: Int, strength: Int, budget: Int = MemoryBudget.machineCeiling(), cancellation: Cancellation? = nil,
                          told: (Phase, _ done: Int, _ of: Int) async throws -> Void = { _, _, _ in }) async throws -> ImageRGB {
        let faults = GPUFault.count
        let time = try recipe.time(factor: factor, strength: strength)
        let side = recipe.dit.side, tiles = RestorationTiles(width: image.width, height: image.height, factor: factor, side: side * vae.space.factor)
        let held = Self.held(tiles, latent: vae.space.channels * side * side)

        try await vae.measureFormats(decoding: vaePath, encoding: vaePath)
        try vae.admitEncoder(height: tiles.side, width: tiles.side, path: vaePath, budget: budget - held.latents)
        let plan = try GraphRestorer.Plan(recipe.dit, path: ditPath)
        let admitted = try await plan.admit(budget: budget, pending: held.latents)
        _ = try vae.admitDecoder(path: vaePath, latentHeight: side, latentWidth: side, budget: budget - held.latents - held.result)

        var latents = try await vae.encoded(tiles.count, height: tiles.side, width: tiles.side, path: vaePath) { i in
            try cancellation?.check()
            try await told(.encoding, i, tiles.count)
            return tiles.tile(i, of: image.pixels)
        }.map { $0.map { $0 * recipe.scaling } }

        try cancellation?.check()
        let dit = try await plan.open(admitted, pending: 0)
        do {
            for i in latents.indices {
                try cancellation?.check()
                try await told(.restoring, i, tiles.count)
                latents[i] = try await dit.restored(latents[i], time: time).map { $0 / recipe.scaling }
            }
        } catch {
            await dit.close()
            throw error
        }
        await dit.close()

        let (width, height) = tiles.result
        var result = [Float](repeating: 0, count: 3 * width * height)
        let decoder = try await GraphVAEDecoder.open(try vae.admitDecoder(path: vaePath, latentHeight: side, latentWidth: side, budget: budget))
        do {
            for i in latents.indices {
                try cancellation?.check()
                try await told(.decoding, i, tiles.count)
                tiles.add(i, try await decoder.planes(latents[i]), to: &result)
                latents[i] = []
            }
        } catch {
            await decoder.stage.close()
            throw error
        }
        await decoder.stage.close()
        try await GPUFault.check(since: faults)
        try FiniteImage.judge(result)
        return ImageRGB(pixels: result, height: height, width: width)
    }
}
