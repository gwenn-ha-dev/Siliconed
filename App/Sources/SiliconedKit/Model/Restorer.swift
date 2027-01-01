import Foundation

/// **A restorer's manifest** (`Restorers/<id>.json`): a one-step model that enlarges a picture (`Restoration`). It is no family:
/// it reads no prompt, has no steps nor seed, and generates nothing by itself — it is declared apart, and no list of models to
/// render with names it.
package struct Restorer: Sendable, Decodable {
    package let schema: Int
    package let id: String, name: String
    package let license: ModelManifest.Terms
    /// Its DiT's graph, the product whose element says the int8 codes, the latent's side of a tile, the times its tables hold.
    package let graph: String, codes: String, side: Int, baked: [Float]
    /// The times of its strengths, weakest first, by factor; the strength it is used at unless told.
    package let times: [String: [Float]], strength: Int
    /// What its latent is the encoder's output times.
    package let scaling: Float
    /// The family whose VAE it reads, file and graphs.
    package let vae: String
    /// Its DiT's file in each stack.
    package let dit: [String: ModelManifest.File]
    package let repositories: [String: String]

    /// Every restorer the app ships.
    package static let all: [Restorer] = ["kandinsky-sr"].map(shipped)

    /// A manifest that does not read is a fault of the build.
    private static func shipped(_ id: String) -> Restorer {
        do {
            guard let url = try PublishedPipeline.resources().url(forResource: id, withExtension: "json", subdirectory: "Restorers") else {
                throw ProgramError("no manifest of \(id) among the app's resources")
            }
            return try JSONDecoder().decode(Restorer.self, from: Data(contentsOf: url))
        } catch { fatalError("\(error)") }
    }

    package var recipe: Restoration.Recipe {
        Restoration.Recipe(dit: .init(graph: graph, name: name, codes: codes, side: side, times: baked), scaling: scaling,
                           times: Dictionary(uniqueKeysWithValues: times.map { (Int($0.key)!, $0.value) }))
    }

    /// The family of its VAE.
    package var family: Family { Family(rawValue: vae)! }

    package var stacks: [Stack] { Stack.allCases.filter { dit[$0.rawValue] != nil } }

    /// Its DiT's file of `stack`, pinned.
    package func file(_ stack: Stack) -> PublishedFile? {
        dit[stack.rawValue].map { f in PublishedFile(Repository(f.repository, repositories[f.repository]!), f.path, at: f.at, bytes: f.bytes, sha256: f.sha256!) }
    }

    /// **What enlarges with it**: its DiT's file and its VAE's, given.
    package func restoration(dit: String, vae path: String) throws -> Restoration {
        let manifest = family.traits.manifest
        return Restoration(recipe, vae: GraphVAE.shipped(manifest, pipeline: PublishedPipeline.shipped(manifest.pipeline)), ditPath: dit, vaePath: path)
    }
}
