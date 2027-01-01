import XCTest
@testable import SiliconedKit

/// **Each family's manifest reads, and holds what a render needs**: its stacks' files among its components', each file's
/// repository pinned, its pipeline shipped.
final class ManifestTests: XCTestCase {
    func testEveryFamilysManifestHoldsItsStacks() throws {
        for f in Family.allCases {
            let m = try ModelManifest.named(f.rawValue)
            XCTAssertEqual(m.family, f.rawValue)
            XCTAssertEqual(m.models.first?.id, f.rawValue, "a request that names the family goes to its first model")
            XCTAssertEqual(Set(m.models.map(\.id)).count, m.models.count, f.rawValue)
            XCTAssertEqual(Set(m.components.keys), [Component.text.rawValue, Component.vae.rawValue], "\(f.rawValue): a DiT is its model's")
            for i in m.models.indices {
                let m = m.reading(i), id = m.model.id
                XCTAssertNoThrow(try PublishedPipeline.named(m.pipeline), id)
                XCTAssertFalse(m.stackPlaces.isEmpty, id)
                for (stack, places) in m.stackPlaces {
                    XCTAssertEqual(Set(places.keys), Set(Component.allCases), "\(id) \(stack)")
                    for (c, place) in places { XCTAssertTrue(m.weights(c).contains { $0.place == place }, "\(id) \(stack): no \(c) at \(place)") }
                }
            }
            let components = m.components.values.joined() + m.models.flatMap(\.dit)
            for weights in components { XCTAssertTrue(weights.files.contains { $0.at == weights.at }, "\(f.rawValue): \(weights.at) among no file") }
            for file in components.flatMap(\.files) + m.common {
                XCTAssertNotNil(m.repositories[file.repository], "\(f.rawValue): \(file.repository) unpinned")
                XCTAssertTrue((file.sha256 == nil) != (file.git == nil), "\(f.rawValue): \(file.path) needs one digest")
            }
        }
    }

    /// **Two published files never take one place**, whatever the family: a place holds the bytes of one digest, so that
    /// two formats of a component stand side by side.
    func testNoTwoPublishedFilesTakeOnePlace() {
        var held: [String: PublishedFile.Digest] = [:]
        for f in Family.allCases {
            let places = f.allFiles.map(\.place)
            XCTAssertEqual(Set(places).count, places.count, "\(f.rawValue): a file written twice")
            for file in f.allFiles {
                XCTAssertTrue(held[file.place].map { $0 == file.digest } ?? true, "\(file.place): two files")
                held[file.place] = file.digest
            }
        }
    }

    func testAManifestOfAnotherSchemaIsRefused() {
        XCTAssertThrowsError(try ModelManifest.read(Data(#"{"schema": 2}"#.utf8)))
    }
}

extension Family {
    /// Its first model's pipeline, its manifest's.
    var drawnPipeline: PublishedPipeline { .shipped(traits.manifest.pipeline) }
    /// Its DiT as its manifest says it, on no file: what a test reads of its σ, its steps, its solvers.
    var drawnDenoiser: ManifestDenoisingModule { ManifestDenoisingModule(traits.manifest, pipeline: drawnPipeline, map: "") }
    /// Its VAE as its manifest draws it (`GraphVAE`).
    var drawnVAE: GraphVAE { .shipped(traits.manifest, pipeline: drawnPipeline) }
    /// Its DiT's kind (`GraphDiT.Kind`), its manifest's.
    var ditKind: GraphDiT.Kind { GraphDiT.Kind(traits.manifest, pipeline: drawnPipeline) }
    /// Its text as its manifest says it, on no file.
    var drawnText: GraphTextModule { GraphTextModule(traits.manifest, tokenizers: [:], encoder: "", denoiser: "") }
}

extension ModelCard {
    /// Its pipeline and its DiT as its manifest says them, on no file.
    var drawnPipeline: PublishedPipeline { .shipped(traits.manifest.pipeline) }
    var drawnDenoiser: ManifestDenoisingModule { ManifestDenoisingModule(traits.manifest, pipeline: drawnPipeline, map: "") }
    static let zImage = of(.zImage), anima = of(.anima), krea2 = of(.krea2), mossImage = of(.mossImage), qwenImage21 = of(.qwenImage21)
    static let h3Image = of(.h3Image), h3 = of(.h3)
}
