import SiliCore
import XCTest
@testable import SiliconedKit

/// **Every size the app accepts is one its graphs were traced for.** `Format.check` bounds a render by its family's rules;
/// a graph refuses a size past the domain its recipe gives it, once the render has started. The domains stopped at 2048 px
/// a side where 0.35 rendered 1440 × 2560 (Anima's DiT at 1920, under the 2048² of its own menu): no check draws past
/// 2048², and nothing said it.
final class SizesInDomainTests: XCTestCase {
    /// The family's menu, the table's cells it is offered, and the longest side it takes, each way.
    private func formats(_ f: Family) -> [(width: Int, height: Int)] {
        let most = Format.maximumSide(for: f), least = Format.minimumSide
        let menu = f.models.flatMap(\.formats).map { ($0.width, $0.height) }
        let cells = SizeScales.ratios.flatMap { r in SizeResolution.allCases.compactMap { SizeScales.cell(r, $0) } }
            .filter { SizeScales.offers($0, family: f) }.map { ($0.width, $0.height) }
        return (menu + cells + [(most, least), (least, most), (most, most)]).filter { (try? Format.check(width: $0.0, height: $0.1, family: f)) != nil }
    }

    func testEverySizeAFamilyAcceptsIsInItsGraphsDomain() throws {
        // A decoder two families share is planned once at a size.
        var planned: Set<String> = []
        for f in Family.allCases {
            let manifest = f.traits.manifest, vae = GraphVAE.shipped(manifest, pipeline: .shipped(manifest.pipeline)), kind = f.ditKind
            let sizes = formats(f), factor = vae.space.factor
            XCTAssertFalse(sizes.isEmpty, f.rawValue)
            let dit = try kind.graph, latent = try XCTUnwrap(dit.variants.first?.inputs.first { dit.roles[$0.name] == "latent" }), k = try kind.fineness
            func refused(_ graph: NeutralGraph, _ input: String, _ h: Int, _ w: Int) throws -> String? {
                let given = try GraphText.sizes(graph, given: [input: [h, w]])
                for (name, n) in given { if let s = graph.sizes[name], !s.domain.contains(n) { return "\(graph.name): \(name) = \(n)" } }
                return nil
            }
            for (width, height) in sizes {
                let (h, w) = (height / factor, width / factor), said = "\(f.rawValue) \(width) × \(height)"
                // A video's latent has its frames before its sides; its canvas is its publisher's.
                if !f.traits.video { XCTAssertNil(try refused(dit, latent.name, h * k, w * k), said) }
                guard vae.tiled == nil else { continue }   // tiles of one size, whatever the picture's
                let decoder = try PublishedGraph.named(vae.decoder.program), (p, q) = vae.latent.cell
                let z = [try XCTUnwrap(decoder.variants.first?.inputs.first?.name): [p * h, q * w]]
                let shape = "\(vae.decoder.program) \(p * h) \(q * w)"
                if planned.insert(shape).inserted {
                let cut = try GraphBands(decoder, sizes: try GraphText.sizes(decoder, given: z))
                XCTAssertNoThrow(try cut.plan(positions: GraphPlanes.candidates[0], emission: GraphPlanes.emission(for: .bf16)).bands.modules(), said)
                }
                if let encoder = try vae.encoder.map({ try PublishedGraph.named($0.program) }), let x = encoder.variants.first?.inputs.first?.name {
                    XCTAssertNil(try refused(encoder, x, height, width), said)
                }
            }
        }
    }
}
