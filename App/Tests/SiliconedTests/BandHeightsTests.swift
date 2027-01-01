import SiliCore
import XCTest
@testable import SiliconedKit

/// **Every height of a decoder's bands bounds the others** (`Bands.extent`, `Stage.Extent.ratio`): a stage's memory is
/// known at the one height this Mac read, and the taller bands are taken from what that reading bounds. A height of
/// another kin is never known, and never taken whatever the memory: bands of 16 384 positions, where a layer run whole
/// holds in one band and slices nothing, left every 1024² decoder at 8192 (the M5 Pro: 0.79 s of GPU for 0.52).
final class BandHeightsTests: XCTestCase {
    func testEveryHeightOfADecodersBandsBoundsTheOthers() throws {
        var seen: Set<String> = []
        for family in Family.allCases {
            let manifest = family.traits.manifest, vae = GraphVAE.shipped(manifest, pipeline: .shipped(manifest.pipeline)), planes = vae.decoder
            guard vae.tiled?.decoder == nil, seen.insert(planes.program).inserted else { continue }
            let graph = try PublishedGraph.named(planes.program), input = graph.variants[0].inputs[0].name
            for (side, format) in [(64, WeightFormat.bf16), (128, .bf16), (64, .fp32), (128, .fp32)] {
                let cut = try GraphBands(graph, sizes: try GraphText.sizes(graph, given: [input: [side, side]]))
                let extents = try GraphPlanes.candidates.map { p in
                    let bands = cut.plan(positions: p, emission: GraphPlanes.emission(for: format)).bands
                    return try bands.extent(planes.name, inFlight: 2, modules: try bands.modules())
                }
                for (i, a) in extents.enumerated() {
                    for (j, b) in extents.enumerated() {
                        let ratio = a.ratio(over: b)
                        XCTAssertNotNil(ratio, "\(planes.program) \(side): \(GraphPlanes.candidates[i]) over \(GraphPlanes.candidates[j])")
                        if i < j, let ratio { XCTAssertGreaterThanOrEqual(ratio, 1, "\(planes.program) \(side): taller bands hold no less") }
                    }
                }
            }
        }
        XCTAssertGreaterThan(seen.count, 1)
    }
}
