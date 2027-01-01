@testable import SiliCore
import Synchronization
import XCTest
@testable import SiliconedKit

/// **A DiT in its file's format keeps the ANE's side** (`Block.beside`): the block offers it rows, on a header alone, not
/// a byte of weights. The forms run once a prompt (a text's blocks, a prefix's) are the GPU's and take nothing from it.
final class BesideInFileFormatTests: XCTestCase {
    func testBlocksWithFormsRunOnceOfferTheANERows() throws {
        let lora = Dictionary(uniqueKeysWithValues: ["proj.qkv.weight", "proj.o.weight", "proj.ffn_up_gate.weight", "proj.ffn_down.weight"]
            .map { ($0, LowRank.Layout(rank: 128)) })
        let cases: [(String, Family, ranks: [String: LowRank.Layout])] = [("moss-image", .mossImage, [:]), ("moss-image", .mossImage, lora),
                                                                          ("qwen-image-2.1", .qwenImage21, [:])]
        for (name, family, ranks) in cases {
            for codes in [true, false] {
                let kind = family.ditKind, file = try Self.header(kind, name, codes: codes)
                let drawn = try kind.drawn(latentHeight: 64, latentWidth: 64, textRows: 77, file: file)
                let d = try GraphDiT.declaration(kind, drawn, about: name, .file(codes: codes, .inFlight), ranks: ranks)
                let flowing = try Block.flowing(d, files: [file])
                XCTAssert(flowing.beside, "\(name), codes \(codes), \(ranks.count) paths")
                XCTAssertEqual(flowing.shareable, 4096, "\(name), codes \(codes), \(ranks.count) paths")
            }
        }
    }

    /// **A guided step's sides share no row**: in each call over the unconditional side's passes, no argument is the
    /// conditional's stream, its other buffer, nor the factor of its rows on the ANE. One factor for both sides left each
    /// side's rows on the ANE under the other's: a band of noise at the top of the image, one unit of rows high.
    func testAGuidedStepsSidesKeepTheirOwnFactors() throws {
        for (name, family) in [("moss-image", Family.mossImage), ("qwen-image-2.1", .qwenImage21)] {
            for a in [Arithmetic.file(codes: true, .inFlight), .file(codes: false, .inFlight), .shared(.codes, .inFlight)] {
                let codes = a != .file(codes: false, .inFlight)
                let kind = family.ditKind, file = try Self.header(kind, name, codes: codes)
                let drawn = try kind.drawn(latentHeight: 64, latentWidth: 64, textRows: 77, file: file)
                let side = GraphDenoiser.Sides.unconditional
                let d = try GraphDiT.declaration(kind, drawn, about: name, a, sides: [side])
                let own = Set(try Block.flowing(d, files: [file]).perRow.map(\.name).filter { $0.hasPrefix(side + ".") }.map { $0.dropFirst(side.count + 1) }.map(String.init))
                XCTAssertFalse(own.isEmpty, name)
                var wrong = Set<String>()
                for f in try Block.functions(d, files: [file], share: .told(512)) {
                    for c in f.calls where c.pass?.hasPrefix(side + ".") == true {
                        for (arg, bound) in c.bound where bound.hasPrefix("rows ") {
                            let row = String(bound.split(separator: " ")[1])
                            if own.contains(row) { wrong.insert("\(f.neural ? "ane" : "gpu") \(arg): \(bound)") }
                        }
                    }
                }
                XCTAssertEqual(wrong.sorted(), [], "\(name), \(a)")
            }
        }
    }

    /// **Nor in the edges around the block**: the factors of the rows an edge reads or writes for a side are that side's.
    /// On a GPU in f16 the unconditional rows were read under factors no one wrote: noise for the whole image.
    func testAGuidedStepsEdgesKeepTheirSidesFactors() throws {
        for (name, family) in [("moss-image", Family.mossImage), ("qwen-image-2.1", .qwenImage21)] {
            let kind = family.ditKind, file = try Self.header(kind, name, codes: true)
            let drawn = try kind.drawn(latentHeight: 64, latentWidth: 64, textRows: 77, file: file)
            let side = GraphDenoiser.Sides.unconditional, s = drawn.stream.name
            let d = try Block.flowing(GraphDiT.declaration(kind, drawn, about: name, .shared(.codes, .inFlight), sides: [side]), files: [file])
            let resolver = Block.Resolver(d, forms: Dictionary(uniqueKeysWithValues: d.forms.map { ($0.name, $0) }), weights: [:])
            let mine = try XCTUnwrap(resolver.perRow[s]?.factor), its = try XCTUnwrap(resolver.perRow[side + "." + s]?.factor)
            XCTAssertNotEqual(mine, its)
            for e in d.flowEdges {
                let bind = e.bind.merging(try drawn.sided(e.name, of: d, side: side)) { $1 }
                XCTAssertEqual(resolver.resolved(mine, input: true, group: nil, pass: nil, step: nil, call: bind), .rows(its, next: false, whole: false), "\(name), \(e.name)")
            }
        }
    }

    /// **No function of the ANE holds a value past what every ANE takes** (`Aicode.Flow.widest`), its own arguments apart: past
    /// it the M1 Pro's compiler refuses the function and Core AI computes it on the GPU without a word. Qwen-Image 2.1's fused SwiGLU
    /// input, 24 576 columns, is one, with and without a LoRA, on its two halves or on the whole; Klein's product of queries, keys, values
    /// and feed-forward, cut in unequal parts, another. H3-Image's two are left whole: its queries, keys and
    /// values, 21 504 columns, which the M1 Pro's ANE takes; its SwiGLU input, 28 672, which it refuses in seconds (`Aicode.Flow.wide`).
    func testTheANEsFunctionsHoldNoValueTooWide() throws {
        try Self.everyANEFunction { about, f in
            let body = f.module.body
            let wide = body.types[body.arguments.count...].map { Aicode.shape($0).shape.last ?? 0 }.max() ?? 0
            XCTAssert(wide <= Aicode.Flow.widest || about.hasPrefix("h3-image") && [21_504, 28_672].contains(wide), "\(about): \(f.name), \(wide) columns")
        }
    }

    /// **This Mac's ANE takes them all** (`Stages.Event.refused`), loaded without a weight: `SILICORE_METAL=1`, since each Mac's
    /// compiler refuses its own.
    func testThisMacsANETakesTheirFunctions() async throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["SILICORE_METAL"] == "1", "on a Mac's own ANE: SILICORE_METAL=1")
        var all: [(about: String, name: String, asset: URL)] = []
        try Self.everyANEFunction { about, f in all.append((about, f.name, try Functions.asset(f.module, try Functions.named(f.module, prefix: "test-ane")))) }
        let refused = Mutex(Set<String>())
        let observation = Stages.observe { if case .refused(let f) = $0 { _ = refused.withLock { $0.insert(f) } } }
        defer { observation.cancel() }
        for f in all {
            _ = try await Functions.load(f.asset, unit: .neuralEngine)
            // Let go before the next: a load is judged on what the ANE holds before and after it.
            for _ in 0..<200 where Memory.neural() > 0 { try await Task.sleep(for: .milliseconds(10)) }
            // Known: the M1 Pro refuses H3-Image's feed-forward, its SwiGLU input 28 672 columns (`Aicode.Flow.widestPart`).
            let known = XCTExpectedFailure.Options()
            known.isStrict = false
            known.issueMatcher = { _ in f.about.hasPrefix("h3-image") && f.name.contains(".1@") }
            XCTExpectFailure("H3-Image's feed-forward, refused by the M1 Pro's ANE", options: known) {
                XCTAssertFalse(refused.withLock { $0.contains(f.asset.lastPathComponent) }, "\(f.about): \(f.name)")
            }
        }
    }

    private static func everyANEFunction(_ body: (String, Block.Listed) throws -> Void) throws {
        let swiGLU = "img_mlp.gate_up.weight"
        let cases: [(String, Family, ranks: [String: LowRank.Layout])] = [
            ("z-image", .zImage, [:]), ("anima", .anima, [:]), ("krea2", .krea2, [:]), ("moss-image", .mossImage, [:]), ("qwen-image-2.1", .qwenImage21, [:]),
            ("flux2-klein-4b", .flux2Klein4B, [:]), ("flux2-klein-9b", .flux2Klein9B, [:]), ("ideogram-4.6", .ideogram46, [:]), ("h3-image", .h3Image, [:]),
            ("qwen-image-2.1", .qwenImage21, [swiGLU: .init(rank: 64)]), ("qwen-image-2.1", .qwenImage21, [swiGLU: .init(rank: 64, bands: 2)]),
        ]
        for (name, family, ranks) in cases {
            for a in family == .qwenImage21 ? [Arithmetic.shared(.codes, .inFlight), .shared(.half, .inFlight)] : [.shared(.codes, .inFlight)] {
                let kind = family.ditKind, file = try header(kind, name, codes: a == .shared(.codes, .inFlight))
                let drawn = family == .h3Image
                    ? try kind.drawn(["height": 64, "width": 64, "references": 0, "caption": 48], values: ["tags": HostTensor(element: "bool", shape: [48], real: [Double](repeating: 1, count: 48))], file: file)
                    : try kind.drawn(latentHeight: 64, latentWidth: 64, textRows: family == .anima ? 512 : 77, file: file)
                let d = try GraphDiT.declaration(kind, drawn, about: name, a, ranks: ranks)
                let ane = try Block.functions(d, files: [file], share: .told(512)).filter(\.neural)
                XCTAssertFalse(ane.isEmpty, "\(name), \(a)")
                for f in ane { try body("\(name), \(a), \(ranks.count) paths", f) }
            }
        }
    }

    /// A header of `kind`'s weights by their published names, the first layer's again for the layers past it: bf16 (f32
    /// where the graph says so), or the blocks' large matrices as int8 codes with their f32 scales `[out, 1]`.
    private static func header(_ kind: GraphDiT.Kind, _ name: String, codes: Bool) throws -> SafeTensors {
        let graph = try kind.graph
        var weights: [(key: String, shape: [Int], single: Bool)] = []
        for w in graph.variants.flatMap(\.weights) {
            var shape = try w.tensor.shape([:]), key = NeutralGraph.published(w.name, graph.names)
            let located = NeutralGraph.located(w.name, graph.names)
            if let fused = located.fused, let of = located.of { (key, shape[0]) = (NeutralGraph.published(fused, graph.names), shape[0] * of) }
            weights.append((key, shape, w.tensor.element == "float32"))
        }
        var header: [String: Any] = [:], at = 0
        func add(_ key: String, _ dtype: String, _ shape: [Int], _ size: Int) {
            guard header[key] == nil else { return }
            let n = shape.reduce(size, *)
            header[key] = ["dtype": dtype, "shape": shape, "data_offsets": [at, at + n]]
            at += n
        }
        func place(_ key: String, _ shape: [Int], _ single: Bool) {
            let block = key.contains("blocks.") && !key.contains("text_embedder.") || key.contains("layers.")
            if codes && block && key.hasSuffix(".weight") && shape.count == 2 && shape.min()! >= 512 {
                add(key, "I8", shape, 1)
                add(String(key.dropLast(".weight".count)) + ".weight_scale", "F32", [shape[0], 1], 4)
            } else {
                add(key, single ? "F32" : "BF16", shape, single ? 4 : 2)
            }
        }
        for w in weights { place(w.key, w.shape, w.single) }
        for w in weights {
            var parts = w.key.split(separator: ".").map(String.init)
            guard let i = parts.firstIndex(of: "0") else { continue }
            for k in 1..<64 {
                parts[i] = "\(k)"
                place(parts.joined(separator: "."), w.shape, w.single)
            }
        }
        let json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        let folder = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../.build/tests").standardizedFileURL
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let url = folder.appendingPathComponent("\(name)-\(codes ? "int8" : "float")-beside-header.safetensors")
        // Whole before it takes its name: two tests in two processes write the same one.
        let made = folder.appendingPathComponent("\(UUID().uuidString).safetensors")
        try (withUnsafeBytes(of: UInt64(json.count).littleEndian, { Data($0) }) + json).write(to: made)
        let h = try FileHandle(forWritingTo: made)
        try h.truncate(atOffset: UInt64(8 + json.count + at))
        try h.close()
        guard rename(made.path, url.path) == 0 else { throw CocoaError(.fileWriteUnknown) }
        return try SafeTensors(url.path)
    }
}
