import CoreAI
import Foundation
import Metal
import SiliCore

/// **A model's text module drawn from its manifest** (`ModelManifest.Text`): its tokenizers' folders and its graphs'
/// files as this installation holds them. Nothing in it names a model: what it encodes is the manifest's.
package struct GraphTextModule: TextModule {
    package let manifest: ModelManifest
    /// Each tokenizer's folder, by its name in the manifest.
    package let tokenizers: [String: String]
    /// The text encoder's file (or the index of its shards) and the DiT's: what a graph's `file` names.
    package let encoder: String, denoiser: String
    /// The file its vision tower's weights lie in: the encoder's, or another's for a language half (`Library.tower`).
    package let tower: String
    package var output: TextFormat { manifest.textFormat }

    package init(_ manifest: ModelManifest, tokenizers: [String: String], encoder: String, denoiser: String, tower: String? = nil) {
        (self.manifest, self.tokenizers, self.encoder, self.denoiser, self.tower) = (manifest, tokenizers, encoder, denoiser, tower ?? encoder)
    }

    /// **The module of `manifest` in `library`**: each tokenizer's folder where the manifest puts it, refused here when
    /// missing (not after a minute of encoder).
    package init(_ manifest: ModelManifest, in library: Library, encoder: String, denoiser: String, tower: String? = nil) throws {
        guard let text = manifest.text else { throw ProgramError("\(manifest.family)'s manifest says no text") }
        var tokenizers: [String: String] = [:]
        for t in text.tokenizers {
            let path = library.map(t.at)
            guard FileManager.default.fileExists(atPath: path) else { throw MissingFile(path, .published) }
            tokenizers[t.name] = path
        }
        self.init(manifest, tokenizers: tokenizers, encoder: encoder, denoiser: denoiser, tower: tower)
    }

    package var text: ModelManifest.Text {
        guard let text = manifest.text else { preconditionFailure("\(manifest.family)'s manifest says no text") }
        return text
    }
    package var name: String { text.name }

    /// The file a graph reads: the text encoder's shards, or the DiT's file under its prefix, `loras`' differences of bias in it.
    func file(_ g: ModelManifest.Text.Graph, loras: LoRAStack) throws -> SafeTensors {
        switch g.file {
        case "text": return try .coded(encoder)
        case "denoiser":
            guard let dit = manifest.dit else { throw ProgramError("\(manifest.family)'s manifest says no DiT") }
            return try loras.biased(try MapWeights.dit(denoiser, marker: dit.codes, of: dit.graph), on: family)
        default: throw ProgramError("\(g.graph): a file \(g.file)")
        }
    }

    /// **The most rows of text its DiT reads**: the domain's last of the size its text input's rows are (`GraphDiT.Kind.longestText`);
    /// nil where they are fixed, or where the manifest says no DiT.
    var longestText: Int? {
        get throws { try manifest.dit.map { _ in try GraphDiT.Kind(manifest, pipeline: PublishedPipeline.shipped(manifest.pipeline)).longestText } ?? nil }
    }

    /// Whether a LoRA reaches graph `g`: a graph beside the DiT, whose weights its file holds (`ModelManifest.Denoiser.beside`).
    package func adapted(_ g: ModelManifest.Text.Graph) -> Bool { manifest.dit?.beside?.contains(g.graph) == true }

    /// **The graphs the cache holds**, by their indices: those before the first a LoRA reaches; it and those after run at
    /// every batch, under the request's LoRAs.
    package var cached: Range<Int> { 0..<(text.graphs.firstIndex(where: adapted) ?? text.graphs.count) }

    /// **The products a LoRA adapts in `traced`**, by their factors' prefix (`LoRAProduct`), for graph `g`: none where no
    /// LoRA reaches it.
    func products(_ g: ModelManifest.Text.Graph, _ traced: GraphTraced) throws -> [(prefix: String, products: [LoRAProduct])] {
        guard adapted(g) else { return [] }
        return try traced.products().map { ($0.prefix, $0.products.map { LoRAProduct(name: $0.name, key: $0.key, inn: $0.inn, out: $0.out) }) }
    }

    /// The family a LoRA's names are read for.
    var family: Family {
        guard let family = Family(rawValue: manifest.family) else { preconditionFailure("no family \(manifest.family)") }
        return family
    }

    /// The ranks of `loras`' low-rank paths on graph `g`'s products.
    func ranks(_ g: ModelManifest.Text.Graph, _ traced: GraphTraced, loras: LoRAStack) throws -> [String: LowRank.Layout] {
        loras.ranks(try products(g, traced).flatMap(\.products), on: family)
    }

    /// **The `i`-th graph's outputs** over `given`, by its inputs' names (a check's: the reference's own states), `loras`
    /// on a graph a LoRA reaches; its stage planned under memmax and let go before returning; each of the graph's shape
    /// (the template's first states dropped, `GraphText.tokenAxis`), in f32, by the graph's names. `pictured`: its graph
    /// over a sequence with pictures (`Graph.pictured`). `taps`: `layer<i>`, the output of the i-th call of the class
    /// called most too, of the output's shape (a check's: what a reference holds midway).
    package func outputs(_ i: Int, given: [String: FloatTensor], loras: LoRAStack = .none, pictured: Bool = false,
                         taps: Set<Int> = []) async throws -> [String: FloatTensor] {
        guard let device = MTLCreateSystemDefaultDevice() else { throw ProgramError("no Metal device") }
        let g = text.graphs[i], program = g.program(pictured: pictured), file = try file(g, loras: loras), graph = try PublishedGraph.named(program)
        let sizes = try GraphText.sizes(graph, given: given.mapValues(\.shape))
        let traced = try GraphTraced(graph, sizes: sizes, files: [file])
        let variant = try graph.variant(sizes)
        var inputs: [String: HostTensor] = [:]
        for t in variant.inputs {
            guard let value = given[t.name] else { throw ProgramError("\(program): \(t.name) given nothing") }
            inputs[t.name] = HostTensor(element: t.element.hasPrefix("int") ? "int32" : "float32", shape: try t.shape(sizes),
                                                 real: value.floats.map(Double.init))
        }
        let ranks = try ranks(g, traced, loras: loras)
        let declaration = try traced.declaration(program, ranks: ranks)
        var calls: [Int: String] = [:]
        if let slot = declaration.slot, let dot = slot.lastIndex(of: ".") {
            for i in taps { calls[i] = slot[..<dot] + ".\(i)" }
        }
        guard calls.count == taps.count, calls.values.allSatisfy(traced.calls.contains) else { throw ProgramError("\(program): no call \(taps.sorted())") }
        let stage = try await SiliCore.Stage.open(device, declaration, files: [file], budget: MemoryBudget.machineCeiling())
        defer { await stage.close() }
        for (prefix, products) in try products(g, traced) {
            try loras.write(products, on: family, ranks: ranks, element: .bfloat16, prefix: prefix, into: stage.pointer)
        }
        let values = try await traced.run(stage, given: inputs, files: [file], ranks: ranks, taps: Set(calls.values))
        let dropped = PublishedPipeline.shipped(manifest.pipeline).template.dropped
        var out: [String: FloatTensor] = [:]
        for o in traced.outputs {
            let shape = try traced.shape(o.value), axis = try GraphText.tokenAxis(g, output: o.value, traced, text: text)
            func kept(_ values: [Float]) -> FloatTensor {
                let whole = FloatTensor(shape, floats: values)
                return axis.map { whole.dropping(dropped, axis: $0) } ?? whole
            }
            out[o.name] = kept(values[o.name]!)
            if traced.outputs.count == 1 { for (i, call) in calls { out["layer\(i)"] = kept(values[call]!) } }
        }
        return out
    }

    /// **The `i`-th graph's output it carries on** (`outputs`; its one, or the manifest's `output`).
    package func run(_ i: Int, given: [String: FloatTensor], loras: LoRAStack = .none, pictured: Bool = false) async throws -> FloatTensor {
        let g = text.graphs[i], out = try await outputs(i, given: given, loras: loras, pictured: pictured)
        return out[try GraphText.carried(g, outputs: out.keys.sorted())]!
    }

    /// **The vision tower** (`ModelManifest.Text.Vision`): its graph, its weights in the text encoder's file or beside it (`tower`).
    package var vision: GraphVision {
        get throws {
            guard let vision = text.vision else { throw ProgramError("\(manifest.family)'s text reads no picture") }
            return try GraphVision(vision.graph, encoder: tower)
        }
    }

    /// **The pictures through the vision tower** (`GraphVision`): `tokens` and `deepstack<j>`, each the pictures' rows one
    /// after the other; `taps`, its blocks' outputs too (`layer<i>`, a check's).
    package func rows(_ pictures: [Qwen3VLImages.Pixels], taps: Set<Int> = []) async throws -> [String: [Float]] {
        try await vision.rows(pictures, taps: taps)
    }
}
