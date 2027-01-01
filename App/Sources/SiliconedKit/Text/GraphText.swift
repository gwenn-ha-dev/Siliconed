import Foundation
import SiliCore

/// **A prompt's text, by the manifest's graphs** (`GraphTraced`): each tokenizer handed the published template's text
/// (`PublishedPipeline.Template.admitted`, refused past the most identifiers its graph's size reads), then each graph
/// at the sizes its inputs say, on a stage of its own planned under memmax and let go before the next. The last graph's
/// output, `[rows, width]`, is the text the DiT reads by its role.
///
/// **With pictures** (`ModelManifest.Text.Vision`, an edit's references): the template's places ahead of the prompt, each
/// picture's slot repeated over its merged rows (`Template.presented`); each picture through the vision tower, then the
/// graph's `pictured` program over the whole sequence, given beside the identifiers the tower's rows at the slots and the
/// rotation on three axes (`Qwen3VLSequence.sequence`). The slots stay in the text: what the DiT does with them is its own.
package struct GraphText: Sendable {
    package let module: GraphTextModule
    /// Each tokenizer's identifiers, by its name.
    package let ids: [String: [Int]]
    /// Each graph's sizes, in the manifest's order, read from what it is given.
    package let sizes: [[String: Int]]
    /// The text's shape `[rows, width]`, from the tokens alone.
    package let shape: [Int]
    /// The pictures' grids in patches, in order (`Qwen3VLImages.Pixels`); none, a text alone.
    package let grids: [(height: Int, width: Int)]
    /// The rows of the pictured tokenizer's identifiers that are a picture's, the template's dropped ones included; empty
    /// without pictures.
    package let slots: [Bool]

    /// Each tokenizer's count of the prompt's own tokens, the template's less (its identifiers' count for a check's).
    package let own: [String: Int]

    /// The tokens the render reports: the prompt's own among the identifiers the first graph reads (the text encoder's).
    package var tokens: Int {
        let first = module.text.graphs[0].inputs.values.compactMap { own[$0] }
        return first.max() ?? 0
    }
    package var rows: Int { shape[0] }
    /// Whether the text reads pictures: its graphs' `pictured` programs run.
    package var pictured: Bool { !grids.isEmpty }
    /// The text's rows that are a picture's, the template's dropped ones less: one a row of `shape`, none without pictures.
    package var textSlots: [Bool] {
        guard pictured else { return [Bool](repeating: false, count: rows) }
        return Array(slots.dropFirst(PublishedPipeline.shipped(module.manifest.pipeline).template.dropped))
    }
    /// **Each picture's vision block** among the text's rows: its slots and the token on each side of them (Qwen3-VL's
    /// `<|vision_start|>`, `<|vision_end|>`, the template's place around its `repeated` slot).
    package var blocks: [Range<Int>] {
        let slots = textSlots
        var blocks: [Range<Int>] = [], i = 0
        while i < slots.count {
            guard slots[i] else { i += 1; continue }
            let first = i
            while i < slots.count, slots[i] { i += 1 }
            blocks.append((first - 1)..<(i + 1))
        }
        return blocks
    }

    /// **`prompt` tokenized and its graphs sized**, nothing computed: what the queue's judge and the render refuse. `grids`:
    /// the pictures it reads, each one's grid in patches.
    package init(_ prompt: String, _ module: GraphTextModule, grids: [(height: Int, width: Int)] = []) throws {
        let found = try Self.admitted(prompt, module, grids: grids)
        try self.init(ids: found.mapValues(\.ids), module, own: found.mapValues(\.prompt), grids: grids,
                      slots: found.values.compactMap(\.slots).first ?? [])
    }

    /// **The graphs sized for `ids`** (a check's: the reference's own identifiers), `slots` the rows of them that are the
    /// pictures' of `grids`.
    package init(ids: [String: [Int]], _ module: GraphTextModule, own: [String: Int]? = nil, grids: [(height: Int, width: Int)] = [],
                 slots: [Bool] = []) throws {
        guard grids.isEmpty || module.text.vision != nil else { throw ProgramError("\(module.manifest.family)'s text reads no picture") }
        if !grids.isEmpty { try module.vision.admit(grids) }
        let dropped = PublishedPipeline.shipped(module.manifest.pipeline).template.dropped
        // A refusal counts the prompt's own tokens, never the template's: where one tokenizer writes the rows, the most they
        // may be less what is not the prompt's.
        func admit(rows n: Int, most: Int) throws {
            let extra = own.flatMap { $0.count == 1 ? $0.values.first : nil }.map { max(0, n - $0) } ?? 0
            try Request.admitPrompt(tokens: n - extra, max: most - extra)
        }
        var sizes: [[String: Int]] = [], shapes: [String: [Int]] = ids.mapValues { [1, $0.count] }, last: [Int] = []
        for g in module.text.graphs {
            let graph = try PublishedGraph.named(g.program(pictured: !grids.isEmpty))
            let s = try Self.sizes(graph, given: try g.inputs.mapValues { name in
                guard let shape = shapes[name] else { throw ProgramError("\(g.graph): \(name), neither a tokenizer nor an earlier graph") }
                return shape
            })
            // A size past its domain is a prompt too long for it: one the first graph's output carries too (the
            // conditioner's states, Qwen's rows, a fusion's caption), which no tokenizer's own bound sees. With pictures,
            // a sequence their rows make too long: refused with its rows.
            for (name, n) in s.sorted(by: { $0.key < $1.key }) {
                guard let most = graph.sizes[name]?.domain.max() else { continue }
                if !grids.isEmpty, n > most { throw EngineError.textTooLong(rows: n, max: most) }
                try admit(rows: n, most: most)
            }
            let traced = try GraphTraced(graph, sizes: s)
            let out = try Self.carried(g, outputs: traced.outputs.map(\.name))
            let value = traced.outputs.first { $0.name == out }!.value
            last = try traced.shape(value)
            if let axis = try Self.tokenAxis(g, output: value, traced, text: module.text) { last[axis] -= dropped }
            shapes[g.graph] = last
            sizes.append(s)
        }
        guard let width = last.last, width > 0 else { throw ProgramError("\(module.manifest.family): no text") }
        // The text's rows are the DiT's: past the most its text input reads (Z-Image's caption, 512), a prompt too long
        // for it, which no graph of the text sees.
        let rows = last.reduce(1, *) / width
        if let most = try module.longestText { try admit(rows: rows, most: most) }
        (self.module, self.ids, self.sizes, self.shape, self.grids, self.slots) = (module, ids, sizes, [rows, width], grids, slots)
        self.own = own ?? ids.mapValues(\.count)
    }

    /// **The output graph `g` carries on**, of `outputs`: its one, or the manifest's `output`.
    package static func carried(_ g: ModelManifest.Text.Graph, outputs: [String]) throws -> String {
        if let out = g.output {
            guard outputs.contains(out) else { throw ProgramError("\(g.graph): no output \(out)") }
            return out
        }
        guard outputs.count == 1 else { throw ProgramError("\(g.graph): \(outputs.count) outputs, the manifest names none") }
        return outputs[0]
    }

    /// **The axis of value `v` the template's first states are dropped from** (`PublishedPipeline.Template.dropped`): in a
    /// graph that reads a tokenizer's identifiers, the axis of the size those set; nil in any other.
    static func tokenAxis(_ g: ModelManifest.Text.Graph, output v: String, _ traced: GraphTraced, text: ModelManifest.Text) throws -> Int? {
        let tokenizers = Set(text.tokenizers.map(\.name)), variant = try traced.graph.variant(traced.sizes)
        var sources: Set<String> = []
        for (input, name) in g.inputs where tokenizers.contains(name) {
            guard let t = variant.inputs.first(where: { $0.name == input }), case .size(let e)? = t.shape.last, e.names == [e.source] else { continue }
            sources.insert(e.source)
        }
        guard !sources.isEmpty else { return nil }
        return try traced.type(of: v).shape.firstIndex {
            guard case .size(let e) = $0 else { return false }
            return e.names == [e.source] && sources.contains(e.source)
        }
    }

    /// **Each tokenizer's identifiers for `prompt`**, in the manifest's order: the template's text, never cut, refused past
    /// `Request.maximumPromptTokens` or past the most its graph's size reads, the template's tokens counted.
    package static func tokens(_ prompt: String, _ module: GraphTextModule) throws -> [String: [Int]] {
        try admitted(prompt, module).mapValues(\.ids)
    }

    /// `tokens`, the count of the prompt's own tokens among each tokenizer's and, with pictures, the rows of its
    /// identifiers that are theirs. Where the pipeline places pictures, a prompt that spells a picture's slot
    /// (`Places.repeated`, Qwen3-VL's `<|image_pad|>`) is refused: the encoder would read it as a picture's row. With
    /// pictures (`grids`, each one's grid in patches, merged by the tower's merge) the template's places come ahead of
    /// the prompt, each slot repeated over its picture's rows (`Template.presented`): the prompt's own tokens bounded by
    /// `Request.maximumPromptTokens`, the whole sequence by its graph's domain (`init(ids:)`).
    static func admitted(_ prompt: String, _ module: GraphTextModule, grids: [(height: Int, width: Int)] = []) throws
        -> [String: (ids: [Int], prompt: Int, slots: [Bool]?)] {
        let template = PublishedPipeline.shipped(module.manifest.pipeline).template
        if !grids.isEmpty, module.text.tokenizers.count != 1 { throw ProgramError("\(module.manifest.family): pictures for \(module.text.tokenizers.count) tokenizers") }
        var ids: [String: (ids: [Int], prompt: Int, slots: [Bool]?)] = [:]
        for t in module.text.tokenizers {
            guard let folder = module.tokenizers[t.name] else { throw ProgramError("no folder for the tokenizer \(t.name)") }
            let tokenizer = try opened(folder)
            if let places = template.places, case let mark = tokenizer.identifiers(places.repeated), mark.count == 1,
               tokenizer.identifiers(prompt).contains(mark[0]) {
                throw EngineError.promptReservedText(text: places.repeated)
            }
            guard module.text.vision != nil, !grids.isEmpty else {
                let found = try template.admitted(prompt, tokenizer: tokenizer, longest: try longest(t.name, module.text))
                guard !found.ids.isEmpty else { throw Request.Failure.emptyPrompt }
                let padded = module.text.graphs.contains { $0.length != nil && $0.inputs.values.contains(t.name) }
                ids[t.name] = (padded ? try template.padded(found.ids) : found.ids, found.prompt, nil)
                continue
            }
            guard let bpe = tokenizer as? Tokenizer else { throw ProgramError("\(t.name): pictures for a tokenizer that is not Qwen's") }
            let own = bpe.encode(prompt).count
            try Request.admitPrompt(tokens: own, max: Request.maximumPromptTokens)
            let group = try module.vision.group
            let (found, slots) = try template.presented(prompt, rows: grids.map { $0.height * $0.width / group }, tokenizer: bpe)
            ids[t.name] = (found, own, slots)
        }
        return ids
    }

    /// **The tokenizer in `folder`**, by the model its `tokenizer.json` says: a unigram's (T5) or a byte-level BPE's.
    package static func opened(_ folder: String) throws -> any TextTokenizer {
        let data = try Data(contentsOf: URL(fileURLWithPath: folder + "/tokenizer.json"), options: .alwaysMapped)
        // The type alone, the megabytes of its vocabulary skipped: the tokenizer it names reads the file.
        let unigram = data.withUnsafeBytes { raw -> Bool in
            let json = TokenizerJSON(bytes: raw)
            guard let model = try? json.members(of: 0, ["model"])["model"],
                  let type = try? json.members(of: model.lowerBound, ["type"])["type"] else { return false }
            return raw[type].elementsEqual(#""Unigram""#.utf8)
        }
        return unigram ? try UnigramTokenizer(directory: folder) : try Tokenizer(directory: folder)
    }

    /// The most identifiers of `tokenizer` its graphs read: the least of the domains of the sizes its inputs set.
    static func longest(_ tokenizer: String, _ text: ModelManifest.Text) throws -> Int? {
        var longest: Int?
        for g in text.graphs {
            let graph = try PublishedGraph.named(g.graph)
            for (input, name) in g.inputs where name == tokenizer {
                for v in graph.variants {
                    guard let t = v.inputs.first(where: { $0.name == input }), case .size(let e)? = t.shape.last, e.names == [e.source],
                          let most = graph.sizes[e.source]?.domain.max() else { continue }
                    longest = min(longest ?? most, most)
                }
            }
        }
        return longest
    }

    /// **A graph's sizes from the shapes it is given**, by its inputs' names: each axis that is a size alone takes the
    /// given extent there, the shapes aligned on their last axis (a leading axis of 1 the one or the other has aside). An
    /// input given nothing sets nothing (a sequence's pictures, sized by its identifiers). An axis the graph fixes is the
    /// given one's or refused: a text already past a graph, handed to it again, would be read as its input, narrower.
    static func sizes(_ graph: NeutralGraph, given: [String: [Int]]) throws -> [String: Int] {
        var sizes: [String: Int] = [:]
        for v in graph.variants {
            for t in v.inputs {
                guard let shape = given[t.name] else { continue }
                for (axis, n) in zip(t.shape.reversed(), shape.reversed()) {
                    if case .fixed(let wide) = axis, wide != n { throw ProgramError("\(graph.name): \(t.name) \(shape), \(wide) where it is \(n)") }
                    guard case .size(let e) = axis, e.names == [e.source] else { continue }
                    guard sizes[e.source].map({ $0 == n }) ?? true else { throw ProgramError("\(graph.name): \(e.source) \(sizes[e.source]!) and \(n)") }
                    sizes[e.source] = n
                }
            }
        }
        return sizes
    }

    /// The files a graph's weights are read from on disk: what an encoding depends on.
    func paths(_ g: ModelManifest.Text.Graph) -> [String] { g.file == "denoiser" ? [module.denoiser] : MapWeights.files(module.encoder) }

    /// **What the cached encoding depends on** (`RenderCache.Key`): the graphs the cache holds (`GraphTextModule.cached`),
    /// their files on disk, every tokenizer's identifiers, the pictures read (their grids and values).
    package func key(pictures: [Qwen3VLImages.Pixels] = []) throws -> RenderCache.Key {
        let graphs = module.text.graphs[module.cached]
        var key = RenderCache.Key("GraphText " + graphs.map { $0.program(pictured: pictured) }.joined(separator: " "))
        for path in Set(graphs.flatMap(paths) + (pictures.isEmpty ? [] : MapWeights.files(module.tower))).sorted() { try key.file(path) }
        for t in module.text.tokenizers { key.integers(ids[t.name]!) }
        for picture in pictures {
            key.integers([picture.gridHeight, picture.gridWidth])
            key.floats(picture.values)
        }
        return key
    }

    /// **What the encoding would specialize** under `loras`, each graph at its sizes, the vision tower on each picture's
    /// grid, nothing allocated (`Stage.prepare`).
    package func prepare(loras: LoRAStack = .none) throws -> [Preparation] {
        let tower = module.text.vision != nil ? try module.vision.prepare(grids: grids) : []
        return try tower + module.text.graphs.indices.flatMap { i in
            let g = module.text.graphs[i], file = try module.file(g, loras: loras), program = g.program(pictured: pictured)
            let traced = try GraphTraced(try PublishedGraph.named(program), sizes: sizes[i], files: [file])
            let ranks = try module.ranks(g, traced, loras: loras)
            return try SiliCore.Stage.prepare(try traced.declaration(program, ranks: ranks), files: [file], budget: MemoryBudget.machineCeiling())
        }
    }

    /// **What a pictured graph reads beside the identifiers** (`Qwen3VLSequence.Pictures.given`): the tower's rows of
    /// `pictures` (the grids the text was sized for) laid at their slots, zeros elsewhere, and the rotation's cos and sin on
    /// three axes, its head's width the graph's `cos`; with the tower's own rows (`tokens`, `deepstack<j>`, a check's).
    package func given(_ pictures: [Qwen3VLImages.Pixels]) async throws -> (given: [String: FloatTensor], rows: [String: [Float]]) {
        guard let vision = module.text.vision, pictured else { return ([:], [:]) }
        guard pictures.map({ [$0.gridHeight, $0.gridWidth] }) == grids.map({ [$0.height, $0.width] }) else {
            throw ProgramError("\(module.manifest.family): \(pictures.count) pictures for the text sized for \(grids.count)")
        }
        guard let i = module.text.graphs.firstIndex(where: { $0.pictured != nil }) else { throw ProgramError("\(module.manifest.family): no graph reads pictures") }
        let variant = try PublishedGraph.named(module.text.graphs[i].program(pictured: true)).variant(sizes[i])
        func width(_ name: String) throws -> Int {
            guard let t = variant.inputs.first(where: { $0.name == name }), let w = try t.shape(sizes[i]).last else {
                throw ProgramError("\(module.text.graphs[i].graph): no input \(name)")
            }
            return w
        }
        let rows = try await module.rows(pictures)
        guard let read = try Qwen3VLSequence.sequence(slots: slots, pictures: pictures, rows: rows, headDim: try width("cos"),
                                                       theta: vision.theta, merge: try module.vision.merge) else { return ([:], rows) }
        return (read.given(length: slots.count, width: try width("pictures")), rows)
    }

    /// **The graphs of `range` in turn**, `given` the outputs of those before it (the cache's last), `loras` on those a
    /// LoRA reaches: the last one's output; the whole text's `[rows, width]` where the range ends the text. `ahead`: the DiT
    /// opens beside the text's last graph. `pictures`: those the text reads, through the tower before the first graph.
    package func encode(_ range: Range<Int>, given: [String: FloatTensor] = [:], loras: LoRAStack = .none, ahead: Stage.Ahead? = nil,
                        pictures: [Qwen3VLImages.Pixels] = []) async throws -> FloatTensor {
        let graphs = module.text.graphs
        var outputs = given
        let beside = range.contains { graphs[$0].pictured != nil } ? try await self.given(pictures).given : [:]
        for i in range {
            let g = graphs[i]
            if i == graphs.count - 1 { ahead?.next() }
            var inputs = try g.inputs.mapValues { name in
                if let found = ids[name] { return FloatTensor([1, found.count], floats: found.map(Float.init)) }
                guard let found = outputs[name] else { throw ProgramError("\(g.graph): \(name) not computed before it") }
                return found
            }
            if pictured, g.pictured != nil { inputs.merge(beside) { a, _ in a } }
            if let length = g.length {
                guard let read = g.inputs.values.lazy.compactMap({ ids[$0] }).first else { throw ProgramError("\(g.graph): a length of no identifiers") }
                let template = PublishedPipeline.shipped(module.manifest.pipeline).template
                inputs[length] = FloatTensor([1], floats: [Float(template.unpadded(read))])
            }
            outputs[g.graph] = try await module.run(i, given: inputs, loras: loras, pictured: pictured)
        }
        let out = outputs[graphs[range.upperBound - 1].graph]!
        return range.upperBound == graphs.count ? FloatTensor(shape, floats: out.floats) : out
    }

    /// **The text** `[rows, width]` under `loras`, over `pictures` (those it was sized for): the graphs the cache holds read
    /// from it (`RenderCache.conditioning` of `model`) or encoded, then those a LoRA reaches; whether the cache held them.
    package func encode(of model: Model, loras: LoRAStack = .none, ahead: Stage.Ahead? = nil,
                        pictures: [Qwen3VLImages.Pixels] = []) async throws -> (text: FloatTensor, cached: Bool) {
        let cached = module.cached, graphs = module.text.graphs
        /// The text's graphs from `first` on, which the cache does not hold.
        func rest(from first: Int, given: [String: FloatTensor]) async throws -> FloatTensor {
            let text = try await encode(first..<graphs.count, given: given, loras: loras, ahead: ahead, pictures: pictures)
            try FiniteImage.judge(text: text)
            return text
        }
        guard !cached.isEmpty else { return (try await rest(from: 0, given: [:]), false) }
        let (head, held) = try await RenderCache.conditioning(try key(pictures: pictures), of: model) {
            try await encode(cached, ahead: ahead, pictures: pictures)
        }
        guard cached.upperBound < graphs.count else { return (head, held) }
        return (try await rest(from: cached.upperBound, given: [graphs[cached.upperBound - 1].graph: head]), held)
    }
}
