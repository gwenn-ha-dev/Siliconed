import Foundation
import SiliCore

/// **A DiT drawn from its graph** (`GraphBlock`), the same for every family: declared to the engine (`Block`: its stage
/// under memmax, the ANE's share, a LoRA's low-rank paths on the products its graph reads, `GraphBlock.adapted`), judged
/// before it opens (`Arithmetic.admit`), run in its graph's order (`GraphBlock.walk`) on the places its inputs' roles name
/// (`NeutralGraph.roles`): the latent written into the input of role `latent`, each side's velocity read from the output.
///
/// What a family says of it is data (`Kind`): its manifest's DiT (`ModelManifest.Denoiser`: its graph, its name in a plan's
/// line, the product whose element says the int8 codes, its paliers), its pipeline, its family (a LoRA's names). What a check
/// reads of a run, it reads as the walk passes (`after`).
package final class GraphDiT {
    package struct Kind: Sendable {
        package let dit: ModelManifest.Denoiser, pipeline: PublishedPipeline, family: Family
        /// The render's latent space (`LatentSpace`): its grid may be coarser than the one the DiT reads (`fineness`).
        package let space: LatentSpace
        package var name: String { dit.name }
        package var codes: String { dit.codes }

        package init(_ manifest: ModelManifest, pipeline: PublishedPipeline) {
            guard let dit = manifest.dit, let family = Family(rawValue: manifest.family) else { fatalError("\(manifest.family): no DiT drawn from its graph") }
            (self.dit, self.pipeline, self.family, space) = (dit, pipeline, family, manifest.latentSpace)
        }

        /// **How many times finer the DiT's latent grid is than the render's**: k where the render's space holds k² times
        /// the channels of the graph's input of role `latent` (MiniMax-H3-Image's 96 at 32 px, the DiT's 24 at 16 px: the
        /// same floats, the VAE's grid), 1 where they are the same.
        package var fineness: Int {
            get throws {
                let graph = try graph
                guard let latent = graph.variants.first?.inputs.first(where: { graph.roles[$0.name] == "latent" }) else {
                    throw Failure("\(dit.graph): no input of role latent")
                }
                let axes = latent.shape.filter { $0 != .fixed(1) }
                let channels = axes.dropLast(2).reduce(1) { if case .fixed(let n) = $1 { $0 * n } else { $0 } }
                guard space.channels != channels else { return 1 }
                let k = Int(Double(space.channels / channels).squareRoot().rounded())
                guard k > 1, channels * k * k == space.channels else { throw Failure("\(dit.graph): a latent of \(channels) channels for a space of \(space.channels)") }
                return k
            }
        }

        /// **The input of role `step`**, where the DiT reads the step's index (one-hot past the first: a distilled
        /// model's head of each step), and the walk's steps it counts (its values and one).
        package var step: (name: String, steps: Int)? {
            get throws {
                let graph = try graph
                guard let name = graph.roles.first(where: { $0.value == "step" })?.key else { return nil }
                guard let t = graph.variants.first?.inputs.first(where: { $0.name == name }), t.shape.count == 1, case .fixed(let n) = t.shape[0] else {
                    throw Failure("\(dit.graph): \(name), a step's index not of one fixed axis")
                }
                return (name, n + 1)
            }
        }

        /// The graph of the DiT.
        package var graph: NeutralGraph { get throws { try PublishedGraph.named(dit.graph) } }

        /// **The latents it reads and the output that gives each one's velocity**, by stream (`""` the render's, `s` the
        /// latent of role `latent:s`, MiniMax H3's sound): the k-th input of a latent role in the graph's order, the k-th
        /// output.
        package var latents: [String: (input: String, output: String)] {
            get throws {
                let graph = try graph
                guard let v = graph.variants.first else { throw Failure("\(dit.graph): no variant") }
                let inputs = v.inputs.map(\.name).filter { graph.roles[$0].map { $0 == "latent" || $0.hasPrefix("latent:") } ?? false }
                guard !inputs.isEmpty, inputs.count <= v.outputs.count else { throw Failure("\(dit.graph): \(inputs.count) latents for \(v.outputs.count) outputs") }
                return Dictionary(uniqueKeysWithValues: zip(inputs, v.outputs).map { input, output in
                    (String(graph.roles[input]!.dropFirst("latent".count).drop { $0 == ":" }), (input, output.name))
                })
            }
        }

        /// **The DiT's file**, read under the prefix it keeps the DiT's names under (`MapWeights.dit`: none in a publisher's
        /// file, a whole checkpoint's), found where it puts the product `codes`.
        package func file(_ path: String) throws -> SafeTensors { try MapWeights.dit(path, marker: codes, of: dit.graph) }

        /// **The block at `sizes`** (`GraphBlock.drawn`): each size of a palier at its palier (a size past its last
        /// refused), the rows at theirs, what the pipeline gives once a prompt given once; `values` the inputs the CPU's
        /// tables read that are no sizes (`GraphBlock.drawn`), its blocks at `file`'s depth.
        package func drawn(_ sizes: [String: Int], values: [String: HostTensor] = [:], file: SafeTensors? = nil) throws -> GraphBlock {
            let graph = try graph
            return try GraphBlock.drawn(graph, sizes: sizes, paliers: try paliers(sizes), rows: dit.rows ?? 1, once: try pipeline.once(graph),
                                        values: values, file: file)
        }

        /// **The block for a latent of `height` × `width` and a text of `rows`** (`sizes`, `drawn`), its blocks at `file`'s depth.
        package func drawn(latentHeight height: Int, latentWidth width: Int, textRows rows: Int, file: SafeTensors? = nil) throws -> GraphBlock {
            try drawn(try sizes(latentHeight: height, latentWidth: width, textRows: rows), file: file)
        }

        /// **The input each side's encoded text goes into**: the graph's of role `text`, the one of the widest rows where
        /// several are (Qwen-Image 2.1's text beside its pictures' rows and their layout).
        package var textInput: String {
            get throws {
                let graph = try graph
                guard let inputs = graph.variants.first?.inputs else { throw Failure("\(dit.graph): no variant") }
                let texts = inputs.filter { graph.roles[$0.name] == "text" }
                func width(_ t: NeutralGraph.Tensor) -> Int { if case .fixed(let n) = t.shape.last { n } else { 0 } }
                guard let widest = texts.max(by: { width($0) < width($1) }), texts.filter({ width($0) == width(widest) }).count == 1 else {
                    throw Failure("\(dit.graph): no one widest input of role text")
                }
                return widest.name
            }
        }

        /// **The most rows of text it reads**: the last of the domain of the size its text input's rows are (`textInput`,
        /// its first axis not 1); nil where those rows are fixed (Anima's conditioned 512).
        package var longestText: Int? {
            get throws {
                let graph = try graph, name = try textInput
                guard let t = graph.variants.first?.inputs.first(where: { $0.name == name }),
                      case .size(let e)? = t.shape.first(where: { $0 != .fixed(1) }), e.names == [e.source] else { return nil }
                return graph.sizes[e.source]?.domain.max()
            }
        }

        /// **The sizes of a latent of sides `height` × `width` and a text of `rows`** (`sizes`): the graph's input of role
        /// `latent` at those sides on its own grid (its last two axes, `fineness`), its text input (`textInput`) at those
        /// rows (its first), each other axis its own fixed extent or the size of `also` it is; `also`, the sizes neither
        /// sets (a DiT's references' rows, `Frames.sizes`; a video's latent frames and its sound's latents, `Clock.sizes`).
        package func sizes(latentHeight height: Int, latentWidth width: Int, textRows rows: Int, also: [String: Int] = [:]) throws -> [String: Int] {
            let graph = try graph, k = try fineness, (height, width) = (height * k, width * k)
            guard let inputs = graph.variants.first?.inputs else { throw Failure("\(dit.graph): no variant") }
            let latents = inputs.filter { graph.roles[$0.name] == "latent" }, text = try textInput
            guard latents.count == 1, let latent = latents.first, let caption = inputs.first(where: { $0.name == text }) else {
                throw Failure("\(dit.graph): no one input of role latent")
            }
            func extents(_ t: NeutralGraph.Tensor, _ given: [Int], last: Bool) throws -> [Int] {
                let axes = t.shape.filter { $0 != .fixed(1) }
                guard axes.count >= given.count else { throw Failure("\(dit.graph): \(t.name) of \(t.shape) for \(given)") }
                let at = last ? axes.count - given.count : 0
                return try axes.indices.map { i in
                    if (at..<at + given.count).contains(i) { return given[i - at] }
                    if case .size(let e) = axes[i], e.names == [e.source], let n = also[e.source] { return n }
                    guard case .fixed(let n) = axes[i] else { throw Failure("\(dit.graph): \(t.name)'s axis \(axes[i]) given no extent") }
                    return n
                }
            }
            // Each axis that is a size alone takes its extent; an axis fixed, or an expression of the sizes, must be it
            // (Anima's caption, 512 rows).
            var sizes = also, checked: [(NeutralGraph.Dimension, Int, String)] = []
            for (t, shape) in [(latent, try extents(latent, [height, width], last: true)), (caption, try extents(caption, [rows], last: false))] {
                for (axis, n) in zip(t.shape.filter { $0 != .fixed(1) }, shape) {
                    if case .size(let e) = axis, e.names == [e.source] {
                        guard sizes[e.source].map({ $0 == n }) ?? true else { throw Failure("\(dit.graph): \(e.source) \(sizes[e.source]!) and \(n)") }
                        sizes[e.source] = n
                    } else {
                        checked.append((axis, n, t.name))
                    }
                }
            }
            for (axis, n, name) in checked where try axis.value(sizes) != n {
                throw Failure("\(dit.graph): \(name)'s axis \(axis) is \(try axis.value(sizes)), not \(n)")
            }
            return sizes
        }

        /// **Each size of a palier at its palier** (`ModelManifest.Palier`), a size past its last refused.
        package func paliers(_ sizes: [String: Int]) throws -> [String: Int] {
            var paliers: [String: Int] = [:]
            for (size, palier) in dit.paliers ?? [:] {
                guard let n = sizes[size] else { throw Failure("\(dit.name): no size \(size)") }
                guard let at = palier.of(n) else { throw EngineError.promptTooLong(tokens: n, max: palier.steps?.last ?? 0) }
                paliers[size] = at
            }
            return paliers
        }
    }

    /// **A DiT to open**: its kind, its file, its block drawn at a geometry (`about`, the geometry in a plan's line), the
    /// part a check opens, the other sides of a guided step (`GraphBlock.sided`), the ranks of the LoRAs' low-rank paths.
    package struct Plan {
        let kind: Kind, file: SafeTensors, drawn: GraphBlock, about: String
        let part: GraphBlock.Part, sides: [String], ranks: [String: LowRank.Layout]

        package init(_ kind: Kind, file: SafeTensors, drawn: GraphBlock, about: String, loras: LoRAStack = .none, part: GraphBlock.Part = .whole,
                     sides: [String] = []) throws {
            self.init(kind, file: file, drawn: drawn, about: about, ranks: try loras.ranks(drawn, on: kind.family), part: part, sides: sides)
        }

        /// At the ranks given (a test's).
        package init(_ kind: Kind, file: SafeTensors, drawn: GraphBlock, about: String, ranks: [String: LowRank.Layout], part: GraphBlock.Part = .whole,
                     sides: [String] = []) {
            (self.kind, self.file, self.drawn, self.about, self.ranks, self.part, self.sides) = (kind, file, drawn, about, ranks, part, sides)
        }

        /// **The declaration** in arithmetic `a` (`GraphBlock.declaration`): its steps in the GPU's format the engine fixed.
        package func declaration(_ a: Arithmetic) throws -> Block.Declaration {
            try GraphDiT.declaration(kind, drawn, about: about, a, ranks: ranks, part: part, sides: sides)
        }

        /// **Whether it would hold** (`Arithmetic.admit`): its declaration judged under `budget`, `pending` on the floor the
        /// process comes back to, nothing allocated nor read; what `open` opens.
        package func admit(budget: Int, pending: Int = 0) async throws -> Arithmetic.Admitted {
            try await Arithmetic.admit(file: file, codes: kind.codes, budget: budget, pending: pending, declaration)
        }

        /// **What `open` would specialize** (`Arithmetic.prepare`): the same declaration, nothing allocated.
        package func prepare(budget: Int) throws -> [Preparation] {
            try Arithmetic.prepare(file: file, codes: kind.codes, budget: budget, declaration)
        }

        /// **The DiT under B** (`budget`), in the arithmetic the engine plans for it (`Arithmetic.planned`), opened from
        /// what `admit` judged (judged here where nothing was), the LoRAs' factors written.
        package func open(_ loras: LoRAStack, budget: Int, pending: Int = 0, admitted: Arithmetic.Admitted? = nil) async throws -> GraphDiT {
            let judged: Arithmetic.Admitted
            if let admitted { judged = admitted } else { judged = try await admit(budget: budget, pending: pending) }
            let (block, arithmetic) = try await Arithmetic.block(judged, pending: pending)
            let group: String? = if case .alone(let g, _) = part { g } else { nil }
            try loras.write(drawn, on: kind.family, ranks: ranks, element: arithmetic.element, group: group) { block.stage.pointer($0) }
            return GraphDiT(block, drawn, arithmetic, part: part, sides: [""] + sides, text: try kind.textInput, latents: try kind.latents)
        }
    }

    /// **The declaration of `drawn`** in arithmetic `a` (`GraphBlock.declaration`), its name for a plan's line.
    package static func declaration(_ kind: Kind, _ drawn: GraphBlock, about: String, _ a: Arithmetic, ranks: [String: LowRank.Layout] = [:],
                                    part: GraphBlock.Part = .whole, sides: [String] = []) throws -> Block.Declaration {
        var name = "\(kind.name) (\(a), \(about), \(drawn.rows) rows)" + (sides.isEmpty ? "" : ", guided")
        switch part {
        case .whole: break
        case .alone(let group, let taps): name += ", \(group) alone" + (taps.isEmpty ? "" : ", tapped")
        case .tapped: name += ", tapped"
        }
        return try drawn.declaration(name, emission: a.format.emission, element: a.element, ranks: ranks, part: part, sides: sides)
    }

    package let block: Block
    package let drawn: GraphBlock
    package let arithmetic: Arithmetic
    package let part: GraphBlock.Part
    /// The sides of a step, by their prefixes, the conditional first (`""`).
    package let sides: [String]
    /// The input each side's text goes into (`Kind.textInput`).
    let text: String
    /// Each stream's latent and the output of its velocity (`Kind.latents`).
    let latents: [String: (input: String, output: String)]

    private init(_ block: Block, _ drawn: GraphBlock, _ arithmetic: Arithmetic, part: GraphBlock.Part, sides: [String], text: String,
                 latents: [String: (input: String, output: String)]) {
        (self.block, self.drawn, self.arithmetic, self.part, self.sides, self.text) = (block, drawn, arithmetic, part, sides, text)
        self.latents = latents
    }

    /// What the DiT is: its arithmetic and its plan under B.
    package var described: String {
        "\(arithmetic), " + block.stage.plan.line + (arithmetic.share == .gpu ? "" : "; the ANE the first \(block.units * block.unit) rows of \(drawn.rows)")
    }

    /// Everything let go, and the footprint waited for (`Stage.close`).
    @discardableResult
    package func close() async -> SiliCore.Stage.Settled { await block.close() }

    /// **`values` written into tensor `name`**, f32, its rest zeros.
    package func fill(_ name: String, with values: [Float]) async throws {
        guard let bytes = block.declaration.tensors.first(where: { $0.name == name })?.bytes, values.count * 4 <= bytes else {
            throw Failure("\(name): no tensor of \(values.count) values in \(block.declaration.name)")
        }
        let p = await block.pointer(name)
        memset(p, 0, bytes)
        _ = values.withUnsafeBytes { memcpy(p, $0.baseAddress!, $0.count) }
    }

    /// **Once a prompt**: each side's text written into the graph's text input (`Kind.textInput`, `fill`), the
    /// conditional first, `also` the conditional side's other inputs, then what a prompt sets (`once`).
    package func prompt(_ texts: [[Float]], also: [String: [Float]] = [:], sizes: [String: [String: Int]] = [:],
                        given: [String: HostTensor] = [:], step: [String: HostTensor]? = nil,
                        after: (GraphBlock.Item) async throws -> Void = { _ in }) async throws {
        guard texts.count == sides.count else { throw Failure("a prompt of \(texts.count) texts for \(sides.count) sides") }
        for (side, values) in zip(sides, texts) { try await fill(try drawn.place(text, side: side), with: values) }
        for (name, values) in also { try await fill(name, with: values) }
        try await once(sizes: sizes, given: given, step: step, after: after)
    }

    /// **What a prompt sets**, its inputs written: the tables of the CPU and the masks at each side's `sizes`, `given` the
    /// inputs they read (`GraphBlock.size`); what the forms compute once (`computeOnce`); the part run once in the graph's
    /// order, after the step's inputs it reads (`step`: a prefix's time).
    package func once(sizes: [String: [String: Int]] = [:], given: [String: HostTensor] = [:], step: [String: HostTensor]? = nil,
                      after: (GraphBlock.Item) async throws -> Void = { _ in }) async throws {
        let alone: String? = if case .alone(let g, _) = part { g } else { nil }
        try await drawn.size(block, part: alone == nil ? .whole : part, sides: sizes, given: given)
        try await drawn.computeOnce(block, groups: alone.map { [$0] })
        guard alone == nil else { return }
        if let step { try await drawn.step(block, given: step) }
        try await drawn.walk(block, once: true, sides: sides, after: after)
    }

    /// **One evaluation**: the latent written into the input of role `latent` and each other stream's into its own
    /// (`streams`, `Kind.latents`), the step's inputs `given` (the time…, `GraphBlock.step`), the cycle run in the graph's
    /// order, each side's velocity read from the latent's output (`count` values each, the conditional first; another
    /// stream's, `velocity`). `alone`: the groups run on the conditional side alone; `tapped`: those run listening;
    /// `after`: what a check reads as the walk passes.
    package func evaluate(_ latent: ArraySlice<Float>, streams: [String: ArraySlice<Float>] = [:], given: [String: HostTensor], count: Int, alone: Set<String> = [],
                          tapped: Set<String> = [], after: (GraphBlock.Item) async throws -> Void = { _ in }) async throws -> [[Float]] {
        try await drawn.step(block, given: given)
        guard let y = latents[""]?.output else { throw Failure("a DiT's graph of no latent") }
        for (stream, values) in [("", latent)] + streams.sorted(by: { $0.key < $1.key }) {
            guard let x = latents[stream]?.input else { throw Failure("a DiT's graph of no latent of stream \(stream)") }
            let l = await block.pointer(x)
            _ = values.withUnsafeBytes { memcpy(l, $0.baseAddress!, $0.count) }
        }
        try await drawn.walk(block, once: false, sides: sides, alone: alone, tapped: tapped, after: after)
        var out: [[Float]] = []
        for side in sides {
            out.append(Array(UnsafeBufferPointer(start: await block.pointer(try drawn.place(y, side: side)).assumingMemoryBound(to: Float.self), count: count)))
        }
        return out
    }

    /// **Stream `stream`'s velocity** after an evaluation, the conditional side's: `count` values of its output.
    package func velocity(_ stream: String, count: Int) async throws -> [Float] {
        guard let y = latents[stream]?.output else { throw Failure("a DiT's graph of no latent of stream \(stream)") }
        return Array(UnsafeBufferPointer(start: await block.pointer(try drawn.place(y, side: "")).assumingMemoryBound(to: Float.self), count: count))
    }
}
