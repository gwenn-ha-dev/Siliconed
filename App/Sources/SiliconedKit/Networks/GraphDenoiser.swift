import Foundation
import SiliCore

/// **A render's DiT drawn from its graph, the step the published pipeline's** (`GraphDiT`), the same for every family
/// whose step is one evaluation of each side at the told time: its sizes read from its graph's inputs at the latent's
/// sides and each side's rows of text (`Opening`, `GraphDiT.Kind.sizes`), its text given once a prompt (each side's into
/// the graph's text input, `GraphDiT.Kind.textInput`), then at each step the latent and the told time
/// (`PublishedPipeline.Schedule.told`, into the input of role `time`), the sides combined and signed as the pipeline's
/// guidance says (`PublishedPipeline.Guidance`), the unconditional pass skipping the layers it names. What a check reads
/// of a run, it reads as the walk passes (`listen`).
package final class GraphDenoiser {
    /// **The sizes of a step's sides**: the conditional's, and the unconditional's where the step is guided.
    package struct Sides: Sendable, Equatable {
        package let conditional: [String: Int], unconditional: [String: Int]?
        package init(_ conditional: [String: Int], unconditional: [String: Int]? = nil) { (self.conditional, self.unconditional) = (conditional, unconditional) }

        /// The block's sizes: each the larger of both sides'.
        package var block: [String: Int] { conditional.merging(unconditional ?? [:]) { max($0, $1) } }
        /// The other sides of a step, by their prefixes (`GraphBlock.sided`).
        var others: [String] { unconditional == nil ? [] : [Self.unconditional] }
        /// Each side's sizes by its prefix, where guided (`GraphBlock.size`); none alone, the block's.
        var byPrefix: [String: [String: Int]] { unconditional.map { ["": conditional, Self.unconditional: $0] } ?? [:] }
        /// The unconditional side's prefix.
        package static let unconditional = "u"
    }

    /// **What a DiT opens from**: its kind (its model's manifest), the file at its map read as a DiT, the request's
    /// LoRAs, the guidance's scale where the step is guided; where its manifest lays its images on frames, the frames of
    /// the render (`GraphDiT.Frames`: the sizes they set, the inputs its block is drawn by); where it lays a video and its
    /// sound on a clock, the render's (`GraphDiT.Clock`, the same).
    package struct Opening {
        package let kind: GraphDiT.Kind, file: SafeTensors, loras: LoRAStack, guidance: Double?, frames: GraphDiT.Frames?, clock: GraphDiT.Clock?
        package init(_ kind: GraphDiT.Kind, file: SafeTensors, loras: LoRAStack = .none, guidance: Double? = nil, frames: GraphDiT.Frames? = nil,
                     clock: GraphDiT.Clock? = nil) {
            (self.kind, self.file, self.loras, self.guidance, self.frames, self.clock) = (kind, file, loras, guidance, frames, clock)
        }

        /// The sizes the frames or the clock set.
        var also: [String: Int] { (frames?.sizes ?? [:]).merging(clock?.sizes ?? [:]) { a, _ in a } }
        /// The inputs the block is drawn by that are no sizes.
        var values: [String: HostTensor] { (frames?.values ?? [:]).merging(clock?.values ?? [:]) { a, _ in a } }

        /// **Each side's sizes** for a latent of sides `height` × `width` and each side's text of `rows` (the
        /// conditional's first; a second, the unconditional's, where guided), read from the graph's inputs
        /// (`GraphDiT.Kind.sizes`).
        package func sides(latentHeight height: Int, latentWidth width: Int, textRows rows: [Int]) throws -> Sides {
            guard (1...2).contains(rows.count), (rows.count == 2) == (guidance != nil) else {
                throw Failure("\(kind.name): \(rows.count) texts, guided \(guidance != nil)")
            }
            let sizes = try rows.map { try kind.sizes(latentHeight: height, latentWidth: width, textRows: $0, also: also) }
            return Sides(sizes[0], unconditional: sizes.count > 1 ? sizes[1] : nil)
        }

        /// **The DiT to open** for a latent of sides `height` × `width` and each side's text of `rows` (`GraphDiT.Plan`):
        /// its block drawn at the larger side, `part` what a check opens.
        package func plan(latentHeight height: Int, latentWidth width: Int, textRows rows: [Int], part: GraphBlock.Part = .whole) throws -> GraphDiT.Plan {
            try plan(try sides(latentHeight: height, latentWidth: width, textRows: rows), part: part)
        }

        fileprivate func plan(_ sides: Sides, part: GraphBlock.Part) throws -> GraphDiT.Plan {
            let s = sides.block, about = s.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: ", ")
            // The LoRAs' differences of bias are the file's own from here on; their factors go beside (`Plan.open`).
            let file = try loras.biased(file, on: kind.family)
            return try GraphDiT.Plan(kind, file: file, drawn: try kind.drawn(s, values: values, file: file), about: about, loras: loras,
                                     part: part, sides: sides.others)
        }

        /// **The DiT** for a latent of sides `height` × `width` and each side's text of `rows`, under B, opened from what
        /// `admit` judged (judged here where nothing was); `part` what a check opens.
        package func open(latentHeight height: Int, latentWidth width: Int, textRows rows: [Int], part: GraphBlock.Part = .whole, pending: Int = 0,
                          admitted: Arithmetic.Admitted? = nil) async throws -> GraphDenoiser {
            let sides = try sides(latentHeight: height, latentWidth: width, textRows: rows)
            return try await GraphDenoiser(try plan(sides, part: part), self, sides: sides, latent: (height, width), pending: pending, admitted: admitted)
        }
    }

    package let kind: GraphDiT.Kind
    package let dit: GraphDiT
    package let sides: Sides
    /// The latent's sides.
    package let latent: (height: Int, width: Int)
    /// The scale of the guidance, where the step is guided.
    let guidance: Double?
    /// **What a prompt writes** (`GraphDiT.prompt`): each side's text, the conditional's first, as the graph's text input
    /// reads it (`[rows, width]`, `GraphDiT.Kind.textInput`); the conditional side's other inputs (`also`); the inputs the
    /// CPU's tables read that are no sizes (`given`); the step's inputs the part run once reads (`step`: a prefix's time).
    package struct Prompt {
        let texts: [[Float]], also: [String: [Float]], given: [String: HostTensor], step: [String: HostTensor]?
        package init(_ texts: [[Float]], also: [String: [Float]] = [:], given: [String: HostTensor] = [:],
                     step: [String: HostTensor]? = nil) {
            (self.texts, self.also, self.given, self.step) = (texts, also, given, step)
        }
    }
    /// **The prompt**, given before the first evaluation, written into the DiT at it.
    package var prompt: Prompt? { didSet { prompted = false } }
    /// **What a check reads as the walk passes**, once a prompt (`once`) and at each evaluation (`GraphDiT.prompt`, `evaluate`).
    package var listen: (_ item: GraphBlock.Item, _ once: Bool) async throws -> Void = { _, _ in }
    private var prompted = false
    /// Whether a prompt was ever written: under a ring, once only (the groups run once a prompt ride it once, first, in
    /// the stage's order).
    private var promptedOnce = false

    /// **The DiT of `plan` under B**, opened from what `admit` judged (`GraphDiT.Plan.open`); guided at the opening's
    /// guidance where `sides` has an unconditional side.
    private init(_ plan: GraphDiT.Plan, _ o: Opening, sides: Sides, latent: (height: Int, width: Int), pending: Int,
                 admitted: Arithmetic.Admitted?) async throws {
        precondition((sides.unconditional != nil) == (o.guidance != nil), "an unconditional side with the guidance, and only then")
        dit = try await plan.open(o.loras, budget: MemoryBudget.machineCeiling(), pending: pending, admitted: admitted)
        (kind, self.sides, self.latent, guidance) = (o.kind, sides, latent, o.guidance)
    }

    /// What the DiT is: its arithmetic and its plan under B.
    package var described: String { dit.described }

    /// The groups a check listens to (`GraphBlock.Part.tapped`).
    private var tapped: Set<String> { if case .tapped(let group, _) = dit.part { [group] } else { [] } }

    /// **Each side's output for `latent` at the told `time`**, the conditional's first: the prompt written first where it
    /// changed (a writing that threw, a cancellation, made again), `given` the step's other inputs (a check's). Guided,
    /// the unconditional pass skips the layers the pipeline names. `step`: the step's index in its walk, where the DiT
    /// reads it (`GraphDiT.Kind.step`), one-hot past the first. `streams`: each other stream's latent and its time, into
    /// the inputs of roles `latent:s` and `time:s` (MiniMax H3's sound, its velocity then `dit.velocity`).
    package func outputs(_ latent: ArraySlice<Float>, time: Float, step: Int? = nil, given: [String: HostTensor] = [:],
                         streams: [String: (latent: ArraySlice<Float>, time: Float)] = [:]) async throws -> [[Float]] {
        guard let prompt else { preconditionFailure("the prompt before the first evaluation") }
        if !prompted {
            guard !promptedOnce || dit.block.stage.plan.depth == 0 else { throw Failure("\(kind.name): a second prompt on a DiT whose weights pass through a ring") }
            promptedOnce = true
            try await dit.prompt(prompt.texts, also: prompt.also, sizes: sides.byPrefix, given: prompt.given,
                                 step: prompt.step) { [listen] in try await listen($0, true) }
            prompted = true
        }
        let times = dit.drawn.inputs(role: "time")
        guard times.count == 1 else { throw Failure("\(kind.name): \(times.count) inputs of role time, not one") }
        let skipped = sides.unconditional == nil ? [] : Set(kind.pipeline.guidance.with.skipped.map { dit.drawn.cycle[$0] })
        var inputs = given.merging([times[0]: HostTensor(shape: [1], floats: [time])]) { a, _ in a }
        for (stream, s) in streams {
            let t = dit.drawn.inputs(role: "time:" + stream)
            guard t.count == 1 else { throw Failure("\(kind.name): \(t.count) inputs of role time:\(stream), not one") }
            inputs[t[0]] = HostTensor(shape: [1], floats: [s.time])
        }
        if let (name, steps) = try kind.step {
            guard let step, (0..<steps).contains(step) else { throw Failure("\(kind.name): step \(step.map(String.init) ?? "none") of a walk of \(steps)") }
            inputs[name] = HostTensor(shape: [steps - 1], floats: (1..<steps).map { $0 == step ? 1 : 0 })
        }
        return try await dit.evaluate(latent, streams: streams.mapValues(\.latent), given: inputs,
                                      count: latent.count, alone: skipped, tapped: tapped) { [listen] in try await listen($0, false) }
    }
}

extension GraphDenoiser: BlockDenoiser {
    /// **The derivative the sampler walks**, stream by stream: the velocity at the time the pipeline tells each stream at
    /// its own σ under the sampler's rule (`PublishedPipeline.Schedule.told`), the conditional output, or guided the
    /// pipeline's combination of both sides', signed as it says (one sign for every stream of a denoiser call). Where the
    /// DiT reads the step's index, σ's place in the pipeline's walk of its steps, σ off that walk refused.
    package func derivative(_ latent: [Float], streams: [LatentStream], step k: Int, solver: Solver, first: Bool) async throws -> [Float] {
        guard let main = streams.first, main.name.isEmpty, streams.map(\.name).sorted() == dit.latents.keys.sorted() else {
            throw Failure("\(kind.name): streams \(streams.map(\.name)) for a DiT of \(dit.latents.keys.sorted()), the render's first")
        }
        guard guidance == nil || streams.count == 1 else { throw Failure("\(kind.name): a guided step of \(streams.count) streams") }
        let sigma = main.schedule[k]
        var index: Int?
        if let (_, steps) = try kind.step {
            guard let i = try kind.pipeline.tabled(steps: steps).dropLast().firstIndex(of: sigma) else {
                throw Failure("\(kind.name): σ \(sigma) is not a step of its walk of \(steps)")
            }
            index = i
        }
        var others: [String: (latent: ArraySlice<Float>, time: Float)] = [:], at = main.count
        for s in streams.dropFirst() {
            guard let schedule = kind.pipeline.scheduler(s.name) else { throw Failure("\(kind.name): no scheduler \(s.name) in its pipeline") }
            others[s.name] = (latent[at..<(at + s.count)], schedule.told(s.schedule[k], solver: solver, first: first))
            at += s.count
        }
        let out = try await outputs(latent[..<main.count], time: kind.pipeline.schedule.told(sigma, solver: solver, first: first), step: index, streams: others)
        let g = kind.pipeline.guidance
        if let guidance { return g.with.combined(out[0], out[1], scale: guidance) }
        var velocity = out[0]
        for s in streams.dropFirst() { velocity += try await dit.velocity(s.name, count: s.count) }
        return g.without.negated ? velocity.map { -$0 } : velocity
    }

    package var block: Block { dit.block }
}

/// **A family whose DiT is drawn from its graph and stepped by `GraphDenoiser`**: the DiT judged, opened and handed its
/// text alike for all (`admitDenoiser`, `denoiser`, `give`), from what the family's part knows — what the DiT opens
/// from (`opening`), each side's rows of text once tokenized (`textRows`), each side's text once encoded (`texts`).
package protocol GraphParts: RenderParts where Judged == Arithmetic.Admitted {
    /// What the DiT opens from: its kind, its file, the request's LoRAs, its guidance.
    var opening: GraphDenoiser.Opening { get throws }
    /// Each side's rows of text the DiT reads, from the tokens: the conditional's, and guided the unconditional's.
    var textRows: [Int] { get }
    /// Each side's text `[rows, width]`, the conditional's first: nil before it is encoded.
    var texts: [FloatTensor]? { get }
    /// **What a prompt writes of `texts`** for a latent of `height` × `width` (`GraphDenoiser.Prompt`): each side's text
    /// by default.
    func prompt(_ texts: [FloatTensor], latentHeight: Int, latentWidth: Int) throws -> GraphDenoiser.Prompt
}

extension GraphParts {
    package func prompt(_ texts: [FloatTensor], latentHeight: Int, latentWidth: Int) throws -> GraphDenoiser.Prompt { .init(texts.map(\.floats)) }

    /// **The DiT to open** for a latent of `height` × `width`: what `admitDenoiser` judges and `prepare` specializes.
    package func ditPlan(height: Int, width: Int) throws -> GraphDiT.Plan {
        try opening.plan(latentHeight: height, latentWidth: width, textRows: textRows)
    }

    package func admitDenoiser(height: Int, width: Int, pending: Int) async throws -> Arithmetic.Admitted {
        try await ditPlan(height: height, width: width).admit(budget: MemoryBudget.machineCeiling(), pending: pending)
    }

    package func denoiser(_ judged: Arithmetic.Admitted, height: Int, width: Int, pending: Int) async throws -> any RenderDenoiser {
        try await opening.open(latentHeight: height, latentWidth: width, textRows: textRows, pending: pending, admitted: judged)
    }

    package func give(_ dit: any RenderDenoiser) async throws {
        guard let dit = dit as? GraphDenoiser, let texts else { preconditionFailure("a DiT drawn from its graph, the text before it") }
        dit.prompt = try prompt(texts, latentHeight: dit.latent.height, latentWidth: dit.latent.width)
    }
}
