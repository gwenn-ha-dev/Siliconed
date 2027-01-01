import Foundation
import SiliCore
import SiliconedKit

// **A family's steps, each judged alone, from its manifest** — `silicheck <family> trajectory`.
//
// The check is data (`ModelManifest.TrajectoryCheck`): the reference's prompt and seed rendered by the app as a user's
// render is (`Engine.render`), its text the reference's (`RenderCache.given`), each step evaluating the reference's own
// latent there (`RenderLoop.probe`). A step's error does not carry to the next: each step is judged alone, at the error
// of the publisher's DiT in bf16 on the same latent and text — what tells two configurations apart where a free render's
// picture cannot. An edit (`--edit N`, the manifest's `edit`) is rendered from the reference's pictures, their latents the
// reference's own, given as its text is.
//
// Where the DiT steps other streams beside the latent (`streams`: a video and its sound), the reference holds the first
// steps of its schedule alone, on fewer frames than a render: no render is made, each step is evaluated by the pieces the
// render's loop steps by (`StreamWalks`, `GraphDenoiser`), every stream at the σ of its own schedule.

enum TrajectoryStage {
    /// The trajectory check of each family whose manifest writes one.
    static var all: [CheckedStage] { Family.allCases.compactMap(stage) }

    static func stage(_ family: Family) -> CheckedStage? {
        guard let check = family.traits.manifest.checks?.trajectory else { return nil }
        let half = check.half.int8 == true ? "W8A8 (the publisher's int8 products)" : "bf16"
        let edits = check.edit?.counts.map { ["--edit", "\($0)"] } ?? []
        if check.streams != nil {
            return CheckedStage(
                model: family.rawValue, name: "trajectory",
                proves: "the seed's video and sound noise bit for bit (one generator, the video's first), every σ of both published schedules, then each of the reference's first steps from its own latents at that step and its text, by the loop's own pieces (StreamWalks, GraphDenoiser): both velocities, and both streams' Euler step from the reference's velocities",
                sizes: check.sizes, options: ["--map"], variants: [[]], oracle: check.oracle, weights: ["DiT"],
                rule: "the noise and σ exact; each step's velocities by the rule against the publisher's same step in \(half); each stream's step within 1e-6 of the reference's next latent (relative: the scheduler's blend and Euler's round apart)"
            ) { invocation in
                try await runStreams(family, check, invocation)
            }
        }
        return CheckedStage(
            model: family.rawValue, name: "trajectory",
            proves: "the seed's noise bit for bit, the σ schedule" + (check.told == nil ? "" : " and the told times")
                + ", then each step's derivative from the reference's own latent at that step and its text, by the render's own session (Engine.render)"
                + (check.lora.map { " under its LoRA (--lora <\($0)>)" } ?? "")
                + (check.edit == nil ? "" : "; with --edit N, an edit of the reference's N pictures, their latents the reference's"),
            sizes: check.sizes, options: Set(["--map", "--lora"] + (check.edit == nil ? [] : ["--edit"])), variants: [[]] + edits,
            oracle: check.oracle + (check.edit.map { "; " + $0.oracle } ?? ""), weights: ["DiT"] + (check.lora == nil ? [] : ["LoRA"]),
            rule: "the noise and σ exact; each step by the rule against the publisher's same step in \(half), against its fp64 witness where one is written"
        ) { invocation in
            try await run(family, check, invocation)
        }
    }

    static func run(_ family: Family, _ check: ModelManifest.TrajectoryCheck, _ invocation: Invocation) async throws -> Report {
        guard let stack = Stack(rawValue: check.stack) else { throw UsageError("\(family.rawValue) trajectory: no stack \(check.stack)") }
        let int8 = stack == .int8
        // An edit's references stand for the generation's.
        let edit = try invocation.edit.map { n -> (n: Int, ModelManifest.TrajectoryCheck.Edit) in
            guard let e = check.edit, e.counts.contains(n) else { throw UsageError("\(family.rawValue) trajectory: no reference for --edit \(n)") }
            return (n, e)
        }
        let (referenceFile, promptValue, seedValue, textTensor, halfFile) = edit.map { ($0.1.reference, $0.1.prompt, $0.1.seed, $0.1.text, $0.1.half) }
            ?? (check.reference, check.prompt, check.seed, check.text, check.half)
        let report = Report(title: "\(family.rawValue) trajectory\(edit.map { " edit \($0.n)" } ?? "")\(int8 ? " int8" : "") \(invocation.size)",
                            half: halfFile.int8 == true ? "W8A8" : "bf16")
        func sized(_ file: String) -> String {
            file.replacingOccurrences(of: "{size}", with: invocation.size).replacingOccurrences(of: "{edit}", with: edit.map { "\($0.n)" } ?? "")
        }
        func stepped(_ name: String, _ step: Int) -> String { sized(name).replacingOccurrences(of: "{step}", with: "\(step)") }
        func value(_ v: ModelManifest.RenderCheck.Value) throws -> Any {
            guard let found = try invocation.goldens.manifest(sized(v.file))[v.key] else { throw Skip("\(sized(v.file)).json: no \(v.key)") }
            return found
        }
        let reference = try invocation.goldens.open(sized(referenceFile) + ".safetensors")
        let half = halfFile.int8 == true
            ? try invocation.goldens.int8(sized(halfFile.file), script: sized(halfFile.oracle))
            : try invocation.goldens.half(sized(halfFile.file), script: sized(halfFile.oracle))
        let text = try invocation.goldens.open(sized(textTensor.file))
        guard let initEntry = reference.tensors["latent_init"], let initial = reference.float32("latent_init"),
              let textEntry = text.tensors[textTensor.tensor], let textValues = text.float32(textTensor.tensor) else {
            throw Skip("\(reference.path): the trajectory's inputs are missing")
        }
        let sigmas = try reference.float32("sigmas").map(Array.init)
            ?? (invocation.goldens.manifest(sized(referenceFile))["sigmas"] as? [Double])?.map(Float.init)
        guard let sigmas, let prompt = try promptValue.map(value) as? String, let seed = try value(seedValue) as? NSNumber else {
            throw Skip("\(reference.path): the σ, the prompt or the seed is missing")
        }
        let steps = sigmas.count - 1

        // The reference's latent in the app's planar order: a token-major one, `[cells, channels]`, transposed.
        let shape = initEntry.shape
        let tokens = check.tokens == true
        let planeCells: Int = shape.suffix(2).reduce(1, *), planes: Int = shape.dropLast(2).reduce(1, *)
        let cells = tokens ? shape[0] : planeCells, channels = tokens ? shape[1] : planes
        func planar(_ values: UnsafeBufferPointer<Float>) -> [Float] {
            guard tokens else { return Array(values) }
            var out = [Float](repeating: 0, count: values.count)
            for t in 0..<cells { for c in 0..<channels { out[c * cells + t] = values[t * channels + c] } }
            return out
        }
        func referenceOrder(_ values: [Float]) -> [Float] {
            guard tokens else { return values }
            var out = [Float](repeating: 0, count: values.count)
            for t in 0..<cells { for c in 0..<channels { out[t * channels + c] = values[c * cells + t] } }
            return out
        }
        // A plane is a channel's cells; token-major, the reference's rows are judged as it writes them, a cell's channels.
        let columns = tokens ? channels : cells

        let path = try invocation.ditMap(of: family, int8: int8)
        let model = try family.judged(stack, dit: path)
        var (width, height, references, pictures) = (invocation.width, invocation.height, [ImageRGB](), [Float]?.none)
        if let (n, e) = edit {
            // The output takes the last picture's ratio: its size is the reference's.
            let info = try invocation.goldens.manifest(sized(referenceFile))
            guard let w = info["width"] as? Int, let h = info["height"] as? Int, let names = try value(e.pictures) as? [String],
                  let latents = reference.float32(e.latents) else {
                throw Skip("\(reference.path): the edit's size, pictures or \(e.latents) is missing")
            }
            guard names.count == n else { throw Skip("\(sized(e.pictures.file)).json names \(names.count) pictures for --edit \(n)") }
            (width, height, pictures) = (w, h, Array(latents))
            references = try names.map { try ImageRGB(contentsOf: try invocation.goldens.input($0)) }
        }
        var request = Request(prompt, width: width, height: height, seed: seed.uint64Value, steps: steps)
        request.references = references
        if let lora = check.lora {
            guard let file = invocation.extras["--lora"] else { throw Skip("the reference's LoRA is not given: --lora <\(lora)>") }
            request.loras = [LoRAEntry(file)]
        }
        if let guidance = check.guidance { request.guidance = guidance }
        let probe = RenderLoop.Probe { step in
            guard let latent = reference.float32(step == 0 ? "latent_init" : "latent_\(step)") else { return nil }
            return planar(latent)
        }
        // The text's rows the DiT reads: a picture's slots dropped, where the reference marks them.
        var given = FloatTensor(textEntry.shape, floats: Array(textValues))
        if let slots = textTensor.slots {
            guard let mask = text.int32(slots), mask.count == textEntry.shape[0] else { throw Skip("\(text.path): no \(slots) of the text's rows") }
            let span = textEntry.shape[1], all = given.floats
            var rows: [Float] = []
            for (i, slot) in mask.enumerated() where slot == 0 { rows += all[(i * span)..<((i + 1) * span)] }
            given = FloatTensor([rows.count / span, span], floats: rows)
        }
        let started = Date()
        let render = try await RenderCache.$given.withValue(RenderCache.Given(text: given, pictures: pictures)) {
            try await RenderLoop.$probe.withValue(probe) { try await Engine().render(request, model: model) }
        }
        try report.rendered(render, since: started, invocation, references: edit != nil)
        guard probe.steps.count == steps else { throw ProgramError("\(family.rawValue) trajectory: \(probe.steps.count) steps walked for the reference's \(steps)") }

        report.add(planar(initial).withUnsafeBufferPointer { Judge.identical("noise (seed \(seed))", probe.steps[0].walked, $0) })
        // Where the walk ends: 0, but for a schedule bounded above it (Ideogram 4.6's logit-normal).
        let walked = try PublishedPipeline.shipped(family.traits.manifest.pipeline).walk(steps: steps, height: height, width: width)
        let ours = probe.steps.map(\.sigma) + walked.suffix(1)
        report.add(sigmas.withUnsafeBufferPointer { Judge.schedule(ours, $0) })
        if let told = check.told {
            guard let times = reference.float32(told) else { throw Skip("\(reference.path): no \(told)") }
            let schedule = PublishedPipeline.shipped(family.traits.manifest.pipeline).schedule
            report.add(Judge.identical("told times", ours.dropLast().map(schedule.told), times))
        }
        for (step, s) in probe.steps.enumerated() {
            let key = stepped(check.velocity, step)
            let derivative = check.negated == true ? s.derivative.map { -$0 } : s.derivative
            let witness = check.witness.flatMap { invocation.goldens.optional(stepped($0.file, step))?.float32(stepped($0.tensor, step)) }
            report.add(reference, key, referenceOrder(derivative), witness: witness, half: half.float32(key).map(Array.init), columns: columns)
        }
        return report
    }

    /// **The reference's first steps on every stream** (`check.streams`), on its own frames: the streams, their noise and
    /// their σ as a render lays them (`GraphDiT.Clock`), the DiT opened once.
    static func runStreams(_ family: Family, _ check: ModelManifest.TrajectoryCheck, _ invocation: Invocation) async throws -> Report {
        let sized = { (file: String) in GraphStages.sized(file, invocation) }
        let report = Report(title: "\(family.rawValue) trajectory \(check.stack) \(invocation.size)", half: check.half.int8 == true ? "W8A8" : "bf16")
        let manifest = family.traits.manifest, pipeline = PublishedPipeline.shipped(manifest.pipeline), kind = GraphDiT.Kind(manifest, pipeline: pipeline)
        guard let names = kind.dit.clock, let (name, other) = check.streams?.first, check.streams?.count == 1, let channels = pipeline.sound?.channels else {
            throw ProgramError("\(family.rawValue) trajectory: other streams than a clock's one sound")
        }
        let reference = try invocation.goldens.open(sized(check.reference) + ".safetensors"), half = try GraphStages.half(check.half, invocation)
        let source = try invocation.goldens.open(sized(check.text.file))
        guard let videoShape = reference.tensors["latent_init"]?.shape, let soundShape = reference.tensors[other.latent + "_init"]?.shape,
              let video = reference.float32("latent_init"), let heard = reference.float32(other.latent + "_init"),
              let sigmas = reference.float32("sigmas"), let otherSigmas = reference.float32(other.sigmas),
              let seed = try GraphStages.value(check.seed, invocation) as? Int else {
            throw Skip("\(reference.path): the noise, the σ or the seed is missing")
        }
        var text = try GraphStages.tensor(check.text.tensor, of: source, masks: nil)
        let rows = text.shape[text.shape.count - 2]
        // The video `[C, frames, h, w]`, the sound's rows `[channels · n, C]`.
        let (planes, frames, h, w) = (videoShape[0], videoShape[1], videoShape[2], videoShape[3])
        let clock = GraphDiT.Clock(names, text: rows, frames: frames, sound: soundShape[0] / channels)

        let streams = try clock.streams(pipeline, video: video.count,
                                       schedule: try pipeline.walk(steps: sigmas.count - 1, height: invocation.height, width: invocation.width),
                                       height: invocation.height, width: invocation.width)
        guard streams.map(\.name) == ["", name], streams[1].count == heard.count else {
            throw ProgramError("\(family.rawValue) trajectory: streams \(streams.map { "\($0.name) \($0.count)" }), the reference's \(name) \(heard.count)")
        }
        let drawn = GraphDiT.Clock.drawn(seed: UInt64(seed), keyframes: [], held: 1, video: video.count, sound: heard.count)
        report.add(Judge.identical("video noise (seed \(seed))", drawn.video, video))
        report.add(Judge.identical("sound noise", drawn.sound, heard))
        report.add(Judge.identical("σ, video", streams[0].schedule, sigmas))
        report.add(Judge.identical("σ, sound", streams[1].schedule, otherSigmas))

        // The reference's latents at a step, every stream's laid as the walk holds them.
        func latent(_ step: Int) -> [Float]? {
            let at = step == 0 ? "init" : "\(step)"
            guard let v = reference.float32("latent_" + at), let s = reference.float32(other.latent + "_" + at) else { return nil }
            return Array(v) + Array(s)
        }
        func stepped(_ tensor: String, _ step: Int) -> String { tensor.replacingOccurrences(of: "{step}", with: "\(step)") }
        let steps = (0..<(sigmas.count - 1)).prefix { reference.tensors[stepped(check.velocity, $0)] != nil }
        guard !steps.isEmpty else { throw Skip("\(reference.path): no \(stepped(check.velocity, 0))") }

        let path = try invocation.ditMap(of: family, int8: check.stack == Stack.int8.rawValue), k = try kind.fineness
        // The encoder's states through the text's graphs the DiT's file holds (its refiner), as a render's text goes.
        let module = GraphTextModule(manifest, tokenizers: [:], encoder: "", denoiser: path)
        for i in module.cached.upperBound..<module.text.graphs.count {
            guard module.text.graphs[i].inputs.count == 1, let input = module.text.graphs[i].inputs.keys.first else {
                throw ProgramError("\(module.text.graphs[i].graph): more than the states before it")
            }
            text = try await module.run(i, given: [input: text])
        }
        let dit = try await GraphDenoiser.Opening(kind, file: try kind.file(path), clock: clock).open(latentHeight: h / k, latentWidth: w / k, textRows: [rows])
        print("\(family.rawValue) trajectory: " + dit.described)
        do {
            dit.prompt = .init([text.floats], also: try clock.also([], channels: planes), given: try clock.given(.init(height: h, width: w)))
            let sign: Float = check.negated == true ? -1 : 1
            let walks = StreamWalks(streams, solver: .euler, seed: UInt64(seed))
            for step in steps {
                let (seen, sounded) = (stepped(check.velocity, step), stepped(other.velocity, step))
                guard var x = latent(step), let next = latent(step + 1), let v = reference.float32(seen), let a = reference.float32(sounded) else {
                    throw Skip("\(reference.path): step \(step)'s latents or velocities are missing")
                }
                dit.expect(evaluations: steps.count - step)
                let velocity = try await walks.derivative(dit, x, step: step).map { sign * $0 }
                report.add(reference, seen, Array(velocity[..<video.count]), half: half.float32(seen).map(Array.init), columns: h * w)
                report.add(reference, sounded, Array(velocity[video.count...]), half: half.float32(sounded).map(Array.init), columns: soundShape[1])
                walks.step(&x, derivative: (Array(v) + Array(a)).map { sign * $0 })
                for (label, part) in [("video", 0..<video.count), ("sound", video.count..<x.count)] {
                    report.add(Judge.bound("\(label) step \(step)", deviation(x[part], next[part]), 1e-6, unit: "relative"))
                }
            }
        } catch {
            await dit.dit.close()
            throw error
        }
        print("let go: \(await dit.dit.close().line)")
        return report
    }

    /// ‖a − b‖ / ‖b‖, in float64.
    private static func deviation(_ a: ArraySlice<Float>, _ b: ArraySlice<Float>) -> Double {
        var (off, whole) = (0.0, 0.0)
        for (x, y) in zip(a, b) {
            off += (Double(x) - Double(y)) * (Double(x) - Double(y))
            whole += Double(y) * Double(y)
        }
        return (off / whole).squareRoot()
    }
}
