import Foundation
import SiliCore
import SiliconedKit

extension GraphStages {
    /// **An edit's references on frames, as the DiT holds them** (`ModelManifest.DiTCheck.Frames`): each reference's grid
    /// cut to patches, its condition, the text's rows of its pictures' vision blocks, σ.
    struct Held { let references: [GraphDiT.Frames.Grid]; let conditions: [[Float]]; let pictures: [Range<Int>]; let sigma: Float }

    /// **An edit's references from the reference's moments and seed**, by the render's own draws (`ManifestParts.drawn`):
    /// the image's noise against the reference's latent input and each condition against the reference's, to the bit;
    /// the rows' positions (`GraphDiT.Frames.positions`) to the bit.
    static func judgeFrames(_ family: Family, _ f: ModelManifest.DiTCheck.Frames, reference: SafeTensors, info: [String: Any], _ report: Report) throws -> Held {
        let manifest = family.traits.manifest, pipeline = PublishedPipeline.shipped(manifest.pipeline)
        guard let names = manifest.dit?.frames, let posterior = manifest.interface.references?.posterior, let held = pipeline.references?.held else {
            throw ProgramError("\(family.rawValue) dit: references on frames, no frames or posterior in its manifest, or no references in its pipeline")
        }
        guard let seed = info[f.seed] as? Int, let sigma = info[f.sigma] as? Double, let tags = reference.int32(f.tags),
              let latentName = family.traits.manifest.checks?.dit?.inputs["latent"], let latent = reference.float32(latentName),
              let textName = family.traits.manifest.checks?.dit?.inputs["text"], let text = reference.tensors[textName] else {
            throw Skip("\(reference.path): the seed, σ, \(f.tags) or the inputs are missing")
        }
        let named = { (name: String, k: Int) in name.replacingOccurrences(of: "{k}", with: "\(k)") }
        var moments: [(values: [Float], height: Int, width: Int)] = []
        while let e = reference.tensors[named(f.moments, moments.count)], let m = reference.float32(named(f.moments, moments.count)) {
            moments.append((Array(m), e.shape[e.shape.count - 2], e.shape.last!))
        }
        guard !moments.isEmpty else { throw Skip("\(reference.path): no \(named(f.moments, 0))") }
        let vae = try GraphVAE(manifest, pipeline: pipeline)
        let drawn = ManifestParts.drawn(seed: UInt64(seed), moments: moments, image: latent.count, vae: vae, posterior: posterior, held: held, patch: names.patch)
        report.add(Judge.identical("image noise (after the references' samples)", drawn.image, latent))
        for (k, condition) in drawn.conditions.enumerated() {
            report.add(Judge.identical("reference \(k + 1) sampled and noised to \(held)", condition, reference.float32(named(f.conditions, k))))
        }
        let references = moments.map { m in GraphDiT.Frames.Grid(height: m.height / names.patch * names.patch, width: m.width / names.patch * names.patch) }
        let pictures = visionBlocks(tags)
        guard let entry = reference.tensors[latentName], let golden = try reference.mapped(f.positions)?.bindMemory(to: Double.self) else {
            throw Skip("\(reference.path): no \(f.positions)")
        }
        let frames = try GraphDiT.Frames(names, text: text.shape[text.shape.count - 2], references: references, pictures: pictures)
        let laid = frames.positions(.init(height: entry.shape[entry.shape.count - 2], width: entry.shape.last!)).flatMap { [$0.0, $0.1, $0.2] }
        report.add(Judge.identity("positions (\(laid.count / 3) rows)", differing: zip(laid, golden).filter { $0.bitPattern != $1.bitPattern }.count
                                  + abs(laid.count - golden.count), of: golden.count, unit: "value"))
        return Held(references: references, conditions: drawn.conditions, pictures: pictures, sigma: Float(sigma))
    }

    /// **One evaluation of the DiT of the file at `path`** (`loras` on it) from `reference`'s latent, text and time (the
    /// check's `inputs`), at the time the pipeline tells; its output (the conditional's) and the boundaries read, by the
    /// oracle's names; the latent's sides and planes. Given a `negative` text, guided as the pipeline's step: the
    /// unconditional output too, no boundary read. Over a prefix (the check's `prefix`): its text the encoder's rows of
    /// `encoder`, the layout from `reference` and its JSON (`info`). Where the DiT lays its images on frames, its frames
    /// (an edit's references `held`, at their σ); on a clock, a video's `keyframes`; where it reads the step's index, the one the JSON writes (`step`).
    static func evaluation(_ family: Family, _ check: ModelManifest.DiTCheck, reference: SafeTensors, path: String, loras: LoRAStack = .none,
                           text given: FloatTensor? = nil, negative: FloatTensor? = nil, encoder: SafeTensors? = nil,
                           info: [String: Any] = [:], held: Held? = nil, keyframes: HeldKeyframes? = nil) async throws
        -> (output: [Float], unconditional: [Float]?, read: [String: [Float]], height: Int, width: Int, planes: Int, over: Boundaries.Over?, boundaries: Boundaries,
            streams: [String: [Float]]) {
        guard let latentName = check.inputs["latent"], let textName = check.inputs["text"], let timeName = check.inputs["time"] else {
            throw ProgramError("\(family.rawValue) dit: the inputs latent, text and time")
        }
        guard let latentEntry = reference.tensors[latentName], let latentValues = reference.float32(latentName),
              let sigma = held?.sigma ?? reference.float32(timeName)?.first ?? (info[timeName] as? Double).map(Float.init) else {
            throw Skip("\(reference.path): the evaluation's inputs are missing")
        }
        let manifest = family.traits.manifest, pipeline = PublishedPipeline.shipped(manifest.pipeline)
        let kind = GraphDiT.Kind(manifest, pipeline: pipeline)
        let rows = { (t: FloatTensor) in t.shape.count == 1 ? 1 : t.shape[t.shape.count - 2] }
        var (latent, h, w, planes) = (Array(latentValues), latentEntry.shape[latentEntry.shape.count - 2], latentEntry.shape.last!,
                                      latentEntry.shape.dropLast(2).reduce(1, *))
        var text: FloatTensor, prompt: GraphDenoiser.Prompt, over: Boundaries.Over?
        if let p = check.prefix {
            // The references' tokens, then the target's, token-major; the encoder's rows the picture's slots dropped.
            guard negative == nil else { throw ProgramError("\(family.rawValue) dit: a guided evaluation over a prefix") }
            guard let encoder, let states = encoder.float32(p.text.tensor), let statesEntry = encoder.tensors[p.text.tensor],
                  let mask = reference.int32(p.slots), let shapes = info[p.shapes] as? [[Int]], let last = shapes.last else {
                throw Skip("\(reference.path): the prefix's text, \(p.slots) or \(p.shapes) is missing")
            }
            let (count, width) = (statesEntry.shape[0], statesEntry.shape.last!)
            let slots = mask.prefix(count).map { $0 != 0 }
            let sequence = try GraphDiT.Prefix(slots: slots, references: shapes.dropLast().map { (height: $0[1], width: $0[2]) }, height: last[1], width: last[2])
            (h, w, planes) = (last[1], last[2], latentEntry.shape.last!)
            let r = sequence.referenceRows
            guard latent.count == (r + h * w) * planes else { throw Skip("\(reference.path): \(latentName) is not the references and the target") }
            text = given ?? GraphDiT.Prefix.spoken(FloatTensor([count, width], floats: Array(states.prefix(count * width))), slots: slots)
            prompt = try sequence.prompt(kind, text: text.floats, references: Array(latent.prefix(r * planes)))
            latent = Latent.planes(tokens: Array(latent[(r * planes)...]), channels: planes)
            over = Boundaries.Over(prefix: sequence, slots: slots)
        } else {
            text = try given ?? tensor(textName, of: reference, masks: nil)
            prompt = .init([text.floats] + (negative.map { [$0.floats] } ?? []))
        }
        // On frames: the text's rows, an edit's references and their pictures' vision blocks; the latent's grid the frames'
        // (`GraphDiT.Kind.fineness` times the DiT's).
        let frames = try kind.dit.frames.map {
            try GraphDiT.Frames($0, text: rows(text), references: held?.references ?? [], pictures: held?.pictures ?? [])
        }
        if let frames {
            prompt = .init([text.floats] + (negative.map { [$0.floats] } ?? []), given: try frames.given(.init(height: h, width: w)))
        }
        // The other streams (the check's `streams`): each one's latent from the reference, its time from its JSON. On a
        // clock, the latent's frames its axis before its sides, the sound's latents its rows over the pipeline's channels.
        let streams = try (check.streams ?? [:]).mapValues { s -> (latent: ArraySlice<Float>, time: Float) in
            guard let values = reference.float32(s.latent), let time = info[s.time] as? Double else { throw Skip("\(reference.path): no \(s.latent) or \(s.time)") }
            return (Array(values)[...], Float(time))
        }
        let clock = try kind.dit.clock.map { names -> GraphDiT.Clock in
            guard latentEntry.shape.count >= 3, let s = check.streams?.values.first, let sound = reference.tensors[s.latent], let channels = pipeline.sound?.channels else {
                throw ProgramError("\(family.rawValue) dit: a clock without the latent's frames or the sound's rows")
            }
            return GraphDiT.Clock(names, text: rows(text), frames: latentEntry.shape[latentEntry.shape.count - 3], sound: sound.shape[0] / channels,
                                  keyframes: keyframes?.anchors ?? [], pictures: keyframes?.pictures ?? [])
        }
        if let clock {
            guard negative == nil else { throw ProgramError("\(family.rawValue) dit: a guided evaluation on a clock") }
            prompt = .init([text.floats], also: try clock.also(keyframes?.conditions ?? [], channels: planes / clock.frames),
                           given: try clock.given(.init(height: h, width: w)))
        }
        let step = try kind.step.map { _ in
            guard let key = check.step, let i = info[key] as? Int else { throw ProgramError("\(family.rawValue) dit: a DiT that reads its step's index, none in the reference's JSON") }
            return i
        }
        let k = try kind.fineness
        // Guided, at the pipeline's scale: the outputs are handed back apart, never combined here.
        let dit = try await GraphDenoiser.Opening(kind, file: try kind.file(path), loras: loras, guidance: negative.map { _ in pipeline.defaults.guidanceScale ?? 1 },
                                                  frames: frames, clock: clock)
            .open(latentHeight: h / k, latentWidth: w / k, textRows: [over?.prefix.rows ?? rows(text)] + (negative.map { [rows($0)] } ?? []))
        print("\(family.rawValue) dit: " + dit.described)
        let (outputs, read): ([[Float]], [String: [Float]])
        var velocities: [String: [Float]] = [:]
        let boundaries: Boundaries
        do {
            boundaries = try Boundaries(negative == nil ? check.boundaries : [], reference: reference, dit: dit.dit,
                                        text: check.textFirst == true ? rows(text) : nil,
                                        order: clock.map { $0.published(.init(height: h, width: w), channels: pipeline.sound?.channels ?? 1) }, over: over)
            dit.listen = { item, once in await boundaries.passed(item, once: once, dit.dit) }
            dit.prompt = prompt
            if let held, let frames { try await dit.dit.fill(frames.names.pictures, with: try frames.patched(held.conditions)) }
            outputs = try await dit.outputs(latent[...], time: check.told == true && held == nil ? sigma : pipeline.schedule.told(sigma), step: step,
                                            streams: streams)
            for (stream, s) in streams { velocities[stream] = try await dit.dit.velocity(stream, count: s.latent.count) }
            read = await boundaries.after(dit.dit)
        } catch {
            await dit.dit.close()
            throw error
        }
        print("let go: \(await dit.dit.close().line)")
        return (outputs[0], outputs.count > 1 ? outputs[1] : nil, read, h, w, planes, over, boundaries, velocities)
    }
}
