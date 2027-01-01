import Foundation
import SiliCore
import SiliconedKit

extension GraphStages {
    static func dit(_ family: Family) -> CheckedStage? {
        guard let check = family.traits.manifest.checks?.dit else { return nil }
        let edits = check.edit?.counts.map { ["--edit", "\($0)"] } ?? []
        // A family without a float stack judges its int8 stack by default.
        return CheckedStage(
            model: family.rawValue, name: "dit",
            proves: "one evaluation of the DiT drawn from its graph, from the reference's latent, text and time, "
                + (check.prefix == nil ? "" : "over its prefix (the layout: the segments, the target's rows, the CPU's tables), ")
                + "boundary by boundary (" + check.boundaries.compactMap(\.first).joined(separator: ", ") + ") and the output per latent plane"
                + (check.edit == nil ? "" : check.edit?.frames == nil ? " (with --edit N, an edit's N reference pictures in the prefix)"
                    : " (with --edit N, an edit's N references on frames: the render's draws and the rows' positions bit for bit, the references held)")
                + (check.stacks["int8"] == nil ? "" : " (with --stack int8, the int8 stack's codes)"),
            sizes: check.sizes, options: Set(["--map", "--stack"] + (check.edit == nil ? [] : ["--edit"])), variants: [[]] + edits,
            oracle: check.oracle + (check.edit.map { "; " + $0.oracle } ?? ""), weights: ["DiT"],
            rule: "the layout bit for bit, the CPU's tables within 1e-3; the rule, with the publisher's run in bf16 beside the oracle (the W8A8 run for an int8 stack); the output per latent plane at the fp64 witness where one is written; at h ≠ w, the orientation counter-test"
        ) { invocation in
            try await runDiT(family, check, invocation)
        }
    }

    /// A file's name of a check at the invocation's size and, in an edit, its count of pictures; with keyframes, their case's.
    static func sized(_ file: String, _ invocation: Invocation, edit: Int?, keyframes: String? = nil) -> String {
        sized(file, invocation).replacingOccurrences(of: "{edit}", with: edit.map { "\($0)" } ?? "").replacingOccurrences(of: "{anchors}", with: keyframes ?? "")
    }

    // MARK: - The evaluation with a video's keyframes

    static func ditKeyframe(_ family: Family) -> CheckedStage? {
        guard let check = family.traits.manifest.checks?.dit, let keyframes = check.keyframes else { return nil }
        return CheckedStage(
            model: family.rawValue, name: "dit-keyframe",
            proves: "the evaluation of `dit` with a video's keyframes (--anchors first, last or first,last): each one's noise drawn first and its latent noised to the point it is held at, the video's and the sound's noise after them; the keyframes' rows before the video's, at the time of the end each holds; the text's vision blocks tagged video; the same boundaries, each stream's velocity",
            sizes: check.sizes, options: ["--map", "--anchors"], variants: keyframes.cases.keys.sorted().map { ["--anchors", $0] },
            oracle: keyframes.oracle, weights: ["DiT"],
            rule: "the noises and the noised keyframes bit for bit; the rest as `dit`'s"
        ) { invocation in
            let anchors = invocation.extras["--anchors"] ?? "first"
            guard keyframes.cases[anchors] != nil else {
                throw UsageError("\(family.rawValue) dit-keyframe: no reference for --anchors \(anchors) (\(keyframes.cases.keys.sorted().joined(separator: "; ")))")
            }
            return try await runDiT(family, check, invocation, keyframes: (anchors, keyframes))
        }
    }

    /// **A video's keyframes as the DiT holds them** (`ModelManifest.DiTCheck.Keyframes`): the ends they hold, their
    /// conditions, the text's rows of their vision blocks.
    struct HeldKeyframes { let anchors: [GraphDiT.Clock.Anchor]; let conditions: [[Float]]; let pictures: [Range<Int>] }

    /// **A video's keyframes from the reference's clean latents and seed**, by the pipeline's draws (`GraphDiT.Clock.drawn`):
    /// each condition, the video's noise and the sound's against the reference's, to the bit.
    static func judgeKeyframes(_ family: Family, _ check: ModelManifest.DiTCheck, _ k: ModelManifest.DiTCheck.Keyframes, anchors: String,
                               reference: SafeTensors, info: [String: Any], _ invocation: Invocation, _ report: Report) throws -> HeldKeyframes {
        guard let held = PublishedPipeline.shipped(family.traits.manifest.pipeline).keyframes?.held, let latentName = check.inputs["latent"], let sound = check.streams?.values.first else {
            throw ProgramError("\(family.rawValue) dit-keyframe: no keyframes in its pipeline, or no latent or sound in its check")
        }
        let ends = try anchors.split(separator: ",").map { word in
            guard let a = GraphDiT.Clock.Anchor(rawValue: String(word)) else { throw UsageError("--anchors \(anchors): first, last or first,last") }
            return a
        }
        let apart = try k.apart?[anchors].map { (try invocation.goldens.open(sized($0.file, invocation) + ".safetensors"), $0.tensor) }
        guard let clean = (apart?.0 ?? reference).float32(apart?.1 ?? k.clean), let conditions = reference.float32(k.conditions), let tags = reference.int32(k.tags),
              let seed = info[k.seed] as? Int, let video = reference.float32(latentName), let heard = reference.float32(sound.latent),
              clean.count == conditions.count, clean.count % ends.count == 0 else {
            throw Skip("\(reference.path): the seed, the keyframes' latents, \(k.conditions), \(k.tags) or the inputs are missing")
        }
        let n = clean.count / ends.count
        let drawn = GraphDiT.Clock.drawn(seed: UInt64(seed), keyframes: ends.indices.map { Array(clean[($0 * n)..<(($0 + 1) * n)]) }, held: held,
                                         video: video.count, sound: heard.count)
        report.add(Judge.identical("keyframes noised to \(held)", drawn.conditions.flatMap { $0 }, conditions))
        report.add(Judge.identical("video noise (after the keyframes')", drawn.video, video))
        report.add(Judge.identical("sound noise", drawn.sound, heard))
        return HeldKeyframes(anchors: ends, conditions: drawn.conditions, pictures: visionBlocks(tags))
    }

    /// The text's rows of its pictures' vision blocks: its tags at 0.
    static func visionBlocks(_ tags: some Collection<Int32>) -> [Range<Int>] {
        var pictures: [Range<Int>] = [], start: Int?
        for (i, t) in tags.enumerated() {
            if t == 0, start == nil { start = i }
            if t != 0, let s = start { pictures.append(s..<i); start = nil }
        }
        if let s = start { pictures.append(s..<tags.count) }
        return pictures
    }

    /// **Each boundary read on the way and each other stream's velocity**, by the rule, the publisher's run beside; those
    /// `named` alone where given.
    static func judgeWalk(_ check: ModelManifest.DiTCheck, _ read: [String: [Float]], _ boundaries: Boundaries, _ streams: [String: [Float]],
                          reference: SafeTensors, half: SafeTensors, witness: (String) -> UnsafeBufferPointer<Float>? = { _ in nil },
                          named: (String) -> Bool = { _ in true }, _ report: Report) {
        for name in check.boundaries.map(\.[0]) where named(name) {
            guard let oracle = boundaries.oracle(name, reference.float32(name).map(Array.init)) else { continue }
            guard let engine = read[name] else { report.add(Judge.missing(name)); continue }
            let exact = boundaries.oracle(name, witness(name).map(Array.init)), beside = boundaries.oracle(name, half.float32(name).map(Array.init))
            let columns = reference.tensors[name]?.shape.last ?? 1
            report.add(oracle.withUnsafeBufferPointer { o in
                let judge = { (w: UnsafeBufferPointer<Float>?) in
                    Judge.boundary(boundaries.label(name), engine: engine, oracle: o, witness: w, half: beside, halfName: report.half, columns: columns)
                }
                return exact.map { x in x.withUnsafeBufferPointer { judge($0) } } ?? judge(nil)
            })
        }
        // Each other stream's velocity per position.
        for (stream, s) in (check.streams ?? [:]).sorted(by: { $0.key < $1.key }) {
            guard let v = streams[stream] else { report.add(Judge.missing(s.output)); continue }
            report.add(reference, s.output, v, half: half.float32(s.output).map(Array.init), columns: reference.tensors[s.output]?.shape.last ?? 1)
        }
    }

    static func runDiT(_ family: Family, _ check: ModelManifest.DiTCheck, _ invocation: Invocation,
                       keyframes: (anchors: String, written: ModelManifest.DiTCheck.Keyframes)? = nil) async throws -> Report {
        // An edit's reference, run and text stand for the generation's, on the stack its reference is written for.
        let edit = try invocation.edit.map { n -> (n: Int, written: ModelManifest.DiTCheck.Edit) in
            guard let e = check.edit, e.counts.contains(n) else { throw UsageError("\(family.rawValue) dit: no reference for --edit \(n)") }
            if e.stack != "int8", try invocation.int8() { throw UsageError("\(family.rawValue) dit: --stack int8 judges the generation, no --edit") }
            return (n, e)
        }
        let int8 = try (edit?.written.stack ?? keyframes?.written.stack).map { $0 == "int8" } ?? (edit != nil ? false : int8(family, invocation))
        let version = check.stacks[int8 ? "int8" : "float"]
        guard let written = edit.map({ ($0.written.reference, $0.written.half, [String]()) }) ?? keyframes.map({ ($0.written.reference, $0.written.half, [String]()) })
            ?? version.map({ ($0.reference, $0.half, $0.witness ?? []) }) else {
            throw UsageError("\(family.rawValue) dit: no reference for this stack")
        }
        let held = keyframes.map { $0.written.cases[$0.anchors] ?? $0.anchors }
        let named = { (file: String) in sized(file, invocation, edit: edit?.n, keyframes: held) }
        let half = try half(written.1, invocation, edit: edit?.n, keyframes: held)
        let report = Report(title: "\(family.rawValue) dit\(keyframes.map { "-keyframe \($0.anchors)" } ?? "")\(edit.map { " edit \($0.n)" } ?? "")\(int8 ? " int8" : "") \(invocation.size)",
                            half: written.1.int8 == true ? "W8A8" : "bf16")
        let reference = try invocation.goldens.open(named(written.0) + ".safetensors")
        // Each boundary at the first witness that writes it.
        let witnesses = written.2.compactMap { invocation.goldens.optional(named($0)) }
        let witness = { (name: String) in witnesses.lazy.compactMap { $0.float32(name) }.first }
        let path = try invocation.ditMap(of: family, int8: int8)
        let encoder = try (edit?.written.text ?? check.prefix?.text).map { try invocation.goldens.open(named($0.file)) }
        let info = try invocation.goldens.manifest(named(written.0))
        let references = try edit?.written.frames.map { try judgeFrames(family, $0, reference: reference, info: info, report) }
        let ends = try keyframes.map { try judgeKeyframes(family, check, $0.written, anchors: $0.anchors, reference: reference, info: info, invocation, report) }
        let e = try await evaluation(family, check, reference: reference, path: path, encoder: encoder, info: info, held: references, keyframes: ends)
        if let over = e.over, let prefix = check.prefix { try judgeLayout(family, prefix, over, reference: reference, info: try invocation.goldens.manifest(named(written.0)), report) }
        let (output, h, w) = (e.output, e.height, e.width)
        judgeWalk(check, e.read, e.boundaries, e.streams, reference: reference, half: half, witness: witness, report)
        guard let expected = reference.float32(check.output) else { return report }
        // Over a prefix, the output token-major as the reference writes it: a latent plane is a column.
        if e.over != nil {
            report.add(reference, check.output, Latent.tokens(planes: output, channels: e.planes), witness: witness(check.output),
                       half: half.float32(check.output).map(Array.init), columns: e.planes)
            return report
        }
        // Per latent plane against the witness where there is one: the worst position is a noisy statistic there (an honest
        // fp32 computation lands from 1× to 3.5× the oracle's). Without one, per position, the publisher's run beside.
        if let exact = witness(check.output) {
            report.add(Judge.planes("\(check.output) per plane", engine: output, oracle: expected, witness: exact,
                                    reference: half.float32(check.output).map(Array.init), planes: e.planes))
        } else {
            report.add(reference, check.output, output, half: half.float32(check.output).map(Array.init), columns: h * w)
        }
        if let m = Judge.orientation(output, expected, height: h, width: w) { report.add(m) }
        return report
    }

    /// **A prefix's layout against the reference's**: its segments, the target's rows, the CPU's tables the graph computes
    /// from it (`ModelManifest.DiTCheck.Prefix`).
    static func judgeLayout(_ family: Family, _ prefix: ModelManifest.DiTCheck.Prefix, _ over: Boundaries.Over, reference: SafeTensors,
                            info: [String: Any], _ report: Report) throws {
        let s = over.prefix, rows = s.rows + s.height * s.width
        let segments = (info[prefix.segments] as? [[Any]] ?? []).map { "\($0[0] as? Int ?? -1)-\($0[1] as? Int ?? -1)\(($0[2] as? Bool) == true ? "t" : "i")" }
        let mine = s.spans.map { "\($0.start)-\($0.end)\($0.isText ? "t" : "i")" }
        report.add(Judge.holds("segments", segments == mine, note: mine.joined(separator: " ")))
        report.add(Judge.integers(prefix.target, (0..<rows).map { $0 >= s.rows ? 1 : 0 }, reference.int32(prefix.target)))
        let kind = GraphDiT.Kind(family.traits.manifest, pipeline: PublishedPipeline.shipped(family.traits.manifest.pipeline))
        guard let names = kind.dit.prefix else { throw ProgramError("\(family.rawValue): a prefix checked, none in its manifest") }
        let graph = try kind.graph, sizes = try kind.sizes(latentHeight: s.height, latentWidth: s.width, textRows: s.rows)
        let tables = try graph.program(in: try graph.variant(sizes), at: sizes).tables(prefix.rope.tables, given: s.layout(names))
        var (cos, sin) = ([Float](), [Float]())
        for name in prefix.rope.tables {
            guard let table = tables[name] else { throw ProgramError("\(family.rawValue): no table \(name)") }
            cos += table.floats
            sin += table.imaginaryFloats
        }
        var deviation: Float = .infinity
        if let cosines = reference.float32(prefix.rope.cos), let sines = reference.float32(prefix.rope.sin), cosines.count == cos.count, sines.count == sin.count {
            deviation = max(zip(cos, cosines).map { abs($0 - $1) }.max() ?? 0, zip(sin, sines).map { abs($0 - $1) }.max() ?? 0)
        }
        report.add(Judge.bound("CPU's tables", Double(deviation), 1e-3, unit: "max |Δ|", note: prefix.rope.tables.joined(separator: ", ") + "; the reference's angles are fp32"))
    }

    // MARK: - The guided evaluation

    static func ditGuided(_ family: Family) -> CheckedStage? {
        guard let check = family.traits.manifest.checks?.dit, let guided = check.guided else { return nil }
        return CheckedStage(
            model: family.rawValue, name: "dit-guided",
            proves: "the guided evaluation of the DiT drawn from its graph, as the pipeline's guided step makes it: the conditional side on the DiT's reference's text, the unconditional on the reference's negative text (its identifiers the template's negative prompt's), the layers the guidance names skipped in its pass; the conditional, unconditional and combined outputs",
            sizes: check.sizes, options: ["--map", "--stack"], variants: stackArguments(guided.stacks.keys), oracle: guided.oracle, weights: ["tokenizer", "DiT"],
            rule: "the negative identifiers bit for bit; each output by the rule beside the stack's run (W8A8 for an int8 stack)"
        ) { invocation in
            try await runDiTGuided(family, check, guided, invocation)
        }
    }

    static func runDiTGuided(_ family: Family, _ check: ModelManifest.DiTCheck, _ guided: ModelManifest.DiTCheck.Guided, _ invocation: Invocation) async throws -> Report {
        let int8 = try int8(family, invocation), name = int8 ? "int8" : "float"
        guard let version = check.stacks[name], let written = guided.stacks[name] else { throw UsageError("\(family.rawValue) dit-guided: no reference for this stack") }
        let report = Report(title: "\(family.rawValue) dit-guided\(int8 ? " int8" : "") \(invocation.size)", half: written.half.int8 == true ? "W8A8" : "bf16")
        let reference = try invocation.goldens.open(sized(version.reference, invocation) + ".safetensors")
        let other = try invocation.goldens.open(sized(written.reference, invocation) + ".safetensors")
        let halfGuided = try half(written.half, invocation), half = try half(version.half, invocation)
        let pipeline = PublishedPipeline.shipped(family.traits.manifest.pipeline)
        guard let empty = pipeline.template.empty, let scale = pipeline.defaults.guidanceScale else {
            throw ProgramError("\(family.rawValue): a pipeline guided without its negative prompt or its scale")
        }
        let module = try textModule(family, try model(family, invocation, int8: int8))
        let ids = try GraphText.tokens(empty, module)
        for (tokenizer, tensor) in guided.ids.sorted(by: { $0.key < $1.key }) {
            guard let ours = ids[tokenizer] else { throw ProgramError("\(family.rawValue): no tokenizer \(tokenizer) in its manifest") }
            report.add(Judge.integers("negative \(tokenizer) tokens", ours, other.int32(tensor)))
        }
        let path = try invocation.ditMap(of: family, int8: int8)
        let e = try await evaluation(family, check, reference: reference, path: path, negative: try tensor(guided.negative, of: other, masks: nil))
        guard let u = e.unconditional else { throw ProgramError("\(family.rawValue) dit-guided: no unconditional output") }
        let columns = e.height * e.width
        report.add(reference, "conditional", e.output, name: check.output, half: half.float32(check.output).map(Array.init), columns: columns)
        report.add(other, "unconditional", u, name: guided.unconditional, half: halfGuided.float32(guided.unconditional).map(Array.init), columns: columns)
        report.add(other, "guided at \(scale)", pipeline.guidance.with.combined(e.output, u, scale: scale), name: guided.combined,
                   half: halfGuided.float32(guided.combined).map(Array.init), columns: columns)
        return report
    }
}
