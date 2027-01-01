import Foundation
import SiliCore
import SiliconedKit

extension GraphStages {
    static func text(_ family: Family) -> CheckedStage? {
        guard let check = family.traits.manifest.checks?.text else { return nil }
        return CheckedStage(
            model: family.rawValue, name: "text",
            proves: "the reference's prompt through each tokenizer (" + check.tokens.keys.sorted().joined(separator: ", ")
                + (check.corpus == nil ? "" : "; " + check.corpus!.keys.sorted().joined(separator: ", ") + " on a corpus of edge cases")
                + "), then each graph of the manifest's text from the reference's own inputs: " + check.graphs.map(\.output).joined(separator: ", "),
            options: Set((check.stacks == nil ? [] : ["--stack"]) + (check.pictures == nil ? [] : ["--edit"])),
            variants: [[]] + (check.pictures?.counts.map { ["--edit", "\($0)"] } ?? []),
            oracle: check.oracle + (check.pictures.map { "; " + $0.oracle } ?? ""),
            weights: ["text encoder"] + (family.traits.manifest.text?.graphs.contains { $0.file == "denoiser" } == true ? ["DiT"] : []),
            rule: "identifiers bit for bit; each graph's output by the rule against the publisher's run in bf16 (with --stack, the stack's own reference and run, W8A8 for an int8 stack)"
                + (check.pictures == nil ? "" : "; with --edit N, N pictures read with the text: their slots and each row's three-axis position bit for bit, the rotation's table within 1e-3, the text from the reference's identifiers and patches by the rule")
        ) { invocation in
            if let n = invocation.edit {
                guard let pictures = check.pictures else { throw UsageError("\(family.rawValue) text: no reference with pictures") }
                return try await runTextPictures(family, check, pictures, n: n, invocation)
            }
            return try await runText(family, check, invocation)
        }
    }

    /// **The text's graphs on each longer text its check writes** (`TextCheck.lengths`), a stage each: `text-<name>`.
    static func textLengths(_ family: Family) -> [CheckedStage] {
        guard let check = family.traits.manifest.checks?.text else { return [] }
        return (check.lengths ?? [:]).sorted { $0.key < $1.key }.map { name, length in
            CheckedStage(
                model: family.rawValue, name: "text-\(name)",
                proves: "each graph of the manifest's text on a longer text (\(name)), from the reference's own inputs: " + check.graphs.map(\.output).joined(separator: ", "),
                options: ["--stack"], variants: stackArguments((length.reference == nil ? [] : ["float"]) + (length.stacks ?? [:]).keys),
                oracle: check.oracle, weights: ["text encoder"],
                rule: "each graph's output by the rule against the publisher's run in bf16 (with --stack, the stack's own reference and run, W8A8 for an int8 stack); its identifiers the reference's"
            ) { invocation in
                try await runText(family, check, invocation, length: (name, length))
            }
        }
    }

    /// The text's check, or one of its longer texts (`length`): its identifiers judged on the check's prompt alone.
    static func runText(_ family: Family, _ check: ModelManifest.TextCheck, _ invocation: Invocation,
                        length: (name: String, written: ModelManifest.TextCheck.Length)? = nil) async throws -> Report {
        let int8 = try int8(family, invocation), version = int8 ? "int8" : "float"
        let versions = length == nil ? check.stacks : length!.written.stacks
        let own = versions?[version]
        let stage = "text" + (length.map { "-" + $0.name } ?? "")
        guard let referenceFile = own?.reference ?? (int8 ? nil : length == nil ? check.reference : length!.written.reference),
              let halfRun = own?.half ?? (int8 ? nil : length == nil ? check.half : length!.written.half) else {
            throw UsageError("\(family.rawValue) \(stage): no reference for this stack")
        }
        let report = Report(title: "\(family.rawValue) \(stage)\(int8 ? " int8" : "")", half: halfRun.int8 == true ? "W8A8" : "bf16")
        let reference = try invocation.goldens.open(referenceFile + ".safetensors")
        // The identifiers and the graphs' inputs where the stack's reference does not write them (its encoder's outputs alone).
        let inputs = try own?.inputs.map { try invocation.goldens.open($0 + ".safetensors") } ?? reference
        let half = try half(halfRun, invocation)
        let module = try textModule(family, invocation, int8: int8)
        if length == nil { try judgeTokens(family, check, module, inputs: inputs, report, invocation) }
        // Each graph from the reference's own inputs: one thing judged at a time. A tensor of one axis is a batch of one.
        guard check.graphs.count == module.text.graphs.count else {
            throw ProgramError("\(family.rawValue): \(check.graphs.count) graphs checked of the text's \(module.text.graphs.count)")
        }
        for (i, g) in check.graphs.enumerated() {
            // Where the reference writes this graph's outputs apart (a fusion its DiT's reference runs, a refiner its own):
            // there, its inputs read where that version says; on a longer text, where its length says.
            let apart = length.map { g.lengths?[$0.name] } ?? g.stacks
            if length != nil, g.stacks != nil, apart == nil { throw ProgramError("\(family.rawValue) \(stage): a graph written apart, not on this longer text") }
            let written = apart?[version]
            if apart != nil, written == nil { throw UsageError("\(family.rawValue) \(stage): no reference of \(g.output) for this stack") }
            let outputs = try written.map { try invocation.goldens.open(sized($0.reference, invocation) + ".safetensors") } ?? reference
            let source = try written?.inputs.map { try invocation.goldens.open($0 + ".safetensors") } ?? inputs
            let beside = try written.map { try Self.half($0.half, invocation) } ?? half
            let given = try g.inputs.mapValues { try tensor($0, of: source, masks: check.masks) }
            let out = try await module.outputs(i, given: given)
            for (name, oracle) in try Self.judged(g, module.text.graphs[i], out.keys.sorted()) {
                report.add(outputs, oracle, out[name]!.floats, half: beside.float32(oracle).map(Array.init), columns: out[name]!.shape.last!)
            }
        }
        return report
    }

    /// **The check's prompt through each tokenizer**, against the reference's identifiers, and each corpus of edge cases.
    static func judgeTokens(_ family: Family, _ check: ModelManifest.TextCheck, _ module: GraphTextModule, inputs: SafeTensors,
                            _ report: Report, _ invocation: Invocation) throws {
        guard let prompt = try value(check.prompt, invocation) as? String else { throw Skip("\(check.prompt.file).json: no prompt") }
        // The identifiers as the render reads them (uncut).
        let ids = try GraphText.tokens(prompt, module)
        for (tokenizer, tensor) in check.tokens.sorted(by: { $0.key < $1.key }) {
            guard let ours = ids[tokenizer] else { throw ProgramError("\(family.rawValue): no tokenizer \(tokenizer) in its manifest") }
            let theirs = try Self.tensor(tensor, of: inputs, masks: check.masks).floats.map(Int.init)
            report.add(theirs.map(Int32.init).withUnsafeBufferPointer { Judge.integers("\(tokenizer) tokens", ours, $0) })
        }
        if let dropped = check.dropped {
            guard let theirs = try value(dropped, invocation) as? Int else { throw Skip("\(dropped.file).json: no \(dropped.key)") }
            let ours = PublishedPipeline.shipped(family.traits.manifest.pipeline).template.dropped
            report.add(Judge.holds("template dropped", ours == theirs, note: "\(ours) identifiers"))
        }
        for (tokenizer, corpus) in (check.corpus ?? [:]).sorted(by: { $0.key < $1.key }) {
            if let key = corpus.cases {
                try judgeCorpus(family, tokenizer, corpus.file, cases: key, module, report, invocation)
                continue
            }
            let path = invocation.goldens.path(corpus.file)
            guard FileManager.default.fileExists(atPath: path),
                  let cases = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) as? [[String: Any]] else {
                throw Skip("corpus missing or unreadable: \(path)")
            }
            guard let folder = module.tokenizers[tokenizer] else { throw ProgramError("\(family.rawValue): no tokenizer \(tokenizer) in its manifest") }
            let t = try GraphText.opened(folder)
            let identifiers: (String) throws -> [Int] = { text in
                guard let cut = corpus.cut else { return t.identifiers(text) }
                guard let cutting = t as? any CuttingTokenizer else { throw ProgramError("\(tokenizer): a corpus written under a cut, a tokenizer that does not cut") }
                return cutting.identifiers(text, cut: cut)
            }
            var differing: [String] = []
            for entry in cases {
                guard let text = entry["text"] as? String, let expected = entry["ids"] as? [Int] else { continue }
                if try identifiers(text) != expected { differing.append(String(text.debugDescription.prefix(40))) }
            }
            report.add(Judge.identity("\(tokenizer) corpus", differing: differing.count, of: cases.count, unit: "case"))
            for text in differing.prefix(8) { print("  differs: \(text)") }
        }
    }

    /// **A corpus written as a reference** (`TextCheck.Corpus.cases`): each case's text through the tokenizer as the
    /// render reads it (uncut), against its tensor, bit for bit; a case the reference cut is no render's, not read.
    static func judgeCorpus(_ family: Family, _ tokenizer: String, _ file: String, cases key: String, _ module: GraphTextModule,
                            _ report: Report, _ invocation: Invocation) throws {
        let reference = try invocation.goldens.open(file + ".safetensors")
        guard let cases = try invocation.goldens.manifest(file)[key] as? [String: [String: Any]] else { throw Skip("\(file).json: no \(key)") }
        guard let folder = module.tokenizers[tokenizer] else { throw ProgramError("\(family.rawValue): no tokenizer \(tokenizer) in its manifest") }
        let t = try GraphText.opened(folder)
        for name in reference.tensors.keys.sorted() {
            guard let entry = cases[name], let text = entry["prompt"] as? String else { continue }
            if let tokens = entry["tokens"] as? Int, let whole = entry["before_the_cut"] as? Int, tokens < whole { continue }
            report.add(Judge.integers("\(tokenizer) \(name) (\(text.count) characters)", t.identifiers(text), reference.int32(name)))
        }
    }

    /// **The outputs of a graph of the text a check judges**: the one it carries on, by the oracle's name `g.output`, and
    /// those `g.outputs` names — the graph's name, the oracle's.
    static func judged(_ g: ModelManifest.TextCheck.Graph, _ graph: ModelManifest.Text.Graph, _ outputs: [String]) throws -> [(String, String)] {
        try [(GraphText.carried(graph, outputs: outputs), g.output)] + (g.outputs ?? [:]).sorted { $0.key < $1.key }.map { ($0.key, $0.value) }
    }

    /// **The text read with N pictures** (`TextCheck.Pictures`): the identifiers of the reference's prompt sized for its
    /// pictures' grids; from the reference's identifiers, the slots, each row's position and the rotation's table the
    /// pictured graph reads; the whole text from the reference's identifiers and patches, through the tower.
    static func runTextPictures(_ family: Family, _ check: ModelManifest.TextCheck, _ p: ModelManifest.TextCheck.Pictures, n: Int,
                                _ invocation: Invocation, stage: String = "text") async throws -> Report {
        guard p.counts.contains(n) else { throw UsageError("\(family.rawValue) text: no reference for --edit \(n)") }
        // Its reference's version: the float stack's where the family has one.
        let float = family.stacks.contains(.float)
        if float, try invocation.int8() { throw UsageError("\(family.rawValue) text: --stack int8 is a generation's text, no --edit") }
        let named = { (file: String) in sized(file, invocation, edit: n) }
        let title = stage == "text" ? "text edit \(n)" : stage
        let report = Report(title: "\(family.rawValue) \(title)\(float ? "" : " int8") \(invocation.size)", half: p.half.int8 == true ? "W8A8" : "bf16")
        let reference = try invocation.goldens.open(named(p.reference) + ".safetensors")
        let half = try half(p.half, invocation, edit: n)
        // The first graph's first layers alone (`layers`): nothing of the DiT's file is read.
        let module = try textModule(family, invocation, int8: !float, encoderAlone: p.layers != nil)
        guard module.text.vision != nil else { throw ProgramError("\(family.rawValue): a text with pictures checked, no tower in its manifest") }
        let vision = try module.vision, width = try vision.width
        guard let prompt = try invocation.goldens.manifest(named(p.reference))[check.prompt.key] as? String,
              let grids = reference.int32(p.grids), let values = reference.float32(p.pixels), grids.count == 3 * n else {
            throw Skip("\(reference.path): the prompt, \(p.grids) or \(p.pixels) is missing")
        }
        // The pictures' patches, the reference's: one thing judged at a time (`references` judges the app's own).
        var pictures: [Qwen3VLImages.Pixels] = [], at = 0
        for i in 0..<n {
            let (gh, gw) = (Int(grids[3 * i + 1]), Int(grids[3 * i + 2])), count = gh * gw * Qwen3VLImages.Pixels.patchValues
            guard at + count <= values.count else { throw Skip("\(reference.path): \(p.pixels) is short") }
            pictures.append(Qwen3VLImages.Pixels(values: Array(values[at..<(at + count)]), gridHeight: gh, gridWidth: gw))
            at += count
        }
        let shapes = pictures.map { (height: $0.gridHeight, width: $0.gridWidth) }
        let text = try GraphText(prompt, module, grids: shapes)
        for (tokenizer, tensor) in check.tokens.sorted(by: { $0.key < $1.key }) {
            report.add(Judge.integers("\(tokenizer) tokens", text.ids[tokenizer] ?? [], reference.int32(tensor)))
        }
        if let tags = p.tags {
            // Each row of text, but in its pictures' vision blocks.
            let ours = (0..<(text.ids[check.tokens.keys.first!]?.count ?? 0)).map { i in text.blocks.contains { $0.contains(i) } ? 0 : 1 }
            report.add(Judge.integers("tags", ours, reference.int32(tags)))
        }
        // From the reference's identifiers: the slots are its picture's pads.
        guard check.tokens.count == 1, let (tokenizer, tensor) = check.tokens.first, let golden = reference.int32(tensor).map({ $0.map(Int.init) }),
              let folder = module.tokenizers[tokenizer] else {
            throw ProgramError("\(family.rawValue) text: pictures read with one tokenizer's identifiers")
        }
        // A picture's slot: the pipeline's repeated place, one token.
        guard let places = PublishedPipeline.shipped(module.manifest.pipeline).template.places,
              case let pad = try Tokenizer(directory: folder).encode(places.repeated), pad.count == 1 else {
            throw ProgramError("\(family.rawValue) text: no picture's slot of one token in its pipeline")
        }
        let slots = golden.map { $0 == pad[0] }
        if let p = p.positions {
            let positions = try Qwen3VLImages.rotaryPositions(slots: slots, grids: shapes, merge: try vision.merge)
            report.add(Judge.integers("positions", positions.map(\.0) + positions.map(\.1) + positions.map(\.2), reference.int32(p)))
        }
        let read = try GraphText(ids: [tokenizer: golden], module, grids: shapes, slots: slots)
        if let layers = p.layers {
            // The first graph's first layers and the tower's rows, from the reference's identifiers and patches.
            let (given, rows) = try await read.given(pictures)
            let taps = try Set(layers.keys.map { key in
                guard let i = Int(key) else { throw ProgramError("\(family.rawValue) text: a layer \(key)") }
                return i
            })
            var out = try await module.outputs(0, given: given.merging(["input_ids": FloatTensor([1, golden.count], floats: golden.map(Float.init))]) { a, _ in a },
                                               pictured: true, taps: taps)
            for (name, values) in rows { out[name] = FloatTensor([values.count / width, width], floats: values) }
            let tapped = layers.sorted { Int($0.key)! < Int($1.key)! }.map { ("layer" + $0.key, $0.value) }
            for (ours, theirs) in (p.tower ?? [:]).sorted(by: { $0.value < $1.value }) + tapped {
                report.add(reference, theirs, out[ours]?.floats, half: half.float32(theirs).map(Array.init), columns: width)
            }
            return report
        }
        if let cos = p.cos, let sin = p.sin {
            let given = try await read.given(pictures).given
            var deviation: Float = .infinity
            if let ours = given["cos"]?.floats, let theirs = given["sin"]?.floats, let cosines = reference.float32(cos), let sines = reference.float32(sin),
               ours.count == cosines.count, theirs.count == sines.count {
                deviation = max(zip(ours, cosines).map { abs($0 - $1) }.max() ?? 0, zip(theirs, sines).map { abs($0 - $1) }.max() ?? 0)
            }
            report.add(Judge.bound("rotation's table", Double(deviation), 1e-3, unit: "max |Δ|", note: "three axes"))
        }
        let states = try await read.encode(0..<module.text.graphs.count, pictures: pictures)
        guard let output = check.graphs.last?.output else { throw ProgramError("\(family.rawValue) text: no graph checked") }
        report.add(reference, output, states.floats, half: half.float32(output).map(Array.init), columns: states.shape.last ?? 1)
        return report
    }
}
