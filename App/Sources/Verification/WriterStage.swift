import Foundation
import SiliconedKit

// **A family's text encoder made to write, from its manifest** — `silicheck <family> writer [--case system|plain|describe]`,
// for a family whose manifest says its encoder writes (`ModelManifest.Writer.language`) and writes the check
// (`ModelManifest.WriterCheck`).
//
// The writer has the encoder continue a chat by its graphs (`GraphWriter`): the prompt's program, then the decoding
// step on the keys and values the engine holds. Three cases: on the bench prompt « woman posing in a library », a rewrite
// with a system turn, the same without one; the description of a picture (`describe`: the oracle's 512² picture ahead of
// an instruction, through the vision tower's graph and the prompt's program over a sequence with pictures). What is
// judged, in this order, each failure stopping the next:
//
//   0. with a picture, its patches as the processor lays them out, bit for bit, and its grid;
//   1. the prompt: identifiers bit for bit (the published template with and without a system turn, with a picture);
//   2. the logits, teacher-forced on the reference's tokens (the prompt's last row, then the step fed each of the
//      reference's tokens), by the rule beside the reference's own bf16 run — a vocabulary entry a channel;
//   3. the tokens those logits pick: at every step the fp32 reference's, or the bf16 reference's where the two differ
//      (a tie the rounding decides);
//   4. the decoding itself: greedy, free, it writes the tokens its own teacher-forced logits pick — the first one and
//      nine in ten at least (a bar fixed before the first run).
//
// The oracle writes the fp32 goldens; its `--bf16` writes the witness, teacher-forced on them.
//
// `--stack int8` is the int8 stack's encoder (its int8 codes, in the arithmetic the engine fixes for them) on the
// `system` case: the prompt and the decoding judged as above; the tokens its teacher-forced logits pick against the
// oracle's fp32 run on the same weights dequantized, at the decoding's bar — the first one and nine in ten at least,
// not one by one: the reference does not quantize the activations, so a token where two candidates nearly tie may go
// either way.

enum WriterStage {
    static let cases = ["system", "plain", "describe"]

    /// The cases' texts, to the character those of the oracle (the golden's manifest carries the oracle's; a difference
    /// fails the stage before anything runs).
    static let prompt = "woman posing in a library"
    static let system = "You write prompts for a text-to-image model. Rewrite the user's short prompt as one vivid, detailed "
        + "paragraph: subject, pose, clothing, setting, light, mood. Answer with the prompt only."
    static let rewritePlain = "Rewrite this short prompt for a text-to-image model as one vivid, detailed paragraph, "
        + "and answer with the prompt only: "
    static let describe = "Describe this picture as a prompt for a text-to-image model: one vivid, detailed paragraph. "
        + "Answer with the prompt only."

    static func stage(_ family: Family) -> CheckedStage? {
        let manifest = family.traits.manifest
        guard let check = manifest.checks?.writer, manifest.writer.language != nil, let text = manifest.text else { return nil }
        let title = "\(family.rawValue) writer"
        return CheckedStage(
            model: family.rawValue, name: "writer",
            proves: "\(text.name) writes by its graphs: the chat prompt (with or without a system turn, with a picture through the vision tower), the logits teacher-forced on the reference's tokens through its program on the keys and values the engine holds, an instruction kept picking the tokens of the prompt read whole, the first and nine in ten at least, and greedy decoding writing what those logits pick",
            options: ["--case", "--stack"], oracle: check.oracle,
            weights: ["text encoder"],
            rule: "a picture's patches bit for bit; identifiers bit for bit; the logits by the rule beside the reference's bf16 run; each token the fp32 reference's or the bf16 one's; the decoding's tokens its own teacher-forced logits', the first and nine in ten at least; with --stack int8 (the system case), the identifiers, the decoding, and the tokens against the fp32 run on the dequantized weights, the first and nine in ten at least"
        ) { invocation in
            guard invocation.extras["--case"].map(cases.contains) ?? true else {
                throw UsageError("--case \(invocation.extras["--case"] ?? ""): " + cases.joined(separator: ", "))
            }
            let int8 = try GraphStages.int8(family, invocation)
            if int8, let other = invocation.extras["--case"], other != "system" {
                throw UsageError("--stack int8 judges the system case: the oracle writes no other golden for it")
            }
            let library = Library.processWide
            let folder = library.map(text.tokenizers[0].at)
            guard FileManager.default.fileExists(atPath: folder) else { throw Skip("tokenizer missing: \(folder) — installed by the app") }
            let path = try library.map(family.judged(.text, in: int8 ? .int8 : .float))
            guard FileManager.default.fileExists(atPath: path) else { throw Skip("map missing: \(path) — installed by the app") }
            try MapCheck.use(path, golden: int8 ? .int8 : .float)
            let writer = try GraphWriter(manifest, tokenizer: folder, encoder: path)
            let report = Report(title: title + (int8 ? " int8" : "") + (invocation.extras["--case"].map { " --case " + $0 } ?? ""))
            if int8 {
                try await checkInt8(check.int8, writer: writer, invocation: invocation, report: report)
                return report
            }
            for name in invocation.extras["--case"].map({ [$0] }) ?? cases {
                try await Self.check(name, check: check, writer: writer, invocation: invocation, report: report)
                guard report.measures.allSatisfy(\.passed) else { break }
            }
            return report
        }
    }

    /// **The writing teacher-forced on `answer`**: each step's logits, one after the other, and the token each picks.
    static func forced(_ writer: GraphWriter, _ prompt: GraphWriter.Prompt, answer: [Int]) async throws -> (logits: [Float], picks: [Int]) {
        var logits: [Float] = [], picks: [Int] = []
        try await writer.write(prompt, steps: answer.count) { step, row in
            logits += row
            picks.append(GraphWriter.greedy(row))
            return answer[step]
        }
        return (logits, picks)
    }

    /// **The int8 stack on the system case**: the prompt, the tokens its teacher-forced logits pick against the oracle's fp32
    /// run on the dequantized weights (the first and nine in ten), and the decoding against those picks.
    static func checkInt8(_ stem: String, writer: GraphWriter, invocation: Invocation, report: Report) async throws {
        let goldens = try invocation.goldens.open(stem + ".safetensors")
        let info = try invocation.goldens.manifest(stem)
        report.add(Judge.holds("system: instructions", info["case"] as? String == "system" && info["system"] as? String == system
                               && info["prompt"] as? String == prompt, note: "the oracle's texts are the stage's"))
        guard let reference = goldens.int32("generated") else { throw Skip("\(stem): generated missing") }
        let tokens = reference.map(Int.init)
        guard !tokens.isEmpty else { throw Skip("\(stem): no token") }
        let asked = try writer.prompt(system: system, user: prompt)
        report.add(Judge.integers("system: ids", asked.ids, goldens.int32("ids")))
        guard report.measures.allSatisfy(\.passed) else { return }

        var started = Date()
        let forced = try await Self.forced(writer, asked, answer: tokens)
        print(String(format: "  system: %d prompt + %d tokens teacher-forced in %.1f s", asked.ids.count, tokens.count, Date().timeIntervalSince(started)))
        let differing = zip(forced.picks, tokens).enumerated().filter { $0.element.0 != $0.element.1 }.map(\.offset)
        report.add(Judge.holds("system: tokens", differing.first != 0 && differing.count * 10 <= tokens.count,
                               note: "\(tokens.count - differing.count) of \(tokens.count) the fp32 run's on the dequantized weights"
                               + (differing.isEmpty ? "" : " (differ at \(differing))")))
        try await kept("system", writer: writer, prompt: asked, answer: tokens, forced: forced.picks, report: report)
        started = Date()
        try await decoding("system", writer: writer, prompt: asked, reference: tokens, forced: forced.picks, report: report, started: started)
    }

    /// **The instruction kept** (`WriterInstructions`): taken back by a second writing, it picks what the prompt read whole picked, the
    /// first token and nine in ten at least — the request's rows go through another function, and two words nearly tied may turn.
    static func kept(_ name: String, writer: GraphWriter, prompt: GraphWriter.Prompt, answer: [Int], forced: [Int], report: Report) async throws {
        try await writer.write(prompt, steps: 2, keeping: true) { step, _ in step == 0 ? answer[0] : nil }
        let kept = try writer.keeps(prompt)
        let again = try await Self.forced(writer, prompt, answer: answer).picks
        let differing = zip(again, forced).enumerated().filter { $0.element.0 != $0.element.1 }
        report.add(Judge.holds("\(name): instruction kept", kept && differing.first?.offset != 0 && differing.count * 10 <= forced.count,
                               note: (kept ? "\(prompt.instruction) rows of \(prompt.ids.count) taken back" : "NOT KEPT")
                               + ", \(forced.count - differing.count) of \(forced.count) tokens those of the prompt read whole"
                               + differing.map { "; step \($0.offset): \($0.element.0), whole \($0.element.1)" }.joined()))
    }

    /// **The decoding, free**: greedy, it writes the tokens its own teacher-forced logits pick, the first and nine in ten
    /// at least; `forced` the picks teacher-forced on `reference`, reused where it wrote the reference's tokens.
    static func decoding(_ name: String, writer: GraphWriter, prompt: GraphWriter.Prompt, reference tokens: [Int], forced: [Int], report: Report,
                         started: Date) async throws {
        let stops = writer.stops
        var written: [Int] = []
        try await writer.write(prompt, steps: tokens.count) { _, row in
            let token = GraphWriter.greedy(row)
            written.append(token)
            return stops.contains(token) ? nil : token
        }
        print(String(format: "  %@: %d tokens decoded in %.1f s", name, written.count, Date().timeIntervalSince(started)))
        print("    « \(try Tokenizer(directory: writer.tokenizer).decode(written.filter { !stops.contains($0) })) »")
        guard !written.isEmpty else { report.add(Judge.holds("\(name): decoding", false, note: "no token")); return }
        // Its own teacher-forced picks: those of the reference's tokens where it wrote them, else its own forced again.
        let own = Array(tokens.prefix(written.count)) == written ? Array(forced.prefix(written.count))
            : try await Self.forced(writer, prompt, answer: written).picks
        let differing = zip(own, written).enumerated().filter { $0.element.0 != $0.element.1 }.map(\.offset)
        report.add(Judge.holds("\(name): decoding", differing.first != 0 && differing.count * 10 <= written.count,
                               note: "\(written.count - differing.count) of \(written.count) tokens its teacher-forced logits'"
                               + (differing.isEmpty ? "" : " (differ at \(differing))")
                               + (written == tokens ? "; the reference's answer" : "")))
    }

    static func named(_ file: String, _ name: String) -> String { file.replacingOccurrences(of: "{case}", with: name) }

    static func check(_ name: String, check: ModelManifest.WriterCheck, writer: GraphWriter, invocation: Invocation, report: Report) async throws {
        let stem = named(check.reference, name)
        let goldens = try invocation.goldens.open(stem + ".safetensors")
        let half = try invocation.goldens.half(named(check.half.file, name), script: named(check.half.oracle, name))
        let info = try invocation.goldens.manifest(stem)
        let texts: [String: String?] = ["system": info["system"] as? String, "prompt": info["prompt"] as? String,
                                        "rewrite_plain": info["rewrite_plain"] as? String, "describe": info["describe"] as? String]
        let expected: [String: String?] = ["system": name == "system" ? system : nil, "prompt": name == "describe" ? nil : prompt,
                                           "rewrite_plain": name == "plain" ? rewritePlain : nil, "describe": name == "describe" ? describe : nil]
        report.add(Judge.holds("\(name): instructions", info["case"] as? String == name && texts == expected, note: "the oracle's texts are the stage's"))
        guard let reference = goldens.int32("generated"), let logits = goldens.float32("logits"), let witness = half.float32("logits") else {
            throw Skip("\(stem): generated or logits missing")
        }
        let tokens = reference.map(Int.init), steps = tokens.count
        guard steps > 0, logits.count % steps == 0, witness.count == logits.count else { throw Skip("\(stem): shapes") }
        let vocabulary = logits.count / steps

        // ── the picture, as the processor lays it out ──
        var pictures: [Qwen3VLImages.Pixels] = []
        if name == "describe" {
            guard let file = info["picture"] as? String else { throw Skip("\(stem): picture missing") }
            let pixels = try Qwen3VLImages.pixels(try Qwen3VLImages.RGB8(contentsOf: try invocation.goldens.input(file)))
            guard let values = goldens.float32("pixel_values"), let grid = goldens.int32("image_grid_thw") else {
                throw Skip("\(stem): pixel_values or image_grid_thw missing")
            }
            report.add(Judge.integers("\(name): grid", [1, pixels.gridHeight, pixels.gridWidth], grid))
            report.add(Judge.identical("\(name): patches", Array(pixels.values), values))
            guard report.measures.allSatisfy(\.passed) else { return }
            pictures = [pixels]
        }

        // ── the prompt ──
        let user = name == "plain" ? rewritePlain + prompt : name == "describe" ? describe : prompt
        let asked = try writer.prompt(system: name == "system" ? system : nil, user: user, pictures: pictures)
        report.add(Judge.integers("\(name): ids", asked.ids, goldens.int32("ids")))
        guard report.measures.allSatisfy(\.passed) else { return }

        // ── the logits and the picks, teacher-forced ──
        let started = Date()
        let forced = try await Self.forced(writer, asked, answer: tokens)
        print(String(format: "  %@: %d prompt + %d tokens teacher-forced in %.1f s", name, asked.ids.count, steps, Date().timeIntervalSince(started)))
        report.add(Judge.boundary("\(name): logits", engine: forced.logits, oracle: logits, half: Array(witness), columns: vocabulary))
        var others: [String] = [], faults: [String] = []
        for step in 0..<steps where forced.picks[step] != tokens[step] {
            let row = UnsafeBufferPointer(rebasing: witness[(step * vocabulary)..<((step + 1) * vocabulary)])
            let theirs = row.indices.max { row[$0] < row[$1] || (row[$0] == row[$1] && $0 > $1) }.map { $0 - row.startIndex } ?? -1
            let line = "step \(step): ours \(forced.picks[step]), fp32 \(tokens[step]), bf16 \(theirs)"
            if forced.picks[step] == theirs { others.append(line) } else { faults.append(line) }
        }
        report.add(Judge.holds("\(name): tokens", faults.isEmpty,
                               note: "\(steps - others.count - faults.count) of \(steps) the fp32 reference's"
                               + (others.isEmpty ? "" : "; the bf16 reference's: " + others.joined(separator: " | "))
                               + (faults.isEmpty ? "" : "; FAULTS: " + faults.joined(separator: " | "))))

        if name == "system" { try await kept(name, writer: writer, prompt: asked, answer: tokens, forced: forced.picks, report: report) }

        // ── the decoding, free ──
        try await decoding(name, writer: writer, prompt: asked, reference: tokens, forced: forced.picks, report: report, started: Date())
    }
}
