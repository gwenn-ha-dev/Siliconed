import Foundation
import Metal
import SiliCore
import Synchronization

/// **A model's text encoder made to write, from its manifest** (`ModelManifest.Writer.Language`) and its published
/// generation (`PublishedGeneration`): the conversation's identifiers by its template, then the prompt's program once on a
/// stage of its own (the last row's logits, each layer's keys and values), then the decoding step on another, its keys
/// and values held by the engine (`GraphState`), one token a run. Nothing in it names a model.
///
///     prefill   input_ids [1, n], cos, sin [1, n, d]     →  logits of the last row, k<i>, v<i> [.., n, ..]
///     decode    input_ids [1, n], cos, sin at the count  →  logits of the last row, k<i>, v<i> of the rows, appended to those held
///
/// **An instruction kept** (`WriterInstructions`) by the writing before: no first stage; the decoding step's reads what
/// follows it 64 rows a run (`reader`), then writes. The prompt read so whole, its weights read once, a plan began 0.1 s sooner on
/// the M5 Pro and took twice as long on an M1 Pro of 16 GB (`GraphState.readers`).
///
/// The rotation is the text's: each position the same on RoPE's three axes, its table as the language model computes
/// it in f32 (`Qwen3VLImages.rotaryTable`).
///
/// **With pictures** (a picture described): the conversation lays each ahead of the user's text, its token repeated
/// once a merged row (`PublishedGeneration.Conversation.Pictures`); each picture goes through the vision tower
/// (`GraphVision`, stages of its own let go before the prompt's), then the prompt's `pictured` program reads, beside
/// the identifiers, the tower's rows at their slots and the rotation on three axes (`Qwen3VLSequence`). The answer's
/// positions then run on from the largest of the prompt's, one a token (`get_rope_index`'s `rope_deltas`).
package struct GraphWriter: Sendable {
    package let language: ModelManifest.Writer.Language
    package let generation: PublishedGeneration
    /// The model's text, its vision tower where it reads pictures.
    package let text: ModelManifest.Text?
    /// The tokenizer's folder, the text encoder's file (or the index of its shards).
    package let tokenizer: String, encoder: String
    /// The file its vision tower's weights lie in: the encoder's, or another's for a language half (`Library.tower`).
    package let tower: String

    package init(_ manifest: ModelManifest, tokenizer: String, encoder: String, tower: String? = nil) throws {
        guard let language = manifest.writer.language else { throw ProgramError("\(manifest.family)'s text encoder does not write") }
        (self.language, self.tokenizer, self.encoder, self.tower, text) = (language, tokenizer, encoder, tower ?? encoder, manifest.text)
        generation = try PublishedGeneration.named(manifest.pipeline)
    }

    /// **A writing's prompt**: its identifiers, the rows that are a picture's, the pictures as the processor lays them out.
    package struct Prompt {
        package let ids: [Int]
        package let slots: [Bool]
        package let pictures: [Qwen3VLImages.Pixels]
        /// The rows ahead of the user's text, the same whatever it says: the system turn and the user's opening.
        package var instruction = 0
    }

    /// **The conversation's prompt**: the template's text around `system` (none, no system turn) and `user`, the
    /// assistant's opening last, refused past the capacity; `pictures` ahead of the user's text, each one's token repeated once
    /// a merged row of its grid (the tower's merge), named before it under `citation`.
    package func prompt(system: String?, user: String, pictures: [Qwen3VLImages.Pixels] = [], citation: ImageCitation? = nil) throws -> Prompt {
        if !pictures.isEmpty { try vision.admit(pictures.map { ($0.gridHeight, $0.gridWidth) }) }
        let text = try generation.conversation.text(system: system, user: user, pictures: pictures.count, citation: citation)
        let tokenizer = try Tokenizer(directory: tokenizer)
        let (ids, slots): ([Int], [Bool])
        if let laid = generation.conversation.pictures, !pictures.isEmpty {
            let merge = try vision.merge
            (ids, slots) = try tokenizer.encode(text, expanding: laid.repeated, rows: pictures.map { $0.patches / (merge * merge) })
        } else {
            ids = tokenizer.encode(text)
            slots = [Bool](repeating: false, count: ids.count)
        }
        guard ids.count < language.capacity else { throw EngineError.textTooLong(rows: ids.count, max: language.capacity - 1) }
        guard system != nil, pictures.isEmpty else { return Prompt(ids: ids, slots: slots, pictures: pictures) }
        let bare = tokenizer.encode(try generation.conversation.text(system: system, user: "", pictures: 0, citation: citation))
        return Prompt(ids: ids, slots: slots, pictures: [], instruction: zip(ids, bare).prefix { $0 == $1 }.count)
    }

    /// **The vision tower** the pictures go through: the text's (`ModelManifest.Text.Vision`), its weights in the encoder's file or beside it (`tower`).
    package var vision: GraphVision {
        get throws {
            guard let graph = text?.vision?.graph else { throw ProgramError("this writer reads no picture") }
            return try GraphVision(graph, encoder: tower)
        }
    }

    /// The tokens that stop a writing.
    package var stops: Set<Int> { Set(generation.stops) }

    func file() throws -> SafeTensors { try .coded(encoder) }

    /// **The rotation's cos and sin at `positions`**, `[1, n, width]` each, the text's: one position on the three axes.
    func rotation(_ positions: Range<Int>, width: Int) -> (cos: HostTensor, sin: HostTensor) {
        let t = Qwen3VLImages.rotaryTable(positions.map { ($0, $0, $0) }, headDim: width, theta: language.theta)
        return (HostTensor(shape: [1, positions.count, width], floats: t.cos), HostTensor(shape: [1, positions.count, width], floats: t.sin))
    }

    /// **A writing of `prompt`, `steps` tokens at most**, its pictures through the tower first: at each step `next` is
    /// handed the step and its logits (the prompt's last row's, then each token's), and answers the token fed next, nil to
    /// stop; the step past the last is never run. The tokens fed, in order. `keeping`: its instruction, once
    /// read, held for the next writing under it (`WriterInstructions`).
    @discardableResult
    package func write(_ prompt: Prompt, steps: Int, keeping: Bool = false, next: (Int, [Float]) throws -> Int?) async throws -> [Int] {
        // The instructions kept are its own: a layer's weights more would cost the next writing the reading of one.
        try await Spare.$serves.withValue(true) { try await written(prompt, steps: steps, keeping: keeping, next: next) }
    }

    private func written(_ prompt: Prompt, steps: Int, keeping: Bool, next: (Int, [Float]) throws -> Int?) async throws -> [Int] {
        guard let device = MTLCreateSystemDefaultDevice() else { throw ProgramError("no Metal device") }
        guard steps > 0 else { return [] }
        let ids = prompt.ids, n = ids.count
        guard n + steps - 1 <= language.capacity else {
            throw EngineError.textTooLong(rows: n + steps - 1, max: language.capacity)
        }
        let file = try file()

        let pictured = !prompt.pictures.isEmpty, instruction = min(prompt.instruction, n - 1)
        let key = try key(prompt)
        // Taken, not lent: beside its rows on the stage, the copy would hold the room of a layer's weights the whole answer.
        var kept = instruction > 0 ? WriterInstructions.taken(key) : nil
        let resumed = kept != nil
        // Stopped before they lay on the stage: put back.
        defer {
            if let kept {
                SiliCore.Stage.shift(by: -kept.bytes)
                WriterInstructions.keep(key, bytes: kept.bytes) { kept }
            }
        }

        // The prompt: its program once, on a stage let go before the step's opens, the pictures' tower before it; nothing to run
        // where its instruction was kept.
        var offset = 0  // the answer's position less its row: past pictures, the positions run on from the largest
        var first: [String: [Float]]?
        if !resumed {
            let program = pictured ? language.pictured : language.prefill
            let prefill = try GraphTraced(try PublishedGraph.named(program), sizes: ["tokens": n], files: [file])
            let width = try prefill.shape("cos").last!
            var given = ["input_ids": Self.identifiers(ids[...])]
            if pictured {
                let vision = try vision, merge = try vision.merge
                let grids = prompt.pictures.map { (height: $0.gridHeight, width: $0.gridWidth) }
                let positions = try Qwen3VLImages.rotaryPositions(slots: prompt.slots, grids: grids, merge: merge)
                offset = (positions.map { max($0.0, $0.1, $0.2) }.max() ?? -1) + 1 - n
                let rows = try await vision.rows(prompt.pictures)
                guard let read = try Qwen3VLSequence.sequence(slots: prompt.slots, pictures: prompt.pictures, rows: rows, headDim: width,
                                                               theta: language.theta, merge: merge) else { throw ProgramError("no picture read") }
                for (name, t) in read.given(length: n, width: try prefill.shape("pictures").last!) {
                    given[name] = HostTensor(shape: t.shape, floats: t.floats)
                }
            } else {
                let r = rotation(0..<n, width: width)
                (given["cos"], given["sin"]) = (r.cos, r.sin)
            }
            first = try await run(prefill, given: given, file: file, device: device)
        }
        var fed: [Int] = [], token = ids[n - 1], step = 0
        if !resumed {
            guard let logits = first?["logits"], let picked = try next(0, logits) else { return fed }
            fed.append(picked)
            (token, step) = (picked, 1)
            guard steps > 1 else { return fed }
        }

        // The answer: the step on the keys and values the engine holds, the prompt's given whole, or the instruction's as kept and
        // the request read after them.
        let capacity = Self.capacity(n + steps - 1, most: language.capacity), graph = try PublishedGraph.named(language.decode)
        var decode = try GraphTraced(graph, sizes: ["tokens": 1, "capacity": capacity], files: [file])
        if decode.rotated { decode.oneRow = try await OneRowProduct.measured() }
        let width = try decode.shape("cos").last!
        let readers = try !resumed ? [] : [GraphTraced(graph, sizes: ["tokens": Self.reader, "capacity": capacity], files: [file])]
        let state = try GraphState(decode, counter: language.counter, readers: readers)
        let stage = try await SiliCore.Stage.open(device, try state.declaration(language.decode), files: [file], budget: MemoryBudget.machineCeiling())
        defer { await stage.close() }
        let session = state.session(on: stage)
        // Copied at the answer's end, where its 280 MB take nothing from the weights the answer reads.
        defer {
            if keeping || resumed, instruction > 0, session.count >= instruction {
                WriterInstructions.keep(key, bytes: session.bytes(instruction)) { session.kept(instruction) }
            }
        }
        if let bytes = kept?.bytes {
            // The request but its last token by the reader; the last by the step, which gives its logits.
            try session.start(kept!)
            kept = nil
            Memory.returnFreed()
            SiliCore.Stage.shift(by: -bytes)
            try await read(ids[instruction..<(n - 1)], session, file: file, width: width)
        } else {
            try session.start(first?.filter { name, _ in state.held.contains { $0.name == name } } ?? [:], rows: n)
            // Let go once they lie on the stage: the assistant's prompt is 580 MB in f32, the room of three layers' weights.
            first = nil
            Memory.returnFreed()
        }
        while step < steps {
            let r = rotation((session.count + offset)..<(session.count + offset + 1), width: width)
            let out = try await session.run(given: ["input_ids": Self.identifiers([token]), "cos": r.cos, "sin": r.sin], files: [file])
            guard let logits = out["logits"], let picked = try next(step, logits) else { break }
            fed.append(picked)
            (token, step) = (picked, step + 1)
        }
        return fed
    }

    /// **The rows a request is read by at a time**: most are read in one or two runs; what more rows cost, `GraphState.readers`.
    package static let reader = 64

    /// The key its instruction is kept under; whether it is.
    private func key(_ prompt: Prompt) throws -> String {
        try WriterInstructions.key(encoder: encoder, graph: language.prefill, ids: prompt.ids[..<min(prompt.instruction, prompt.ids.count - 1)])
    }
    package func keeps(_ prompt: Prompt) throws -> Bool { try prompt.instruction > 0 && Spare.holds(key(prompt)) }

    /// **`ids` read after what `session` holds**, by its reader.
    func read(_ ids: ArraySlice<Int>, _ session: GraphState.Session, file: SafeTensors, width: Int) async throws {
        guard let reader = session.state.readers.first else { throw ProgramError("a writer of no reader") }
        var left = ids
        while !left.isEmpty {
            let rows = min(reader.rows, left.count), r = rotation(session.count..<(session.count + reader.rows), width: width)
            let padded = left.prefix(rows) + [Int](repeating: 0, count: reader.rows - rows)
            try await session.read(reader, rows: rows, given: ["input_ids": Self.identifiers(padded), "cos": r.cos, "sin": r.sin], files: [file])
            left = left.dropFirst(rows)
        }
    }

    static func identifiers(_ ids: ArraySlice<Int>) -> HostTensor { HostTensor(element: "int32", shape: [1, ids.count], real: ids.map(Double.init)) }

    /// **The rows a writing's keys and values are held at**: `rows` brought up to a multiple of 512, from 1 024, at most `most`. Each
    /// token's attention joins its row to the held ones and reads them whole, the empty ones too: a token's 36 take 9.2 ms at 1 024
    /// rows, 11.9 at 2 560, 13.6 at 4 096 (M5 Pro); one capacity a size would compile the step at every prompt.
    package static func capacity(_ rows: Int, most: Int) -> Int { min(max(1024, (rows + 511) / 512 * 512), most) }

    /// **`traced` once over `given`**, on a stage of its own let go before returning.
    func run(_ traced: GraphTraced, given: [String: HostTensor], file: SafeTensors, device: MTLDevice) async throws -> [String: [Float]] {
        let stage = try await SiliCore.Stage.open(device, try traced.declaration(traced.graph.name), files: [file], budget: MemoryBudget.machineCeiling())
        defer { await stage.close() }
        return try await traced.run(stage, given: given, files: [file])
    }

    /// **The greedy pick**: the highest score, the first of equals (`argmax`).
    package static func greedy(_ logits: [Float]) -> Int {
        var best = 0
        for i in logits.indices where logits[i] > logits[best] { best = i }
        return best
    }
}

/// **The instructions read, their keys and values kept in the process**: the assistant's is some 1 900 tokens, the same at every
/// request until the installed models change. In memory alone, the last two, 280 MB for the assistant's; the first thing a render
/// lets go where it needs their room (`Spare`). An instruction holds nothing of what the user wrote (`GraphWriter.Prompt.instruction`).
enum WriterInstructions {
    /// What an instruction read depends on: the encoder's file, by what tells another put in its place, the program, the tokens.
    static func key(encoder path: String, graph: String, ids: ArraySlice<Int>) throws -> String {
        let file = try URL(fileURLWithPath: path).resolvingSymlinksInPath().resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
        return "\(path) \(file.fileSize ?? 0) \(file.contentModificationDate?.timeIntervalSince1970 ?? 0) \(graph) \(ids.map(String.init).joined(separator: ","))"
    }

    /// Its caller's from now on: put back by `keep`.
    static func taken(_ key: String) -> GraphState.Kept? { Spare.take(key) }

    static func keep(_ key: String, bytes: Int, _ rows: () -> GraphState.Kept) { Spare.keep(key, bytes: bytes, most: 2, rows) }
}
