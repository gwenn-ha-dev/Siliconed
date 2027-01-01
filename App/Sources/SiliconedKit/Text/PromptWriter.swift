import Foundation
import SiliCore

/// **The prompt writer**: a prompt in, a prompt out, written by an installed text encoder made to write, from its
/// manifest (`GraphWriter`). Rewrite turns a text into another following an instruction (the system turn); Describe turns
/// a picture into a prompt; an edit writes a short instruction out with the pictures it edits in view.
///
///     write(request) ─▶ AsyncThrowingStream<Event>
///         prompt (template, tokenizer, picture) ─ past what the writer holds? `Failure.promptTooLong`
///         `.loading(0)` ─ the prompt's stage, then the step's, each planned under B (none fits: `EngineError.insufficientMemory`)
///         `.loading(1)` at the first token ─ each token's bytes ─ `UTF8Stream` ─ `.text(so far)` ─ `.finished(text, tokens)`
///     cancel()    the run in flight stops at its next token, the runs waiting before they start: `.cancelled`
///
/// What its use asks of it, and what a caller would get wrong:
///
///   - **It never runs during a render, and the engine sees to it.** A run takes the engine's turn (`Engine.inTurn`) and
///     holds the machine's render lock (`RenderLock.machine`): the exclusion with a render, in this process and in any
///     other, is not a convention of the app.
///   - **One thing at a time**: a run waits for the one before it for the engine's turn.
///   - **The weights go back at the end of every run**: the stages are the run's, let go with it.
///   - **A cancelled stream ends with `.cancelled`, not an error**; a consumer that stops reading cancels the run.
///   - **The text is cumulative**, and never ends inside a character (`UTF8Stream`).
///   - **Greedy under a presence penalty** (`Limits.presence`), whatever the published generation samples with: the same
///     text for the same request. The traced generation's own sampling is the rewriter's of the image model it ships with,
///     not ours: this writer writes under our instructions for every family.
///   - **A loop is cut** (`RepetitionGuard`): an exact cycle of the last tokens ends the run, the text keeping one turn of it.
package final class PromptWriter: @unchecked Sendable {
    package enum Request: Sendable {
        /// `instruction` is the system turn (empty: none); `text` the user turn.
        case rewrite(text: String, instruction: String)
        /// The assistant's request, answered with a plan in JSON (`Assistant`): **greedy with no presence penalty**, whose keys and
        /// brackets have to come back at every step. `form`: what the answer is held to as it is written.
        case plan(text: String, instruction: String, form: AnswerForm? = nil)
        /// `instruction` is the system turn (empty: none); the user turn is the picture, then `ask` if any.
        case describe(image: Qwen3VLImages.RGB8, instruction: String, ask: String = "")
        /// An edit's instruction written out with its references in view, in their order, each named by `citation` as the
        /// image model's text names them: the references (at most `PromptWriterImage.maxPixels` between them), then `text`.
        case edit(text: String, references: [ImageRGB], instruction: String, citation: ImageCitation)
    }

    package enum Event: Sendable, Equatable, Codable {
        /// Another program renders on this Mac: the writer begins once it is done. Said by the app that waits (`WriterGesture`), never here.
        case waiting
        /// The weights being brought in, 0…1 (once a run).
        case loading(Double)
        /// The text so far (cumulative).
        case text(String)
        /// The whole answer, and the tokens it took (the stop token not counted).
        case finished(text: String, tokens: Int)
        case cancelled
    }

    package enum Failure: Error, CustomStringConvertible, Equatable, Codable {
        case notInstalled
        case promptTooLong(tokens: Int, limit: Int)

        package var description: String {
            switch self {
            case .notInstalled: return "the writer is not installed"
            case let .promptTooLong(tokens, limit): return "the prompt is \(tokens) tokens, the writer reads at most \(limit)"
            }
        }
    }

    package struct Limits: Sendable, Equatable {
        /// The tokens the answer may take.
        package var newTokens = 768
        /// **The presence penalty**: every token already written has its logit lowered by it before the pick, as vLLM's
        /// `presence_penalty` does over the output. Qwen's for Qwen3-VL-8B (its README, "Generation Hyperparameters", VL:
        /// 1.5). Greedy alone, a rewrite for MiniMax-H3-Image of « a 30 year old woman posing in a library » ran its last
        /// 350 words round one cycle of 170 tokens to the limit, too long a turn for the loop guard to see.
        package var presence: Float = 1.5
        package init() {}
        package init(newTokens: Int) { self.newTokens = newTokens }

        /// **A short prompt written out inside a render** (`rewrite(_:instruction:cancellation:)`): about 450 tokens, past
        /// the 200 to 260 words the instruction asks for, so that an answer that runs over is cut at its last sentence
        /// rather than carrying on.
        package static let render = Limits(newTokens: 450)
    }

    private let writer: GraphWriter
    private let limits: Limits
    private let lock = NSLock()
    /// Every run not yet finished, queued or in flight: the tokens `cancel()` reaches.
    private var pending: [ObjectIdentifier: Cancellation] = [:]

    package init(_ writer: GraphWriter, limits: Limits = .init()) {
        (self.writer, self.limits) = (writer, limits)
    }

    /// **The family whose installed encoder writes**, in `library`: the first whose manifest says its encoder writes and
    /// whose files are there.
    package static func family(in library: Library = .processWide) -> Family? {
        Family.allCases.first { (try? graph(of: $0, in: library)) != nil }
    }

    /// The writer of `library`; `nil` while no family's writer is installed.
    package convenience init?(library: Library = .processWide, limits: Limits = .init()) {
        guard let writer = Family.allCases.lazy.compactMap({ try? Self.graph(of: $0, in: library) }).first else { return nil }
        self.init(writer, limits: limits)
    }

    /// **`family`'s writer in `library`**: its encoder's file, the one the writer reads
    /// (`Library.writerEncoder`), and its text's tokenizer; thrown missing while they are not installed.
    static func graph(of family: Family, in library: Library) throws -> GraphWriter {
        let manifest = family.traits.manifest
        guard manifest.writer.language != nil, let text = manifest.text else { throw Failure.notInstalled }
        let place = library.writerEncoder(family), encoder = library.map(place)
        guard Library.exists(encoder) else { throw MissingFile(encoder, .published) }
        let tokenizer = library.map(text.tokenizers[0].at)
        guard Library.exists(tokenizer) else { throw MissingFile(tokenizer, .published) }
        return try GraphWriter(manifest, tokenizer: tokenizer, encoder: encoder, tower: library.path(library.tower(family, beside: place)))
    }

    /// Starts a run (after the one in flight, if any) and streams its events.
    package func write(_ request: Request) -> AsyncThrowingStream<Event, Error> {
        AsyncThrowingStream { continuation in
            let token = Cancellation()
            // Registered now, not when the run starts: a run still queued is cancelled too.
            let id = ObjectIdentifier(token)
            lock.withLock { pending[id] = token }
            continuation.onTermination = { _ in token.cancel() }
            Task { [self] in
                await Engine.inTurn { await writing(request, token: token, id: id, continuation) }
            }
        }
    }

    /// `write`'s run, in the engine's turn.
    private func writing(_ request: Request, token: Cancellation, id: ObjectIdentifier,
                         _ continuation: AsyncThrowingStream<Event, Error>.Continuation) async {
        defer { lock.withLock { _ = pending.removeValue(forKey: id) } }
        do {
            // The machine's lock, as a render takes it: another process rendering refuses this run by name.
            let machine = try RenderLock.acquire(RenderLock.machine) { _ in }
            defer { withExtendedLifetime(machine) {} }
            try await run(request, keeping: true, cancellation: token) { continuation.yield($0) }
            continuation.finish()
        } catch EngineError.cancelled {
            continuation.yield(.cancelled)
            continuation.finish()
        } catch let failure as Failure {
            continuation.finish(throwing: failure)
        } catch {
            continuation.finish(throwing: EngineError(error))
        }
    }

    /// **A short prompt written out inside a render** (`Engine.Stage.writing`): in the render's turn, under the machine's lock
    /// the render already holds — `write` would wait behind the render that calls it. The finished text, its loop cut as
    /// `write`'s, cut at its last sentence when the limit stopped it; its stages let go before the render's own open.
    func rewrite(_ text: String, instruction: String, cancellation: Cancellation) async throws -> String {
        try await inRender(.rewrite(text: text, instruction: instruction), cancellation: cancellation)
    }

    /// **An edit's instruction written out inside a render**, the request's references in view (`Request.edit`), as `rewrite`.
    func edit(_ text: String, references: [ImageRGB], instruction: String, citation: ImageCitation,
              cancellation: Cancellation) async throws -> String {
        try await inRender(.edit(text: text, references: references, instruction: instruction, citation: citation), cancellation: cancellation)
    }

    /// The most tokens of an answer that is not an edit's (`most`): one that has them all was cut.
    package static let mostWritten = 512

    /// **The most tokens `request`'s answer takes**: an edit's, `limits`; any other's 512 at most, above the longest a rewrite, a plan or a
    /// description is asked for (350 words): the rows are held for the longest answer, and every token pays for them.
    private func most(_ request: Request) -> Int {
        if case .edit = request { return limits.newTokens }
        return min(limits.newTokens, Self.mostWritten)
    }

    private func inRender(_ request: Request, cancellation: Cancellation) async throws -> String {
        precondition(Engine.holding, "a write outside a render's turn")
        var written = "", tokens = 0
        try await run(request, cancellation: cancellation) {
            if case .finished(let t, let n) = $0 { (written, tokens) = (t, n) }
        }
        return tokens >= most(request) ? Self.wholeSentences(written) : written
    }

    /// **A text cut at its last sentence's end** (`.`, `!` or `?`, a closing quote after it kept): an answer the limit
    /// stopped in mid-sentence. A text with no sentence's end stays whole.
    package static func wholeSentences(_ text: String) -> String {
        let closers: Set<Character> = ["\"", "'", "”", "’", ")"]
        var end: String.Index?
        var i = text.startIndex
        while i < text.endIndex {
            if ".!?".contains(text[i]) {
                var j = text.index(after: i)
                while j < text.endIndex, closers.contains(text[j]) { j = text.index(after: j) }
                if j == text.endIndex || text[j].isWhitespace { end = j }
            }
            i = text.index(after: i)
        }
        return end.map { String(text[..<$0]) } ?? text
    }

    /// Stops the run in flight at its next token, and the runs still waiting.
    package func cancel() { lock.withLock { Array(pending.values) }.forEach { $0.cancel() } }

    /// **The request's conversation**, tokenized: what `write` continues, and what says whether a request is within what
    /// the writer holds (its prompt and its answer under the step's capacity) before anything is loaded.
    package func prompt(_ request: Request) throws -> GraphWriter.Prompt {
        let (system, user, images, citation): (String?, String, [Qwen3VLImages.RGB8], ImageCitation?)
        switch request {
        case let .rewrite(text, instruction): (system, user, images, citation) = (Self.system(instruction), text, [], nil)
        case let .plan(text, instruction, _): (system, user, images, citation) = (Self.system(instruction), text, [], nil)
        case let .describe(picture, instruction, ask): (system, user, images, citation) = (Self.system(instruction), ask, [picture], nil)
        case let .edit(text, references, instruction, cited):
            // The references share the budget of one picture: an edit of several costs the picture tokens of one.
            let budget = PromptWriterImage.maxPixels / max(references.count, 1)
            (system, user, images, citation) = (Self.system(instruction), text, references.map { PromptWriterImage.rgb8(of: $0, maxPixels: budget) }, cited)
        }
        let pictures = try images.map { try Qwen3VLImages.pixels($0) }
        let limit = writer.language.capacity - most(request) + 1
        let prompt: GraphWriter.Prompt
        do {
            prompt = try writer.prompt(system: system, user: user, pictures: pictures, citation: citation)
        } catch EngineError.textTooLong(let rows, _) {
            throw Failure.promptTooLong(tokens: rows, limit: limit)
        }
        guard prompt.ids.count <= limit else { throw Failure.promptTooLong(tokens: prompt.ids.count, limit: limit) }
        return prompt
    }

    private func run(_ request: Request, keeping: Bool = false, cancellation: Cancellation, emit: @escaping (Event) -> Void) async throws {
        try cancellation.check()
        let faults = GPUFault.count
        let prompt = try prompt(request)
        let tokenizer = try Tokenizer(directory: writer.tokenizer)
        let stops = writer.stops, presence = if case .plan = request { Float(0) } else { limits.presence }
        // Every publisher asks for straight quotes around the words to draw, and the writer curls them whatever it is told. Not a plan's:
        // a straight one inside its JSON would close the string.
        let straight: (String) -> String = { text in
            if case .plan = request { return text }
            return text.replacing("“", with: "\"").replacing("”", with: "\"")
        }
        let emit: (Event) -> Void = { event in
            switch event {
            case let .text(text): emit(.text(straight(text)))
            case let .finished(text, tokens): emit(.finished(text: straight(text), tokens: tokens))
            default: emit(event)
            }
        }
        emit(.loading(0))

        // ── the decoding, streamed ──
        var table: TokenBytes?
        var stream = UTF8Stream(), text = ""
        // Every token picked, for the penalty; the identifiers written (the stop and special tokens apart), for the loop guard.
        var picked = Set<Int>(), written: [Int] = [], loop: Int?
        var reader: AnswerForm.Reader? = if case .plan(_, _, let form?) = request { .init(form) } else { nil }
        let fed = try await writer.write(prompt, steps: most(request), keeping: keeping) { step, logits in
            if step == 0 { emit(.loading(1)) }
            try cancellation.check()
            var scores = logits
            if presence != 0 { for t in picked { scores[t] -= presence } }
            if table == nil { table = tokenizer.tokenBytes(rows: logits.count) }
            let token: Int
            if let form = reader {
                // A special token's bytes are letters like others inside a string.
                for t in tokenizer.specialIdentifiers where scores.indices.contains(t) { scores[t] = -.infinity }
                guard let held = form.pick(scores, bytes: table!.bytes) else { return nil }
                token = held
                reader!.read(table!.bytes(of: token))
            } else { token = GraphWriter.greedy(scores) }
            picked.insert(token)
            if stops.contains(token) { return nil }
            guard !tokenizer.specialIdentifiers.contains(token) else { return token }
            written.append(token)
            if let keep = RepetitionGuard.cut(written) { loop = keep; return nil }
            let more = stream.push(Array(table!.bytes(of: token)))
            if !more.isEmpty { text += more; emit(.text(text)) }
            // Whole: the token that says so is not waited for.
            return reader?.ended == true ? nil : token
        }
        try cancellation.check()
        try await GPUFault.check(since: faults)
        if let loop, let table {
            // The model went round in a circle: what was shown so far shrinks to the text before the second turn.
            written.removeSubrange(loop...)
            var again = UTF8Stream()
            text = written.map { again.push(Array(table.bytes(of: $0))) }.joined() + again.finish()
            emit(.text(text))
            emit(.finished(text: text, tokens: written.count))
            return
        }
        let rest = stream.finish()
        if !rest.isEmpty { text += rest; emit(.text(text)) }
        emit(.finished(text: text, tokens: fed.count))
    }

    /// The system turn of an instruction: none for an empty one (the template writes a system turn when one is given).
    package static func system(_ instruction: String) -> String? {
        instruction.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : instruction
    }
}

/// **The writer's instructions: one system prompt per family it writes for, per gesture**, ours, or the user's in its place (`Edits`).
///
///     Rewrite   user's text ──▶ system: common rules + the family's style + output contract
///     Describe  image       ──▶ system: common rules + the family's caption style + output contract
///
/// Each family's rules are the style its publisher states for its own model, turned into short instructions for the
/// language model that writes; they live in the family's manifest (`ModelManifest.Writer`), under their sources. No
/// publisher's text is copied (their licences, and Qwen's rewriters were trained for other weights).
///
/// What a port by analogy would get wrong, and these do not:
///   - **Nothing is removed, softened, sanitized or refused**, and no rating tag is added.
///   - **Text meant to appear in the image is quoted and left as written**, in its own language.
///   - **The answer is the prompt alone**: it goes straight to the text encoder, or to the prompt's field.
///   - **What must not be written is never spelled out**: the writer copies it. The tags Anima's instruction forbade came back in ten
///     texts of ten (« 1girl, @artistname, 2024, explicit » for a lighthouse), « add no person » wrote « no people, no boats », and
///     « any wording to be drawn goes in quotes » made it invent some. The rules say what to write; a form is shown whole, filled in.
package enum PromptWriterInstructions {
    package enum Gesture: String, CaseIterable, Sendable { case rewrite, describe }

    /// The system turn for `family` and `gesture`.
    package static func instruction(for family: Family, _ gesture: Gesture) -> String {
        let style = family.traits.manifest.writer
        switch gesture {
        case .rewrite:
            return [
                "You rewrite a prompt for \(family.name): the same picture, in English, in the words this model reads best.",
                "Describe only what is in the picture, never what is absent: write no phrase beginning with \"no\" or \"without\" unless the user wrote it.",
                "Keep what the user's text says of the picture: each subject and how many, people, artists, names, explicit content, medium, style. "
                    + "Never remove, soften, sanitize, moralize or refuse. "
                    + "Its subjects are the only subjects: everything around them is ground, water, sky, walls, plants, weather and light.",
                // The job is to adapt, not to lengthen: a long prompt comes back with its repetitions and contradictions, or past what the model reads.
                "Tidy it: correct its mistakes, say each thing once, and where two details cannot both be true, keep the one the rest of the text agrees with. "
                    + "Leave out what cannot be seen: praise, orders about the quality of the work. "
                    + "A text that already shows the whole picture comes back as long or shorter; a short one is developed from what it names: "
                    + "how it looks, where it is, the light, the framing. At most \(style.words) words in all.",
                "Straight double quotes (\") hold the words the user wants written in the picture, character for character, in their own language, and nothing else.",
                style.rewrite,
                contract,
            ].joined(separator: "\n")
        case .describe:
            return [
                "You write the prompt that would recreate the attached image with \(family.name).",
                "Describe what is visible, plainly and without judgment, nudity and violence included; invent nothing that is not visible. "
                    + "Text visible in the image goes in double quotes, character for character, in its own language.",
                style.describe,
                contract,
            ].joined(separator: "\n")
        }
    }

    /// **The system turn that writes an edit's instruction out, the references in view** (`PromptWriter.Request.edit`):
    /// `nil` for a family whose manifest has no edit style. The publisher's own service does this for every edit and never
    /// sends the short instruction to the model; the pictures are cited as the family's text cites them (`ImageCitation`).
    package static func edit(for family: Family) -> String? {
        guard let style = family.traits.manifest.writer.edit else { return nil }
        let citation = family.traits.manifest.textFormat.citation
        return [
            "You write the brief of an image edit for \(family.name). You see the reference pictures, in order, each named before it (\(citation.name(1)), \(citation.name(2))…), then the user's short instruction.",
            "Keep what the instruction does not change, and everything it says: names, quoted words, explicit content. "
                + "Never remove, soften, sanitize, moralize or refuse. Change only what the instruction asks, and add nothing it does not imply. "
                + "Text meant to appear in the image stays in double quotes, character for character, in its own language.",
            style,
            contract,
        ].joined(separator: "\n")
    }

    /// **The system turn of a prompt whose render starts from a picture in view** (`PromptWriter.Request.edit`): « Rewrite »'s, and what the
    /// picture is there for. Unseen, a sketch « turned into an oil painting » became a woman the writer made up.
    /// `rewrite`, ours or the user's.
    static func starting(_ rewrite: String) -> String {
        rewrite + "\nThe attached picture is what the render starts from: its subjects, their places and its framing are the "
            + "prompt's, described as they are seen. The user's text says what becomes of them: the style, or the movement."
    }

    /// `text` as the model is to read it when its render starts from a picture: the publisher's own first line ahead (`Writer.opening`).
    package static func opened(_ text: String, for family: Family) -> String {
        guard let line = family.traits.manifest.writer.opening, !text.hasPrefix(line) else { return text }
        return line + "\n\n" + text
    }

    /// `text` without that first line.
    package static func unopened(_ text: String, for family: Family) -> String {
        guard let line = family.traits.manifest.writer.opening, text.hasPrefix(line) else { return text }
        return text.dropFirst(line.count).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// **What the writer answered to « Rewrite », as the model is to read it**: `asked` quoted back taken out, the family's fields in their form.
    package static func finished(_ text: String, asked: String, for family: Family) -> String {
        let text = unquoted(text, asked: asked)
        return family.traits.manifest.writer.fields.map { formed(text, fields: $0) } ?? text
    }

    /// `text` without the sentence that quotes the whole request back: 4 answers of 54 did, and what is in quotes is drawn in the
    /// image. A request of a few words may be the very words to draw: it stays.
    static func unquoted(_ text: String, asked: String) -> String {
        let asked = asked.trimmingCharacters(in: .whitespacesAndNewlines)
        guard asked.split(whereSeparator: \.isWhitespace).count > 5,
              let quote = text.range(of: "\"" + asked + "\"", options: .caseInsensitive) else { return text }
        func ends(_ i: String.Index) -> Bool {
            let next = text.index(after: i)
            return text[i].isNewline || ".!?".contains(text[i]) && (next == text.endIndex || text[next].isWhitespace)
        }
        let start = text[..<quote.lowerBound].indices.last(where: ends).map { text.index(after: $0) } ?? text.startIndex
        // What follows the quote is its sentence's unless a new one begins there.
        let next = text[quote.upperBound...].first { !$0.isWhitespace }
        let end = next.map { $0.isUppercase } ?? true ? quote.upperBound
            : text[quote.upperBound...].indices.first(where: ends).map { text[$0].isNewline ? $0 : text.index(after: $0) } ?? text.endIndex
        let rest = (text[..<start] + text[end...]).trimmingCharacters(in: .whitespacesAndNewlines)
        return rest.isEmpty ? text : rest
    }

    /// `text` in `fields`, in their order, one a paragraph: what comes before any is the first's, one not written says N/A. What always
    /// follows a field's name (`[Shot 1]`) is written once, there: the writer lost a bracket, or put it after the description with a time.
    static func formed(_ text: String, fields: [String]) -> String {
        let names = fields.map { String($0[...$0.firstIndex(of: ":")!]) }
        var found = names.enumerated().compactMap { i, name in text.range(of: name).map { (field: i, name: $0) } }.sorted { $0.name.lowerBound < $1.name.lowerBound }
        if !found.contains(where: { $0.field == 0 }) { found.insert((0, text.startIndex..<text.startIndex), at: 0) }
        var bodies = [String](repeating: "", count: fields.count)
        for (n, f) in found.enumerated() {
            let end = n + 1 < found.count ? found[n + 1].name.lowerBound : text.endIndex
            bodies[f.field] = text[f.name.upperBound..<end].trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return zip(fields, zip(names, bodies)).map { field, written in
            var body = written.1
            let mark = field.dropFirst(written.0.count).trimmingCharacters(in: .whitespaces)
            if !mark.isEmpty {
                let bare = NSRegularExpression.escapedPattern(for: mark.trimmingCharacters(in: ["[", "]"])), time = "(?:At [0-9:.]+,?\\s*)?"
                for pattern in ["^\\[?\(bare)\\b\\]?[\\s:.,]*\(time)", "\\[\(bare)\\]\\s*\(time)"] {
                    guard let r = body.range(of: pattern, options: .regularExpression) else { continue }
                    let after = body[r.upperBound...]
                    body = body[..<r.lowerBound] + after.prefix(1).uppercased() + after.dropFirst()
                }
            }
            return field + " " + (body.isEmpty ? "N/A" : body)
        }.joined(separator: "\n\n")
    }

    /// The instructions a user reads and changes: the two gestures', and an edit's where the family writes its edits out.
    package enum Kind: String, CaseIterable, Sendable {
        case rewrite, describe, edit
        package init(_ gesture: Gesture) { self = gesture == .rewrite ? .rewrite : .describe }
        /// Those `family` has.
        package static func of(_ family: Family) -> [Kind] { allCases.filter { ours(family, $0) != nil } }
    }

    /// Ours, whole; `nil` for an edit's where the family has none.
    package static func ours(_ family: Family, _ kind: Kind) -> String? {
        switch kind {
        case .rewrite: instruction(for: family, .rewrite)
        case .describe: instruction(for: family, .describe)
        case .edit: edit(for: family)
        }
    }

    /// **The user's own instructions, each whole in the place of ours** (Settings › Writer). One left untouched follows ours from
    /// version to version; a blank one is kept while it is typed, and ours is sent.
    package struct Edits: Equatable, Sendable {
        /// `krea2.rewrite` → its text: what the preferences keep.
        package private(set) var texts: [String: String]

        /// A text that has become ours is no longer theirs.
        package init(_ texts: [String: String] = [:]) {
            self.texts = [:]
            for family in Family.allCases { for kind in Kind.of(family) { set(texts[Self.key(family, kind)], for: family, kind) } }
        }

        private static func key(_ family: Family, _ kind: Kind) -> String { "\(family.rawValue).\(kind.rawValue)" }

        package func isEdited(_ family: Family, _ kind: Kind) -> Bool { texts[Self.key(family, kind)] != nil }

        /// What the field shows: theirs, blank included, or ours.
        package func text(_ family: Family, _ kind: Kind) -> String { texts[Self.key(family, kind)] ?? ours(family, kind) ?? "" }

        /// **What the writer is sent**; `nil` where the family has none.
        package func sent(_ family: Family, _ kind: Kind) -> String? {
            guard let ours = ours(family, kind) else { return nil }
            return texts[Self.key(family, kind)].flatMap { $0.allSatisfy(\.isWhitespace) ? nil : $0 } ?? ours
        }

        /// The same for a prompt whose render starts from a picture in view.
        package func starting(_ family: Family) -> String { PromptWriterInstructions.starting(sent(family, .rewrite) ?? "") }

        /// `nil`, or ours: ours is back.
        package mutating func set(_ text: String?, for family: Family, _ kind: Kind) {
            texts[Self.key(family, kind)] = text == ours(family, kind) ? nil : text
        }
    }

    private static let contract = "Answer with the prompt alone: no preamble, no quotes around it, no markdown, no commentary."
}

/// **A dropped image, as the writer reads it**: ImageIO's decoding, the EXIF orientation applied, then brought to
/// `smart_resize` under `maxPixels` — so that the processor's own resize (`Qwen3VLImages.pixels`, under the published
/// 16 Mpx) is the identity. An opaque image by the processor's resize (torch's bicubic, `TorchResample`), as
/// `processor(images=…, max_pixels=…)` would; one with transparency by Pillow's rule for an RGBA picture: Lanczos on the
/// premultiplied copy, then `white.paste(img, mask=A)` (compositing before resizing is what an analogy would do).
package enum PromptWriterImage {
    /// **The ceiling of a described image**: the writer's oracle's (`tools/oracle/qwen-image-2.1-writer.py`,
    /// `MAX_PIXELS`), not the published processor's 16 Mpx — there a photo gives 65 536 patches and 16 384 tokens to
    /// prefill, minutes on a small Mac with no reference to judge them; here at most 1 024.
    package static let maxPixels = 1 << 20

    package static func rgb8(from data: Data) throws(EngineError) -> Qwen3VLImages.RGB8 {
        rgb8(of: try ImageRGB(data: data, name: "image"))
    }

    /// The same for a picture already decoded (an edit's reference as the render holds it), under `maxPixels`: an edit's
    /// references share one picture's.
    package static func rgb8(of image: ImageRGB, maxPixels: Int = maxPixels) -> Qwen3VLImages.RGB8 {
        let size = Qwen3VLImages.smartResize(height: image.height, width: image.width, factor: 32, maxPixels: maxPixels)
        guard let rgba = image.rgba else {
            let bytes = image.rgba8()
            var rgb = [UInt8](repeating: 0, count: 3 * image.width * image.height)
            for p in 0..<(image.width * image.height) { for c in 0..<3 { rgb[3 * p + c] = bytes[4 * p + c] } }
            return TorchResample.bicubic(Qwen3VLImages.RGB8(bytes: rgb, width: image.width, height: image.height),
                                         width: size.width, height: size.height)
        }
        let resized = PillowAlpha.lanczos(rgba, width: image.width, height: image.height, toWidth: size.width, toHeight: size.height)
        return PillowAlpha.overWhite(resized, width: size.width, height: size.height)
    }
}
