// **A gesture of the writer, whoever asks for it**: « Rewrite » and « Describe » in the line, `silicontrol rewrite` and `describe`. The same service
// (`EngineWorker.write`), the same instructions (`PromptWriterInstructions`), the same refusals.
//
// - **On the Mac the window follows**, its writer (`Order.link`): the instructions and the finishing of the text stay here, the call
//   crosses (`MirrorLink.write`), and that Mac runs it as its own gesture (`lend`).
// - **One at a time, and the render goes first**: refused while an image renders or waits on this Mac; a render asked meanwhile waits
//   for the gesture, the engine running one call at a time.
// - **Another program's render is waited for**, as a render of the queue waits for it (`AppState.executeWhenFree`): said by `.waiting`.
// - **Incognito**: the text is handed to who asked, and kept nowhere here.
// - **Cancelling the task stops the writing**: the stream's end cancels the worker's call.

import Foundation
import SiliconedKit

/// **Why the writer does not write, or wrote nothing**: `code` for the terminal, the sentence for both.
struct WriterRefusal: Error {
    let code: String, problem: Problem
    var help: String?

    private init(code: String, problem: Problem, help: String? = nil) { (self.code, self.problem, self.help) = (code, problem, help) }
    init(_ code: String, _ sentence: String, help: String? = nil, detail: String? = nil) {
        var problem = Problem(sentence)
        problem.detail = detail
        self.init(code: code, problem: problem, help: help)
    }

    init(_ error: any Error) {
        switch error {
        case let e as WriterRefusal: self = e
        case let PromptWriter.Failure.promptTooLong(tokens, limit):
            self.init("prompt_too_long", String(localized: "This text is too long for the writer: \(tokens) tokens, at most \(limit)."))
        case PromptWriter.Failure.notInstalled: self = .absent
        case is CancellationError: self = .cancelled
        case let e as EngineError: self.init(code: e.code, problem: Problem(e))
        default: self.init("writer_failed", error.localizedDescription)
        }
    }

    static var absent: Self { .init("writer_absent", String(localized: "No writer is installed yet."), help: "silicontrol install writer") }
    static func absent(on mac: String?) -> Self {
        mac.map { .init("writer_absent", String(localized: "No writer is installed on “\($0)”."), help: "silicontrol install writer") } ?? .absent
    }
    static func link(_ why: String) -> Self { .init("link", why) }
    /// What the Mac whose writer writes said.
    init(_ f: RemoteWriting.Failure, on mac: String) {
        switch f {
        case .absent: self = .absent(on: mac)
        case .busy: self = .busy
        case .writerBusy: self.init("writer_busy", String(localized: "The writer of “\(mac)” is writing something else."), help: "silicontrol wait, then retry")
        case .writer(let e): self.init(e)
        case .engine(let e): self.init(e)
        case .refused(let r): self.init(code: "refused", problem: Problem(RemoteRefusal.app(r)))
        }
    }
    static var busy: Self {
        .init("busy", String(localized: "An image is rendering or waiting: the writer writes once it is done."), help: "silicontrol wait, then retry")
    }
    static var cancelled: Self { .init("cancelled", String(localized: "Cancelled.")) }
    static var nothing: Self { .init("writer_failed", String(localized: "The writer wrote nothing.")) }
}

@MainActor @Observable
final class WriterGesture {
    static let shared = WriterGesture()

    /// What the writer is given.
    struct Order {
        var gesture = PromptWriterInstructions.Gesture.rewrite
        let family: Family
        /// Rewrite's text.
        var text: String?
        /// Describe's image, its bytes as they are.
        var image: Data?
        /// The same, still to be read: its bytes are, off the main thread.
        var picture: ReferenceImage?
        /// The images the text edits: a family that writes its edits out has its writer see them, the text their instruction.
        var editing: [InputImage] = []
        /// The image a render starts from, that its prompt is written with in view.
        var starting: InputImage?
        /// The assistant's system prompt: the text is what is wanted, and the answer a plan (`Assistant`).
        var planning: String?
        /// What that answer is held to as it is written.
        var form: AnswerForm?
        let library: Library
        /// The Mac whose writer writes; nil, this one's.
        var link: MirrorLink?
        /// A video's length, when it is not the shortest: the instruction bounds its shots by it.
        var length: VideoLength?
    }
    struct Written { let text: String, tokens: Int }
    typealias Events = AsyncThrowingStream<PromptWriter.Event, Error>

    private static let editsKey = "writerInstructions", wishesKey = "assistantWishes", assistantKey = "assistantInstructions", notesKey = "loraNotes"
    /// **The user's instructions** (Settings › Writer, `silicontrol instructions`): what is sent, whoever asks, a render's short prompt too.
    var edits = PromptWriterInstructions.Edits(UserDefaults.standard.dictionary(forKey: WriterGesture.editsKey) as? [String: String] ?? [:]) {
        didSet { UserDefaults.standard.set(edits.texts, forKey: Self.editsKey) }
    }
    /// The assistant's own, a text a pass.
    var assistant = Assistant.Instructions(UserDefaults.standard.dictionary(forKey: WriterGesture.assistantKey) as? [String: String] ?? [:]) {
        didSet { UserDefaults.standard.set(assistant.texts, forKey: Self.assistantKey) }
    }
    /// What they want of every request to the assistant, at most `Assistant.mostWishes` characters.
    var wishes = UserDefaults.standard.string(forKey: WriterGesture.wishesKey) ?? "" {
        didSet { UserDefaults.standard.set(wishes, forKey: Self.wishesKey) }
    }
    /// What each LoRA does, in the user's words, by its file's name without its extension (`LoRACard.rawName`), for the assistant.
    private(set) var loraNotes = UserDefaults.standard.dictionary(forKey: WriterGesture.notesKey) as? [String: String] ?? [:] {
        didSet { UserDefaults.standard.set(loraNotes, forKey: Self.notesKey) }
    }

    /// Kept as typed, its spaces too: trimmed as it is typed, no second word could be begun. `Assistant.note` trims what is told.
    func setNote(_ text: String, of rawName: String) {
        let line = String(text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).joined(separator: " ").prefix(Assistant.mostNote))
        loraNotes[rawName] = line.isEmpty ? nil : line
    }

    /// The phrases of `loras`, by the name the assistant is told.
    func notes(of loras: [LoRACard]) -> [String: String] {
        Dictionary(loras.compactMap { l in loraNotes[l.rawName].map { (l.name, $0) } }, uniquingKeysWith: { a, _ in a })
    }

    /// A gesture is under way.
    private(set) var running = false
    /// The engine's process; a test's own writer in its place.
    @ObservationIgnored var write: (Order, [ImageRGB], String) -> Events = { order, pictures, instruction in
        EngineWorker.shared.write(rewrite: order.text, plan: order.planning == nil ? nil : order.text, form: order.form, describe: order.image, edit: pictures, citation: order.family.traits.manifest.textFormat.citation,
                                  instruction: instruction, library: order.library)
    }

    /// The lock waited for; a test's own in its place.
    @ObservationIgnored var lock = RenderLock.machine

    /// Why a gesture cannot begin now where `app` renders: this Mac, or the one it follows.
    func refusal(_ app: AppState) -> WriterRefusal? {
        // The queue held between two images is held for the writer.
        if app.inProgress || app.busy && app.queueHolds == 0 || app.mirror != nil && app.othersQueued > 0 { return .busy }
        return running ? .init("writer_busy", String(localized: "Another Rewrite or Describe is under way."), help: "silicontrol wait, then retry") : nil
    }

    /// **The gesture itself**, begun once `refusal` said nothing: `heard` has its events as they come, the task its whole text — or a
    /// `WriterRefusal`.
    func begin(_ order: Order, heard: @escaping @MainActor (PromptWriter.Event) -> Void) -> Task<Written, Error> {
        running = true
        return Task { @MainActor [self] in
            defer { running = false }
            do {
                let edit = order.gesture == .rewrite && !order.editing.isEmpty ? edits.sent(order.family, .edit) : nil
                let edited = order.starting.map { [$0.shown] } ?? (edit == nil ? [] : order.editing.map(\.shown))
                let starting = order.starting == nil ? nil : edits.starting(order.family)
                var order = order
                // Rewritten once already: the publisher's first line is put back at the end, not given to the writer.
                if starting != nil { order.text = order.text.map { PromptWriterInstructions.unopened($0, for: order.family) } }
                let instruction = order.planning ?? order.family.traits.instruction(
                    starting ?? edit ?? edits.sent(order.family, .init(order.gesture)) ?? "", for: order.length)
                let events = if let link = order.link { try link.write(order, pictures: edited, instruction: instruction) }
                    else { try await here(order, edited, instruction) }
                for try await event in events {
                    switch event {
                    case .waiting, .loading, .text: heard(event)
                    case let .finished(text, tokens):
                        var text = text.trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !text.isEmpty else { throw WriterRefusal.nothing }
                        if order.gesture == .rewrite, order.planning == nil, edit == nil, let asked = order.text {
                            text = PromptWriterInstructions.finished(text, asked: asked, for: order.family)
                        }
                        return Written(text: starting == nil ? text : PromptWriterInstructions.opened(text, for: order.family), tokens: tokens)
                    case .cancelled: throw WriterRefusal.cancelled
                    }
                }
                throw Task.isCancelled ? WriterRefusal.cancelled : .nothing
            } catch {
                throw WriterRefusal(error)
            }
        }
    }

    /// This Mac's writer, its pictures decoded as the render decodes them, off the main thread.
    private func here(_ order: Order, _ pictures: [ReferenceImage], _ instruction: String) async throws -> Events {
        var order = order
        let seen = try await Task.detached(priority: .userInitiated) { try pictures.map { try $0.imageRGB() } }.value
        if let picture = order.picture { order.image = try await Task.detached(priority: .userInitiated) { try picture.fileBytes() }.value }
        try Task.checkCancellation()
        return whenFree { [write, order] in write(order, seen, instruction) }
    }

    /// **`begin`'s events, begun again once the machine is free**: the writer takes the lock a render does, and is refused before it writes
    /// anything while another program holds it. The stream dropped ends the wait.
    private func whenFree(_ begin: @escaping @MainActor () -> Events) -> Events {
        let (stream, continuation) = Events.makeStream()
        let lock = lock
        let task = Task { @MainActor in
            do {
                while true {
                    do {
                        for try await event in begin() { continuation.yield(event) }
                        return continuation.finish()
                    } catch let e as EngineError where e == .renderAlreadyRunning {
                        continuation.yield(.waiting)
                        try await RenderLock.released(lock)
                    }
                }
            } catch { continuation.finish(throwing: error) }
        }
        continuation.onTermination = { _ in task.cancel() }
        return stream
    }

    /// **This Mac's writer for another Mac's gesture**, begun once `refusal` said nothing: what was asked is given as it came, `heard` has the
    /// events before the last, which is returned.
    func lend(_ order: Order, pictures: [ReferenceImage], instruction: String,
              heard: @MainActor (PromptWriter.Event) -> Void) async throws -> PromptWriter.Event {
        running = true
        defer { running = false }
        for try await event in try await here(order, pictures, instruction) {
            switch event {
            case .waiting, .loading, .text: heard(event)
            case .finished, .cancelled: return event
            }
        }
        return .cancelled
    }
}
