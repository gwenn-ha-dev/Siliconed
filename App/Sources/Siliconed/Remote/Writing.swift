import Foundation

/// **The Prompt Lab's writer, lent**: a Mac that follows another one rewrites its prompt and describes its images with the
/// writer of the Mac that renders — the one that needs it most is the small Mac, whose own writer may not fit.
///
///     borrower → lender
///                  write          a text to rewrite, its `@names` already put aside (`LabInputs.MentionGuard` stays on the
///                                 borrower, as the subjects do), or an image to describe, its bytes as a blob (a message
///                                 never waits for a blob: the write is held until it comes); and the instruction the
///                                 borrower's user chose for the model and the gesture
///                  stopWriting    the borrower stopped, or left: the run ends at its next token
///     lender → borrower
///                  writing        loading · text (all of it so far) · finished · stoppedByRender · failed(code, sentence)
///
/// - **The lender decides**, as for a render: the borrower's buttons wait on what it was told (the queue there, the catalog's
///   `writes`), but the lender judges again — an image rendering there (`busy`), no writer installed (`writer_absent`), its
///   writer already writing for its window, a command or another Mac (`writer_busy`).
/// - **The render has priority where it renders**: one that starts on the lender stops the write (`stoppedByRender`), whoever
///   asked for that render.
/// - **One end per write**: `finished`, `stoppedByRender` or `failed`; what follows an end, or names a write the borrower no
///   longer waits for, is dropped (`RemoteWrites`). A cut ends every write waited for.
/// - **A failure crosses as the Prompt Lab's code and the lender's sentence**: the borrower says the codes it knows in its own
///   words, naming the lender (`busy`, `writer_absent`, `writer_busy`, `stopped`); the others carry numbers only the lender
///   has (its memory limit, the writer's length), and keep its sentence.
/// - Incognito: the text lives in the messages and the writer's run, nowhere else.
package struct RemoteWrite: Codable, Equatable, Sendable {
    /// The borrower's number for this write: the lender's answers carry it.
    package var id: Int
    package var input: Input
    /// The system turn: ours for the model and the gesture, or the user's (Settings › Prompt Lab, kept on the borrower).
    package var instruction: String
    package init(id: Int, input: Input, instruction: String) { self.id = id; self.input = input; self.instruction = instruction }

    package enum Input: Codable, Equatable, Sendable {
        /// Rewrite: the text, its mentions put aside.
        case text(String)
        /// Describe: the image's bytes as the borrower holds them (a file's, or a PNG), the blob that goes with it.
        case image(blob: UInt32)
    }

    /// The blob the write waits for before it can start; `nil`: none.
    package var blob: UInt32? {
        if case .image(let blob) = input { return blob }
        return nil
    }

    /// **Why the lender does not write**, in the order the Prompt Lab says it (`WriterPause.decide`), then the writer already
    /// holding a text; `nil`: it writes.
    package static func refusal(rendering: Bool, installed: Bool, writing: Bool) -> Refusal? {
        if let pause = WriterPause.decide(rendering: rendering, installed: installed, hasTarget: true) { return .paused(pause) }
        return writing ? .writerBusy : nil
    }

    package enum Refusal: Equatable, Sendable {
        case paused(WriterPause)
        /// Another Rewrite or Describe holds the writer: of the window, a command, or another Mac.
        case writerBusy

        /// The stable code, the one `silicontrol rewrite` gives.
        package var code: String {
            switch self {
            case .paused(let pause): pause.code
            case .writerBusy: "writer_busy"
            }
        }
    }
}

package enum RemoteWriting: Codable, Equatable, Sendable {
    /// The weights being brought in, 0…1.
    case loading(Double)
    /// Everything written so far: the detokenizer may revise its last word.
    case text(String)
    case finished(text: String, tokens: Int)
    /// A render started on the lender: it has priority.
    case stoppedByRender
    /// Refused before it began, or failed: the stable code and the lender's sentence.
    case failed(code: String, message: String)

    package var ends: Bool {
        switch self {
        case .loading, .text: false
        case .finished, .stoppedByRender, .failed: true
        }
    }
}

/// **The writes a borrower waits for**, by number: each answer reaches the one that asked, until its end. `Sink` is what
/// receives them (a stream's continuation in the app, a recorder in the tests).
package struct RemoteWrites<Sink> {
    private var open: [Int: Sink] = [:]
    private var next = 1

    package init() {}

    /// A new write: its number, for `RemoteWrite.id`.
    package mutating func begin(_ sink: Sink) -> Int {
        let id = next
        next += 1
        open[id] = sink
        return id
    }

    /// The sink an answer goes to — and the write closed when the answer ends it; `nil`: nobody waits for that number.
    package mutating func answer(_ id: Int, _ w: RemoteWriting) -> Sink? {
        guard let sink = open[id] else { return nil }
        if w.ends { open[id] = nil }
        return sink
    }

    /// The borrower stops waiting: `true` when the write was still open, and the lender is to be told.
    package mutating func stop(_ id: Int) -> Bool { open.removeValue(forKey: id) != nil }

    /// The link is cut, or the window leaves the lender: every write waited for, in its order, to be ended.
    package mutating func cut() -> [(id: Int, sink: Sink)] {
        defer { open = [:] }
        return open.keys.sorted().map { ($0, open[$0]!) }
    }

    package var isEmpty: Bool { open.isEmpty }
}
