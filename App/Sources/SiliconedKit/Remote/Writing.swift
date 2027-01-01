import Foundation

/// **The writer, lent**: « Rewrite » and « Describe » of a Mac that follows another one are written by the Mac that renders —
/// the one that needs it most is the small Mac, whose own writer may not fit.
///
///     borrower → lender
///                  write          what the writer is given, whole: the instruction is the borrower's user's, their
///                                 pictures blobs, or images of the lender's history. A message never waits for a blob:
///                                 the write is held until they are there
///                  stopWriting    the borrower stopped, or left
///     lender → borrower
///                  writing        the writer's events (`PromptWriter.Event`), or why it does not write; one end a write
///
/// - **Only the writer's call crosses**: what is asked and how its text is finished stay the borrower's (`WriterGesture`).
/// - **The lender decides**, as for a render: the borrower's button waits on what it was told (its queue there, the catalog's
///   `writes`), the lender judges again — an image that renders or waits there, no writer, its writer already writing.
/// - Incognito: the text lives in the messages and the writer's call, nowhere else.
package struct RemoteWrite: Codable, Equatable, Sendable {
    package enum Input: Codable, Equatable, Sendable {
        case rewrite(String)
        /// A text that edits `pictures`, or starts from one: the writer sees them, named as `family`'s prompts name them.
        case edit(String, pictures: [RemoteReference])
        case describe(RemoteReference)
    }
    /// The borrower's number for this write, which the answers carry.
    package var id: Int
    package var family: Family
    package var input: Input
    package var instruction: String
    package init(id: Int, family: Family, input: Input, instruction: String) {
        self.id = id; self.family = family; self.input = input; self.instruction = instruction
    }

    package var pictures: [RemoteReference] {
        switch input {
        case .rewrite: []
        case .edit(_, let pictures): pictures
        case .describe(let picture): [picture]
        }
    }
}

package enum RemoteWriting: Codable, Equatable, Sendable {
    case event(PromptWriter.Event)
    case failed(Failure)

    /// Said by the borrower in its own words and language, the lender named.
    package enum Failure: Codable, Equatable, Sendable {
        case busy, writerBusy, absent
        case writer(PromptWriter.Failure)
        case refused(AppRefusal)
        case engine(EngineError)
    }

    /// Nothing comes after it.
    package var ends: Bool {
        switch self {
        case .event(.waiting), .event(.loading), .event(.text): false
        case .event(.finished), .event(.cancelled), .failed: true
        }
    }
}
