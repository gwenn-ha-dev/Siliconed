// **The lender's own timings of the borrower's last render**: `trace`, `ceilings` and `witness` asked from the Mac that follows it. The
// render ran there, so its operations are timed there and read against that Mac's figures.

import Foundation

package enum RemoteMeasure: String, Codable, Sendable { case trace, ceilings, witness }

/// What the lender says to a measure, by its number.
package enum RemoteMeasured: Codable, Equatable, Sendable {
    /// A piece of its answer, the very bytes `silicontrol` prints there: a long line comes in several.
    case piece(Data)
    case ended
    case failed(Failure)

    /// Said by the Mac that asked, in its own language.
    package enum Failure: Error, Codable, Equatable, Sendable {
        case busy, nothingRendered, untimed
        case engine(EngineError)
    }

    package var ends: Bool { if case .piece = self { false } else { true } }

    /// Well under a message's bound once written in base 64 (`Frame.maximumPayload`).
    package static let pieceBytes = 512 << 10
    package static func pieces(_ line: Data) -> [RemoteMeasured] {
        stride(from: 0, to: line.count, by: pieceBytes).map { .piece(Data(line.dropFirst($0).prefix(pieceBytes))) }
    }
}

/// **Whether a prompt will be written out before its render** (`Admission.writesOut`): the lender's tokenizer, switch and writer say it.
package struct RemoteShortPrompt: Codable, Equatable, Sendable {
    package var id: Int
    package var model: String
    package var prompt: String
    package var editing: Bool
    package init(id: Int, model: String, prompt: String, editing: Bool) {
        self.id = id; self.model = model; self.prompt = prompt; self.editing = editing
    }
    /// Past it no prompt is short: it is not sent.
    package static let longest = 64 << 10
}
