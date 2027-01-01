import Foundation

/// **How a published model writes**, as its reader traced `generate` (`tools/reader/neutral/generation.py`): one file a
/// repository, `Pipelines/<owner>--<name>.generation.json`, at the revision it was traced from. What the app
/// reads of it: the conversation's template (each turn's text around its content, the assistant's opening), the tokens that
/// stop it.
package struct PublishedGeneration: Sendable, Decodable {
    package let conversation: Conversation
    package let stops: [Int]

    /// **The chat template**: a turn's text before and after its content; the assistant's opening, the answer's start;
    /// the pictures of the user's turn, where the model reads any.
    package struct Conversation: Sendable, Decodable {
        package let system: [String]
        package let user: [String]
        package let assistant: String
        package let pictures: Pictures?

        /// **The pictures of the user's turn, ahead of its text**: each one's text, one after the other, and the token the
        /// processor repeats once a merged row of the picture (the reader checked both against the published processor).
        package struct Pictures: Sendable, Decodable {
            package let each: String
            package let repeated: String
        }

        /// **The conversation's text**: the system's turn where there is one, the user's (`pictures` pictures ahead of its
        /// text), the assistant's opening. `citation`: each picture is then named before it (`<Picture 1>: `), so that a
        /// writer asked to cite its pictures knows which is which; the published template names none.
        package func text(system s: String?, user u: String, pictures count: Int = 0, citation: ImageCitation? = nil) throws -> String {
            guard count == 0 || pictures != nil else { throw ProgramError("the conversation reads no picture") }
            let laid = (0..<count).map { i in (citation.map { $0.name(i + 1) + ": " } ?? "") + (pictures?.each ?? "") }.joined()
            return (s.map { system[0] + $0 + system[1] } ?? "") + user[0] + laid + u + user[1] + assistant
        }

        /// **What a user's turn says for `u` to come after `past`**: the turns before it, each asked and answered, in the template's own
        /// words, an answer closed as a user's turn is.
        package func following(_ past: [(asked: String, answered: String)], _ u: String) -> String {
            past.map { $0.asked + user[1] + assistant + $0.answered + user[1] + user[0] }.joined() + u
        }
    }

    /// **The generation of a published repository** (`owner/name`), from the app's resources; none where it writes nothing.
    package static func named(_ repo: String) throws -> PublishedGeneration {
        let name = repo.replacingOccurrences(of: "/", with: "--") + ".generation"
        guard let url = try PublishedPipeline.resources().url(forResource: name, withExtension: "json", subdirectory: "Pipelines") else {
            throw ProgramError("no generation data for \(repo)")
        }
        return try JSONDecoder().decode(PublishedGeneration.self, from: Data(contentsOf: url))
    }
}
