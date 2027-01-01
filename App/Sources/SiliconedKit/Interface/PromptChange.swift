import Foundation

/// **What one prompt says where the other says something else**: the words between what they begin with and what they end with, both
/// alike. Cut at words, as the language of the text cuts them: an accent or an ending changed gives the whole word.
package struct PromptChange: Equatable, Sendable {
    package let from: String, to: String

    /// `nil`: the same words.
    package init?(_ a: String, _ b: String) {
        guard a != b else { return nil }
        let x = Self.pieces(a), y = Self.pieces(b)
        let (start, end) = Self.shared(x, y)
        func said(_ pieces: [Substring], _ edge: CharacterSet) -> String {
            pieces[start..<pieces.count - end].joined().trimmingCharacters(in: edge)
        }
        let edge = CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: ",;，、；"))
        // Only the punctuation at the edges changed: said as it is.
        let bare = (said(x, edge), said(y, edge))
        (from, to) = bare.0 == bare.1 ? (said(x, CharacterSet()), said(y, CharacterSet())) : bare
    }

    /// **Where in `text` it is no longer `before`**, whole words; `nil` when nothing is new in it: the same words, or some taken out.
    package static func range(in text: String, since before: String) -> Range<String.Index>? {
        guard text != before else { return nil }
        let y = pieces(text), (start, end) = shared(pieces(before), y)
        let new = y[start..<y.count - end]
        guard let first = new.first, let last = new.last else { return nil }
        return first.startIndex..<last.endIndex
    }

    /// How many pieces are the same at the start of both, then at their end.
    private static func shared(_ x: [Substring], _ y: [Substring]) -> (start: Int, end: Int) {
        let most = min(x.count, y.count)
        var start = 0
        while start < most, x[start] == y[start] { start += 1 }
        var end = 0
        while end < most - start, x[x.count - 1 - end] == y[y.count - 1 - end] { end += 1 }
        return (start, end)
    }

    /// The text's words and what is between them, in order: joined, they are the text.
    private static func pieces(_ text: String) -> [Substring] {
        var out: [Substring] = [], at = text.startIndex
        text.enumerateSubstrings(in: text.startIndex..., options: [.byWords, .substringNotRequired]) { _, word, _, _ in
            if at < word.lowerBound { out.append(text[at..<word.lowerBound]) }
            out.append(text[word])
            at = word.upperBound
        }
        if at < text.endIndex { out.append(text[at...]) }
        return out
    }
}
