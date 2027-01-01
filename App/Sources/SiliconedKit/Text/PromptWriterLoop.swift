/// **The writer's loop guard**: greedy decoding can fall into a cycle it never leaves (a tag list that repeats
/// "solo, solo, solo, …" until `Limits.newTokens`, pages of it on screen). The decoding itself is its graphs' and
/// stays as it is; this is the product's answer, on the identifiers alone.
///
/// A loop is **exact**: the last `period` tokens repeat, token for token, at least `minimumRepeats` times over at least
/// `minimumSpan` tokens. The thresholds are what keeps a normal text out of it: "ha ha ha" is three repeats, a tag
/// list shares its commas but not a whole period, and a refrain a writer means (a line said four times) is short of
/// the span. The loop seen (a one-word tag every other token) is hundreds of repeats, so the margin is wide.
///
/// **A period longer than the span is cut at three turns** (`longRepeats`): a list of thirteen « no visible wear on
/// bike … » (about 90 tokens a turn) began past 350 tokens under Z-Image's Rewrite and ran to the budget — four turns
/// would not have fitted, and a stretch of 33 tokens or more written three times over, token for token, is no prompt.
/// `maximumPeriod` is the longest whose three turns still end well inside `Limits.newTokens`.
///
/// A fuzzy loop (a sentence that drifts at each turn) is not seen here, by design: nothing approximate stops a text.
package enum RepetitionGuard {
    package static let maximumPeriod = 192
    package static let minimumRepeats = 4
    package static let longRepeats = 3
    package static let minimumSpan = 32

    /// Where `tokens` should end, or nil when its tail is no loop: the first occurrence of the cycle is kept, the rest dropped.
    /// Asked after each token, so the cost stays at `maximumPeriod` comparisons in the common case (a few microseconds a token).
    package static func cut(_ tokens: [Int]) -> Int? {
        let n = tokens.count
        guard n >= minimumSpan else { return nil }
        for period in 1...min(maximumPeriod, n / longRepeats) {
            // How far back the sequence is periodic with this period, from the end.
            var run = 0
            while run < n - period && tokens[n - 1 - run] == tokens[n - 1 - run - period] { run += 1 }
            let span = run + period
            guard span >= minimumSpan, span / period >= (period > minimumSpan ? longRepeats : minimumRepeats) else { continue }
            // `run` equal pairs from the end: the periodic stretch starts at n - span, one occurrence is kept.
            return n - span + period
        }
        return nil
    }
}

/// **An incremental UTF-8 decoder**: bytes in, the text they complete out. A byte-level BPE token can end in
/// the middle of a character (an accent is two bytes, a kanji three, an emoji four, and the tokens cut
/// where the merges fell), so the bytes of an incomplete tail wait for the next token; `finish` turns a tail
/// that never completed into U+FFFD, as `String(decoding:)` (`errors="replace"`) does. Everything else is
/// decoded by `String(decoding:)` itself, so the concatenation of what `push` and `finish` return is
/// that call's result on all the bytes, whatever the cuts.
package struct UTF8Stream {
    private var pending: [UInt8] = []

    package init() {}

    /// The text completed by `bytes`; an incomplete character at their end is kept for the next call.
    package mutating func push(_ bytes: [UInt8]) -> String {
        pending += bytes
        let keep = UTF8Stream.incompleteTail(pending)
        let head = pending.count - keep
        guard head > 0 else { return "" }
        let text = String(decoding: pending[0..<head], as: UTF8.self)
        pending.removeFirst(head)
        return text
    }

    /// What is left: a character cut short, replaced.
    package mutating func finish() -> String {
        defer { pending = [] }
        return pending.isEmpty ? "" : String(decoding: pending, as: UTF8.self)
    }

    /// The length of the longest suffix that is a proper prefix of a well-formed UTF-8 sequence (Unicode
    /// Table 3-7: `E0` wants `A0…BF` next, `ED` `80…9F`, `F0` `90…BF`, `F4` `80…8F`).
    package static func incompleteTail(_ bytes: [UInt8]) -> Int {
        guard !bytes.isEmpty else { return 0 }
        for back in 1...min(3, bytes.count) {
            let lead = bytes[bytes.count - back]
            let needed: Int
            switch lead {
            case 0xC2...0xDF: needed = 2
            case 0xE0...0xEF: needed = 3
            case 0xF0...0xF4: needed = 4
            case 0x80...0xBF: continue          // a continuation byte: look further back for its lead
            default: return 0                   // ASCII, or a byte no sequence starts with
            }
            guard back < needed else { return 0 }   // complete (or longer than needed: invalid, decoded now)
            let tail = bytes[(bytes.count - back + 1)...]
            for (offset, byte) in tail.enumerated() {
                var range: ClosedRange<UInt8> = 0x80...0xBF
                if offset == 0 {
                    switch lead {
                    case 0xE0: range = 0xA0...0xBF
                    case 0xED: range = 0x80...0x9F
                    case 0xF0: range = 0x90...0xBF
                    case 0xF4: range = 0x80...0x8F
                    default: break
                    }
                }
                guard range.contains(byte) else { return 0 }
            }
            return back
        }
        return 0
    }
}
