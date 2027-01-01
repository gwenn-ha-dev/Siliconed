import Testing
import XCTest
import MetalPerformanceShadersGraph
@testable import SiliconedKit

/// **The two pieces that escaped the second pass**.
///
/// The tokenizer parses 7 MB of JSON at startup, the decoder reads a weights file: neither fits in
/// a test target that forbids itself from reading a file. That is no reason to leave them out,
/// though, because what is risky about them is **not** the reading — it is the rule that comes
/// after.
///
///   - For the tokenizer: its bytes' alphabet, its tables and its merges.
///   - For the decoder: the tile geometry. `positions` and `ramp` decide where we cut and how we
///     glue back together — hence whether a seam shows. They are pure, and the close-out only
///     judges them through a PSNR of 53 dB that says "roughly" and nothing more.
///
/// **What these tests do not replace**: the tokenizer check compares the 512 identifiers to the
/// ground truth of `transformers`, and "vae tuiles" compares an image. No assertion here says the
/// tokenizer tokenizes correctly — only that what it does *afterwards* is what is written.
final class TokenizerAndVAETests: XCTestCase {

    // ── the tokenizer: the half that does not depend on the vocabulary ─────────────────────────

    func testByteAlphabetIsABijectionOver256Bytes() {
        // The byte → symbol table of the `ByteLevel` stage. A wrong entry does not crash: it
        // encodes a non-ASCII byte as a symbol the vocabulary does not know, and the fault surfaces
        // three stages later, in a caption.
        let symbols = Tokenizer.byteSymbols
        XCTAssertEqual(symbols.count, 256)
        XCTAssertEqual(Set(symbols).count, 256, "two bytes cannot share a symbol")
        // Printable ASCII characters represent themselves — this is what makes a `tokenizer.json`
        // readable to the naked eye.
        for byte in UInt8(ascii: "!")...UInt8(ascii: "~") {
            XCTAssertEqual(symbols[Int(byte)], String(UnicodeScalar(byte)))
        }
        // The space, on the other hand, is moved: it is the famous "Ġ".
        XCTAssertNotEqual(symbols[Int(UInt8(ascii: " "))], " ")
    }

    /// **The tables read from the raw bytes**: escapes, both merge spellings, a repeated key
    /// (the last wins, as the dictionaries did), and the BPE that runs on them. Equal to the
    /// `JSONSerialization` dictionaries on Z-Image's and Qwen-Image-2.1's 151 k + 151 k entries
    /// (checked once on the files).
    func testTokenizerTablesFromRawBytes() throws {
        let json = #"""
        {"version": "1.0", "added_tokens": [{"id": 9, "content": "<|x|>", "single_word": false, "lstrip": false,
          "rstrip": false, "normalized": false, "special": true}],
         "normalizer": null,
         "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": "\\p{L}+|\\s+"},
           "behavior": "Isolated", "invert": false}, {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}]},
         "post_processor": {"type": "ByteLevel", "add_prefix_space": false},
         "decoder": {"type": "ByteLevel", "add_prefix_space": false},
         "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "",
           "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false,
           "vocab": {"a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4, "q\"\\": 5, "b": 6, "😀": 7},
           "merges": ["a b", ["ab", "c"], ["a", "b"]]}}
        """#
        let path = NSTemporaryDirectory() + "siliconed-tokenizer-\(getpid()).json"
        try json.write(toFile: path, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(atPath: path) }
        let t = try Tokenizer(file: path)
        XCTAssertEqual(t.id(of: "abc"), 4)
        XCTAssertEqual(t.id(of: "q\"\\"), 5)
        XCTAssertEqual(t.id(of: "b"), 6)
        XCTAssertEqual(t.id(of: "😀"), 7)
        XCTAssertNil(t.id(of: "abd"))
        XCTAssertEqual(t.rank(of: "a", "b"), 2)
        XCTAssertEqual(t.rank(of: "ab", "c"), 1)
        XCTAssertEqual(t.encode("abc<|x|>"), [4, 9])
    }

    // ── the decoder: a missing weight ────────────────────────────────────────────────────────
}

struct TokenizerMergesTests {
    /// **A tokenizer's kind is its `model.type`**, wherever it stands in the file, whatever its vocabulary spells.
    @Test func aTokenizersKindIsItsModelsType() throws {
        func opened(_ json: String) throws -> any TextTokenizer {
            let folder = FileManager.default.temporaryDirectory.appendingPathComponent("tokenizer-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: folder) }
            try Data(json.utf8).write(to: folder.appendingPathComponent("tokenizer.json"))
            return try GraphText.opened(folder.path)
        }
        // Each refused by the one it names: neither file is whole.
        #expect(throws: UnigramTokenizer.Failure.self) {
            try opened(#"{"added_tokens": [{"type": "BPE"}], "model": {"vocab": [["\"type\": \"BPE\"", 0]], "type" : "Unigram"}}"#)
        }
        #expect(throws: Tokenizer.Failure.self) {
            try opened(#"{"type": "Unigram", "model": {"vocab": {"\"type\": \"Unigram\"": 0}, "type": "BPE"}}"#)
        }
        #expect(throws: Tokenizer.Failure.self) { try opened("no JSON") }
        #expect(throws: Tokenizer.Failure.self) { try opened("{") }
    }

    /// **A long piece without a space**, merged as the reference's rule says it — the lowest rank, the leftmost first,
    /// looked for again after each merge — and in a time that follows its length.
    @Test func aLongPieceIsMergedInTime() throws {
        // Merges that overlap, compete and build on one another, over the letters a to d.
        var vocab: [String: Int] = [:], merges: [[String]] = []
        for symbol in Tokenizer.byteSymbols { vocab[symbol] = vocab.count }
        var random = SystemRandomNumberGenerator(), known = ["a", "b", "c", "d"]
        while merges.count < 120 {
            let (left, right) = (known.randomElement(using: &random)!, known.randomElement(using: &random)!)
            guard vocab[left + right] == nil, (left + right).count <= 12 else { continue }
            vocab[left + right] = vocab.count
            merges.append([left, right])
            known.append(left + right)
        }
        let level: [String: Any] = ["type": "ByteLevel", "add_prefix_space": false, "use_regex": false]
        let object: [String: Any] = [
            "added_tokens": [[String: Any]](), "normalizer": NSNull(), "post_processor": level, "decoder": level,
            "pre_tokenizer": ["type": "Sequence", "pretokenizers": [
                ["type": "Split", "pattern": ["Regex": "\\S+|\\s+"], "behavior": "Isolated", "invert": false], level]],
            "model": ["type": "BPE", "dropout": NSNull(), "unk_token": NSNull(), "continuing_subword_prefix": "",
                      "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false, "vocab": vocab, "merges": merges],
        ]
        let path = NSTemporaryDirectory() + "siliconed-long-piece-\(getpid()).json"
        try JSONSerialization.data(withJSONObject: object).write(to: URL(fileURLWithPath: path))
        defer { try? FileManager.default.removeItem(atPath: path) }
        let t = try Tokenizer(file: path)

        func scanned(_ piece: String) -> [Int] {
            var parts = piece.utf8.map { Tokenizer.byteSymbols[Int($0)] }
            while let best = (0..<max(0, parts.count - 1)).compactMap({ i in t.rank(of: parts[i], parts[i + 1]).map { (rank: $0, at: i) } })
                .min(by: { ($0.rank, $0.at) < ($1.rank, $1.at) }) {
                parts[best.at] += parts.remove(at: best.at + 1)
            }
            return parts.map { t.id(of: $0)! }
        }
        for length in 1...200 {
            let piece = String((0..<length).map { _ in "aaabbcdé".randomElement(using: &random)! })
            #expect(t.encode(piece) == scanned(piece))
        }
        for piece in ["a", String(repeating: "a", count: 101), String(repeating: "ab", count: 50)] {
            #expect(t.encode(piece) == scanned(piece))
        }

        let long = String((0..<200_000).map { _ in "abcd".randomElement(using: &random)! })
        let start = ContinuousClock.now
        #expect(t.decode(t.encode(long)) == long)
        // Seconds where the scan would take hours.
        #expect(ContinuousClock.now - start < .seconds(30))
    }
}
