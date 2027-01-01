import ImageIO
import XCTest
@testable import SiliconedKit

/// What the prompt writer computes without a byte of weights: the incremental detokenization, the cut at the last
/// sentence, its instructions, the arguments of `rewrite` and `describe`. The tokens themselves are judged against
/// the references, with the installed maps (`silicheck <family> writer`).
final class PromptWriterTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-writer-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: root) }

    // ── a synthetic byte-level tokenizer: id = byte, then the control tokens, then one merge ──────

    private static let endOfText = 256, start = 257, end = 258, visionStart = 259, visionEnd = 260, imagePad = 261, acute = 262

    /// The 256 bytes are ids 0…255 (so a text's identifiers are its UTF-8 bytes), `é`'s two bytes merge into 262,
    /// every character is its own piece: nothing here depends on the real vocabulary, only on its structure.
    private func tokenizer() throws -> Tokenizer {
        var vocab: [String: Int] = [:]
        for (byte, symbol) in Tokenizer.byteSymbols.enumerated() { vocab[symbol] = byte }
        let e = Tokenizer.byteSymbols[0xC3], a = Tokenizer.byteSymbols[0xA9]
        vocab[e + a] = Self.acute
        func added(_ id: Int, _ content: String) -> [String: Any] {
            ["id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true]
        }
        let object: [String: Any] = [
            "version": "1.0",
            "added_tokens": [added(Self.endOfText, "<|endoftext|>"), added(Self.start, "<|im_start|>"), added(Self.end, "<|im_end|>"),
                             added(Self.visionStart, "<|vision_start|>"), added(Self.visionEnd, "<|vision_end|>"),
                             added(Self.imagePad, "<|image_pad|>")],
            "normalizer": NSNull(),
            "pre_tokenizer": ["type": "Sequence", "pretokenizers": [
                ["type": "Split", "pattern": ["Regex": "(?s:.)"], "behavior": "Isolated", "invert": false],
                ["type": "ByteLevel", "add_prefix_space": false, "use_regex": false]]],
            "post_processor": ["type": "ByteLevel", "add_prefix_space": false],
            "decoder": ["type": "ByteLevel", "add_prefix_space": false],
            "model": ["type": "BPE", "dropout": NSNull(), "unk_token": NSNull(), "continuing_subword_prefix": "",
                      "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false, "vocab": vocab, "merges": [[e, a]]],
        ]
        let path = root.appendingPathComponent("tokenizer.json").path
        try JSONSerialization.data(withJSONObject: object, options: [.withoutEscapingSlashes]).write(to: URL(fileURLWithPath: path))
        return try Tokenizer(file: path)
    }


    /// A stream cut anywhere gives what `String(decoding:)` gives on the whole: French accents (2 bytes),
    /// Japanese (3), emoji (4) and a ZWJ family (4 × 3 + 2 joiners), cut byte by byte and at every pair of cuts —
    /// and never a broken character before the end.
    func testTheStreamNeverBreaksACharacter() {
        let text = "Café déjà vu — 日本語のプロンプト 😀 👨‍👩‍👧 ça va ?"
        let all = Array(text.utf8)
        func stream(_ cuts: [Int]) -> String {
            var s = UTF8Stream(), out = ""
            for (a, b) in zip([0] + cuts, cuts + [all.count]) {
                let piece = s.push(Array(all[a..<b]))
                XCTAssertFalse(piece.contains("\u{FFFD}"), "a broken character after \(cuts)")
                out += piece
            }
            return out + s.finish()
        }
        XCTAssertEqual(stream(Array(1..<all.count)), text)
        for i in 1..<all.count { XCTAssertEqual(stream([i]), text) }
        for i in stride(from: 1, to: all.count, by: 3) { for j in stride(from: i + 1, to: all.count, by: 5) { XCTAssertEqual(stream([i, j]), text) } }
        // The emoji arrives in four pieces: nothing until the fourth.
        var s = UTF8Stream()
        let smile = Array("😀".utf8)
        XCTAssertEqual([s.push([smile[0]]), s.push([smile[1]]), s.push([smile[2]])], ["", "", ""])
        XCTAssertEqual(s.push([smile[3]]), "😀")
    }

    /// What never completes is replaced as `errors="replace"` does, at the end; an invalid byte is not
    /// held back (a lone continuation, a lead followed by a non-continuation, an overlong lead).
    func testTheStreamReplacesWhatCannotComplete() {
        var s = UTF8Stream()
        XCTAssertEqual(s.push([0xE6, 0x97]), "")
        XCTAssertEqual(s.finish(), String(decoding: [0xE6, 0x97], as: UTF8.self))
        for invalid: [UInt8] in [[0x80], [0xE6, 0x41], [0xC0, 0xAF], [0xF5, 0x80], [0xED, 0xA0, 0x80], [0xF0, 0x80, 0x80, 0x80], [0xFF]] {
            var s = UTF8Stream()
            XCTAssertEqual(s.push(invalid) + s.finish(), String(decoding: invalid, as: UTF8.self), "\(invalid)")
        }
        // Table 3-7's second-byte ranges: E0 A0…BF, ED 80…9F, F0 90…BF, F4 80…8F.
        XCTAssertEqual(UTF8Stream.incompleteTail([0xE0, 0xA0]), 2)
        XCTAssertEqual(UTF8Stream.incompleteTail([0xE0, 0x9F]), 0)
        XCTAssertEqual(UTF8Stream.incompleteTail([0xED, 0x9F]), 2)
        XCTAssertEqual(UTF8Stream.incompleteTail([0xF4, 0x90]), 0)
        XCTAssertEqual(UTF8Stream.incompleteTail([0x61, 0xF0]), 1)
        XCTAssertEqual(UTF8Stream.incompleteTail(Array("é".utf8)), 0)
    }

    /// Token by token through the tokenizer's byte table: an accent merged into one token, an emoji spread over
    /// four, the control tokens left out of the text — and the whole equals `decode`.
    func testTheTokenBytesFeedTheStream() throws {
        let t = try tokenizer()
        let table = t.tokenBytes(rows: 300)
        XCTAssertEqual(Array(table.bytes(of: Self.acute)), [0xC3, 0xA9])
        XCTAssertEqual(Array(table.bytes(of: 0x41)), [0x41])
        XCTAssertEqual(String(decoding: table.bytes(of: Self.end), as: UTF8.self), "<|im_end|>")
        XCTAssertTrue(table.bytes(of: 299).isEmpty && table.bytes(of: 5000).isEmpty)
        let text = "Café 😀 日本"
        let ids = t.encode(text) + [Self.end]
        XCTAssertTrue(ids.contains(Self.acute))
        var s = UTF8Stream(), out = ""
        for id in ids where !t.specialIdentifiers.contains(id) {
            let piece = s.push(Array(table.bytes(of: id)))
            XCTAssertFalse(piece.contains("\u{FFFD}"))
            out += piece
        }
        out += s.finish()
        XCTAssertEqual(out, text)
        XCTAssertEqual(t.decode(ids.filter { !t.specialIdentifiers.contains($0) }), text)
        XCTAssertEqual(t.specialIdentifiers, [Self.endOfText, Self.start, Self.end, Self.visionStart, Self.visionEnd, Self.imagePad])
    }

    // ── an edit written out ─────────────────────────────────────────────────────────────────────

    /// The writer's conversation names each picture before it when asked to cite them; the published template names none.
    func testAConversationNamesItsPicturesBeforeThem() throws {
        let conversation = try PublishedGeneration.named(Family.qwenImage21.traits.manifest.pipeline).conversation
        let each = try XCTUnwrap(conversation.pictures?.each)
        XCTAssertTrue(try conversation.text(system: nil, user: "T", pictures: 2, citation: .picture)
            .contains("<Picture 1>: \(each)<Picture 2>: \(each)T"))
        XCTAssertTrue(try conversation.text(system: nil, user: "T", pictures: 2).contains(each + each + "T"))
    }

    /// An edit is written out with the references in view, in the form of the publisher's own service: only a family whose
    /// manifest has the style, it keeps everything the user wrote, and the pictures are cited as its text cites them.
    func testAnEditInstructionIsTheFamilysAndCitesThePictures() throws {
        for family in Family.allCases where family != .h3Image {
            XCTAssertNil(PromptWriterInstructions.edit(for: family), "\(family)")
        }
        let text = try XCTUnwrap(PromptWriterInstructions.edit(for: .h3Image))
        XCTAssertTrue(text.contains(Family.h3Image.name))
        XCTAssertTrue(text.contains("<Picture 1>") && text.contains("<Subject 1>"))
        XCTAssertTrue(text.contains("Never remove, soften, sanitize, moralize or refuse") && text.contains("explicit content"))
        XCTAssertTrue(text.contains("double quotes, character for character"))
        XCTAssertTrue(text.hasSuffix("no commentary."))
        XCTAssertEqual(Family.h3Image.traits.manifest.textFormat.citation, .picture)
    }

    /// An edit's references share one picture's budget, whatever their sizes.
    func testAnEditsReferencesShareOneBudget() {
        let side = 1088   // just past the budget: the sizes alone are judged
        let image = ImageRGB(pixels: [Float](repeating: 0, count: 3 * side * side), height: side, width: side)
        let one = PromptWriterImage.rgb8(of: image), half = PromptWriterImage.rgb8(of: image, maxPixels: PromptWriterImage.maxPixels / 2)
        XCTAssertLessThanOrEqual(one.width * one.height, PromptWriterImage.maxPixels)
        XCTAssertLessThanOrEqual(2 * half.width * half.height, PromptWriterImage.maxPixels)
        XCTAssertGreaterThan(2 * half.width * half.height, PromptWriterImage.maxPixels / 2)
    }

    // ── the render's short prompt ──────────────────────────────────────────────────────────────

    /// An answer the limit stopped is cut at its last sentence's end, a closing quote kept; a dot inside a number is no
    /// end; a text with no end stays whole.
    func testAnAnswerCutByTheLimitEndsAtItsLastSentence() {
        XCTAssertEqual(PromptWriter.wholeSentences("A lighthouse at dawn. The sea is calm and"), "A lighthouse at dawn.")
        XCTAssertEqual(PromptWriter.wholeSentences("A sign reads \"OPEN.\" Behind it a"), "A sign reads \"OPEN.\"")
        XCTAssertEqual(PromptWriter.wholeSentences("Is it raining? Yes! Then"), "Is it raining? Yes!")
        XCTAssertEqual(PromptWriter.wholeSentences("Version 2.5 of the poster, by J.R. Smith and"), "Version 2.5 of the poster, by J.R.")
        XCTAssertEqual(PromptWriter.wholeSentences("no end at all"), "no end at all")
    }

    /// Our instructions, one per family and gesture: the family named, its style from its manifest, the contract last.
    func testEachFamilyHasItsTwoInstructions() {
        for family in Family.allCases {
            for gesture in PromptWriterInstructions.Gesture.allCases {
                let text = PromptWriterInstructions.instruction(for: family, gesture)
                XCTAssertTrue(text.contains(family.name), "\(family) \(gesture)")
                let style = gesture == .rewrite ? family.traits.manifest.writer.rewrite : family.traits.manifest.writer.describe
                XCTAssertTrue(text.contains(style), "\(family) \(gesture)")
                XCTAssertTrue(text.hasSuffix("no commentary."), "\(family) \(gesture)")
            }
        }
    }

    /// A rewrite fits what every model reads: 512 tokens for the shortest, the template's among them, at 1.5 tokens a word; the ceiling is
    /// said once, by the preamble.
    func testARewriteFitsWhatItsModelReads() {
        for family in Family.allCases {
            let writer = family.traits.manifest.writer
            XCTAssertLessThanOrEqual(writer.words, [.h3, .h3Image, .qwenImage21].contains(family) ? 500 : 300, "\(family)")
            XCTAssertTrue(PromptWriterInstructions.instruction(for: family, .rewrite).contains("At most \(writer.words) words"), "\(family)")
            XCTAssertFalse(writer.rewrite.contains("Under "), "\(family)")
        }
    }

    /// A video that starts from an image opens on its publisher's line, once; the other families' prompts are left as written.
    func testAPromptThatStartsFromAPictureOpensOnThePublishersLine() {
        let opened = PromptWriterInstructions.opened("x", for: .h3)
        XCTAssertTrue(opened.hasPrefix("For the target video, at 0.00 seconds") && opened.hasSuffix("fully referenced.\n\nx"))
        XCTAssertEqual(PromptWriterInstructions.opened(opened, for: .h3), opened)
        XCTAssertEqual(PromptWriterInstructions.opened("x", for: .krea2), "x")
    }

    /// The request quoted back is not left in quotes, where the model would draw it: the forms the writer gave.
    func testTheRequestQuotedBackIsTakenOut() {
        typealias W = PromptWriterInstructions
        let asked = "une fame rousse asise sur un ban, elle li un livre, foto"
        XCTAssertEqual(W.finished("A woman reads. Warm light. \"\(asked)\"", asked: asked, for: .krea2), "A woman reads. Warm light.")
        XCTAssertEqual(W.finished("A woman reads. \"\(asked)\" appears in the lower corner, faded. Warm light.", asked: asked, for: .krea2), "A woman reads. Warm light.")
        XCTAssertEqual(W.finished("A woman reads. \"\(asked)\" Warm light.", asked: asked, for: .krea2), "A woman reads. Warm light.")
        XCTAssertEqual(W.finished("\"\(asked)\"", asked: asked, for: .krea2), "\"\(asked)\"")
        XCTAssertEqual(W.finished("A sign reads \"AU MOT JUSTE\".", asked: "AU MOT JUSTE", for: .krea2), "A sign reads \"AU MOT JUSTE\".")
    }

    /// H3's three fields, whatever the writer made of them: its answers of 27/12.
    func testTheFieldsTakeTheirForm() {
        let good = "integrated_multimodal_description: [Shot 1] Live-action, a mouse. Still.\n\noverall_soundscape: Leaves.\n\nnon_diegetic_music: N/A"
        for text in [good,
                     "integrated_multimodal_description: Shot 1] Live-action, a mouse. Still.  \noverall_soundscape: Leaves.  \nnon_diegetic_music: N/A",
                     "integrated_multimodal_description: Shot 1  \nLive-action, a mouse. Still.\noverall_soundscape:  \nLeaves.\nnon_diegetic_music:",
                     "integrated_multimodal_description: Live-action, a mouse. [Shot 1] At 00:00.000, still.\noverall_soundscape: Leaves.",
                     "Live-action, a mouse. Still.\nnon_diegetic_music: N/A\noverall_soundscape: Leaves."] {
            XCTAssertEqual(PromptWriterInstructions.finished(text, asked: "a mouse", for: .h3), good)
        }
        let two = "integrated_multimodal_description: [Shot 1] A quay. [Shot 2] At 00:02.500, the camera cuts to the harbor.\n\noverall_soundscape: Sea.\n\nnon_diegetic_music: N/A"
        XCTAssertEqual(PromptWriterInstructions.finished(two, asked: "a quay", for: .h3), two)
        XCTAssertEqual(PromptWriterInstructions.finished("A mouse.", asked: "a mouse", for: .krea2), "A mouse.")
    }

    // ── rewrite and describe ───────────────────────────────────────────────────────────────────

    /// **The user's instructions**: theirs in the place of ours, a blank one not sent, one equal to ours not kept, an edit's only where there is one.
    func testAnInstructionOfTheUsersIsTheOneSent() {
        typealias I = PromptWriterInstructions
        var edits = I.Edits()
        XCTAssertEqual(edits.sent(.krea2, .rewrite), I.instruction(for: .krea2, .rewrite))
        XCTAssertEqual(edits.starting(.krea2), I.starting(I.instruction(for: .krea2, .rewrite)))
        edits.set("Mine.", for: .krea2, .rewrite)
        XCTAssertEqual(edits.sent(.krea2, .rewrite), "Mine.")
        XCTAssertTrue(edits.starting(.krea2).hasPrefix("Mine.\nThe attached picture"))
        XCTAssertFalse(edits.isEdited(.krea2, .describe) || edits.isEdited(.anima, .rewrite))
        XCTAssertEqual(I.Edits(edits.texts), edits, "kept from one launch to the next")
        edits.set(" ", for: .krea2, .rewrite)
        XCTAssertEqual(edits.text(.krea2, .rewrite), " ")
        XCTAssertEqual(edits.sent(.krea2, .rewrite), I.instruction(for: .krea2, .rewrite))
        edits.set(I.instruction(for: .krea2, .rewrite), for: .krea2, .rewrite)
        XCTAssertTrue(edits.texts.isEmpty)
        XCTAssertNil(edits.sent(.krea2, .edit))
        XCTAssertEqual(I.Kind.of(.krea2), [.rewrite, .describe])
        XCTAssertEqual(I.Kind.of(.h3Image), [.rewrite, .describe, .edit])
        XCTAssertTrue(I.Edits(["krea2.edit": "x", "gone.rewrite": "x"]).texts.isEmpty)
    }

    func testInstructionsListsShowsAndChangesOne() throws {
        typealias O = InstructionOrder
        XCTAssertEqual(try O.parse([]).get(), O())
        XCTAssertEqual(try O.parse(["--for", "krea2"]).get(), O(target: "krea2"))
        XCTAssertEqual(try O.parse(["edit", "--for", "h3-image"]).get(), O(subject: .one(.edit), target: "h3-image"))
        XCTAssertEqual(try O.parse(["--file", "mine.txt", "rewrite"]).get(), O(subject: .one(.rewrite), change: .file("mine.txt")))
        XCTAssertEqual(try O.parse(["assistant", "--set", "Mine."]).get(), O(subject: .assistant, change: .set("Mine.")))
        XCTAssertEqual(try O.parse(["describe", "--restore"]).get().change, .restore)
        for bad in [["--restore"], ["rewrite", "--set", "a", "--restore"], ["rewrite", "describe"], ["caption"], ["assistant", "--for", "krea2"]] {
            XCTAssertEqual(O.parse(bad), .failure(.usage(O.usage)), "\(bad)")
        }
        XCTAssertEqual(O.parse(["rewrite", "--set", " "]), .failure(.emptyText))
        XCTAssertEqual(O.parse(["rewrite", "--set"]), .failure(.flagWithoutValue("--set")))
    }

    private func failure(_ gesture: WriterOrder.Gesture, _ arguments: [String]) -> WriterOrder.Failure? {
        if case .failure(let f) = WriterOrder.parse(gesture, arguments) { return f }
        return nil
    }

    /// Without `--for`, the window's model's family if installed, else the first installed; `--for` names an installed
    /// family or one of its models, never one that is not installed.
    func testTheFamilyWrittenFor() {
        let installed: [Family] = [.zImage, .mossImage, .anima]
        let modelFamily: (String) -> Family? = { $0 == "my-imported-model" ? .anima : nil }
        XCTAssertEqual(WriterOrder.family(nil, rack: .mossImage, installed: installed, modelFamily: modelFamily), .mossImage)
        XCTAssertEqual(WriterOrder.family(nil, rack: .krea2, installed: installed, modelFamily: modelFamily), .zImage)
        XCTAssertNil(WriterOrder.family(nil, rack: nil, installed: [], modelFamily: modelFamily))
        XCTAssertEqual(WriterOrder.family("anima", rack: nil, installed: installed, modelFamily: modelFamily), .anima)
        XCTAssertEqual(WriterOrder.family("my-imported-model", rack: nil, installed: installed, modelFamily: modelFamily), .anima)
        XCTAssertNil(WriterOrder.family("krea2", rack: .zImage, installed: installed, modelFamily: modelFamily))
        XCTAssertNil(WriterOrder.family("nope", rack: .zImage, installed: installed, modelFamily: modelFamily))
    }
    func testRewriteTakesOneTextAndAnOptionalTarget() {
        XCTAssertEqual(try WriterOrder.parse(.rewrite, ["a cat"]).get(), WriterOrder(gesture: .rewrite, subject: "a cat", target: nil))
        XCTAssertEqual(try WriterOrder.parse(.rewrite, ["--for", "anima", "a cat"]).get().target, "anima")
        XCTAssertEqual(try WriterOrder.parse(.rewrite, ["a cat", "--for", "anima"]).get().subject, "a cat")
        // A text that begins like a flag is one, refused by name; after a lone `--`, it is the text.
        XCTAssertEqual(failure(.rewrite, ["--ar 16:9 a cat"]), .unknownFlag("--ar 16:9 a cat"))
        XCTAssertEqual(try WriterOrder.parse(.rewrite, ["--for", "anima", "--", "--ar 16:9 a cat"]).get().subject, "--ar 16:9 a cat")
    }

    func testRewriteRefusesWhatIsNotItsSyntax() {
        XCTAssertEqual(failure(.rewrite, []), .usage(WriterOrder.usage(.rewrite)))
        XCTAssertEqual(failure(.rewrite, ["a", "b"]), .usage(WriterOrder.usage(.rewrite)), "two texts: the quotes are missing")
        XCTAssertEqual(failure(.rewrite, ["a cat", "--for"]), .flagWithoutValue("--for"))
        XCTAssertEqual(failure(.rewrite, ["a cat", "--wait"]), .unknownFlag("--wait"))
        XCTAssertEqual(failure(.rewrite, ["   "]), .emptyText)
        XCTAssertEqual(failure(.rewrite, ["a", "--for", "x", "--for", "y"]), .usage(WriterOrder.usage(.rewrite)))
    }

    func testDescribeTakesAnImageNameOrAPath() {
        XCTAssertEqual(try WriterOrder.parse(.describe, ["i7"]).get().subject, "i7")
        XCTAssertEqual(try WriterOrder.parse(.describe, ["photo.jpg", "--for", "z-image"]).get(),
                       WriterOrder(gesture: .describe, subject: "photo.jpg", target: "z-image"))
        XCTAssertEqual(failure(.describe, []), .usage(WriterOrder.usage(.describe)))
    }

    /// **A described image is read under 1 Mpx**, the writer's oracle's ceiling: a 1280×960 photo at `smart_resize`'s
    /// 1152×864 (not the published processor's 16 Mpx, where it would stay whole), at most 1 024 tokens after the merge;
    /// an image already within it unchanged, opaque or not.
    func testADescribedImageIsReadUnderTheOraclesCeiling() throws {
        XCTAssertEqual(PromptWriterImage.maxPixels, 1_048_576)
        for alpha in [255, 128] as [UInt8] {
            let big = try PromptWriterImage.rgb8(from: png(width: 1280, height: 960, alpha: alpha))
            XCTAssertEqual([big.width, big.height], [1152, 864], "alpha \(alpha)")
            let grid = Qwen3VLImages.fittedGrid(height: big.height, width: big.width)
            XCTAssertLessThanOrEqual(grid.height * grid.width / 4, 1024)
            XCTAssertEqual([grid.height, grid.width], [54, 72], "the processor's own resize is the identity")
            let small = try PromptWriterImage.rgb8(from: png(width: 512, height: 512, alpha: alpha))
            XCTAssertEqual([small.width, small.height], [512, 512])
        }
    }

    private func png(width: Int, height: Int, alpha: UInt8) throws -> Data {
        var bytes = [UInt8](repeating: 0, count: 4 * width * height)
        for p in 0..<(width * height) {
            bytes[4 * p] = UInt8(p % 251); bytes[4 * p + 1] = UInt8(p / width % 256); bytes[4 * p + 2] = 90; bytes[4 * p + 3] = alpha
        }
        let info = CGBitmapInfo(rawValue: alpha == 255 ? CGImageAlphaInfo.noneSkipLast.rawValue : CGImageAlphaInfo.last.rawValue)
        let provider = CGDataProvider(data: Data(bytes) as CFData)!
        let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 4 * width,
                            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: info, provider: provider, decode: nil,
                            shouldInterpolate: false, intent: .defaultIntent)!
        let data = NSMutableData()
        let destination = CGImageDestinationCreateWithData(data, "public.png" as CFString, 1, nil)!
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        return data as Data
    }
}
