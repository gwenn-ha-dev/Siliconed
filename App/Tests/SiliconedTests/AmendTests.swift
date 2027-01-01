import Foundation
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// **A waiting render changed where it waits** (`AppState.amend`), on a library with no model: nothing renders.
@MainActor struct AmendTests {
    /// t9 renders; t1, t2, t3 wait.
    static func queue() -> LineRecipeTests.Window {
        let w = LineRecipeTests.Window()
        w.app.currentJob = LineRecipeTests.job(9, "a quay")
        w.app.file = [(1, "a fox"), (2, "a dune"), (3, "a boat")].map { LineRecipeTests.job($0.0, $0.1) }
        return w
    }

    @Test func itsRecipeIsInTheLineAndTheButtonUpdates() {
        let w = Self.queue(), app = w.app
        #expect(app.amended == nil)
        w.act { app.amend(app.file[1]) }
        #expect(app.prompt == "a dune" && app.amended?.ordinal == 2)
        #expect(app.file.map(\.ordinal) == [1, 2, 3])
        w.act { app.prompt = "a dune at night" }
        #expect(app.promptBefore == "a dune")
        #expect(app.amended?.ordinal == 2)
        // Given up, the render waits as it was.
        w.act { app.backToRecipe() }
        #expect(app.amended == nil && app.prompt == "a quay" && app.file[1].settings.prompt == "a dune")
    }

    @Test func updatedItKeepsItsPlace() {
        let app = Self.queue().app
        let new = LineRecipeTests.job(4, "a dune at night")
        app.judging = [new]
        app.enter([new], .last, replacing: 2)
        #expect(app.file.map(\.ordinal) == [1, 4, 3])
        if case .removed? = app.completed[2]?.issue {} else { Issue.record("t2 did not end removed") }
        // Asked right after the image under way, it goes there, and its old place is no more.
        let next = LineRecipeTests.job(5, "a boat at night")
        app.judging = [next]
        app.enter([next], .next, replacing: 3)
        #expect(app.file.map(\.ordinal) == [5, 1, 4])
    }

    @Test func startedMeanwhileTheChangesAreANewImage() {
        let w = Self.queue(), app = w.app
        w.act { app.amend(app.file[0]) }
        w.act { app.prompt = "a fox in snow" }
        app.currentJob = app.file.removeFirst()
        #expect(app.amended == nil && app.amending == nil)
        #expect(app.prompt == "a fox in snow" && app.hasBegun)
    }

    @Test func startedUnchangedThereIsNoNewImage() {
        let w = Self.queue(), app = w.app
        w.act { app.amend(app.file[0]) }
        app.currentJob = app.file.removeFirst()
        #expect(!app.hasBegun && app.prompt == "a fox")
    }

    @Test func theImageBegunBeforeIsNotLost() {
        let w = Self.queue(), app = w.app
        w.act { app.prompt = "my draft" }
        w.act { app.amend(app.file[0]) }
        #expect(app.prompt == "a fox" && app.amended?.ordinal == 1)
        w.act { app.backToRecipe() }
        #expect(app.lineState.waits && app.begunPrompt == "my draft")
    }

    @Test func aSeriesRenderIsNotChangedAlone() {
        let w = Self.queue(), app = w.app
        app.gridCells[2] = (1, 0)
        app.amend(app.file[1])
        #expect(app.amended == nil && !app.hasBegun)
        #expect(app.amendRefusal(app.file[1]) != nil && app.amendRefusal(app.file[0]) == nil)
    }

    private static func tokenizer() throws -> Data {
        let split: [String: Any] = ["type": "Split", "pattern": ["Regex": "\\p{L}+|\\s+|[^\\s\\p{L}]+"], "behavior": "Isolated", "invert": false]
        let bytes: [String: Any] = ["type": "ByteLevel", "add_prefix_space": false, "use_regex": false]
        let special = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"].enumerated().map { ["id": 256 + $0, "content": $1, "special": true] as [String: Any] }
        return try JSONSerialization.data(withJSONObject: [
            "version": "1.0", "added_tokens": special, "normalizer": NSNull(),
            "pre_tokenizer": ["type": "Sequence", "pretokenizers": [split, bytes]],
            "post_processor": bytes, "decoder": bytes,
            "model": ["type": "BPE", "vocab": Dictionary(uniqueKeysWithValues: Tokenizer.byteSymbols.enumerated().map { ($1, $0) }), "merges": [String]()],
        ] as [String: Any])
    }

    /// A series that takes a waiting render's place, that render started while the door judged: no series is made, the changes stay in the
    /// line — as for one render.
    @Test(arguments: [false, true]) func startedAtTheDoorNothingTakesItsPlace(series: Bool) async throws {
        let library = MirrorStateTests.library()
        defer { try? FileManager.default.removeItem(at: library.root) }
        for file in ModelCard.zImage.files(.int8) {
            let url = URL(fileURLWithPath: library.map(file.place))
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            // Holes of the published sizes, and a tokenizer of the bytes alone: what the door reads.
            if url.lastPathComponent == "tokenizer.json" { try Self.tokenizer().write(to: url); continue }
            #expect(FileManager.default.createFile(atPath: url.path, contents: nil) && truncate(url.path, off_t(file.bytes)) == 0)
        }
        let app = AppState(library: library)
        app.currentJob = LineRecipeTests.job(9, "a quay")
        app.file = [LineRecipeTests.job(1, "a fox")]
        let (gate, opened) = AsyncStream<Void>.makeStream()
        app.door = Task { for await _ in gate {}; return nil }
        let asked = Task { () -> EngineError? in
            do throws(EngineError) {
                if series {
                    let grid = try! RenderGrid(.init(prompt: "a fox", seed: 7, steps: 8), x: .seeds([1, 2]))
                    _ = try await app.enqueueGrid(grid, settings: LineRecipeTests.settings("a fox"), references: [], previews: false, replacing: 1)
                } else { try await app.enqueue([LineRecipeTests.job(4, "a fox in snow")], replacing: 1) }
                return nil
            } catch { return error }
        }
        while app.judging.isEmpty { await Task.yield() }
        app.currentJob = app.file.removeFirst()
        opened.finish()
        let refusal = await asked.value
        #expect(refusal == (series ? .cancelled : nil))
        #expect(app.file.isEmpty && app.judging.isEmpty && app.series.isEmpty && app.shownSeries == nil)
        #expect(app.completed.count == (series ? 2 : 1))
    }
}
