import AppKit
import SwiftUI
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// **The gallery flat**: every image is one of its own, a series' too, over its yellow line; with images made here, nothing renders.
@MainActor struct GalleryTests {
    /// A series of three step counts, its cells the jobs 10, 11, 12.
    static func series(_ w: LineRecipeTests.Window, _ axis: RenderGrid.Axis = .steps([4, 8, 12])) throws -> GridRun {
        let grid = try RenderGrid(.init(prompt: "a fox", seed: 7, steps: 8), x: axis)
        var run = GridRun(ordinal: 1, grid: grid, settings: LineRecipeTests.settings("a fox"), jobs: [10, 11, 12], references: 0)
        run.cellJobs = run.jobs.map { LineRecipeTests.job($0, "a fox") }
        w.app.series[1] = run
        for (i, job) in run.jobs.enumerated() { w.app.gridCells[job] = (1, i) }
        return run
    }

    /// i1, a series (i2 i3 i4), i5.
    static func session() throws -> (w: LineRecipeTests.Window, images: [Entry]) {
        let w = LineRecipeTests.Window()
        _ = try series(w)
        return (w, [try w.image(1, "a quay"), try w.image(2, "a fox", job: 10), try w.image(3, "a fox", job: 11), try w.image(4, "a fox", job: 12),
                    try w.image(5, "a dune")])
    }

    // MARK: Its menus

    /// A menu opened from AppKit reads the Mac's language: with an empty locale, every phrase showed as its English key.
    @Test func itsMenusHaveTheLanguageOfTheMac() {
        struct Said: View {
            @Environment(\.locale) var locale
            var body: some View { Button(locale.identifier as String) {} }
        }
        let menu = GalleryView.hosted(Said())
        menu.update()
        #expect(menu.items.map(\.title) == [Locale.current.identifier])
    }

    // MARK: The order, the keys

    @Test func theArrowsGoFromImageToImageOpenOrNot() throws {
        let (w, i) = try Self.session(), app = w.app
        for open in [false, true] {
            app.show(i[0].id)
            app.galleryOpen = open
            for n in 1...4 { app.chooseAdjacent(1); #expect(app.selection == i[n].id && app.targets.map(\.id) == [i[n].id]) }
            app.chooseAdjacent(1)
            #expect(app.selection == i[4].id)
            app.chooseEnd(oldest: true)
            #expect(app.selection == i[0].id)
            app.chooseEnd(oldest: false)
            #expect(app.selection == i[4].id)
        }
    }

    @Test func aStepBackFromAnImageOfASeriesIsTheGallery() throws {
        let (w, i) = try Self.session(), app = w.app
        app.show(i[2].id)
        app.zoom(.gallery)
        #expect(app.galleryOpen && app.shownSeries == nil && app.targets.map(\.id) == [i[2].id])
        // From the grid too, where no one image was looked at.
        app.galleryOpen = false
        app.shownSeries = 1
        app.zoom(.gallery)
        #expect(app.galleryOpen && app.targets.isEmpty)
    }

    @Test func aRunAndALassoTakeTheImagesOneByOne() throws {
        let (w, i) = try Self.session(), app = w.app
        app.galleryOpen = true
        app.click(i[1].id, modifiers: [])
        #expect(app.targets.map(\.id) == [i[1].id], "an image of a series is one image")
        app.click(i[2].id, modifiers: .command)
        #expect(app.targets.map(\.id) == [i[1].id, i[2].id], "in the gallery's order")
        app.click(i[0].id, modifiers: [])
        app.click(i[2].id, modifiers: .shift)
        #expect(app.targets.map(\.id) == i[0...2].map(\.id))
        // One taken out by ⌘: ⇧ goes on from the one left, which wears the edge.
        app.click(i[0].id, modifiers: [])
        app.click(i[1].id, modifiers: .command)
        app.click(i[1].id, modifiers: .command)
        #expect(app.targets.map(\.id) == [i[0].id])
        app.click(i[3].id, modifiers: .shift)
        #expect(app.targets.map(\.id) == i[0...3].map(\.id))
        app.lasso([i[3].id, i[4].id], kept: [])
        #expect(app.targets.map(\.id) == [i[3].id, i[4].id] && app.selection == i[3].id)
    }

    @Test func seedsAloneHaveNoLine() throws {
        let w = LineRecipeTests.Window()
        _ = try Self.series(w, .consecutiveSeeds(count: 3))
        #expect(w.app.ruled((1, 0)) == nil)
        _ = try Self.series(w, .seeds([7, 42, 3]))
        #expect(w.app.ruled((1, 0)) != nil, "seeds compared have theirs")
        let run = try Self.series(w)
        #expect(w.app.ruled((1, 0)) != nil && w.app.ruled(nil) == nil)
        #expect(w.app.cellWords(1, of: run).contains("8"))
    }

    // MARK: What a gesture in the gallery puts in the line

    @Test func theNewImageIsTakenUpAgainFromTheGallery() throws {
        let (w, i) = try Self.session(), app = w.app
        app.show(i[0].id)
        #expect(!app.hasBegun)
        w.act { app.prompt = "a quay at night" }
        app.zoom(.gallery)
        #expect(app.hasBegun && app.begunPrompt == "a quay at night")
        app.show(i[4].id)
        app.resumeImage()
        #expect(!app.galleryOpen && app.selection == i[0].id && app.prompt == "a quay at night" && app.lineState.saysNew)
        // Looked at from elsewhere, it still says what is written of it.
        app.show(i[4].id)
        #expect(app.hasBegun && app.begunPrompt == "a quay at night" && app.prompt == "a dune")
    }

    @Test func aGestureOnAnImageOfTheGalleryStartsFromItsRecipe() throws {
        let (w, i) = try Self.session(), app = w.app
        app.show(i[0].id)
        app.zoom(.gallery)
        app.open(i[4])
        #expect(!app.galleryOpen && app.prompt == "a dune" && app.lineState.place == .image(i[4].id))
        // Already looked at, what is being written stays.
        w.act { app.prompt = "a dune in snow" }
        app.open(i[4])
        #expect(app.prompt == "a dune in snow" && app.lineState.saysNew)
    }

    @Test func anImageSentToTheLineGoesInTheImageBegun() throws {
        let (w, i) = try Self.session(), app = w.app
        app.show(i[0].id)
        w.act { app.prompt = "a quay at night" }
        app.zoom(.gallery)
        app.click(i[4].id, modifiers: [])
        app.bringLine()
        #expect(!app.galleryOpen && app.prompt == "a quay at night" && app.lineState.saysNew)
    }

    // MARK: Comparing

    @Test func theOneKeptGivesTheLineItsRecipe() throws {
        let (w, i) = try Self.session(), app = w.app
        app.galleryOpen = true
        app.lasso([i[0].id, i[4].id], kept: [])
        #expect(!app.compares)
        app.compareMarked()
        #expect(app.compares && app.targets.map(\.id) == [i[0].id, i[4].id], "the older on the left")
        app.show(app.targets[1].id)
        #expect(!app.compares && app.prompt == "a dune" && app.lineState.untouched)
    }

    @Test func aNewImageLeavesTheComparison() throws {
        let (w, i) = try Self.session(), app = w.app
        app.galleryOpen = true
        app.lasso([i[0].id, i[4].id], kept: [])
        app.compareMarked()
        app.newImage()
        #expect(!app.compares && app.blank && app.prompt.isEmpty)
    }

    /// An image removed from a comparison: it goes on between the others, then gives way to the last one.
    @Test func aComparisonGoesOnWithoutAnImageRemoved() throws {
        let (w, i) = try Self.session(), app = w.app
        app.galleryOpen = true
        app.lasso([i[0].id, i[1].id, i[4].id], kept: [])
        app.compareMarked()
        w.act { app.delete(i[2]) }
        #expect(app.compares && app.targets.count == 3, "one that was not compared")
        w.act { app.delete(i[4]) }
        #expect(app.compares && app.targets.map(\.id) == [i[0].id, i[1].id] && app.selection.map(app.marked.contains) == true)
        w.act { app.delete(i[1]) }
        #expect(!app.compares && app.marked.isEmpty && app.selection == i[0].id)
    }

    @Test func whatChangesFromOneRecipeToAnother() throws {
        func entry(_ prompt: String, seed: UInt64 = 7, _ change: (inout RenderSettings) -> Void = { _ in }) throws -> Entry {
            var s = LineRecipeTests.settings(prompt)
            change(&s)
            return Entry(ordinal: 1, job: 0, png: try MirrorStateTests.png(), vignette: try MirrorStateTests.image(), width: s.format.width, height: s.format.height,
                         seed: seed, timings: Engine.Timings(), footprints: Engine.Footprints(), evaluations: 1, settings: s, metadata: [:])
        }
        func between(_ a: Entry, _ b: Entry) -> [RecipeChange] { RecipeChange.between(a, b) { $0 } }
        let a = try entry("a woman in black, smiling")
        #expect(between(a, try entry("a woman in black, smiling")).isEmpty)
        #expect(between(a, try entry("a woman in yellow, smiling", seed: 8)).map(\.what) == [.prompt, .seed])
        #expect(between(a, try entry("a woman in yellow, smiling")) == [RecipeChange(what: .prompt, from: "black", to: "yellow")])
        #expect(between(a, try entry("a woman in black, smiling") { $0.steps = 12 }).map(\.what) == [.steps])
        #expect(between(a, try entry("a woman in black, smiling") { $0.guidance = 3 }).map(\.what) == [.guidance])
        #expect(between(a, try entry("a woman in black, smiling") { $0.format = RecommendedFormat(768, 512) }).map(\.what) == [.size])
        // Another model: its own guidance goes with it.
        #expect(between(a, try entry("a woman in black, smiling") { $0.identifier = "anima"; $0.modelName = "Anima"; $0.guidance = 3 })
                == [RecipeChange(what: .model, from: "Z-Image", to: "Anima")])
        // A LoRA put in the stack and off changes nothing.
        let on = try entry("a woman in black, smiling") { $0.loras = [LoRASlot(path: "x", strength: 0.5)] }
        #expect(between(a, on).map(\.what) == [.loras])
        // The sentence reads the words that change; a long passage is named.
        #expect(RecipeChange(what: .prompt, from: "black", to: "yellow").words.contains("yellow"))
        #expect(!RecipeChange(what: .prompt, from: String(repeating: "word ", count: 30), to: "x").words.contains("word word"))
        #expect(!RecipeChange.sentence([]).isEmpty)
    }

    // MARK: The mouse, in a window

    @MainActor final class Shown {
        let s = BandTests.Shown()
        var app: AppState { s.app }
        private var gallery: GalleryView? {
            func find(_ v: NSView) -> GalleryView? { (v as? GalleryView) ?? v.subviews.lazy.compactMap(find).first }
            return s.window.contentView.flatMap(find)
        }
        var tiles: NSView? {
            func find(_ v: NSView) -> NSScrollView? { (v as? NSScrollView) ?? v.subviews.lazy.compactMap(find).first }
            return gallery.flatMap(find)?.documentView
        }
        var lines: [SeriesRule] { tiles?.subviews.compactMap { $0 as? SeriesRule } ?? [] }

        func until(_ true: () -> Bool) async -> Bool {
            for _ in 0..<100 {
                s.window.layoutIfNeeded()
                if `true`() { return true }
                try? await Task.sleep(for: .milliseconds(50))
            }
            return false
        }

        func click(_ p: NSPoint, count: Int = 1, _ flags: NSEvent.ModifierFlags = []) throws {
            let tiles = try #require(tiles), at = tiles.convert(p, to: nil)
            for (type, act) in [(NSEvent.EventType.leftMouseDown, NSView.mouseDown), (.leftMouseUp, NSView.mouseUp)] {
                let event = try #require(NSEvent.mouseEvent(with: type, location: at, modifierFlags: flags, timestamp: 0, windowNumber: s.window.windowNumber, context: nil,
                                                             eventNumber: 0, clickCount: count, pressure: 1))
                act(tiles)(event)
            }
        }
    }

    @Test func aLineIsClickedForItsGridAndATileForItsImage() async throws {
        let shown = Shown(), app = shown.app, w = shown.s.w
        _ = try Self.series(w)
        let i = [try w.image(1, "a quay"), try w.image(2, "a fox", job: 10), try w.image(3, "a fox", job: 11), try w.image(4, "a fox", job: 12), try w.image(5, "a dune")]
        app.galleryOpen = true
        #expect(await shown.until { !shown.lines.isEmpty })
        // Squares of 190 and 12 between: three to a row of 960, four to it; the series is on one row or two, a line under each piece.
        let layout = GalleryLayout(shapes: i.map { _ in CGSize(width: 1, height: 1) } + [CGSize(width: 3, height: 2)], series: [nil, 1, 1, 1, nil, nil],
                                   width: try #require(shown.tiles).bounds.width, side: app.thumbnailSide)
        #expect(shown.lines.map(\.frame).sorted { $0.minY < $1.minY } == layout.rules.map(\.frame))
        try shown.click(NSPoint(x: layout.frames[2].midX, y: layout.frames[2].midY))
        #expect(app.galleryOpen && app.targets.map(\.id) == [i[2].id])
        let line = layout.rules[0].frame
        try shown.click(NSPoint(x: line.midX, y: line.midY))
        #expect(!app.galleryOpen && app.shownSeries == 1)
        app.zoom(.gallery)
        #expect(await shown.until { !shown.lines.isEmpty })
        try shown.click(NSPoint(x: layout.frames[2].midX, y: layout.frames[2].midY), count: 2)
        #expect(!app.galleryOpen && app.shownSeries == nil && app.selection == i[2].id)
    }
}
