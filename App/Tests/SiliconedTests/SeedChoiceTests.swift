import Foundation
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// **What the next image keeps of the seed** (`SeedChoice`), and how many images: on a library with no model, nothing renders here.
@MainActor struct SeedChoiceTests {
    typealias Window = LineRecipeTests.Window

    @Test func eachChoiceIsWhatTheRenderTakes() throws {
        let w = Window(), app = w.app
        try w.image(1, "a quay")
        #expect(app.seedChoice == .random)
        let drawn = app.seedAtTheClick()
        #expect(drawn.seed != 7 && drawn.variations.isEmpty)
        w.act { app.choose(.same) }
        let same = app.seedAtTheClick()
        #expect(same.seed == 7 && same.variations.isEmpty)
    }

    /// A choice is a change like another: it begins a new image, and the first choice again is the image's own recipe.
    @Test func aChoiceBeginsAnImageAndGoesBack() throws {
        let w = Window(), app = w.app
        try w.image(1, "a quay")
        app.missing = nil
        w.act { app.choose(.same) }
        #expect(app.lineState.saysNew)
        #expect(LineView.title(app, renders: 1) == String(localized: "Generate"))
        w.act { app.choose(.random) }
        #expect(app.lineState.untouched)
        #expect(LineView.title(app, renders: 1) == String(localized: "Generate Another"))
    }

    /// A variation's very seed makes it again; another number leaves the variation out.
    @Test func aVariationKeepsItsOwn() throws {
        let w = Window(), app = w.app
        let first = Variation(seed: 81, strength: 0.1)
        var s = LineRecipeTests.settings("a quay")
        s.variations = [first]
        app.admit(Entry(ordinal: 1, job: 0, png: try MirrorStateTests.png(), vignette: try MirrorStateTests.image(), width: 512, height: 512, seed: 7,
                        timings: Engine.Timings(), footprints: Engine.Footprints(), evaluations: 1, settings: s, metadata: [:]),
                  image: try MirrorStateTests.image(), shows: true)
        #expect(app.seedAtTheClick().variations.isEmpty, "a seed drawn has none")
        w.act { app.choose(.same) }
        #expect(app.seedAtTheClick().variations == [first])
        w.act { app.seed = 8 }
        #expect(app.seedAtTheClick() == (8, []))
    }

    @Test func aSeedKeptWithNoneYetIsDrawn() throws {
        let w = Window(), app = w.app
        w.act { app.choose(.same) }
        #expect(app.seedChoice == .same && app.seedShown)
        let e = try w.image(1, "a quay")
        var cropped = e
        cropped.cropped = Crop.Box(x: 0, y: 0, width: 256, height: 256)
        #expect(app.noOwnSeed(cropped) != nil && app.noOwnSeed(e) == nil)
    }

    /// A LoRA's box: ticked it enters at its own strength, unticked it leaves; a strength set by hand is kept, off.
    @Test func aLoRAIsABox() {
        let app = Window().app, path = "/loras/ink.safetensors"
        app.tick(path, true)
        #expect(app.loras.map(\.strength) == [0.8] && app.loras[0].on)
        app.tick(path, false)
        #expect(app.loras.isEmpty)
        app.tick(path, true)
        app.loras[0].strength = 0.5
        app.tick(path, false)
        #expect(app.loras.map(\.on) == [false])
        app.tick(path, true)
        #expect(app.loras.map(\.strength) == [0.5] && app.loras[0].on)
    }

    /// Several images: consecutive seeds; beside another setting that varies, one axis of its grid.
    @Test func severalImagesFollowTheChoice() throws {
        let w = Window(), app = w.app
        try w.image(1, "a {quay|dune}")
        w.act { app.prompt = "a quay"; app.batch = 3 }
        let seeds = try #require(try app.seriesGrid(seed: 100).get())
        #expect(seeds.cells.map(\.seed) == [100, 101, 102])
        w.act { app.prompt = "a {quay|dune}" }
        #expect(app.seriesReading.renders == 6 && app.seriesReading.blocker == nil)
    }

    /// **Seeds compared**: listed, each its own cell, never beside the lot; any other choice of the seed takes them away.
    @Test func seedsComparedAreTheSeedsListed() throws {
        let w = Window(), app = w.app
        try w.image(1, "a quay")
        #expect(app.draftBracket(.seed).seeds == [7, 8, 9], "from the image's")
        w.act { app.batch = 4 }
        w.act { app.setBracket(Bracket(key: .seed, seeds: [7, 42, 3]), at: 0) }
        #expect(app.batch == 1 && app.varies(.seed) && !app.varies(.seeds) && app.lineState.saysNew)
        let grid = try #require(try app.seriesGrid(seed: app.seedAtTheClick().seed).get())
        #expect(grid.cells.map(\.seed) == [7, 42, 3] && !grid.variesSeedsAlone)
        #expect(app.command().contains("seed=7,42,3"))
        // Its recipe taken up again has them.
        app.brackets = []
        app.setSeries(from: grid)
        #expect(app.bracket(.seed)?.seeds == [7, 42, 3])
        w.act { app.setImages(2) }
        #expect(!app.varies(.seed) && app.batch == 2)
        w.act { app.setBracket(Bracket(key: .seed, seeds: [1, 2]), at: 0) }
        w.act { app.choose(.random) }
        #expect(!app.varies(.seed) && app.seriesReading.renders == 1)
    }
}
