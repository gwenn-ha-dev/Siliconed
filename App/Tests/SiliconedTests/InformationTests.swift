import AppKit
import SwiftUI
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// **Information, over the image** (`InformationPanel`): what it says of a render, when it shows, how it goes.
@MainActor struct InformationTests {
    static func held(_ stage: Engine.Stage, process: Int, neuralEngine: Double? = nil) -> Engine.Held {
        var h = Engine.Held(stage: stage)
        (h.process, h.held, h.budget, h.neuralEngine) = (process, process / 2, 10 << 30, neuralEngine)
        return h
    }

    static func entry(like e: Entry, enlarged: Int? = nil, cropped: Crop.Box? = nil) -> Entry {
        var timings = Engine.Timings()
        (timings.text, timings.denoising, timings.decoding, timings.total) = (1, 44, 3, 48)
        var prints = Engine.Footprints()
        prints.stages = [held(.text, process: 2 << 30), held(.denoising, process: 6 << 30, neuralEngine: 0.28), held(.decoding, process: 3 << 30, neuralEngine: 1)]
        return Entry(ordinal: e.ordinal, job: e.job, png: e.png, vignette: e.vignette, width: e.width, height: e.height, seed: e.seed, timings: timings,
                     footprints: prints, evaluations: 8, settings: e.settings, metadata: [:], enlarged: enlarged, cropped: cropped)
    }

    @Test func anImageSaysItsStagesTheirTimeTheirMemoryAndTheirUnit() throws {
        let w = LineRecipeTests.Window()
        let made = Computed(Self.entry(like: try w.image(1, "a quay")))
        #expect(made.stages.map(\.id) == [.text, .denoising, .decoding])
        #expect(made.stages.map(\.seconds) == [1, 44, 3])
        // The footprint the limit bounds, not what lay above the floor.
        #expect(made.stages.map(\.memory) == [2 << 30, 6 << 30, 3 << 30])
        #expect(made.stages.map(\.units) == ["GPU", String(localized: "GPU and Neural Engine (\(Figures.percent(28)))"), "Neural Engine"])
        #expect(made.shares.map { ($0 * 48).rounded() } == [1, 44, 3])
        #expect(made.headline.contains(Figures.duration(48)) && made.headline.contains(Figures.duration(44)))
        #expect(made.summary.contains(Figures.memory(6 << 30)) && made.summary.contains(Figures.memory(10 << 30)))
    }

    @Test func whatWasNotRenderedHasNoStage() throws {
        let w = LineRecipeTests.Window(), e = try w.image(1, "a quay")
        #expect(Computed(Self.entry(like: e, enlarged: 4)).stages.isEmpty)
        #expect(Computed(Self.entry(like: e, cropped: Crop.Box(x: 0, y: 0, width: 64, height: 64))).stages.isEmpty)
    }

    @Test func aRenderUnderWaySaysTheStageItIsAt() throws {
        let app = LineRecipeTests.Window().app
        #expect(Computed(rendering: app, at: Date()) == nil)
        app.currentJob = LineRecipeTests.job(5, "a dune")
        app.followsRender = true
        #expect(app.hasInformation)
        app.stage = .denoising
        let made = try #require(Computed(rendering: app, at: Date()))
        #expect(made.stages.map(\.id) == [.text, .denoising, .decoding])
        #expect(made.stages.map(\.running) == [false, true, false])
        app.currentJob = nil
    }

    /// The block says its share when it closes: while it runs, its cycles do, and before the first one nothing says « GPU ».
    @Test func theNeuralEnginesShareIsSaidWhileItComputesAndAfter() {
        var h = Self.held(.denoising, process: 1)
        var s = Computed.Stage(id: .denoising, running: true, held: h)
        #expect(s.neuralShare == nil && s.units == nil)
        h.cycles = [.init(rows: 1024, shareable: 4096, unit: 512, seconds: 1), .init(rows: 2048, shareable: 4096, unit: 512, seconds: 1)]
        s.held = h
        #expect(s.neuralShare == 0.5, "the last step's")
        s.running = false
        #expect(s.neuralShare == 0.375, "the whole's")
        #expect(MachineTimeline(series: .init(), held: [h]).neuralShare == 0.375)
        h.cycles = []
        #expect(MachineTimeline(series: .init(), held: [h]).neuralShare == 0 && MachineTimeline(series: .init(), held: [h], live: true).neuralShare == nil)
    }

    /// `SILICONED_DRAWN=<folder>` keeps what was drawn, to look at.
    @Test(arguments: [NSAppearance.Name.darkAqua, .aqua]) func theShareIsDrawn(_ name: NSAppearance.Name) throws {
        let renderer = ImageRenderer(content: VStack(spacing: 16) {
            ForEach([nil, 0, 0.5, 1], id: \.self) { (share: Double?) in UnitsBar(share: share) }
            UnitsBar(share: 0.5, small: true).frame(width: 400)
        }.padding(24).frame(width: 700).background(Palette.column).environment(\.colorScheme, name == .aqua ? .light : .dark))
        var image: CGImage?
        try #require(NSAppearance(named: name)).performAsCurrentDrawingAppearance { image = renderer.cgImage }
        let drawn = try #require(image)
        if let folder = ProcessInfo.processInfo.environment["SILICONED_DRAWN"] {
            try NSBitmapImageRep(cgImage: drawn).representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: folder).appendingPathComponent("units-\(name.rawValue).png"))
        }
    }

    @Test func itStaysFromImageToImageAndHidesWithTheRest() throws {
        let w = LineRecipeTests.Window(), app = w.app
        #expect(!app.hasInformation, "an empty window")
        let a = try w.image(1, "a quay"), b = try w.image(2, "a dune")
        app.show(a.id)
        app.show(information: true)
        #expect(app.showsInformation)
        app.show(b.id)
        #expect(app.showsInformation)
        // The image alone: nothing over it, and Space again brings it back with the rest.
        app.componentsAway = true
        #expect(!app.showsInformation)
        app.componentsAway = false
        #expect(app.showsInformation)
        // Asked from the image alone, it brings the controls back.
        app.show(information: false)
        app.componentsAway = true
        app.show(information: true)
        #expect(app.showsInformation && !app.componentsAway)
        // Several images have none.
        app.lasso([a.id, b.id], kept: [])
        app.compareMarked()
        #expect(app.compares && !app.hasInformation && !app.showsInformation)
        app.unmark()
        app.galleryOpen = true
        #expect(!app.showsInformation)
    }

    @Test func theIconLeadsThereAndBack() async throws {
        let s = BandTests.Shown(), app = s.app
        app.show(try s.w.image(1, "a quay").id)
        #expect(await s.settles(BandTests.ofAnImage + BandTests.ofTheApp), "\(s.names)")
        app.show(information: true)
        #expect(await s.settles(["Gallery", "Back to the Image", "Image Alone", "Star", "Retouch", "Export", "Remove from Gallery"] + BandTests.ofTheApp), "\(s.names)")
        #expect(s.buttons.first { $0.label == "Back to the Image" }?.toolTip?.contains("⌘I") == true)
    }
}
