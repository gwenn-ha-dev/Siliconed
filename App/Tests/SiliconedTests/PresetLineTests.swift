import AppKit
import SwiftUI
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// **The presets as the line uses them** (`AppState+Presets`), on a library with no model: two are said to be there, nothing renders.
@MainActor struct PresetLineTests {
    typealias Window = LineRecipeTests.Window

    private func window() throws -> Window {
        let w = Window()
        w.app.readySet = ["z-image", "anima"]
        w.app.missing = nil
        try w.image(1, "a quay")
        return w
    }

    /// A preset of the line, eight steps, at another size than the image's.
    private func night(_ app: AppState) -> Preset {
        var s = app.keptRack
        (s.width, s.height) = (832, 1216)
        return Preset(name: "Night", model: app.identifier, settings: s)
    }

    @Test func aPresetChosenIsAChangeLikeAnother() throws {
        let w = try window(), app = w.app
        app.presets.save(night(app))
        let p = try #require(app.presets.named("Night"))
        #expect(app.preset == nil)
        w.act { #expect(app.use(p)) }
        #expect(app.lineState.saysNew && app.prompt == "a quay" && app.format.width == 832)
        #expect(app.preset == p && !app.presetRetouched && app.presetToUpdate == nil)
        w.undo.undo()
        #expect(app.lineState.untouched && app.format.width == 512)
        // The image's own recipe is not said to be the preset's; what it brings can still go in it.
        #expect(app.preset == nil && app.presetToUpdate == p)
    }

    @Test func aPresetRetouchedIsUpdated() throws {
        let w = try window(), app = w.app
        app.presets.save(night(app))
        w.act { #expect(app.use(app.presets.named("Night")!)) }
        w.act { app.format = RecommendedFormat(1024, 1024) }
        #expect(app.preset?.name == "Night" && app.presetRetouched && app.presetToUpdate?.name == "Night")
        #expect(app.savePreset("Night") != nil)
        #expect(!app.presetRetouched && app.presetToUpdate == nil && app.presets.named("Night")?.settings.width == 1024)
        // Equal to another: that one, not the first retouched.
        var day = night(app)
        day.name = "Day"
        app.presets.save(day)
        w.act { app.format = RecommendedFormat(832, 1216) }
        #expect(app.preset?.name == "Day" && !app.presetRetouched)
    }

    @Test func aPresetWhoseModelIsGoneIsNotUsed() throws {
        let w = try window(), app = w.app
        let p = Preset(name: "Sea", model: "krea2-turbo", settings: app.keptRack)
        app.presets.save(p)
        #expect(!app.use(p) && app.lineState.untouched)
        #expect(app.remove(p) && app.presets.presets.isEmpty)
    }

    @Test func aPresetIsSaidByItsModelAndWhatSetsItApart() throws {
        let app = try window().app
        var p = night(app)
        #expect(app.presetWords(p) == "\(app.modelName("z-image")) · \(Figures.size(832, 1216))")
        p.settings = KeptSettings(RackSettings(loras: [.init(path: "/x/ink.safetensors", strength: 0.8, on: true), .init(path: "/x/off.safetensors", strength: 1, on: false)],
                                               steps: 8, solver: .euler, width: 832, height: 1216), keeping: nil, negativeStrengths: true)
        #expect(app.presetWords(p) == "\(app.modelName("z-image")) · \(app.loraName("ink.safetensors")) \(0.8.formatted())")
    }

    /// What another model would cost: learned in the session at the settings kept for it, else nothing.
    @Test func aModelNeverRenderedHasNoCost() throws {
        let app = try window().app
        let anima = try #require(app.cards.first { $0.id == "anima" })
        #expect(app.costOnceChosen(anima) == nil)
    }

    /// The menu and the head of the panel lay out with every kind of row, in the width they are given.
    @Test func theMenuAndTheBlockAreDrawn() async throws {
        let app = try window().app
        app.presets.save(night(app))
        app.presets.save(Preset(name: "A preset whose name is far too long for one row of it", model: "krea2-turbo", settings: app.keptRack))
        app.chosenPreset = "Night"
        for (name, view, width) in [("menu", AnyView(ModelMenu(app: app).padding(6)), CGFloat(330)), ("block", AnyView(PresetBlock(app: app).padding(11)), 360)] {
            let host = NSHostingView(rootView: view.frame(width: width))
            let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: width, height: 600), styleMask: [.borderless], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.contentView = host
            for _ in 0..<5 { host.layoutSubtreeIfNeeded(); try await Task.sleep(for: .milliseconds(50)) }
            let size = host.fittingSize
            #expect(size.width == width && size.height > 60 && size.height < 600, "\(name): \(size)")
        }
    }
}
