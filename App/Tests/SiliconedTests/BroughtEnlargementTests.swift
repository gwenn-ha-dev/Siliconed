import Foundation
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// **An image brought in, enlarged by a restorer**: a job without a prompt, and a result without a recipe.
@MainActor struct BroughtEnlargementTests {
    private func file() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appending(path: "brought-\(UUID().uuidString).png")
        try MirrorStateTests.png().write(to: url)
        return url
    }

    /// `enlarge FILE --detailed` reads the file, then asks for the model, which this library does not have; a missing file is said.
    @Test func theCommandTakesAFile() throws {
        let app = LineRecipeTests.Window().app, remote = RemoteControl(app: app), url = try file()
        defer { try? FileManager.default.removeItem(at: url) }
        func code(_ word: String) -> String? {
            do { _ = try remote.enlargeDetailed([word, "--detailed"], cwd: "/"); return nil } catch { return (error as? RemoteControl.Refusal)?.code }
        }
        #expect(code(url.path) == "model")
        #expect(code(url.path + ".gone") == "ref")
        #expect(code("i7") == "unknown_image")
    }

    /// `subjects add` takes a file or an image of the history, as `lab add` does.
    @Test func aSubjectIsMadeOfAnImageOfTheHistory() throws {
        let w = LineRecipeTests.Window(), remote = RemoteControl(app: w.app), url = try file()
        defer { try? FileManager.default.removeItem(at: url) }
        let e = try w.image(4, "a quay")
        _ = try remote.subjects(["add", "i4", "--name", "quay", "--kind", "place", "--second", url.path], cwd: "/")
        #expect(w.app.subjects.subject(named: "quay")?.pictures.count == 2 && w.app.history.first?.id == e.id)
        #expect(throws: RemoteControl.Refusal.self) { try remote.subjects(["add", "i9", "--name", "dune", "--kind", "place"], cwd: "/") }
        #expect(w.app.subjects.subject(named: "dune") == nil)
    }

    @Test func itsJobAndItsImageHaveNoRecipe() throws {
        let app = LineRecipeTests.Window().app, url = try file()
        defer { try? FileManager.default.removeItem(at: url) }
        app.holdQueue()
        let image = try #require(ReferenceImage.file(url)), r = Restorer.all[0]
        let job = app.enqueue(app.enlargeable(image), by: r, factor: 2, strength: 4)
        #expect(job.settings.prompt.isEmpty && job.modelName == r.name)
        #expect(job.settings.format.width == 2 * image.width && job.enlargement?.source.name == url.lastPathComponent)

        app.prompt = "a lighthouse"
        let model = app.identifier
        let e = Entry(ordinal: 1, job: job.ordinal, png: try MirrorStateTests.png(), vignette: try MirrorStateTests.image(), width: 16, height: 16,
                      seed: 0, timings: Engine.Timings(), footprints: Engine.Footprints(), evaluations: 0, settings: job.settings, metadata: [:],
                      enlarged: 2, enlargedFrom: try MirrorStateTests.png(), brought: image)
        let recipe = app.recipe(of: e)
        #expect(recipe.prompt.isEmpty && recipe.model == model)
        #expect(recipe.inputs.map(\.role) == [.neutral] && recipe.inputs[0].shown.same(image))
        #expect(!app.canVary(e) && app.redo(e) == nil && app.problem != nil)
        #expect(!e.legend.contains("seed"))
    }

    /// An image of the line that came from the history is enlarged as the history's own: its recipe goes with it.
    @Test func anImageOfTheHistoryKeepsItsRecipe() throws {
        let w = LineRecipeTests.Window(), e = try w.image(3, "a lighthouse")
        let image = try #require(w.app.fromHistory(e))
        #expect(w.app.enlargeable(image).entry?.id == e.id)
    }
}
