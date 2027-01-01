import AppKit
import Testing
@testable import SiliconedApp

/// **The stars** (issue 24): what the filter shows is what the gestures act on, and emptying the gallery spares them. Nothing renders.
@MainActor struct StarTests {
    @Test func aStarGoesOnAllOrOffThemAll() throws {
        let (w, i) = try GalleryTests.session(), app = w.app
        app.star([i[1]], on: true)
        app.toggleStar([i[1], i[3]])
        #expect(app.starred == [i[1].id, i[3].id])
        app.toggleStar([i[1], i[3]])
        #expect(app.starred.isEmpty && !app.hasStars)
    }

    @Test func filteredTheGesturesStayAmongTheStars() throws {
        let (w, i) = try GalleryTests.session(), app = w.app
        app.star([i[0], i[2], i[4]], on: true)
        app.galleryOpen = true
        app.filterStars(true)
        app.show(i[0].id)
        app.chooseAdjacent(1)
        #expect(app.selection == i[2].id)
        app.chooseAdjacent(1)
        app.chooseAdjacent(1)
        #expect(app.selection == i[4].id)
        app.markAll()
        #expect(app.marked == [i[0].id, i[2].id, i[4].id])
        app.show(i[0].id)
        app.click(i[2].id, modifiers: .shift)
        #expect(app.marked == [i[0].id, i[2].id])
        app.show(i[2].id)
        w.act { app.delete(i[2]) }
        #expect(app.selection.map { [i[0].id, i[4].id].contains($0) } == true)
    }

    @Test func whatLeavesSightIsNoLongerChosen() throws {
        let (w, i) = try GalleryTests.session(), app = w.app
        app.star([i[0], i[4]], on: true)
        app.galleryOpen = true
        app.show(i[1].id)
        app.filterStars(true)
        #expect(app.targets.isEmpty)
        app.show(i[0].id)
        app.toggleStar(app.targets)
        #expect(app.targets.isEmpty && app.filtersStars)
        // The last star gone, every image is back.
        app.star([i[4]], on: false)
        #expect(!app.filtersStars && !app.starsOnly && i.allSatisfy(app.isInSight))
    }

    /// The filter put on over an image without a star, then the gallery opened: ⌫ has nothing to remove.
    @Test func whatTheFilterHidesIsNotChosenAsTheGalleryOpens() throws {
        let (w, i) = try GalleryTests.session(), app = w.app
        app.star([i[0]], on: true)
        app.show(i[1].id)
        app.filterStars(true)
        app.zoom(.gallery)
        #expect(app.galleryOpen && app.targets.isEmpty && app.chosenEntry == nil)
        app.zoom(.zoomIn)
        #expect(app.chosenEntry?.id == i[1].id)
    }

    /// Every starred image removed, the filter is over: the next star hides nothing.
    @Test func theFilterEndsWithTheLastStarredImage() throws {
        let (w, i) = try GalleryTests.session(), app = w.app
        app.star([i[0]], on: true)
        app.galleryOpen = true
        app.filterStars(true)
        w.act { app.delete(i[0]) }
        app.star([i[1]], on: true)
        #expect(!app.filtersStars && i[2...].allSatisfy(app.isInSight))
    }

    /// ⌘Z under the filter: what comes back is marked, so it is seen.
    @Test func whatComesBackIsInSight() throws {
        let (w, i) = try GalleryTests.session(), app = w.app
        app.star([i[1]], on: true)
        app.saved = Set(i.map(\.id))
        app.galleryOpen = true
        app.filterStars(true)
        w.act { app.clearHistory() }
        w.undo.undo()
        #expect(app.history.count == i.count && !app.marked.isEmpty && app.targets.allSatisfy(app.isInSight))
    }

    @Test func emptyingTheGallerySparesThem() throws {
        let (w, i) = try GalleryTests.session(), app = w.app
        app.star([i[1], i[3]], on: true)
        app.saved = Set(i.map(\.id))
        w.act { app.clearHistory() }
        #expect(app.history.map(\.id) == [i[3].id, i[1].id])
        app.clearHistory()
        #expect(app.history.count == 2)
    }

    @Test func aStarComesBackWithItsImage() throws {
        let (w, i) = try GalleryTests.session(), app = w.app
        app.star([i[1]], on: true)
        w.act { app.delete(i[1]) }
        #expect(!app.hasStars)
        w.undo.undo()
        #expect(app.history.first { $0.id == i[1].id }.map(app.isStarred) == true)
    }

    /// A render followed hides the image still chosen: nothing removes, stars nor crops it, over the canvas or in the gallery, until it is
    /// looked at — or several are marked in the gallery.
    @Test func whatARenderHidesIsNotActedOn() throws {
        let (w, i) = try GalleryTests.session(), app = w.app
        app.currentJob = LineRecipeTests.job(9, "a cliff")
        app.followsRender = true
        #expect(app.chosenUnseen && app.seenTargets.isEmpty)
        #expect(app.chosenEntry != nil && !app.targets.isEmpty, "still chosen under the render, greyed by `chosenUnseen`")
        app.zoom(.gallery)
        #expect(app.galleryOpen && app.seenTargets.isEmpty)
        app.markAll()
        #expect(app.followsRender && !app.chosenUnseen && app.seenTargets.count == i.count)
        app.galleryOpen = false
        #expect(app.seenTargets.isEmpty)
        app.show(i[1].id)
        #expect(app.seenTargets.map(\.id) == [i[1].id])
        app.currentJob = nil
    }

    /// ⌘Q ended a download without a word.
    @Test func quittingAsksOverAnInstallationOnly() throws {
        let app = try GalleryTests.session().0.app
        #expect(!app.installationRuns)
        app.libraryJob = "Installing Z-Image"
        app.libraryJobTask = .installing("z-image")
        #expect(app.installationRuns)
        app.libraryJobTask = .other
        #expect(!app.installationRuns)
        app.libraryJob = nil
    }

    /// ⌥⌘A over an image being cropped marked them all behind it.
    @Test func croppingNothingIsMarked() throws {
        let (w, i) = try GalleryTests.session(), app = w.app
        app.cropping = CropSession(target: .entry(i[0].id), image: try MirrorStateTests.image(1024))
        app.markAll()
        #expect(app.marked.isEmpty && !app.galleryOpen)
        app.cropping = nil
        app.markAll()
        #expect(app.marked.count == i.count)
    }
}
