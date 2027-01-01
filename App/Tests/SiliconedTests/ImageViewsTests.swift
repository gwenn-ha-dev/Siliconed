import AppKit
import SwiftUI
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// **What the views of images decide without a window**: how an image is smoothed, how far it goes, the size it is read at, when a video plays.
@MainActor struct ImageViewsTests {
    // MARK: The zoom

    @Test func theWindowAloneNeverShowsThePixelsAsSquares() {
        // 512 pixels over 1500 points, nearly three each: smooth until one zooms in.
        #expect(Zoom.interpolation(1, pixels: 512, fitted: 1500) == .high)
        #expect(Zoom.interpolation(1.1, pixels: 512, fitted: 1500) == .none)
        // Zoomed in, squares from two points a pixel.
        #expect(Zoom.interpolation(1.9, pixels: 1000, fitted: 1000) == .high)
        #expect(Zoom.interpolation(2, pixels: 1000, fitted: 1000) == .none)
        #expect(Zoom.interpolation(3, pixels: 2048, fitted: 1000) == .high)
        // Pinched towards the gallery.
        #expect(Zoom.interpolation(0.8, pixels: 100, fitted: 1000) == .high)
    }

    @Test func theLimitFollowsTheImageInOneZone() {
        let zone = CGSize(width: 1000, height: 500)
        #expect(Zoom.fitted(CGSize(width: 1024, height: 1024), in: zone) == CGSize(width: 500, height: 500))
        #expect(Zoom.fitted(CGSize(width: 2000, height: 1000), in: zone) == zone)
        #expect(Zoom.fitted(.zero, in: zone) == .zero)
        let square = Zoom.limit(pixels: 1000, fitted: Zoom.fitted(CGSize(width: 1000, height: 1000), in: zone).width)
        let wide = Zoom.limit(pixels: 1000, fitted: Zoom.fitted(CGSize(width: 1000, height: 500), in: zone).width)
        #expect(square == 32 && wide == 16)
    }

    @Test func aPinchIsDrawnWhereItIsReleased() {
        #expect(Zoom.pinched(2, by: 1.5, limit: 16) == 3)
        #expect(Zoom.pinched(2, by: 20, limit: 16) == 16, "never past the limit, to come back from")
        #expect(Zoom.pinched(2, by: 0.1, limit: 16) == 1)
        #expect(Zoom.pinched(1, by: 0.5, limit: 16) == 0.5, "towards the gallery")
    }

    @Test func aDraggedImageStaysInItsZone() {
        let zone = CGSize(width: 1000, height: 600), shown = CGSize(width: 600, height: 600)
        // Twice as large: 100 beyond each side and 300 above and below, and a quarter of the zone.
        let far = Zoom.clamped(CGSize(width: 9000, height: -9000), shown: shown, zoom: 2, in: zone)
        #expect(far == CGSize(width: 350, height: -450))
        #expect(Zoom.clamped(CGSize(width: 40, height: -30), shown: shown, zoom: 2, in: zone) == CGSize(width: 40, height: -30))
        #expect(Zoom.clamped(.zero, shown: shown, zoom: 1, in: zone) == .zero)
    }

    // MARK: The size read

    @Test func anImageIsReadAtItsSizeOnTheScreenByRungs() {
        func pixels(_ points: CGFloat, _ scale: CGFloat = 2, image: Int = 2048) -> Int? {
            ScreenImage.pixels(points: points, scale: scale, thumbnail: 480, image: image)
        }
        #expect(pixels(240) == nil, "the thumbnail covers it")
        #expect(pixels(480, 1) == nil)
        #expect(pixels(241) == 512)
        #expect(pixels(300) == 768 && pixels(384) == 768, "one rung, one reading")
        #expect(pixels(385) == 1024)
        #expect(pixels(1024, image: 1000) == 1000, "never more than the image has")
        #expect(pixels(1024, image: 480) == nil)
    }

    @Test func theImageReadHasThePixelsAsked() async throws {
        let png = try PNG.data(MirrorStateTests.image(600))
        #expect(await ScreenImage.read(png, side: 512).image?.width == 512)
        #expect(await ScreenImage.read(Data([1, 2, 3]), side: 512).image == nil)
    }

    // MARK: A video

    @Test func aVideoOutOfSightPausesAndGoesOn() {
        var a = MoviePlayer.Attention()
        #expect(a.turns(inSight: true, playing: true) == nil)
        #expect(a.turns(inSight: false, playing: true) == .pause)
        // The window hidden under the gallery already open: nothing more.
        #expect(a.turns(inSight: false, playing: false) == nil)
        #expect(a.turns(inSight: true, playing: false) == .play)
        // Paused by hand, it stays so.
        #expect(a.turns(inSight: false, playing: false) == nil)
        #expect(a.turns(inSight: true, playing: false) == nil)
    }

    @Test func aVideosFileGoesWithWhatHoldsIt() throws {
        var film: MoviePlayer.Film? = MoviePlayer.Film(Data([1, 2, 3]), "mp4")
        let path = film?.url.path ?? ""
        #expect(FileManager.default.fileExists(atPath: path))
        film = nil
        #expect(!FileManager.default.fileExists(atPath: path))
    }

    // MARK: The renders that wait

    @Test func aWaitingTileIsMadeAgainOnlyWhenItsRenderChanges() {
        let job = LineRecipeTests.job(3, "a fox")
        var changed = job
        changed.settings.prompt = "a hare"
        #expect(GalleryItem(.waiting(job, place: 1)).says(as: GalleryItem(.waiting(job, place: 2))))
        #expect(!GalleryItem(.waiting(job, place: 1)).says(as: GalleryItem(.waiting(changed, place: 1))))
        #expect(!GalleryItem(.waiting(job, place: 1)).says(as: GalleryItem(.live(job))))
        #expect(GalleryItem(.new).says(as: GalleryItem(.new)) && !GalleryItem(.new).says(as: GalleryItem(.begun)))
    }

    @Test func theQueueIsCountedOnceForAllItsRenders() {
        let app = LineRecipeTests.Window().app
        let plan = DenoisingPlan(startStep: 0, startSigma: 1, evaluations: 8)
        let jobs = (1...3).map {
            Job(ordinal: $0, settings: LineRecipeTests.settings("a fox"), seeds: [9], references: [], previews: false, defaultSteps: 8, plan: plan)
        }
        app.file = jobs
        app.speeds[jobs[0].speedKey] = Speed(full: 1, text: 1, image: 0, decoding: 1)
        // The shape is still to prepare: the first starts at once, what follows it is a minimum.
        app.preparedShapes = []
        #expect(app.queueStarts(at: Date()).starts == [1: .init(seconds: 0, isComplete: true), 2: .init(seconds: 10, isComplete: false),
                                                3: .init(seconds: 20, isComplete: false)])
        app.preparedShapes = [app.shape(of: jobs[0])]
        let ready = app.queueStarts(at: Date())
        #expect(ready.starts[3] == .init(seconds: 20, isComplete: true) && ready.end == .init(seconds: 30, isComplete: true))
    }
}
