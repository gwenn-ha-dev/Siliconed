import Foundation
import Testing
@testable import SiliconedApp
@testable import SiliconedKit

/// **What leaves the app on a full disk** (`AppState.written`, `write`, `writeSound`): said as such, never as a file not written.
@MainActor struct ExportTests {
    private static let film = Data(repeating: 7, count: 64)

    /// An image and a video, on a disk without room.
    private func session() throws -> (w: LineRecipeTests.Window, image: Entry, video: Entry) {
        let w = LineRecipeTests.Window()
        let image = try w.image(1, "a quay")
        var video = try w.image(2, "a wave")
        let sound = Movie.Sound(samples: [Float](repeating: 0, count: 9600), channels: 2, rate: 48000)
        video.movie = Movie.File(data: Self.film, frames: 1, framesPerSecond: 24, format: .hevc, sound: sound.wav)
        w.app.writeFile = { _, _, _ in throw NSError(domain: NSPOSIXErrorDomain, code: Int(ENOSPC)) }
        return (w, image, video)
    }

    private let folder = FileManager.default.temporaryDirectory

    @Test func aLotStopsOnTheFullDisk() async throws {
        let (w, image, video) = try session(), folder = folder
        for e in [image, video] {
            let why = await w.app.written([e], as: .png) { folder.appendingPathComponent("\($0).\($1 ?? "png")") }
            #expect(why == .diskFull(needed: e.movie == nil ? e.png.count : Self.film.count, available: nil, writing: .image))
        }
        #expect(w.app.saved.isEmpty)
    }

    /// Any other failure keeps its own words, an image's or a video's.
    @Test func anotherFailureIsNotAFullDisk() async throws {
        let (w, image, video) = try session(), folder = folder
        w.app.writeFile = { _, _, _ in throw NSError(domain: NSPOSIXErrorDomain, code: Int(EACCES)) }
        let a = await w.app.written([image], as: .png) { _, _ in folder.appendingPathComponent("a.png") }
        let b = await w.app.written([video], as: .png) { _, _ in folder.appendingPathComponent("a.mp4") }
        #expect(a?.code == "image_write_failed" && b?.code == "video_write_failed")
    }

    @Test(arguments: ["mp4", "wav", "m4a"]) func aVideoAndItsSoundSayIt(_ ext: String) async throws {
        let (w, _, video) = try session(), url = folder.appendingPathComponent("a.\(ext)")
        do {
            if ext == "mp4" { try w.app.write(video, to: url) } else { try await w.app.writeSound(video, to: url) }
            Issue.record("written")
        } catch { #expect(EngineError(error).code == "disk_full") }
    }
}
