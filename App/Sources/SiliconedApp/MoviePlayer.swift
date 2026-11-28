import AVKit
import Siliconed
import SwiftUI

/// **A video of the history, played** (`Entry.movie`): its MP4 read from the memory it lives in, looped, the player's
/// own controls. AVFoundation reads a movie from a file only: the bytes are written to a file of the user's temporary
/// folder for as long as the player shows them, and removed when it goes — the history itself writes nothing.
struct MoviePlayer: NSViewRepresentable {
    let entry: Entry

    final class Coordinator {
        var file: URL?
        var looper: AVPlayerLooper?
        deinit { file.map { try? FileManager.default.removeItem(at: $0) } }
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> AVPlayerView {
        let view = AVPlayerView()
        view.controlsStyle = .floating
        view.videoGravity = .resizeAspect
        load(view, context.coordinator)
        return view
    }

    func updateNSView(_ view: AVPlayerView, context: Context) {}

    static func dismantleNSView(_ view: AVPlayerView, coordinator: Coordinator) {
        view.player?.pause()
        view.player = nil
        coordinator.looper = nil
        coordinator.file.map { try? FileManager.default.removeItem(at: $0) }
        coordinator.file = nil
    }

    private func load(_ view: AVPlayerView, _ coordinator: Coordinator) {
        guard let movie = entry.movie else { return }
        // A file of this player's own: two players of one entry (the canvas, the curtain) must not remove each other's.
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-\(entry.id.uuidString)-\(UUID().uuidString).\(entry.fileExtension)")
        guard (try? movie.data.write(to: url, options: .atomic)) != nil else { return }
        coordinator.file = url
        let player = AVQueuePlayer()
        coordinator.looper = AVPlayerLooper(player: player, templateItem: AVPlayerItem(url: url))
        view.player = player
        player.play()
    }
}
