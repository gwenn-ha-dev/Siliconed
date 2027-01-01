import AVKit
import enum Measurement.Scratch
import SiliconedKit
import SwiftUI

/// **A video of the history, played** (`Entry.movie`), and nothing over it: a click plays or pauses, as on any film, and a thin bar of
/// ours comes up only as the pointer nears the picture's foot (`MovieBar`). AVKit's own controls stood in the middle of
/// the image at every move of the pointer.
struct MoviePlayer: View {
    let entry: Entry
    /// The gallery or the information is over it.
    let covered: Bool

    @State private var transport = Transport()
    @State private var near = false
    @Environment(\.accessibilityVoiceOverEnabled) private var voiceOver

    /// How far from the picture's foot the pointer brings the bar up.
    private static let reach: CGFloat = 72

    var body: some View {
        MovieScreen(entry: entry, covered: covered, transport: transport)
            // Over AVKit's view, which would keep the clicks and the pointer for itself.
            .overlay {
                GeometryReader { area in
                    Color.clear.contentShape(Rectangle())
                        .onTapGesture {
                            MainWindow.shared.releaseTextFocus()
                            LineModel.shared.close()
                            transport.toggle()
                        }
                        .onContinuousHover { phase in
                            if case .active(let p) = phase { near = p.y > area.size.height - Self.reach } else { near = false }
                        }
                }
            }
            .overlay(alignment: .bottom) {
                // Always there for VoiceOver, which has no pointer to bring near.
                if near || transport.scrubbing || voiceOver {
                    MovieBar(transport: transport, length: entry.movie?.seconds ?? 0, sounds: entry.movie?.sound != nil)
                        .padding(10)
                        .onHover { if $0 { near = true } }
                        .transition(.opacity)
                }
            }
            .animation(Motion.pick(.easeOut(duration: 0.15)), value: near)
    }

    /// **What plays, and where it is**: read by the bar, moved by it.
    @MainActor @Observable final class Transport {
        fileprivate(set) var playing = false
        fileprivate(set) var time = 0.0
        var scrubbing = false
        /// Kept from one film to the next while the app is open: silence asked for once is not asked again at each video.
        private static var silent = false
        var muted = Transport.silent { didSet { Self.silent = muted; player?.isMuted = muted } }

        @ObservationIgnored fileprivate var player: AVPlayer? {
            didSet {
                if let clock { oldValue?.removeTimeObserver(clock) }
                clock = nil; watch = nil
                guard let player else { return }
                player.isMuted = muted
                clock = player.addPeriodicTimeObserver(forInterval: CMTime(value: 1, timescale: 20), queue: .main) { [weak self] t in
                    MainActor.assumeIsolated { if let self, !self.scrubbing { self.time = t.seconds } }
                }
                watch = player.observe(\.timeControlStatus, options: [.initial]) { [weak self] p, _ in
                    let playing = p.timeControlStatus != .paused
                    DispatchQueue.main.async { MainActor.assumeIsolated { self?.playing = playing } }
                }
            }
        }
        @ObservationIgnored private var clock: Any?
        @ObservationIgnored private var watch: NSKeyValueObservation?

        func toggle() {
            guard let player else { return }
            if player.timeControlStatus == .paused { player.play() } else { player.pause() }
        }

        /// To that frame, not to the key frame nearest.
        func seek(to seconds: Double) {
            time = seconds
            player?.seek(to: CMTime(seconds: seconds, preferredTimescale: 600), toleranceBefore: .zero, toleranceAfter: .zero)
        }
    }
}

/// **The film itself**: read from the memory it lives in, looped. AVFoundation reads a movie from a file only (`MoviePlayer.Film`) — the
/// history itself writes nothing.
/// Under the gallery or the information, or its window minimised or hidden, it pauses: its sound went on with no picture. Behind another
/// window it plays on: one may listen to it while working elsewhere.
private struct MovieScreen: NSViewRepresentable {
    let entry: Entry
    let covered: Bool
    let transport: MoviePlayer.Transport

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> AVPlayerView {
        let view = AVPlayerView()
        view.controlsStyle = .none
        view.videoGravity = .resizeAspect
        context.coordinator.covered = covered
        context.coordinator.transport = transport
        context.coordinator.load(entry, in: view)
        return view
    }

    func updateNSView(_ view: AVPlayerView, context: Context) { context.coordinator.covered = covered }

    static func dismantleNSView(_ view: AVPlayerView, coordinator: Coordinator) { coordinator.leave() }

    @MainActor final class Coordinator: NSObject {
        private weak var view: AVPlayerView?
        private var loading: Task<Void, Never>?
        private var film: MoviePlayer.Film?
        var transport: MoviePlayer.Transport?
        private var looper: AVPlayerLooper?
        private var attention = MoviePlayer.Attention()
        var covered = false { didSet { if covered != oldValue { settle() } } }

        func load(_ entry: Entry, in view: AVPlayerView) {
            guard let movie = entry.movie else { return }
            self.view = view
            for name in [NSWindow.didMiniaturizeNotification, NSWindow.didDeminiaturizeNotification, NSApplication.didHideNotification, NSApplication.didUnhideNotification] {
                NotificationCenter.default.addObserver(self, selector: #selector(windowPutAway), name: name, object: nil)
            }
            let data = movie.data, ending = entry.fileExtension
            loading = Task { [weak self] in
                let film = await Task.detached(priority: .userInitiated) { MoviePlayer.Film(data, ending) }.value
                // Gone meanwhile: nothing holds the film, its file goes with it.
                guard let self, !Task.isCancelled, let film, let view = self.view else { return }
                self.film = film
                let player = AVQueuePlayer()
                self.looper = AVPlayerLooper(player: player, templateItem: AVPlayerItem(url: film.url))
                view.player = player
                self.transport?.player = player
                if self.attention.turns(inSight: self.inSight, playing: true) != .pause { player.play() }
            }
        }

        func leave() {
            NotificationCenter.default.removeObserver(self)
            loading?.cancel()
            view?.player?.pause()
            view?.player = nil
            transport?.player = nil
            looper = nil
            film = nil
        }

        private var inSight: Bool { !covered && !NSApp.isHidden && view?.window?.isMiniaturized != true }

        /// The window minimised or the app hidden, or back.
        @objc private func windowPutAway(_ notification: Notification) { settle() }

        private func settle() {
            guard let player = view?.player else { return }
            switch attention.turns(inSight: inSight, playing: player.timeControlStatus != .paused) {
            case .play: player.play()
            case .pause: player.pause()
            case nil: break
            }
        }
    }
}

extension MoviePlayer {
    /// **What a video does as it leaves sight and comes back**: it pauses, then goes on — unless the user had paused it.
    struct Attention {
        enum Order { case play, pause }
        /// Out of sight: whether it played until then.
        private var played: Bool?

        mutating func turns(inSight: Bool, playing: Bool) -> Order? {
            if inSight {
                defer { played = nil }
                return played == true ? .play : nil
            }
            guard played == nil else { return nil }
            played = playing
            return playing ? .pause : nil
        }
    }

    /// **The movie's file, there as long as something holds this**: of this player's own (`Scratch`) — two players of one entry must not
    /// remove each other's —, and removed even when the view left before it was written.
    final class Film: Sendable {
        let url: URL

        init?(_ data: Data, _ ending: String) {
            url = Scratch.file(ending)
            guard (try? data.write(to: url)) != nil else { return nil }
        }
        deinit { try? FileManager.default.removeItem(at: url) }
    }
}

/// **A film's bar**: play or pause, where it is, its sound — on the line's glass, at the picture's foot.
private struct MovieBar: View {
    @Bindable var transport: MoviePlayer.Transport
    let length: Double
    /// The film has a sound.
    let sounds: Bool

    var body: some View {
        HStack(spacing: 10) {
            Button { transport.toggle() } label: {
                Image(systemName: transport.playing ? "pause.fill" : "play.fill").frame(width: 16)
            }
            .accessibilityLabel(transport.playing ? Text("Pause") : Text("Play"))
            Slider(value: Binding(get: { min(transport.time, length) }, set: { transport.seek(to: $0) }), in: 0...max(length, 0.1)) {
                Text("Position in the video")
            } onEditingChanged: { transport.scrubbing = $0 }
                .labelsHidden().controlSize(.mini).tint(Palette.live)
            Text(verbatim: Self.clock(transport.time) + " / " + Self.clock(length))
                .font(.caption).monospacedDigit().foregroundStyle(Palette.secondary).fixedSize()
            if sounds {
                Button { transport.muted.toggle() } label: {
                    Image(systemName: transport.muted ? "speaker.slash.fill" : "speaker.wave.2.fill").frame(width: 18)
                }
                .accessibilityLabel(transport.muted ? Text("Unmute") : Text("Mute"))
            }
        }
        .buttonStyle(.plain)
        .padding(.horizontal, 12).padding(.vertical, 6)
        .frame(maxWidth: 460)
        .contentShape(Capsule())
        .lineGlass(Capsule())
    }

    private static func clock(_ seconds: Double) -> String {
        Duration.seconds(max(0, seconds.isFinite ? seconds : 0)).formatted(.time(pattern: .minuteSecond))
    }
}
