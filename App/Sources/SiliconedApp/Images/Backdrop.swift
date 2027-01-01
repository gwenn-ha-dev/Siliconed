// **What the window shows around the image**: the image itself, blurred — the window is the image's, to its edges —, or, with nothing
// to look at, noise: where every render begins.
//
// Both are small pictures made once and stretched, never a live blur: nothing composes while the image stands still, and a render keeps
// the whole GPU.

import AppKit
import CoreImage
import SiliconedKit
import SwiftUI

struct Backdrop: View {
    let app: AppState
    /// The light shown (`HaloView`).
    @State private var halo: CGImage?
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        let source = self.source
        ZStack {
            Palette.canvas
            // Under the light, always: the first one rises over it too.
            Noise(scheme: scheme)
            if source != nil, let halo {
                ZStack {
                    HaloLayers(image: halo)
                    Palette.canvas.opacity(0.38)
                }
                .transition(.opacity)
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
        .task(id: source?.id) {
            guard let source else { halo = nil; return }
            let picture = Decoded(source.image)
            let blurred = await Task.detached(priority: .userInitiated) { Decoded(picture.image.flatMap(Self.blurred)) }.value.image
            guard !Task.isCancelled, let blurred else { return }
            // The first rises over the noise; the next ones over it, in the window server.
            if halo == nil { withAnimation(Motion.pick(.easeInOut(duration: HaloView.rise))) { halo = blurred } } else { halo = blurred }
        }
    }

    /// What the canvas shows; none for a series or a comparison, whose images are judged side by side on the plain ground.
    private var source: (id: String, image: CGImage)? {
        if app.shownRun != nil { return nil }
        if app.blank || app.amended != nil { return nil }
        if let job = app.renderShown {
            return app.preview.map { ("t\(job.ordinal) \(app.currentStep)", $0) } ?? app.history.first.map { ("i\($0.ordinal)", $0.vignette) }
        }
        return app.selectedEntry.map { ("i\($0.ordinal)", $0.vignette) }
    }

    /// On the CPU: a blur of 256 pixels is nothing to it, and the GPU is the render's.
    nonisolated private static let context = CIContext(options: [.cacheIntermediates: false, .useSoftwareRenderer: true])

    /// 256 pixels are plenty for what is only light and colour.
    nonisolated private static func blurred(_ image: CGImage) -> CGImage? {
        guard let small = FinishedImage.reduce(image, side: 256) else { return nil }
        let whole = CIImage(cgImage: small)
        let soft = whole.clampedToExtent().applyingGaussianBlur(sigma: 14).cropped(to: whole.extent)
        return context.createCGImage(soft, from: whole.extent)
    }
}

private struct HaloLayers: NSViewRepresentable {
    let image: CGImage
    func makeNSView(context: Context) -> HaloView { HaloView() }
    func updateNSView(_ view: HaloView, context: Context) { view.show(image) }
}

/// **The light, and what it covers**: a new one rises over the last, which stays whole under it until it is covered — two crossed let
/// the ground through at mid-way, a blue flash at each step of a render. The window server fades it: faded by SwiftUI, the whole window
/// was laid out again at every frame, 5 to 9 ms of the main thread for 0.6 s at each image looked at (M1 Pro).
private final class HaloView: NSView {
    static let rise = 0.6
    private var shown: CGImage?

    override init(frame: NSRect) {
        super.init(frame: frame)
        wantsLayer = true
        layer?.masksToBounds = true
    }
    required init?(coder: NSCoder) { nil }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    override func layout() {
        super.layout()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        layer?.sublayers?.forEach { $0.frame = bounds }
        CATransaction.commit()
    }

    func show(_ image: CGImage) {
        guard image !== shown, let layer else { return }
        let first = shown == nil
        shown = image
        let new = CALayer()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        new.contents = image
        new.contentsGravity = .resizeAspectFill
        new.masksToBounds = true
        new.frame = bounds
        let under = layer.sublayers ?? []
        CATransaction.setCompletionBlock { under.forEach { $0.removeFromSuperlayer() } }
        layer.addSublayer(new)
        if !first, !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion {
            let fade = CABasicAnimation(keyPath: "opacity")
            fade.fromValue = 0
            fade.duration = Self.rise
            fade.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
            new.add(fade, forKey: "rise")
        }
        CATransaction.commit()
    }
}

/// **Noise, still**: slow clouds of the app's inks under a fine grain, drawn once.
struct Noise: View {
    let scheme: ColorScheme

    var body: some View {
        let dark = scheme == .dark
        ZStack {
            if let clouds = dark ? Self.night : Self.day {
                Color.clear.overlay { Image(decorative: clouds, scale: 1).resizable().interpolation(.high).scaledToFill() }.clipped()
            }
            if let grain = Self.grain {
                Image(decorative: grain, scale: 2).resizable(resizingMode: .tile).opacity(dark ? 0.13 : 0.08).blendMode(dark ? .plusLighter : .multiply)
            }
        }
        .drawingGroup()
    }

    private static let night = clouds([(0.07, 0.08, 0.16), (0.13, 0.17, 0.30), (0.05, 0.25, 0.28), (0.20, 0.10, 0.27)])
    private static let day = clouds([(0.97, 0.96, 0.94), (0.88, 0.92, 0.95), (0.84, 0.94, 0.92), (0.94, 0.89, 0.95)])

    /// The same clouds at each launch: a ground, not an event.
    private struct Dice: RandomNumberGenerator {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }

    /// Few points of colour, smoothed into clouds.
    private static func clouds(_ inks: [(Double, Double, Double)]) -> CGImage? {
        var dice = Dice(state: 7)
        let w = 9, h = 6
        let pixels = (0..<w * h).flatMap { _ -> [UInt8] in
            let c = inks.randomElement(using: &dice) ?? inks[0]
            return [c.0, c.1, c.2].map { UInt8($0 * 255) } + [255]
        }
        guard let points = picture(pixels, w, h) else { return nil }
        let grown = CIImage(cgImage: points).samplingNearest().transformed(by: CGAffineTransform(scaleX: 40, y: 40))
        return CIContext().createCGImage(grown.clampedToExtent().applyingGaussianBlur(sigma: 26).cropped(to: grown.extent), from: grown.extent)
    }

    private static let grain: CGImage? = {
        var dice = Dice(state: 11)
        let side = 256
        return picture((0..<side * side).flatMap { _ -> [UInt8] in let v = UInt8.random(in: 0...255, using: &dice); return [v, v, v, 255] }, side, side)
    }()

    private static func picture(_ pixels: [UInt8], _ w: Int, _ h: Int) -> CGImage? {
        guard let data = CGDataProvider(data: Data(pixels) as CFData), let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        return CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4, space: space,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue), provider: data, decode: nil,
                       shouldInterpolate: false, intent: .defaultIntent)
    }
}
