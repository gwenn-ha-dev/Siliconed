// **An image read at the size the screen shows it**: what a large tile, a large cell and the sheet draw. Whole, a 2048² image takes
// 16 MB however small it is shown.

import CoreGraphics
import Foundation
import ImageIO

enum ScreenImage {
    /// The sizes read are multiples of this many pixels: a window or a slider dragged does not read again at each point.
    static let rung = 256

    /// The pixels to read on the long side for `points` on a screen of `scale`; `nil` where the thumbnail has as many, or the image no more.
    static func pixels(points: CGFloat, scale: CGFloat, thumbnail: Int, image: Int) -> Int? {
        let needed = Int((points * scale).rounded())
        guard needed > thumbnail, image > thumbnail else { return nil }
        return min((needed + rung - 1) / rung * rung, image)
    }

    static func pixels(of entry: Entry, points: CGFloat, scale: CGFloat) -> Int? {
        pixels(points: points, scale: scale, thumbnail: max(entry.vignette.width, entry.vignette.height), image: max(entry.width, entry.height))
    }

    /// A PNG decoded straight to `side` pixels on its long side.
    static func reduced(_ png: Data, side: Int) -> CGImage? {
        guard let source = CGImageSourceCreateWithData(png as CFData, nil) else { return nil }
        let options: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                        kCGImageSourceThumbnailMaxPixelSize: side,
                                        kCGImageSourceCreateThumbnailWithTransform: true]
        return CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
    }

    /// `reduced` off the main thread, drawn there in the window server's own pixels (`FinishedImage.reduce`): neither decoded nor converted
    /// as it is first shown.
    static func read(_ png: Data, side: Int) async -> Decoded {
        await Task.detached(priority: .userInitiated) {
            Decoded(reduced(png, side: side).flatMap { FinishedImage.reduce($0, side: side) })
        }.value
    }
}
