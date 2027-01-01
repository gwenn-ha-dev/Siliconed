// **`AppState`: View › Zoom In, Zoom Out, Zoom to Fit** (⌘+ ⌘− ⌘0) — the menu's items and `silicontrol zoom in|out|fit`,
// one gesture each. They act on what the canvas shows: a series' grid, its cells' size; otherwise the chosen image's zoom. Further
// out than the whole image is the gallery (`Gallery`), and in again the image.

import CoreGraphics
import SiliconedKit

extension AppState {
    /// **A pinch between the image and the gallery**: the whole image pinched recedes to the gallery, the gallery spread comes back
    /// to the image. A zoomed image's pinch is its own (`SceneView`).
    func pinch(_ magnification: CGFloat) {
        if pinched == nil { pinchedFrom = zoom }
        pinched = magnification
        if pinches { galleryPinch(magnification) }
    }
    func pinchEnded() {
        defer { pinched = nil }
        guard let m = pinched, pinches else { return }
        if galleryOpen { if m > 1.25 { galleryOpen = false } } else if m < 0.8 { zoom(.gallery) }
        galleryPinchEnded(galleryOpen)
    }
    private var pinches: Bool { galleryOpen || pinchedFrom == 1 && shownSeries == nil && cropping == nil && canOpenGallery }

    var canZoomIn: Bool { galleryOpen || shownSeries != nil || selectedImage != nil }
    var canZoomOut: Bool { !galleryOpen && (shownSeries != nil || zoom != 1 || canOpenGallery && cropping == nil) }
    /// The gallery holds something: an image, a render under way or waiting.
    var canOpenGallery: Bool { !history.isEmpty || busy }
    /// A series whose cells already fill the canvas, or an image already fitted: ⌘0 has nothing to give back.
    var canZoomToFit: Bool { galleryOpen || (shownSeries != nil ? !seriesFillsWindow : zoom != 1) }

    /// One step of the gesture, where the menu item would be enabled; otherwise nothing, as the greyed item does nothing.
    func zoom(_ step: GestureOrder.ZoomStep) {
        switch step {
        // Over an image being cropped, Return would crop it unseen.
        case .gallery where canOpenGallery && cropping == nil: componentsAway = false; zoom = 1; galleryOpen = true
        case .zoomIn where canZoomIn:
            if galleryOpen { galleryOpen = false } else if shownSeries != nil { exploreCellSide = Self.clampedCellSide(exploreCellSide * 1.25) }
            else { zoom = min(zoom * 1.5, zoomLimit) }
        case .zoomOut where canZoomOut:
            if shownSeries != nil { exploreCellSide = Self.clampedCellSide(exploreCellSide / 1.25) }
            else if zoom == 1 { zoom(.gallery) } else { zoom = max(zoom / 1.5, 1) }
        case .fit where canZoomToFit:
            if galleryOpen { galleryOpen = false } else if shownSeries != nil { fitSeries() } else { zoom = 1 }
        default: break
        }
    }
}
