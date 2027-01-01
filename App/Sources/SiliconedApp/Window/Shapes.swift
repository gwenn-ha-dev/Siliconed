// The scale of the app's shapes, beside its colors (`Palette`): the corners, the two movements, what lifts an image or an ink off a picture.
// A view takes one of these, never a figure of its own: fifteen radii a point or two apart read as carelessness.

import SwiftUI

enum Corner {
    /// A mark, a grip, a cell of a grid: what is a few points high, or must not cut the picture.
    static let mark: CGFloat = 3
    /// A control, a row, a small tile.
    static let control: CGFloat = 6
    /// A thumbnail, a notice, a list.
    static let tile: CGFloat = 8
    /// A card.
    static let card: CGFloat = 12
    /// Glass over the image: the line, the information, the comparison, the assistant.
    static let glass: CGFloat = 22
}

/// The animations, none where macOS reduces motion.
enum Motion {
    static func pick(_ animation: Animation) -> Animation? {
        NSWorkspace.shared.accessibilityDisplayShouldReduceMotion ? nil : animation
    }

    /// Something goes to another place or size.
    static var move: Animation? { pick(.spring(duration: 0.3)) }
    /// Something comes, goes or changes in its place.
    static var appear: Animation? { pick(.easeOut(duration: 0.2)) }
}

extension Palette {
    /// Behind white words or a white glyph laid on a picture.
    static let scrim = Color.black.opacity(0.55)
}

extension View {
    /// An image lifted off its halo.
    func imageShadow() -> some View { shadow(color: .black.opacity(0.35), radius: 18, y: 6) }
}

extension View {
    /// **A glass's edge under « Increase Contrast »**: a glass is told from the image by its light alone, which the image
    /// decides. Nothing while the setting is off.
    func contrastRim<S: InsettableShape>(_ shape: S) -> some View { modifier(ContrastRim(shape: shape)) }
}

private struct ContrastRim<S: InsettableShape>: ViewModifier {
    let shape: S
    @Environment(\.colorSchemeContrast) private var contrast

    func body(content: Content) -> some View {
        content.overlay {
            if contrast == .increased { shape.strokeBorder(Palette.hairline).allowsHitTesting(false) }
        }
    }
}
