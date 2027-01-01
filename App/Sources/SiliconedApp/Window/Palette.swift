// **The app's colors: the « Icon » chart** — drawn from the app's icon,
// its indigo night, its mint glow, the peach and the rose of its gradient, and **not the same by day and by night**:
//
//                     dark: the icon's night             light: sand, electric indigo
//     canvas          #131424                            #F9F3EC
//     column          #1B1C2F                            #EADECD
//     card            #2A283D                            #FEFDFB
//     what runs       mint #3BDCC7, dark label           indigo #5224EF, white label
//     text wire       peach #FBA451                      #994F1A
//     image wire      rose #FB92D5                       #B32284
//     latent wire     sky #75C4FA                        #1964A6
//     a series        yellow #FFD60A, as an ink          yellow #FFD60A as a ground, dark ink on it; its rim #B89400
//     refused         red #FC5852                        #DB0118
//     secondary text  the system's                       black at 60 %
//
// - **Strong colors, the day's above all**: seen in the app, the first day chart was found faded. Its indigo, its rose and its violet
//   had half the chroma sRGB gives their hue at that lightness, its grounds almost none (OKLCH 0.006 to 0.011). Of three steps tried
//   (80, 90 and 100 % of that chroma) the middle one was kept; the grounds are a sand (0.012 to 0.026).
// - **By day, the bars are set first**: 4.5:1 for a text, 3:1 for a line or a glyph, on the card, the column and the canvas; each
//   ink is the most colored that holds them. The Neural Engine's teal, an area and never a text, holds 3.6:1: its hue has little chroma to
//   give, and less of it darker. **The series' yellow is a ground by day, not an ink**: as an ink it read at 2.8:1 on a
//   card, and darkened to pass it landed on the text wire. So a highlighter: the mark a yellow disc with a dark ±, a group of words
//   washed in yellow, their ink the text's (`BracketGlyph`, `bracketWash`, `onBracket` at 11:1 on the yellow).
// - **Three wires, what runs, a series, a refusal** stay apart (OKLab ΔE ≥ 0.12 at night, 0.14 by day).
// - **What runs at night is the icon's mint, a step under it**: OKLCH 0.81 / 0.13 where the icon's #6EF1DD is at 0.88; its dark
//   label at 11:1. By day the indigo holds a white label at 7.2:1.
// - **What runs is not the system's accent**: mint at night, indigo by day, whatever accent System Settings holds.
//   Mint cannot take macOS's white label (1.3:1): the buttons that start something are drawn here (`ProminentButtonStyle`),
//   mint with a dark label and a halo at night.
// - **The system's own controls** take the icon's indigo, never the system's blue, which was the one color on screen from
//   outside the chart. A segment or a checkbox, by `.tint(Palette.control)` on the control itself: the
//   chart's indigo by day, a lighter one at night (#6A5EE7) so that their white label holds (4.8:1) —
//   not mint, on which a white label reads at 1.3:1. **Not a tint over the window**: macOS 26 paints the label of every
//   menu and bordered button in it (« Euler », « Add » in violet, 3:1 at night). A link, by `.chartLink`: the system's
//   `.link` keeps its blue whatever the tint; at night a lighter indigo (#9898F8, 5.5:1 or more). In the prompt
//   and the writer's instructions (`Palette.ink`), the caret in the text wire's peach and a selection in a faint indigo,
//   not the system's blue: both are AppKit text views, since SwiftUI's `TextEditor` has no setting for a selection's color.
// - **An icon wears its wire** (`IconTile`): a full tile of the color of the wire its stage gives, the glyph hollowed in the
//   card's color; the stage at work wears what runs, a refused one red.
// - Edges and recesses stay translucent (`hairline`, `well`): over the indigo, they take its tint by themselves.
// - **« Increase Contrast »** (macOS) raises the bars: 7:1 for the secondary text and the inks that carry words, 4.5:1 for
//   an edge or a glyph (`Palette.Tone`, its high columns). The grounds do not move; the glass gets a rim (`contrastRim`).

import AppKit
import SwiftUI

enum Palette {
    /// What macOS shows: night or day, and « Increase Contrast ».
    struct Shade: Hashable, Sendable {
        var dark: Bool
        var high: Bool

        init(dark: Bool, high: Bool) { (self.dark, self.high) = (dark, high) }

        /// The four names, the high ones too: asked for `.darkAqua` and `.aqua` alone, AppKit folds them into those two.
        init(_ appearance: NSAppearance) {
            switch appearance.bestMatch(from: [.aqua, .darkAqua, .accessibilityHighContrastAqua, .accessibilityHighContrastDarkAqua]) {
            case .darkAqua: self.init(dark: true, high: false)
            case .accessibilityHighContrastAqua: self.init(dark: false, high: true)
            case .accessibilityHighContrastDarkAqua: self.init(dark: true, high: true)
            default: self.init(dark: false, high: false)
            }
        }
    }

    /// One role's four colors. Apart from the dynamic color made of them, so that a test reads each: an appearance of
    /// high contrast cannot be built by name while the setting is off.
    struct Tones: Sendable {
        let light: NSColor, dark: NSColor, highLight: NSColor, highDark: NSColor

        subscript(shade: Shade) -> NSColor {
            shade.high ? (shade.dark ? highDark : highLight) : (shade.dark ? dark : light)
        }

        /// For AppKit's drawing: follows the appearance it is drawn under.
        var ink: NSColor { NSColor(name: nil) { self[Shade($0)] } }
        var color: Color { Color(nsColor: ink) }
    }

    /// **Every role that changes with the appearance**, in one table. The high columns are the chart's hues pushed in
    /// lightness alone (OKLab) until they read at 7:1 on the card, the column and the canvas.
    enum Tone {
        static let editionSea = tones(dark: 0x3BDCC7, light: 0x008171, highLight: 0x044F45)
        static let editionDusk = tones(dark: 0xB596F9, light: 0x7429F0, highDark: 0xC2A9FF, highLight: 0x5A02C4)
        static let peach = tones(dark: 0xFBA451, light: 0x994F1A, highLight: 0x733501)
        static let rose = tones(dark: 0xFB92D5, light: 0xB32284, highDark: 0xFE95D8, highLight: 0x870261)
        static let sky = tones(dark: 0x75C4FA, light: 0x1964A6, highLight: 0x00487F)
        /// 3:1 on the sand of the column by day, no lighter.
        static let resting = tones(dark: 0x8D90A6, light: 0x7F7C84, highDark: 0xB4B7CE, highLight: 0x48454C)
        static let gpu = tones(dark: 0xA79CF9, light: 0x7E2AEE, highDark: 0xB6AEFF, highLight: 0x5F00BD)
        static let neuralEngine = tones(dark: 0x3BDCC7, light: 0x008171, highLight: 0x044F45)
        /// By day a rim and a glyph, never words: 4.5:1 is its high bar, and it stays a yellow.
        static let bracket = tones(dark: 0xFFD60A, light: 0xB89400, highLight: 0x7F5D02)
        static let live = tones(dark: 0x3BDCC7, light: 0x5224EF, highLight: 0x4603D5)
        /// The system writes white on it, which bounds how light it gets at night: 4.6:1 for that label, 3:1 on a card.
        static let control = tones(dark: 0x6A5EE7, light: 0x5224EF, highDark: 0x6D61EB, highLight: 0x4603D5)
        static let link = tones(dark: 0x9898F8, light: 0x5224EF, highDark: 0xAFB2FB, highLight: 0x4603D5)
        /// At night its high red turns a little to the pink, as far from the text wire's peach as from the image wire's rose.
        static let failure = tones(dark: 0xFC5852, light: 0xDB0118, highDark: 0xFF9D9A, highLight: 0x91000C)
        static let caution = Tones(light: .systemOrange, dark: .systemOrange, highLight: srgb(0x871E00), highDark: srgb(0xFFA345))
        /// A subject's words and tile (`NamedSubjects`).
        static let subject = tones(dark: 0xC6A9FA, light: 0x8C27DE, highLight: 0x6A02AE)
        static let onLive = tones(dark: 0x0F1021, light: 0xFCFCFC)
        static let canvas = tones(dark: 0x131424, light: 0xF9F3EC)
        static let column = tones(dark: 0x1B1C2F, light: 0xEADECD)
        static let surface = tones(dark: 0x2A283D, light: 0xFEFDFB)
        static let secondary = Tones(light: NSColor(white: 0, alpha: 0.6), dark: .secondaryLabelColor,
                                     highLight: NSColor(white: 0, alpha: 0.74), highDark: NSColor(white: 1, alpha: 0.74))
        static let hairline = Tones(light: NSColor(white: 0, alpha: 0.14), dark: NSColor(white: 1, alpha: 0.16),
                                    highLight: NSColor(white: 0, alpha: 0.58), highDark: NSColor(white: 1, alpha: 0.52))
    }

    /// **The edition's name** (`EditionMark`): an Atlantic evening, the sea's teal into its dusk — by day deeper, to hold
    /// on the pearl paper.
    static let editionSea = Tone.editionSea.color
    static let editionDusk = Tone.editionDusk.color
    static let peach = Color(nsColor: peachInk)
    /// The same, for AppKit: the prompt's caret.
    static let peachInk = Tone.peach.ink
    static let rose = Tone.rose.color
    static let sky = Tone.sky.color
    /// **The Machine window's roles** (`MachineInspector`), one color each, never two readings for one: the weights in sky, the
    /// calculation in peach, the app in grey; the GPU in violet, the Neural Engine in the icon's mint, a deep teal by day where
    /// what runs is indigo. As areas on the column: 3:1 or more.
    static let weights = sky
    static let calculation = peach
    static let resting = Tone.resting.color
    static let gpu = Tone.gpu.color
    static let neuralEngine = Tone.neuralEngine.color
    /// **A series** (bracketing): the mark at the left of what can vary, the text's groups, the axes beside « Generate » — one
    /// yellow everywhere, a hue of its own: what runs is mint or indigo, peach the text's wire.
    static let bracketInk = Tone.bracket.ink
    static let bracket = Color(nsColor: bracketInk)
    /// The series' yellow as a ground: by day under a mark's glyph, full.
    static let bracketFill = Color(nsColor: srgb(0xFFD60A))
    /// A glyph on `bracketFill`.
    static let onBracket = Color(nsColor: srgb(0x2B2400))
    /// Behind the words of a series: a faint wash at night, where the yellow is their edge; by day the highlighter.
    static let bracketWashInk = NSColor(name: nil) { a in srgb(0xFFD60A, alpha: Shade(a).dark ? 0.14 : 0.45) }
    /// The words of a series, outside the field: yellow at night; by day the text's ink, on `bracketWashInk`.
    static let bracketText = Color(nsColor: NSColor(name: nil) { a in Shade(a).dark ? srgb(0xFFD60A) : .labelColor })
    /// What runs: the stage at work, the steps done, the image followed, the button that starts something.
    static let live = Color(nsColor: liveInk)
    /// The same, for AppKit: the Dock tile's progress.
    static let liveInk = Tone.live.ink
    /// A selected segment, a checked box: `.tint(Palette.control)` on the control.
    static let control = Tone.control.color
    /// A selection in the prompt (AppKit): `control`, faint, under the words.
    static let selectionInk = tones(dark: 0x6A5EE7, light: 0x5224EF, alpha: 0.3).ink
    /// **A text view in the chart's ink**: the caret in the text wire's peach, a selection in a faint indigo — never the
    /// system's blue. Every editable text of the app goes through it (`PromptField`).
    @MainActor static func ink(_ view: NSTextView) {
        view.insertionPointColor = peachInk
        view.selectedTextAttributes = [.backgroundColor: selectionInk]
    }
    /// A link's words (`ChartLinkStyle`).
    static let link = Tone.link.color
    /// A label or a glyph on `live`.
    static let onLive = Tone.onLive.color
    static let failure = Tone.failure.color
    /// **A caveat, not an error**: the system's orange — an image ignored, a non-commercial license, a beta, another Mac on
    /// its way, an axis beyond the two a series has. In high contrast, the chart's own: the system's reads at 1.8:1 by day.
    static let caution = Tone.caution.color
    /// Behind the image: the color is the image's, the ground stays dark at night, pale by day.
    static let canvas = Tone.canvas.color
    /// The rack's column; the ground of the Settings.
    static let column = Color(nsColor: columnInk)
    static let columnInk = Tone.column.ink
    /// **A secondary text** — a setting's name, a tag, a cost: the system's at night; by day black at 60 %, where the system's
    /// 50 % reads at 4.0:1 on a card, under the bar, in the small sizes the rack writes most of its words in.
    static let secondary = Color(nsColor: secondaryInk)
    /// The same, for AppKit: the prompt's greyed words.
    static let secondaryInk = Tone.secondary.ink
    /// A box: a card a step above the column.
    static let surface = Tone.surface.color
    /// A field inside a box: a recess.
    static let well = Color.primary.opacity(0.08)
    /// A card's edge, a separator: a notch firmer than the system's `separatorColor` (10 %), which
    /// let a box melt into the column on both grounds.
    static let hairline = Tone.hairline.color

    private static func srgb(_ v: Int, alpha: CGFloat = 1) -> NSColor {
        NSColor(srgbRed: CGFloat(v >> 16 & 0xFF) / 255, green: CGFloat(v >> 8 & 0xFF) / 255, blue: CGFloat(v & 0xFF) / 255, alpha: alpha)
    }

    /// A high tone left out is the plain one.
    private static func tones(dark: Int, light: Int, highDark: Int? = nil, highLight: Int? = nil, alpha: CGFloat = 1) -> Tones {
        Tones(light: srgb(light, alpha: alpha), dark: srgb(dark, alpha: alpha),
              highLight: srgb(highLight ?? light, alpha: alpha), highDark: srgb(highDark ?? dark, alpha: alpha))
    }
}

/// **The series' ±**: at night the glyph in yellow, outlined (it offers) or filled (it varies); by day a yellow disc, pale
/// or full, under a dark ± — the glyph's own size either way, so that the marks' column does not move.
struct BracketGlyph: View {
    let varies: Bool
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        let glyph = Image(systemName: varies ? "plusminus.circle.fill" : "plusminus.circle")
        if scheme == .dark {
            glyph.foregroundStyle(Palette.bracket)
        } else {
            glyph.hidden().overlay {
                Circle().fill(Palette.bracketFill.opacity(varies ? 1 : 0.3))
                    .overlay(Circle().strokeBorder(Palette.bracket, lineWidth: 1))
                    .overlay(Image(systemName: "plusminus").font(.system(size: 8, weight: .heavy)).foregroundStyle(Palette.onBracket))
                    .padding(0.5)
            }
        }
    }
}

/// **A stage's or a port's icon**: a full tile of `color`, the glyph hollowed in the card's color.
struct IconTile: View {
    let symbol: String
    let color: Color
    /// 20 in a box's title; 26 before a setting.
    var side: CGFloat = 20

    var body: some View {
        Image(systemName: symbol)
            .font(.system(size: side * 0.55, weight: .semibold))
            .foregroundStyle(Palette.surface)
            .frame(width: side, height: side)
            .background(RoundedRectangle(cornerRadius: side / 4, style: .continuous).fill(color))
            // Always beside its title: VoiceOver read the glyph's name (« memory chip », « cpu ») before every setting.
            .accessibilityHidden(true)
    }
}

/// **The button that starts something** (« Generate », « Install… », « Crop »): filled with what runs, its label in
/// `onLive`; at night, a halo of the same mint. Its size follows the control size it is given, as the system's does.
/// `side`: one zone of a button in two (« Generate » and its family's workaround), rounded on that side alone.
struct ProminentButtonStyle: ButtonStyle {
    enum Side { case whole, leading, trailing }
    var side = Side.whole

    func makeBody(configuration: Configuration) -> some View { Face(configuration: configuration, side: side) }

    private struct Face: View {
        let configuration: Configuration
        let side: Side
        @Environment(\.isEnabled) private var enabled
        @Environment(\.controlSize) private var size
        @Environment(\.colorScheme) private var scheme

        var body: some View {
            let large = size == .large || size == .extraLarge
            let r: CGFloat = large ? 8 : 6, leading: CGFloat = side == .trailing ? 0 : r, trailing: CGFloat = side == .leading ? 0 : r
            let shape = UnevenRoundedRectangle(topLeadingRadius: leading, bottomLeadingRadius: leading, bottomTrailingRadius: trailing,
                                               topTrailingRadius: trailing, style: .continuous)
            let night = enabled && scheme == .dark
            configuration.label
                .font(.body)
                .foregroundStyle(enabled ? AnyShapeStyle(Palette.onLive) : AnyShapeStyle(Palette.secondary))
                .padding(.horizontal, side == .whole ? (large ? 14 : 10) : (large ? 10 : 7))
                .frame(minHeight: large ? 30 : 24)
                .background(shape.fill(enabled ? AnyShapeStyle(Palette.live) : AnyShapeStyle(Palette.well)))
                .overlay(shape.strokeBorder(.white.opacity(night ? 0.35 : 0), lineWidth: 0.5))
                .shadow(color: night ? Palette.live.opacity(0.45) : .clear, radius: 7)
                .opacity(configuration.isPressed ? 0.78 : 1)
                .contentShape(shape)
        }
    }
}

extension ButtonStyle where Self == ProminentButtonStyle {
    static var prominent: ProminentButtonStyle { ProminentButtonStyle() }
    static func prominent(_ side: ProminentButtonStyle.Side) -> ProminentButtonStyle { ProminentButtonStyle(side: side) }
}

/// **A link in the chart's indigo** (`.chartLink`): the system's `.link`, its words in `Palette.link`.
struct ChartLinkStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View { Face(configuration: configuration) }

    private struct Face: View {
        let configuration: Configuration
        @Environment(\.isEnabled) private var enabled

        var body: some View {
            configuration.label
                .foregroundStyle(enabled ? AnyShapeStyle(Palette.link) : AnyShapeStyle(.tertiary))
                .opacity(configuration.isPressed ? 0.7 : 1)
                .contentShape(Rectangle())
        }
    }
}

extension ButtonStyle where Self == ChartLinkStyle {
    static var chartLink: ChartLinkStyle { ChartLinkStyle() }
}

extension View {
    /// **The ✕ of a hovered tile** (issue 16), in its top-right corner, `padding` from it: the lab's images and the history's
    /// images and series, the lab's subjects. No question asked when what it removes comes back (⌘Z), or is dropped again;
    /// a subject's, which deletes it from the library, asks as Delete… does.
    func removalOnHover(_ hover: Bool, padding: CGFloat, help: LocalizedStringKey, label: LocalizedStringKey,
                        action: @escaping () -> Void) -> some View {
        overlay(alignment: .topTrailing) {
            if hover {
                Button(action: action) {
                    Image(systemName: "xmark.circle.fill").symbolRenderingMode(.palette)
                        .foregroundStyle(.white, Palette.scrim)
                }
                .buttonStyle(.plain).padding(padding)
                .help(help)
                .accessibilityLabel(Text(label))
            }
        }
    }
}
