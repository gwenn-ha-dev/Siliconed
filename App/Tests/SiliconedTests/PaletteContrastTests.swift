import AppKit
import XCTest
@testable import SiliconedApp

/// **The chart's contrasts, computed** (WCAG's ratio): each tone of `Palette` over the card, the column and the canvas,
/// by night and by day, with « Increase Contrast » off and on. The tones are read by their shade, not through an
/// appearance: AppKit builds no high-contrast appearance by name while the setting is off.
final class PaletteContrastTests: XCTestCase {
    private struct RGBA { var r, g, b, a: Double }

    private let shades = [false, true].flatMap { dark in [false, true].map { Palette.Shade(dark: dark, high: $0) } }
    private let grounds = [("card", Palette.Tone.surface), ("column", Palette.Tone.column), ("canvas", Palette.Tone.canvas)]

    private func read(_ tones: Palette.Tones, _ shade: Palette.Shade) -> RGBA {
        var out = RGBA(r: 0, g: 0, b: 0, a: 0)
        // A system color answers for the appearance it is read under.
        NSAppearance(named: shade.dark ? .darkAqua : .aqua)!.performAsCurrentDrawingAppearance {
            let c = tones[shade].usingColorSpace(.sRGB)!
            out = RGBA(r: c.redComponent, g: c.greenComponent, b: c.blueComponent, a: c.alphaComponent)
        }
        return out
    }

    private func over(_ top: RGBA, _ ground: RGBA) -> RGBA {
        func mix(_ t: Double, _ g: Double) -> Double { t * top.a + g * (1 - top.a) }
        return RGBA(r: mix(top.r, ground.r), g: mix(top.g, ground.g), b: mix(top.b, ground.b), a: 1)
    }

    private func luminance(_ c: RGBA) -> Double {
        func linear(_ v: Double) -> Double { v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4) }
        return 0.2126 * linear(c.r) + 0.7152 * linear(c.g) + 0.0722 * linear(c.b)
    }

    private func ratio(_ a: RGBA, _ b: RGBA) -> Double {
        let (x, y) = (luminance(a), luminance(b))
        return (max(x, y) + 0.05) / (min(x, y) + 0.05)
    }

    private func check(_ name: String, _ tones: Palette.Tones, _ shade: Palette.Shade, atLeast bar: Double,
                       line: UInt = #line) {
        for (ground, under) in grounds {
            let g = read(under, shade)
            let r = ratio(over(read(tones, shade), g), g)
            XCTAssertGreaterThanOrEqual(r, bar, "\(name) on the \(ground), dark \(shade.dark), high \(shade.high)", line: line)
        }
    }

    func testSecondaryText() {
        for shade in shades { check("secondary", Palette.Tone.secondary, shade, atLeast: shade.high ? 7 : 4.5) }
    }

    func testInks() {
        let inks: [(String, Palette.Tones)] = [
            ("editionSea", Palette.Tone.editionSea), ("editionDusk", Palette.Tone.editionDusk), ("peach", Palette.Tone.peach),
            ("rose", Palette.Tone.rose), ("sky", Palette.Tone.sky), ("resting", Palette.Tone.resting), ("gpu", Palette.Tone.gpu),
            ("neuralEngine", Palette.Tone.neuralEngine), ("live", Palette.Tone.live), ("link", Palette.Tone.link),
            ("failure", Palette.Tone.failure), ("caution", Palette.Tone.caution), ("subject", Palette.Tone.subject),
        ]
        for shade in shades {
            for (name, tones) in inks {
                // Off, the caveat's orange is the system's, not the chart's to answer for.
                if !shade.high && name == "caution" { continue }
                check(name, tones, shade, atLeast: shade.high ? 7 : 3)
            }
        }
    }

    /// The series' yellow, the edges, and the controls' tint, which has a white label to keep.
    func testGlyphsAndEdges() {
        for shade in shades where shade.high {
            check("bracket", Palette.Tone.bracket, shade, atLeast: 4.5)
            check("hairline", Palette.Tone.hairline, shade, atLeast: 4.5)
            check("control", Palette.Tone.control, shade, atLeast: 3)
            let white = RGBA(r: 1, g: 1, b: 1, a: 1)
            XCTAssertGreaterThanOrEqual(ratio(white, read(Palette.Tone.control, shade)), 4.5)
            XCTAssertGreaterThanOrEqual(ratio(read(Palette.Tone.onLive, shade), read(Palette.Tone.live, shade)), 7)
        }
    }

    /// Only the two appearances AppKit builds with the setting off.
    func testShadeOfAnAppearance() {
        XCTAssertEqual(Palette.Shade(NSAppearance(named: .aqua)!), Palette.Shade(dark: false, high: false))
        XCTAssertEqual(Palette.Shade(NSAppearance(named: .darkAqua)!), Palette.Shade(dark: true, high: false))
    }
}
