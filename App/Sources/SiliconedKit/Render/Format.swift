import Foundation
import Measurement

// **The formats a render accepts** (`Format`): the per-side floor, the multiple of 16, the longest
// side, and what a family adds — a coarser multiple, a shorter longest side. There is no area ceiling:
// the engine plans the render under B or refuses it. The request that carries them is in `Request.swift`.

/// **The formats a render accepts — three rules, each with its reason, and none of them a memory
/// ceiling.**
///
/// 1. **Each side ≥ 512 px** (`minimumSide`), read **per side** and not per area: 832×1216 has the
///    area of 1024², but a 416×608 would have that of 512² with one side outside the models' domain.
/// 2. **Each side a multiple of 16**: the VAE divides by 8, the DiTs' patch by 2.
/// 3. **Each side at most `maximumSide(for:)`**: what a position table or a 32-bit index can address,
///    not what memory can hold. It is the guard against an absurd request (`99 999 999 984²` would
///    overflow the product), and nothing more.
///
/// **The area is not bounded here**: a Mac with 32, 64 or 128 GB renders what its B holds. Memory is the
/// engine's: it plans each session under B (`MemoryBudget.machineCeiling`) or refuses it, and the render
/// fails with `insufficientMemory`, which says what the plan needed.
///
/// **A family may ask more** (`check(width:height:family:)`, what the preflight applies), each read
/// in its reference and declared in its traits: a coarser multiple (`FamilyTraits.sideMultiple`: a VAE
/// that divides by 16 under a patch of 2), refused before any computation rather than floored without
/// a word as a pipeline may; a shorter longest side (`FamilyTraits.maximumSide`: a RoPE table's
/// positions, past which the reference fails and the engine would extrapolate); a smallest area
/// (`FamilyTraits.minimumArea`: MiniMax-H3-Image's 2048², below which its reference enlarges the canvas); a largest
/// area and the farthest proportions (`FamilyTraits.maximumArea`, `maximumRatio`: MiniMax H3's recipe, ≈ 1 Mpx from 1:4
/// to 4:1, the area B bounds besides).
package enum Format {
    /// **The smallest side, in pixels: 512.** Below 512² the
    /// models are out of their domain, so nothing rendered there — neither image nor timing — means
    /// anything. **Per side**, rectangles included.
    package static let minimumSide = 512
    package static let multiple = 16

    /// **The longest side any render takes, in pixels: 8 192** — the guard against an absurd request, past which the VAEs'
    /// 32-bit element indexes would not address the picture. A family whose model draws less says so in its traits
    /// (`FamilyTraits.maximumSide`: a RoPE table's positions).
    package static let maximumSide = 8192

    /// **The area an edit's output is kept under, in pixels (1024×1536)** — not a memory bound. An edit
    /// takes the first reference's proportions at about 1 megapixel (the reference pipeline's own
    /// `calculate_dimensions`); raising a long strip's short side to the floor can push its area past
    /// that, and its long side then gives way down to this area. The figure is the one the edit
    /// formats were measured and judged at; B still decides whether the Mac renders them.
    package static let editSurface = 1024 * 1536

    /// **An edit's area, in the app: the denoiser's** (`DenoisingModule.editingSurface`, 1024² by default). Its own rule
    /// already lands under it; only an image elongated enough that its short side is raised to the floor goes beyond — its
    /// long side then gives way, to a multiple of 32, the short side kept.
    package static func cappedForEditing(width: Int, height: Int, surface: Int) -> (width: Int, height: Int) {
        guard width * height > surface else { return (width, height) }
        return width >= height ? (surface / height / 32 * 32, height) : (width, surface / width / 32 * 32)
    }

    /// **The multiple each side of `family` must be.**
    package static func multiple(for family: Family) -> Int { family.traits.sideMultiple ?? multiple }

    /// **The longest side `family` renders**, in pixels.
    package static func maximumSide(for family: Family) -> Int { min(maximumSide, family.traits.maximumSide ?? maximumSide) }

    /// **The smallest area `family` renders**, in pixels: 0 where only the sides' floor holds.
    package static func minimumArea(for family: Family) -> Int { family.traits.minimumArea ?? 0 }

    /// **The largest area `family`'s recipe draws**, in pixels, `nil` where B alone bounds it.
    package static func maximumArea(for family: Family) -> Int? { family.traits.maximumArea }

    /// Throws if the format is not renderable by any model. The order of the rules is that of the
    /// most useful error.
    package static func check(width: Int, height: Int) throws(EngineError) {
        try check(width: width, height: height, multiple: multiple, maximumSide: maximumSide)
    }

    /// **Throws if `family` does not render the format** — the general rules, then the family's own:
    /// what the preflight checks, what the app's size field judges.
    package static func check(width: Int, height: Int, family: Family) throws(EngineError) {
        try check(width: width, height: height, multiple: multiple(for: family), maximumSide: maximumSide(for: family))
        // Both sides are bounded by now: the product cannot overflow.
        let area = minimumArea(for: family)
        guard width * height >= area else {
            throw .formatRefused(width: width, height: height, reason: .areaTooSmall, bound: area)
        }
        if let n = family.traits.maximumRatio, max(width, height) > n * min(width, height) {
            throw .formatRefused(width: width, height: height, reason: .ratioTooFar, bound: n)
        }
        // The recipe rounds each side to the multiple after bounding the area (`resolve_canvas_size`): a side it gives
        // is at most half a multiple over, so the area is judged on the sides less that half — exactly what it can draw
        // (its 4:1, 2048 × 512, is 1 048 576 px over a budget of 768 × 1344).
        if let most = maximumArea(for: family) {
            let half = multiple(for: family) / 2
            guard (width - half) * (height - half) <= most else {
                throw .formatRefused(width: width, height: height, reason: .areaTooLarge, bound: most)
            }
        }
    }

    private static func check(width: Int, height: Int, multiple: Int, maximumSide side: Int) throws(EngineError) {
        guard width >= minimumSide, height >= minimumSide else {
            throw .formatRefused(width: width, height: height, reason: .sideTooShort, bound: minimumSide)
        }
        guard width % multiple == 0, height % multiple == 0 else {
            throw .formatRefused(width: width, height: height, reason: .notMultiple, bound: multiple)
        }
        // Each side bounded BEFORE anything is multiplied.
        guard width <= side, height <= side else {
            throw .formatRefused(width: width, height: height, reason: .sideTooLong, bound: side)
        }
    }

    /// **`LxH`: width × height**, the order of Draw Things and of screens — `832x1216` is a
    /// portrait. `×` counts as `x`, spaces around it nothing (`832 × 1216`, as `label` writes it);
    /// a lone integer is a square. Checks nothing but the syntax, `silicontrol measure`'s too (`SizeSyntax`).
    package static func parse(_ text: String) -> (width: Int, height: Int)? { SizeSyntax.parse(text) }

    /// `512` for a square, `832x1216` otherwise — what a file name carries. Square names do not
    /// change: the close-out and the journal find them again.
    package static func fileLabel(width: Int, height: Int) -> String {
        width == height ? "\(width)" : "\(width)x\(height)"
    }

    /// An area as it is read: `2048²` for a square's, else `4.2 Mpx`.
    package static func areaLabel(_ pixels: Int) -> String {
        let side = Int(Double(pixels).squareRoot().rounded())
        return side * side == pixels ? "\(side)²" : String(format: "%.1f Mpx", Double(pixels) / 1e6)
    }

    /// `512²` or `832×1216` — what is displayed.
    package static func label(width: Int, height: Int) -> String {
        width == height ? "\(width)²" : "\(width)×\(height)"
    }
}
