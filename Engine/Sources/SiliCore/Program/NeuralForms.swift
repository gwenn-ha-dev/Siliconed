import Foundation

/// **The guard's pieces that Flow's operations are emitted with** (`Neural.swift`'s forms put together, `FlowOps.swift`):
/// a product's input rotated under its target, a LayerNorm without affine in f16, the exact GELU of a true value within
/// f16's range.
extension Aicode.Block {
    /// **t rotated under a product's target**: t under 2^`e0` (F₀; nil, t as it is, F₀ = 1), rotated, under the target
    /// (F₁) — (the unit, F₀ · F₁, the unrotated t / (F₀ · F₁), what a low-rank path beside the product reads,
    /// `Aicode.Flow.products`). Both factors powers of two: the rotation of t / F is the rotation of t, over F. The
    /// rotation sums 256 terms of ±2⁻⁴: its largest is 16 times t's at most, so t under 2¹⁰ leaves it under 2¹⁴. Before
    /// halves (`SharedWeights.half`), nothing to rotate: t under the target alone, the unit what the path reads.
    public func rotated16(_ t: Int, under e0: Double? = 10, target: Int, of weights: SharedWeights) -> (unit: Int, factor: Int, input: Int) {
        guard weights.isCodes else {
            let (u, f) = ranged16(t, target: target)
            return (u, f, u)
        }
        guard let e0 else {
            let (r, f1) = ranged16(rotation(t), target: target)
            return (r, f1, binary(.divide, t, f1))
        }
        let (u, f0) = ranged16(t, under: e0)
        let (r, f1) = ranged16(rotation(u), target: target)
        return (r, binary(.mul, f0, f1), binary(.divide, u, f1))
    }

    /// **A LayerNorm without affine of the stream (x̂, X)** in f16: ū the mean of u = x̂ · 2⁻¹⁴ (x̂ within 2¹⁴, u within 1,
    /// exact), the norm of (u − ū) · 2¹⁴, within 2¹⁵, read as the true value times X (`norm`). The row takes its size back
    /// before the norm rather than 2¹⁴ standing among the norm's factors: the ANE divides √eps by that constant wrong, the
    /// eps read 4 096 times its own whatever the row (4.1e-3 for 1e-6, 4.1e-2 for 1e-5, the GPU's right; on the
    /// M5 Pro), a row of rms 0.1 brought out 16 % short.
    public func layerNorm16(_ x: Int, _ xf: Int, eps: Double) -> Int {
        let u = scale("mul", x, 0x1p-14)
        return norm(scale("mul", binary(.sub, u, meanLast(u)), 0x1p14), eps: eps, factors: [xf])
    }

    /// **The exact GELU (erf) of a true value z in f16**: GELU(clip(z, ±16)) + max(z − 16, 0) — Φ is 1 or 0 in f16 past
    /// ±16, so that the primitive never reads a value its range does not hold.
    public func gelu16(_ z: Int) -> Int {
        let clipped = scale("minimum", scale("maximum", z, -16), 16)
        return binary(.add, gelu(clipped, tanh: false), scale("maximum", scale("sub", z, 16), 0))
    }
}
