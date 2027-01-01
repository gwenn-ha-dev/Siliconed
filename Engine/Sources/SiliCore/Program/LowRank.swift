import CoreAI
import Foundation

/// **A low-rank path beside a product**: `y + (x · down) · up`, the change `Δ = down · up` (`[in, out]`, the arena's
/// layout of a product's weight) never added into the weight.
///
/// **Why beside and not merged** (measured on the published weights of three transformers and low-rank changes
/// trained for them, the change's own error ‖Δ_kept − Δ‖ / ‖Δ‖ for a
/// Gaussian input): merged into int8 codes and requantized per row, a change of 0.1 % to 3 % of a quantization step —
/// most of the products measured — is rounded away whole (error 1.00, nothing of it along Δ), and one of 41 % of a step
/// keeps an error of 0.47; merged into bf16, the change loses 0.63 to 0.95 of itself on half the products measured
/// (‖Δ‖/‖W‖ of 10⁻⁴ to 10⁻³: under half an ulp of most entries), 0.08 to 0.15 on the others; merged into f16, 0.19 to
/// 0.68 on the small ones. Beside the product, the change is computed as it is, whatever the weight's element; what it
/// costs is two thin products, `rows · r · (in + out)`, against the product's `rows · in · out`.
///
/// **The element**: the factors' (`write`). f16 factors compute in f16 — the element the ANE computes in —, kept in range
/// by `write` (below); bf16 factors on a bf16 x in bf16; any other pair in f32, both widened. Measured on the
/// M5 Pro (4 224 rows of 3 072, rank 128, x, y and factors in bf16): to 3 072 columns 0.67 ms in bf16 against 1.89 in
/// f32, to 16 384 1.63 against 4.27 — the GPU's f32 products come with a search of each operand's peak and conversions.
extension Aicode.Block {
    /// `y + (x · down) · up`: x `[rows, in]` as the product reads it (an input kept under a factor gives a change kept
    /// under the same), down `[in, r]`, up `[r, out]`, y `[rows, out]`.
    public func lowRank(_ y: Int, _ x: Int, down: Int, up: Int, bands: Int = 1) -> Int {
        binary(.add, y, castUnlessSame(lowRankChange(x, down: down, up: up, bands: bands), to: Aicode.shape(types[y]).element))
    }

    /// The change `(x · down) · up` alone, `[rows, out]`, in the element it computes in (above): what a product of
    /// another shape than `[rows, out]` adds to itself, the change reshaped to it (`Aicode.Flow`). In `bands`
    /// (`LowRank.Layout`): up `[R, out / bands]`, band b's change `(x · down)[:, b R/B ..< (b+1) R/B] · up[b R/B ..< (b+1) R/B]`
    /// on its columns of the product, the bands side by side.
    public func lowRankChange(_ x: Int, down: Int, up: Int, bands: Int = 1) -> Int {
        let factors = Aicode.shape(types[down]).element, given = Aicode.shape(types[x]).element
        let inner: Aicode.Element = factors == .f16 ? .f16 : factors == .bf16 && given == .bf16 ? .bf16 : .f32
        let rows = Aicode.shape(types[x]).shape[0], r = Aicode.shape(types[down]).shape[1], n = Aicode.shape(types[up]).shape[1]
        let t = matmul(castUnlessSame(x, to: inner), castUnlessSame(down, to: inner), result: Aicode.tensor([rows, r], inner), added: .lowRank)
        let u = castUnlessSame(up, to: inner)
        guard bands > 1 else { return matmul(t, u, result: Aicode.tensor([rows, n], inner), added: .lowRank) }
        let rb = r / bands
        return concat((0..<bands).map { b in
            matmul(slice(t, axis: 1, start: b * rb, size: rb), slice(u, axis: 0, start: b * rb, size: rb), result: Aicode.tensor([rows, n], inner), added: .lowRank)
        }, axis: 1)
    }
}

public enum LowRank {
    /// **How a product's factors lie**: down `[in, rank]`, up `[rank, out / bands]`. A product whose changes land on
    /// disjoint equal bands of its columns (a fused `qkv` adapted by its thirds) keeps a block of rank R/B a band, its up
    /// rows on that band's columns alone: one up `[R, out]` there was block-diagonal, (B − 1)/B of it zeros, held and
    /// multiplied at every call (189 MiB, ⅔ zeros, on a 42-layer `qkv` at rank 3 · 128). `bands` 1: the dense path.
    public struct Layout: Sendable, Hashable, CustomStringConvertible {
        public let rank, bands: Int
        public init(rank: Int, bands: Int = 1) {
            precondition(rank > 0 && bands > 0 && rank % bands == 0, "a rank of \(rank) in \(bands) bands")
            (self.rank, self.bands) = (rank, bands)
        }
        /// The factors' shapes on a product of `inn` × `out`.
        public func shapes(inn: Int, out: Int) -> (down: [Int], up: [Int]) { ([inn, rank], [rank, out / bands]) }
        /// An asset's word for it: `rank`, or `rank`x`bands`.
        public var description: String { bands == 1 ? "\(rank)" : "\(rank)x\(bands)" }
    }

    /// **The rank a function is written at**: `rank` rounded up to 32, so that a row of `down` (`r` elements) is a
    /// multiple of 64 bytes in f16 as in f32 — what Core AI's GPU binds as it lies (`Arena.aligned`). The columns past
    /// the rank are zeros: they add nothing.
    public static func padded(_ rank: Int) -> Int { rank == 0 ? 0 : (rank + 31) / 32 * 32 }

    /// **The factors written into their places**: `down` f32 `[r, in]` and `up` f32 `[out, r]` (a change `up · down`
    /// `[out, in]`, as a file stores its factors; any scale already in `up`) into `[in, R]` and `[R, out]` of `element`
    /// (f16, bf16 or f32), R ≥ r, the columns past r zeros.
    ///
    /// **Each column of the path is balanced by a power of two**, in every element (exact: no rounding of its own): down's
    /// column j times c = 2^⌊log₂(2 / ‖down_j‖₁)⌋, up's row j divided by it — so that |(x · down)_j| ≤ 2 · max |x| whatever
    /// x, the product's input in f16 under 2¹⁴ (`Guard`) leaving `x · down` under 2¹⁵. In bf16 or f32 the path computes in
    /// f32 the bits it would unbalanced (each term of `x · down` times c, of `· up` divided by it, both exact but at f32's
    /// subnormals), and the factors are what the ANE beside such a GPU reads, rounded to f16 into its copy (`Block.copy`).
    /// Throws when a factor still passes f16's range, whatever the element: a low-rank path every unit can compute.
    public static func write(down: UnsafePointer<Float>, up: UnsafePointer<Float>, rank r: Int, inn: Int, out: Int,
                             into downPlace: UnsafeMutableRawPointer, _ upPlace: UnsafeMutableRawPointer, rank R: Int,
                             element: NDArray.ScalarType) throws {
        precondition(R >= r, "a rank of \(r) into a place of \(R)")
        var scale = [Float](repeating: 1, count: r)
        for j in 0..<r {
            var l1: Float = 0
            for k in 0..<inn { l1 += abs(down[j * inn + k]) }
            if l1 > 0 { scale[j] = Float(sign: .plus, exponent: Int((2 / l1).exponent), significand: 1) }
        }
        // Each value as it is stored, within f16's range: in bf16 a value just under 65 504 rounds to 65 536.
        func inRange(_ v: Float) throws -> Float {
            guard abs(v) <= 65504 else { throw Failure("a low-rank factor of \(v) past f16's range") }
            return v
        }
        func store(_ to: UnsafeMutableRawPointer, _ count: Int, _ value: (Int) -> Float) throws {
            switch element {
            case .float32:
                let p = to.bindMemory(to: Float.self, capacity: count)
                for i in 0..<count { p[i] = try inRange(value(i)) }
            case .float16:
                let p = to.bindMemory(to: Float16.self, capacity: count)
                for i in 0..<count { p[i] = Float16(try inRange(value(i))) }
            case .bfloat16:
                // Rounded to nearest, ties to even, as a cast to bf16 rounds.
                let p = to.bindMemory(to: UInt16.self, capacity: count)
                for i in 0..<count {
                    let b = BFloat16Bits.rounded(value(i))
                    _ = try inRange(BFloat16Bits.widened(b))
                    p[i] = b
                }
            default: preconditionFailure("low-rank factors in \(element)")
            }
        }
        try store(downPlace, inn * R) { i in
            let (k, j) = i.quotientAndRemainder(dividingBy: R)
            return j < r ? down[j * inn + k] * scale[j] : 0
        }
        try store(upPlace, R * out) { i in
            let (j, o) = i.quotientAndRemainder(dividingBy: out)
            return j < r ? up[o * r + j] / scale[j] : 0
        }
    }

    /// What the factors of a product of `inn` × `out` take in `layout` and `element` (`Layout.shapes`).
    public static func bytes(inn: Int, out: Int, _ layout: Layout, element: NDArray.ScalarType) -> (down: Int, up: Int) {
        let size = element == .float32 ? 4 : 2, s = layout.shapes(inn: inn, out: out)
        return (s.down.reduce(size, *), s.up.reduce(size, *))
    }
}
