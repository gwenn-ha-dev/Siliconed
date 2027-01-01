import Foundation

extension Aicode.Block {
    /// **`rotate_half`'s rotary embedding** over the last axis of `t`: its first `dims` channels (all unless told) as
    /// `x · cos + rotate_half(x) · sin`, `rotate_half(x) = (−x₂, x₁)` on their two halves, the tables as wide as `dims`
    /// and broadcast against t; the channels past `dims` as they are. Computed in `element` (t's unless told: t and the
    /// tables cast to it), then one rounding to t's element.
    ///
    /// The ops in one order wherever a client writes it and in Flow's `rotateHalf`: the same bytes for the same
    /// computation, the second half sliced before the first.
    public func rotateHalf(_ t: Int, cos: Int, sin: Int, dims: Int? = nil, in element: Aicode.Element? = nil) -> Int {
        let (shape, own) = Aicode.shape(types[t])
        let axis = shape.count - 1, hd = shape[axis], r = dims ?? hd, e = element ?? own
        precondition(r <= hd && r % 2 == 0, "rotateHalf: \(r) of \(hd) channels")
        let w = castUnlessSame(t, to: e), c = castUnlessSame(cos, to: e), s = castUnlessSame(sin, to: e)
        let rotated = r == hd ? w : slice(w, axis: axis, start: 0, size: r)
        let passed = r == hd ? nil : slice(t, axis: axis, start: r, size: hd - r)
        let half = concat([scale("mul", slice(rotated, axis: axis, start: r / 2, size: r / 2), -1), slice(rotated, axis: axis, start: 0, size: r / 2)], axis: axis)
        let y = castUnlessSame(binary(.add, binary(.mul, rotated, c), binary(.mul, half, s)), to: own)
        return passed.map { concat([y, $0], axis: axis) } ?? y
    }
}
