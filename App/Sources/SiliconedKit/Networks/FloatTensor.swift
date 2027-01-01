import Foundation
import SiliCore

/// **A tensor handed from one piece of a render to the next on the CPU** (a text's conditioning, a latent): its shape
/// and its values in fp32, which hold what an encoder writes (bf16, f16, f32) bit for bit.
package struct FloatTensor: Sendable, Equatable {
    package var shape: [Int]
    package var floats: [Float]
    package init(_ shape: [Int], floats: [Float]) { (self.shape, self.floats) = (shape, floats) }
}

extension FloatTensor {
    /// The tensor less the first `n` entries of `axis`.
    func dropping(_ n: Int, axis: Int) -> FloatTensor {
        guard n > 0 else { return self }
        let inner = shape[(axis + 1)...].reduce(1, *), outer = shape[..<axis].reduce(1, *), rows = shape[axis]
        var kept: [Float] = []
        kept.reserveCapacity(outer * (rows - n) * inner)
        for o in 0..<outer { kept += floats[((o * rows + n) * inner)..<((o + 1) * rows * inner)] }
        var s = shape
        s[axis] = rows - n
        return FloatTensor(s, floats: kept)
    }
}
