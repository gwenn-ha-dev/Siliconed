import Foundation

/// The rotation ComfyUI's `convrot` codes carry, as a product of Core AI: `W = (q · s) · R` with R the Hadamard by 256 of
/// the regular order 4 (`H₄ ⊗ H₄ ⊗ H₄ ⊗ H₄`, normalized), so `x · Wᵀ = (x · R) · (q · s)ᵀ` (R is symmetric). Recopied
/// from the former engine (`CoreAIAttention.swift`'s `lowerHadamard`, 0.21), its product form along the last axis.
///
///     x [rows, n]  reshape [rows · n/256, 256] · matmul(·, Kᵀ) · reshape [rows, n]        K = H₂₅₆ / 16
///
/// What a port by analogy would miss (the former engine's findings):
///   - **1/√256 is folded into the matrix**: 256 = 4⁴, so every entry ±2⁻⁴ is exact in f16 and bf16, and no scaling op
///     follows the product;
///   - **the constants are created in the reverse of their order in the block** (the last shape, the matrix, the first
///     shape), and the matrix is a composite's own constant: dense in the IR, shared by every rotation of a module (the
///     writer keeps one attribute for equal entries).

extension Aicode {
    /// The regular Hadamard matrix of order 4 (constant row sums: all ones but −1 on the anti-diagonal), ConvRot's.
    static let regular: [[Int8]] = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]

    /// The values ConvRot rotates together: 4⁴.
    public static let rotationGroup = 256

    /// `F ⊗ … ⊗ F` (`count` factors), row-major, the last factor on the fastest digit.
    static func kronecker(_ f: [[Int8]], _ count: Int) -> (order: Int, entries: [Int8]) {
        var order = 1, entries: [Int8] = [1]
        let n = f.count
        for _ in 0..<count {
            let next = order * n
            var out = [Int8](repeating: 0, count: next * next)
            for i in 0..<order {
                for k in 0..<n {
                    for j in 0..<order {
                        for l in 0..<n { out[(i * n + k) * next + j * n + l] = entries[i * order + j] * f[k][l] }
                    }
                }
            }
            order = next; entries = out
        }
        return (order, entries)
    }

    /// ConvRot's H₂₅₆ (entries ±1, unnormalized): what a rotation multiplies by, for a reference to compute with.
    public static func convrotMatrix() -> (order: Int, entries: [Int8]) { kronecker(regular, 4) }

    /// A number in the element's bytes, rounded to nearest once from f32 (as torch converts a Python scalar).
    static func roundedScalar(_ x: Double, _ e: Element) -> [UInt8] {
        let f = Float(x)
        switch e {
        case .f16: return withUnsafeBytes(of: Float16(f).bitPattern.littleEndian) { Array($0) }
        case .bf16: return withUnsafeBytes(of: UInt16(f.bitPattern >> 16).littleEndian) { Array($0) }  // ±2⁻⁴: exact
        default: return withUnsafeBytes(of: f.bitPattern.littleEndian) { Array($0) }
        }
    }
}

extension Aicode.Block {
    /// **ConvRot's K = H₂₅₆ / 16 transposed**, `[256, 256]` in `element` (y = x · Kᵀ), its entries ±2⁻⁴ exact: the
    /// matrix every rotation multiplies by, a constant of the block.
    func rotationMatrix(_ element: Aicode.Element) -> Int {
        let m = 4, g = Aicode.rotationGroup
        let (order, entries) = Aicode.kronecker(Aicode.regular, m)
        precondition(order == g, "rotation: an order of \(order)")
        let one = Aicode.roundedScalar(Double(sign: .plus, exponent: -m, significand: 1), element)
        let minus = Aicode.roundedScalar(-Double(sign: .plus, exponent: -m, significand: 1), element)
        let bytes = (0..<g * g).flatMap { i in entries[(i % g) * g + i / g] > 0 ? one : minus }
        return constant(Aicode.dense(bytes, splat: false), Aicode.tensor([g, g], element))
    }

}

extension SafeTensors {
    /// **Whether ComfyUI's note on `key` says its codes carry ConvRot's rotation** (`note`, by 256: the only group a product
    /// here turns its input by); none, codes as they lie (SDNQ's).
    public func convrot(_ key: String) throws -> Bool {
        switch tensors[key + ".weight"]?.stored {
        case .requantized?: return true
        case .joined(let parts)? where parts.contains { if case .requantized = $0.stored { true } else { false } }: return true
        default: break
        }
        guard let group = try note(key).flatMap(Self.rotation) else { return false }
        guard group == Aicode.rotationGroup else { throw Failure("\(key): a rotation by other groups than \(Aicode.rotationGroup)") }
        return true
    }

    private static let turnedByName: Set<String> = ["convrot_w4a4", "w3a8_int8", "asym_w4a8_int8", "w5a8_int8", "w6a8_int8"]

    /// **The groups a note says its codes are turned by**, 256 where it gives none (ComfyUI's default); nil, not turned.
    /// `convrot_w4a4` and the codes at a scale a group (`SafeTensors.Grouped`) are turned by their name alone: ComfyUI turns them
    /// whether their notes say `convrot` or not.
    public static func rotation(_ note: [String: Any]) -> Int? {
        guard note["convrot"] as? Bool == true || (note["format"] as? String).map({ turnedByName.contains($0) }) == true else { return nil }
        return note["convrot_groupsize"] as? Int ?? 256
    }
}
