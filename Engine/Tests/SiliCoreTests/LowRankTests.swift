import CoreAI
import Foundation
import Testing
@testable import SiliCore

// MARK: - The low-rank path's factors, written into their places

/// `down [in, R] · up [R, out]` in f64 from the places' f32 values.
private func change(_ down: [Float], _ up: [Float], inn: Int, out: Int, rank: Int) -> [Double] {
    var d = [Double](repeating: 0, count: inn * out)
    for k in 0..<inn { for o in 0..<out { for j in 0..<rank { d[k * out + o] += Double(down[k * rank + j]) * Double(up[j * out + o]) } } }
    return d
}

/// The factors as a file stores them, `[r, in]` and `[out, r]`, transposed into `[in, R]` and `[R, out]`, the columns past
/// the rank zeros; each column of down times a power of two, up's row divided by it (balanced in every element).
@Test func theFactorsAreTransposedAndPaddedWithZeros() throws {
    let (r, inn, out, R) = (3, 5, 4, 32)
    let down = (0..<r * inn).map { Float($0 % 7) - 3 }, up = (0..<out * r).map { Float($0 % 5) * 0.25 - 0.5 }
    var dp = [Float](repeating: .nan, count: inn * R), upp = [Float](repeating: .nan, count: R * out)
    try dp.withUnsafeMutableBytes { d in
        try upp.withUnsafeMutableBytes { u in
            try LowRank.write(down: down, up: up, rank: r, inn: inn, out: out, into: d.baseAddress!, u.baseAddress!, rank: R, element: .float32)
        }
    }
    for j in 0..<R {
        let l1 = j < r ? (0..<inn).reduce(Float(0)) { $0 + abs(down[j * inn + $1]) } : 1
        let c = Float(sign: .plus, exponent: Int((2 / l1).exponent), significand: 1)
        for k in 0..<inn { #expect(dp[k * R + j] == (j < r ? down[j * inn + k] * c : 0)) }
        for o in 0..<out { #expect(upp[j * out + o] == (j < r ? up[o * r + j] / c : 0)) }
    }
}

/// **Balanced in bf16 or f32, the path computes the unbalanced one's bits** in f32, as a GPU in the file's format computes
/// it: each term of `x · down` times the column's power of two, of `· up` divided by it — columns of L1 600 and 10⁻³.
@Test(arguments: [NDArray.ScalarType.bfloat16, .float32])
func balancedThePathComputesTheUnbalancedOnesBits(_ element: NDArray.ScalarType) throws {
    let (r, inn, out, R) = (2, 300, 6, 32)
    let down = (0..<r * inn).map { i in i < inn ? Float(i % 2 == 0 ? 2 : -2) : Float(i % 3) * 1e-3 / Float(inn) }
    let up = (0..<out * r).map { Float($0 + 1) * 1e-2 }
    let x = (0..<inn).map { Float(($0 * 37) % 17) / 2 - 4 }
    func rounded(_ v: Float) -> Float { element == .float32 ? v : BFloat16Bits.widened(BFloat16Bits.rounded(v)) }
    var places = [UInt8](repeating: 0, count: 4 * (inn + out) * R)
    let size = element == .float32 ? 4 : 2
    try places.withUnsafeMutableBytes { p in
        try LowRank.write(down: down, up: up, rank: r, inn: inn, out: out, into: p.baseAddress!, p.baseAddress! + inn * R * size, rank: R, element: element)
    }
    func written(_ i: Int) -> Float {
        places.withUnsafeBytes { p in
            element == .float32 ? p.load(fromByteOffset: 4 * i, as: Float.self) : BFloat16Bits.widened(p.load(fromByteOffset: 2 * i, as: UInt16.self))
        }
    }
    func change(_ d: (Int, Int) -> Float, _ u: (Int, Int) -> Float) -> [UInt32] {
        let t = (0..<r).map { j in (0..<inn).reduce(Float(0)) { $0 + x[$1] * d($1, j) } }
        return (0..<out).map { o in (0..<r).reduce(Float(0)) { $0 + t[$1] * u($1, o) }.bitPattern }
    }
    let balanced = change({ k, j in written(k * R + j) }, { j, o in written(inn * R + j * out + o) })
    let unbalanced = change({ k, j in rounded(down[j * inn + k]) }, { j, o in rounded(up[o * r + j]) })
    #expect(balanced == unbalanced)
    #expect(written(0) != rounded(down[0]), "the first column balanced")
}

/// In f16 each column is balanced by a power of two: down's column at most 2 in L1, the change the same up to f16's
/// rounding of the factors — a column whose L1 is 600 (a factor of 2⁻⁹) as well as one of 10⁻³ (2¹¹).
@Test func inF16EachColumnIsBalancedByAPowerOfTwo() throws {
    let (r, inn, out, R) = (2, 300, 6, 32)
    let down = (0..<r * inn).map { i in i < inn ? Float(i % 2 == 0 ? 2 : -2) : Float(i % 3) * 1e-3 / Float(inn) }
    let up = (0..<out * r).map { Float($0 + 1) * 1e-2 }
    var dp = [Float16](repeating: 0, count: inn * R), upp = [Float16](repeating: 0, count: R * out)
    try dp.withUnsafeMutableBytes { d in
        try upp.withUnsafeMutableBytes { u in
            try LowRank.write(down: down, up: up, rank: r, inn: inn, out: out, into: d.baseAddress!, u.baseAddress!, rank: R, element: .float16)
        }
    }
    for j in 0..<r {
        let l1 = (0..<inn).reduce(0.0) { $0 + abs(Double(dp[$1 * R + j])) }
        #expect(l1 <= 2 && l1 > 1, "column \(j): L1 \(l1)")
    }
    let got = change(dp.map(Float.init), upp.map(Float.init), inn: inn, out: out, rank: R)
    let want = change((0..<inn * R).map { i in let (k, j) = i.quotientAndRemainder(dividingBy: R); return j < r ? down[j * inn + k] : 0 },
                      (0..<R * out).map { i in let (j, o) = i.quotientAndRemainder(dividingBy: out); return j < r ? up[o * r + j] : 0 },
                      inn: inn, out: out, rank: R)
    let e = zip(got, want).reduce(0.0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) }.squareRoot() / want.reduce(0.0) { $0 + $1 * $1 }.squareRoot()
    #expect(e < 2e-3, "relative error \(e)")
}

/// A factor past f16's range once balanced is refused, not rounded to infinity, whatever the element: the ANE beside a GPU
/// in bf16 reads it in f16.
@Test(arguments: [NDArray.ScalarType.float16, .bfloat16, .float32])
func aFactorPastF16IsRefused(_ element: NDArray.ScalarType) {
    var dp = [Float](repeating: 0, count: 32), upp = [Float](repeating: 0, count: 32)
    #expect(throws: Failure.self) {
        try dp.withUnsafeMutableBytes { d in
            try upp.withUnsafeMutableBytes { u in
                try LowRank.write(down: [2], up: [1e5], rank: 1, inn: 1, out: 1, into: d.baseAddress!, u.baseAddress!, rank: 32, element: element)
            }
        }
    }
}

/// In bf16 a factor is judged as stored: 65 500 rounds to 65 536, past f16's range, which f16 keeps as 65 504.
@Test func inBF16AFactorIsJudgedAsStored() throws {
    var dp = [Float](repeating: 0, count: 32), upp = [Float](repeating: 0, count: 32)
    func write(_ element: NDArray.ScalarType) throws {
        try dp.withUnsafeMutableBytes { d in
            try upp.withUnsafeMutableBytes { u in
                try LowRank.write(down: [2], up: [65500], rank: 1, inn: 1, out: 1, into: d.baseAddress!, u.baseAddress!, rank: 32, element: element)
            }
        }
    }
    #expect(throws: Failure.self) { try write(.bfloat16) }
    try write(.float16)
}

/// The rank a function is written at: a multiple of 32, none for none.
@Test func aRankIsPaddedTo32() {
    #expect(LowRank.padded(0) == 0 && LowRank.padded(1) == 32 && LowRank.padded(32) == 32 && LowRank.padded(96) == 96 && LowRank.padded(97) == 128)
}
