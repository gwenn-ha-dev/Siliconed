import _Builtin_intrinsics.arm.neon
import Foundation

/// **NVFP4** (ComfyUI's `nvfp4`; comfy-kitchen, `float_utils.py` and `backends/eager/quantization.py`): codes of 4 bits, a float
/// each (E2M1: a sign, then 0, ½, 1, 1½, 2, 3, 4 or 6), a scale for 16 of them along a row, another for the whole matrix.
///
/// `<k>` U8 `[out, in / 2]`, the high half of a byte first; `<k>_scale` fp8 e4m3, a scale a group; `<k>_scale_2` F32, the matrix's.
/// **The groups' scales lie as cuBLAS takes them, never row by row** (`from_blocked`): tiles of 128 rows by 4 groups, padded to
/// whole tiles, each written as 32 lines of 4 × 4 — line i holds the rows i, 32 + i, 64 + i and 96 + i. Read by rows they would
/// give a plausible, wrong matrix.
public struct NVFP4: Sendable, Equatable {
    static let group = 16, rows = 128, groups = 4
    static let tile = rows * groups
    /// The matrix's scale; where its groups' begin in the file, as a tensor's `start`.
    let scale: Float, start: Int

    /// The names beside the codes `k`.
    static func beside(_ k: String) -> (groups: String, whole: String) { (k + "_scale", k + "_scale_2") }

    /// The bytes of a line of tiles, 128 rows, of a matrix `width` wide.
    static func line(_ width: Int) -> Int { (width / group + groups - 1) / groups * tile }
    static func scales(_ rows: Int, _ width: Int) -> Int { (rows + Self.rows - 1) / Self.rows * line(width) }

    /// E2M1, a code's 16 values.
    static let values: [Float] = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
    /// The two values of a byte of codes, the high half's first.
    private static let pairs: [SIMD2<Float>] = (0..<256).map { SIMD2(values[$0 >> 4], values[$0 & 15]) }

    /// The row `r` at `codes`, its scales in the line of tiles at `line`.
    func unfold(_ r: Int, _ codes: UnsafePointer<UInt8>, line: UnsafePointer<UInt8>, width: Int, into: UnsafeMutablePointer<Float>) {
        let row = r % Self.rows, from = row % 32 * 16 + row / 32 * 4
        Self.pairs.withUnsafeBufferPointer { pairs in SafeTensors.e4m3.withUnsafeBufferPointer { e4m3 in
            for g in 0..<width / Self.group {
                let s = scale * e4m3[Int(line[g / Self.groups * Self.tile + from + g % Self.groups])]
                let from = codes + g * Self.group / 2, to = UnsafeMutableRawPointer(into + g * Self.group).assumingMemoryBound(to: SIMD4<Float>.self)
                for i in 0..<Self.group / 4 { to[i] = SIMD4(lowHalf: pairs[Int(from[2 * i])], highHalf: pairs[Int(from[2 * i + 1])]) * s }
            }
        } }
    }

    /// Twice a code's value, an integer; a group's scale, as an f16, exact.
    private static let twice = SIMD16<Int8>(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
    private static let halves: [Float16] = SafeTensors.e4m3.map { Float16($0) }

    /// **The row `r` turned and quantized** (`Requantized`): its scale, `known` where an earlier read found it, its codes `into`;
    /// `x`, room for a turn. Without `known` the row is turned twice, once for its largest magnitude: a file the ring reads
    /// again is read so at its first pass alone.
    ///
    /// The values as `unfold` and `Requantized.turn` give them, each sum exact until the rounding: the matrix's scale, and the
    /// halves of the turn's passes, only come in there (`unit`). A code may then differ from theirs where a value lies within an f32's last bits of
    /// the middle of two. On one core of the M5 Pro: 0.40 s a G values by them, 0.17 so.
    func quantize(_ r: Int, _ codes: UnsafePointer<UInt8>, line: UnsafePointer<UInt8>, width: Int, x: UnsafeMutablePointer<Float>, known: Float?,
                  into: UnsafeMutablePointer<Int8>?) -> Float {
        let row = r % Self.rows, line = line + row % 32 * 16 + row / 32 * 4, unit = scale / 32
        return Self.halves.withUnsafeBufferPointer { halves in
            let x = UnsafeMutableRawPointer(x).assumingMemoryBound(to: SIMD4<Float>.self), halves = halves.baseAddress!, blocks = width / 256
            @inline(__always) func turned(_ block: Int) { Self.threePasses(codes + 128 * block, line + 4 * block * Self.tile, halves, into: x) }
            var scale = known ?? 0
            if known == nil {
                var top = SIMD4<Float>()
                for block in 0..<blocks {
                    turned(block)
                    for i in 0..<16 {
                        let v = Self.fourth(x + i)
                        top = vmaxq_f32(top, vmaxq_f32(vmaxq_f32(vabsq_f32(v.0), vabsq_f32(v.1)), vmaxq_f32(vabsq_f32(v.2), vabsq_f32(v.3))))
                    }
                }
                scale = max(top.max() * abs(unit) / 127, 1e-30)
            }
            guard let into else { return scale }
            let by = unit / scale
            // At most 127 in magnitude, rounded as `Requantized.row` does.
            @inline(__always) func rounded(_ v: SIMD4<Float>) -> SIMD8<Int16> { vreinterpretq_s16_f32(v * by + 0x1.8p23) }
            @inline(__always) func put(_ a: SIMD4<Float>, _ b: SIMD4<Float>, _ c: SIMD4<Float>, _ d: SIMD4<Float>, _ at: Int) {
                let low = vreinterpretq_s8_s16(vuzp1q_s16(rounded(a), rounded(b))), high = vreinterpretq_s8_s16(vuzp1q_s16(rounded(c), rounded(d)))
                UnsafeMutableRawPointer(into + at).storeBytes(of: vuzp1q_s8(low, high), as: SIMD16<Int8>.self)
            }
            for block in 0..<blocks {
                turned(block)
                for i in stride(from: 0, to: 16, by: 4) {
                    let a = Self.fourth(x + i), b = Self.fourth(x + i + 1), c = Self.fourth(x + i + 2), d = Self.fourth(x + i + 3), at = 256 * block + 4 * i
                    put(a.0, b.0, c.0, d.0, at); put(a.1, b.1, c.1, d.1, at + 64); put(a.2, b.2, c.2, d.2, at + 128); put(a.3, b.3, c.3, d.3, at + 192)
                }
            }
            return scale
        }
    }

    /// The turn's last pass, across the quarters of 256 values, on the four values at `x`.
    @inline(__always) private static func fourth(_ x: UnsafeMutablePointer<SIMD4<Float>>) -> (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>) {
        let a = x[0], b = x[16], c = x[32], d = x[48], sum = (a + b) + (c + d)
        return (vfmsq_n_f32(sum, d, 2), vfmsq_n_f32(sum, c, 2), vfmsq_n_f32(sum, b, 2), vfmsq_n_f32(sum, a, 2))
    }

    /// **The turn's three first passes on 256 values**, 32 times what they are but for the matrix's scale. Within a group, 16 values
    /// under one scale, two passes are sums of small integers: on bytes, then on 16 bits, where f32s take four times the registers.
    /// The third brings the groups' scales in, by products of f16s summed in f32: 9 bits by 4, exact.
    @inline(__always) private static func threePasses(_ codes: UnsafePointer<UInt8>, _ line: UnsafePointer<UInt8>, _ halves: UnsafePointer<Float16>,
                                                      into: UnsafeMutablePointer<SIMD4<Float>>) {
        let twice = Self.twice, two = SIMD8<Int8>(repeating: 2)
        for q in 0..<4 {
            let at = UnsafeRawPointer(codes + 32 * q), k = line + q * tile
            // Four groups' values, by their rank modulo 4: a to d.
            let p0 = at.loadUnaligned(as: SIMD16<UInt8>.self), p1 = at.loadUnaligned(fromByteOffset: 16, as: SIMD16<UInt8>.self)
            let h0 = vqtbl1q_s8(twice, p0 &>> 4), h1 = vqtbl1q_s8(twice, p1 &>> 4), l0 = vqtbl1q_s8(twice, p0 & 15), l1 = vqtbl1q_s8(twice, p1 & 15)
            let a = vuzp1q_s8(h0, h1), b = vuzp1q_s8(l0, l1), c = vuzp2q_s8(h0, h1), d = vuzp2q_s8(l0, l1)
            // The first pass: 48 at most, a byte holds it.
            let sum = (a &+ b) &+ (c &+ d), t0 = sum &- (d &+ d), t1 = sum &- (c &+ c), t2 = sum &- (b &+ b), t3 = sum &- (a &+ a)
            // Each group's 4 × 4 transposed.
            let u0 = vreinterpretq_s16_s8(vtrn1q_s8(t0, t1)), u1 = vreinterpretq_s16_s8(vtrn2q_s8(t0, t1))
            let u2 = vreinterpretq_s16_s8(vtrn1q_s8(t2, t3)), u3 = vreinterpretq_s16_s8(vtrn2q_s8(t2, t3))
            let e = vreinterpretq_s8_s16(vtrn1q_s16(u0, u2)), f = vreinterpretq_s8_s16(vtrn1q_s16(u1, u3))
            let g = vreinterpretq_s8_s16(vtrn2q_s16(u0, u2)), h = vreinterpretq_s8_s16(vtrn2q_s16(u1, u3))
            // The second: 192 at most.
            let low = vaddl_s8(e.lowHalf, f.lowHalf) &+ vaddl_s8(g.lowHalf, h.lowHalf)
            let high = vaddl_s8(e.highHalf, f.highHalf) &+ vaddl_s8(g.highHalf, h.highHalf)
            // The third, across the four groups, each under its scale.
            let s0 = SIMD8(repeating: halves[Int(k[0])]), s1 = SIMD8(repeating: halves[Int(k[1])])
            let s2 = SIMD8(repeating: halves[Int(k[2])]), s3 = SIMD8(repeating: halves[Int(k[3])])
            let d0 = s0 + s0, d1 = s1 + s1, d2 = s2 + s2, d3 = s3 + s3
            @inline(__always) func third(_ i: Int, _ x: SIMD16<Int8>) {
                let l = vcvtq_f16_s16(vmlsl_s8(low, x.lowHalf, two)), h = vcvtq_f16_s16(vmlsl_s8(high, x.highHalf, two)), o = into + 16 * q + i
                let sum = vfmlalq_high_f16(vfmlalq_low_f16(vfmlalq_high_f16(vfmlalq_low_f16(SIMD4<Float>(), l, s0), l, s1), h, s2), h, s3)
                o[0] = vfmlslq_high_f16(sum, h, d3); o[4] = vfmlslq_low_f16(sum, h, d2)
                o[8] = vfmlslq_high_f16(sum, l, d1); o[12] = vfmlslq_low_f16(sum, l, d0)
            }
            third(0, h); third(1, g); third(2, f); third(3, e)
        }
    }

    /// Whether the header's entries `<k>`, of `dtype`, and those beside it, are such codes.
    public static func holds(_ k: String, _ dtype: String, beside: (String) -> String?) -> Bool {
        let names = Self.beside(k)
        return dtype == "U8" && beside(names.groups) == "F8_E4M3" && beside(names.whole) == "F32"
    }
}

/// **Values a file keeps by blocks, no value alone**: ggml's (`GGUF.Blocks`), or a row's groups beside their scales (`NVFP4`);
/// and fp8 e4m3 under a scale for the whole matrix, here only to be quantized (`Stored.requantized`): unfolded, it is `Stored.f8`.
public enum Packed: Sendable, Equatable {
    case ggml(GGUF.Blocks)
    case nvfp4(NVFP4)
    case fp8(scale: Float)

    /// The bytes of a row of `width` values, its scales aside.
    func bytes(_ width: Int) -> Int {
        switch self {
        case .ggml(let kind): width / kind.values * kind.bytes
        case .nvfp4: width / 2
        case .fp8: width
        }
    }

    /// The row `r` at `from`, `line` its groups' scales, as the f32s it stands for.
    func unfold(_ r: Int, _ from: UnsafePointer<UInt8>, line: UnsafePointer<UInt8>?, width: Int, into: UnsafeMutablePointer<Float>) {
        switch self {
        case .ggml(let kind): kind.unfold(from, count: width, into: into)
        case .nvfp4(let kind): kind.unfold(r, from, line: line!, width: width, into: into)
        case .fp8(let scale): Self.unfold(from, scale: scale, width: width, into: into)
        }
    }

    /// fp8 e4m3 by sixteens, exact: a code's magnitude, laid over an f16's exponent and mantissa, is its value / 2⁸, subnormals
    /// included. A NaN's code, which no weight holds, reads as 480.
    private static func unfold(_ from: UnsafePointer<UInt8>, scale: Float, width: Int, into: UnsafeMutablePointer<Float>) {
        let from = UnsafeRawPointer(from), to = UnsafeMutableRawPointer(into), by = scale * 256, whole = width / 16 * 16
        for i in stride(from: 0, to: whole, by: 16) {
            let codes = SIMD16<UInt16>(truncatingIfNeeded: from.loadUnaligned(fromByteOffset: i, as: SIMD16<UInt8>.self))
            let halves = unsafeBitCast((codes & 0x80) &<< 8 | (codes & 0x7f) &<< 7, to: SIMD16<Float16>.self)
            to.storeBytes(of: SIMD16<Float>(halves) * by, toByteOffset: 4 * i, as: SIMD16<Float>.self)
        }
        for i in whole..<width { into[i] = SafeTensors.e4m3[Int(from.load(fromByteOffset: i, as: UInt8.self))] * scale }
    }

    /// The same row as int8 codes (`Requantized`); its scale. `x`: room for a row, on 64 bytes.
    func quantize(_ r: Int, _ from: UnsafePointer<UInt8>, line: UnsafePointer<UInt8>?, width: Int, x: UnsafeMutablePointer<Float>, known: Float?,
                  into: UnsafeMutablePointer<Int8>?) -> Float {
        if case .nvfp4(let kind) = self { return kind.quantize(r, from, line: line!, width: width, x: x, known: known, into: into) }
        unfold(r, from, line: line, width: width, into: x)
        return Requantized.row(x, width, known: known, into: into)
    }
}

extension SafeTensors {
    /// What the matrix `k` is, `raw` its codes, if they are NVFP4; nil, they are not.
    static func nvfp4(_ k: String, _ raw: Tensor, in file: [String: Tensor], fd: Int32, base: Int, path: String) throws -> NVFP4? {
        guard NVFP4.holds(k, raw.dtype, beside: { file[$0]?.dtype }) else { return nil }
        func refused(_ why: String) -> Failure { Failure("\(path): \(k), nvfp4: \(why)") }
        let names = NVFP4.beside(k), groups = file[names.groups]!
        guard raw.shape.count == 2, raw.shape[0] > 0, raw.shape[1] > 0, 2 * raw.shape[1] % NVFP4.group == 0 else { throw refused("codes \(raw.shape)") }
        guard groups.end - groups.start == NVFP4.scales(raw.shape[0], 2 * raw.shape[1]) else { throw refused("scales \(groups.shape) for \(raw.shape)") }
        guard let scale = try scale(file[names.whole], fd: fd, base: base), scale.isFinite else { throw refused("no scale for the matrix") }
        return NVFP4(scale: scale, start: groups.start)
    }

    /// The groups' scales of the rows `rows` of `t`, whole lines of tiles.
    func scales(_ kind: NVFP4, _ t: Tensor, rows: Range<Int>) throws -> [UInt8] {
        let line = NVFP4.line(t.shape[1]), first = rows.lowerBound / NVFP4.rows, end = (rows.upperBound + NVFP4.rows - 1) / NVFP4.rows
        let from = Tensor(dtype: "U8", shape: [(end - first) * line], start: kind.start + first * line, end: kind.start + end * line, file: t.file)
        var bytes = [UInt8](repeating: 0, count: (end - first) * line)
        try bytes.withUnsafeMutableBytes { try readStored(from, from: 0, count: $0.count, into: $0.baseAddress!) }
        return bytes
    }

    /// **The rows `rows` of the matrix `t`, one after the other**, each given to `each` as the file keeps it: its codes, its
    /// groups' scales, room for its f32s. Their codes come in one read: the caller asks for 128 rows at most (by 32, the reads of
    /// a 7 GB file past the system's cache took the kernel 1.35 s of CPU instead of 0.95).
    func packed(_ kind: Packed, _ t: Tensor, rows: Range<Int>, _ each: (Int, UnsafePointer<UInt8>, UnsafePointer<UInt8>?, UnsafeMutablePointer<Float>) -> Void) throws {
        let width = t.shape[1], bytes = kind.bytes(width)
        var x = [SIMD16<Float>](repeating: SIMD16(), count: (width + 15) / 16)
        let raw = try [UInt8](unsafeUninitializedCapacity: rows.count * bytes) { raw, count in
            try readStored(t, from: rows.lowerBound * bytes, count: rows.count * bytes, into: raw.baseAddress!)
            count = rows.count * bytes
        }
        let scales: [UInt8]? = if case .nvfp4(let kind) = kind { try scales(kind, t, rows: rows) } else { nil }
        let line = NVFP4.line(width), first = rows.lowerBound / NVFP4.rows
        raw.withUnsafeBufferPointer { raw in x.withUnsafeMutableBytes { x in
            let x = x.assumingMemoryBound(to: Float.self).baseAddress!
            func all(_ scales: UnsafePointer<UInt8>?) {
                for r in rows { each(r, raw.baseAddress! + (r - rows.lowerBound) * bytes, scales.map { $0 + (r / NVFP4.rows - first) * line }, x) }
            }
            if let scales { scales.withUnsafeBufferPointer { all($0.baseAddress!) } } else { all(nil) }
        } }
    }
}
