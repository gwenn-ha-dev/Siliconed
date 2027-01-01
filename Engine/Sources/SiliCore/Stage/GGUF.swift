import Darwin
import Foundation
import simd

/// **A GGUF file, opened as a safetensors is**: its header said in the same form (`SafeTensors.header`), each tensor by its
/// name, its type, its shape and its bytes from the start of the data. What reads a file reads this one; nothing is
/// written beside it. Little-endian: `GGUF` · version · tensors · metadata, then each tensor's name, dimensions (the
/// fastest first, turned here), type and offset, then the data on `general.alignment` bytes.
public enum GGUF {
    /// `GGUF`, the file's first four bytes: as a safetensors' first eight, a length no header has.
    static let magic: [UInt8] = [0x47, 0x47, 0x55, 0x46]

    /// ggml's types a safetensors has a name for; the quantized ones are `Blocks`.
    private static let plain: [UInt32: String] = [0: "F32", 1: "F16", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 30: "BF16"]

    /// **ggml's quantized types**: a row in blocks of `values` values on `bytes` bytes, each block with a scale of its own (the
    /// `_K` ones one a sub-block of 16 or 32, themselves in 4 or 6 bits).
    public enum Blocks: String, Sendable, CaseIterable {
        case q4_0 = "Q4_0", q4_1 = "Q4_1", q5_0 = "Q5_0", q5_1 = "Q5_1", q8_0 = "Q8_0"
        case q2K = "Q2_K", q3K = "Q3_K", q4K = "Q4_K", q5K = "Q5_K", q6K = "Q6_K"
        /// 4-bit codes into a table of 16 values, uneven (`uneven`); a scale a block, or in 6 bits a sub-block of 32.
        case iq4NL = "IQ4_NL", iq4XS = "IQ4_XS"

        static let types: [UInt32: Blocks] = [2: .q4_0, 3: .q4_1, 6: .q5_0, 7: .q5_1, 8: .q8_0, 10: .q2K, 11: .q3K, 12: .q4K, 13: .q5K, 14: .q6K,
                                               20: .iq4NL, 23: .iq4XS]

        var values: Int { switch self { case .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .iq4NL: 32; default: 256 } }
        var bytes: Int {
            switch self {
            case .q4_0, .iq4NL: 18
            case .q4_1: 20
            case .q5_0: 22
            case .q5_1: 24
            case .q8_0: 34
            case .q2K: 84
            case .q3K: 110
            case .q4K: 144
            case .q5K: 176
            case .q6K: 210
            case .iq4XS: 136
            }
        }
        /// The bytes of a tensor of `shape`; nil where its rows are not whole blocks.
        func size(_ shape: [Int]) -> Int? {
            guard let last = shape.last, last % values == 0, let n = SafeTensors.byteCount(shape, width: 1) else { return nil }
            let (size, overflow) = (n / values).multipliedReportingOverflow(by: bytes)
            return overflow ? nil : size
        }
    }

    /// A header's bytes, read as they are asked for: a language model's holds its vocabulary, megabytes of it.
    private struct Cursor {
        let fd: Int32, path: String, size: Int
        var bytes: [UInt8] = [], at = 0

        mutating func need(_ n: Int) throws {
            guard n >= 0, n <= SafeTensors.maximumHeader, at + n <= min(size, SafeTensors.maximumHeader) else { throw refused("cut short, or longer than any header") }
            while bytes.count < at + n {
                let more = min(max(1 << 20, at + n - bytes.count), size - bytes.count), from = bytes.count
                bytes.append(contentsOf: repeatElement(0, count: more))
                let got = bytes.withUnsafeMutableBytes { pread(fd, $0.baseAddress! + from, more, off_t(from)) }
                guard got == more else { throw SafeTensors.Unreadable.system(path, call: "pread", code: errno) }
            }
        }
        mutating func number<T: FixedWidthInteger>(_: T.Type) throws -> T {
            try need(MemoryLayout<T>.size)
            defer { at += MemoryLayout<T>.size }
            return bytes.withUnsafeBytes { T(littleEndian: $0.loadUnaligned(fromByteOffset: at, as: T.self)) }
        }
        mutating func count() throws -> Int {
            guard let n = Int(exactly: try number(UInt64.self)), n <= SafeTensors.maximumHeader else { throw refused("a count no header holds") }
            return n
        }
        /// A tensor's offset: a file's, not a header's.
        mutating func offset() throws -> Int {
            guard let n = Int(exactly: try number(UInt64.self)) else { throw refused("an offset past any file") }
            return n
        }
        mutating func string() throws -> String {
            let n = try count()
            try need(n)
            defer { at += n }
            return String(decoding: bytes[at..<at + n], as: UTF8.self)
        }
        func refused(_ why: String) -> SafeTensors.Unreadable { .header(path, "GGUF: \(why)") }
    }

    /// One metadata value: a string, an integer, or an array of integers; nil for another, passed over.
    private static func value(_ type: UInt32, _ c: inout Cursor, nested: Bool = false) throws -> Any? {
        switch type {
        case 0, 7: return Int(try c.number(UInt8.self))
        case 1: return Int(try c.number(Int8.self))
        case 2: return Int(try c.number(UInt16.self))
        case 3: return Int(try c.number(Int16.self))
        case 4: return Int(try c.number(UInt32.self))
        case 5: return Int(try c.number(Int32.self))
        case 6: _ = try c.number(UInt32.self); return nil
        case 8: return try c.string()
        case 9:
            let element = try c.number(UInt32.self), n = try c.count()
            guard !nested else { throw c.refused("an array of arrays") }
            var ints: [Int] = []
            for _ in 0..<n { if let i = try value(element, &c, nested: true) as? Int, n <= 8 { ints.append(i) } }
            return ints.count == n ? ints : nil
        case 10, 11: return Int(exactly: try c.number(Int64.self))
        case 12: _ = try c.number(UInt64.self); return nil
        default: throw c.refused("a value of type \(type)")
        }
    }

    /// **The header of the open file `fd`, in a safetensors' form.** A type neither names is said as such, and refused
    /// where the tensor is opened (`SafeTensors.entry`).
    static func header(_ fd: Int32, _ path: String, size: Int) throws -> (json: [String: Any], base: Int, dataBytes: Int) {
        var c = Cursor(fd: fd, path: path, size: size)
        c.at = 4
        let version = try c.number(UInt32.self)
        guard version == 2 || version == 3 else { throw c.refused("version \(version)") }
        let tensors = try c.count(), pairs = try c.count()
        var said: [String: String] = [:], shapes: [String: [Int]] = [:], alignment = 32
        // The shape a tensor had before ggml's four dimensions, where its converter says it (ComfyUI-GGUF's).
        let original = "comfy.gguf.orig_shape."
        for _ in 0..<pairs {
            let key = try c.string(), type = try c.number(UInt32.self), v = try value(type, &c)
            if let s = v as? String { said[key] = s }
            if key == "general.alignment", let a = v as? Int { alignment = a }
            if key.hasPrefix(original), let s = v as? [Int] { shapes[String(key.dropFirst(original.count))] = s }
        }
        guard alignment > 0, alignment <= 1 << 20 else { throw c.refused("an alignment of \(alignment)") }
        var json: [String: Any] = [:]
        for _ in 0..<tensors {
            let name = try c.string(), rank = try c.number(UInt32.self)
            guard rank <= 8 else { throw c.refused("\(name): \(rank) dimensions") }
            var shape = try (0..<rank).map { _ in try c.count() }
            shape.reverse()
            let type = try c.number(UInt32.self), offset = try c.offset()
            let blocks = Blocks.types[type], dtype = blocks?.rawValue ?? plain[type] ?? "ggml type \(type)"
            guard let bytes = blocks.map({ $0.size(shape) }) ?? SafeTensors.byteCount(shape, width: SafeTensors.width(dtype) ?? 0) else {
                throw c.refused("\(name): \(shape) is not in blocks of \(dtype)")
            }
            guard json[name] == nil else { throw c.refused("\(name) twice") }
            let (end, overflow) = offset.addingReportingOverflow(bytes)
            guard !overflow else { throw c.refused("\(name): past any file") }
            // Its blocks lie one after the other whatever the axes: a width of no whole blocks is unfolded too.
            if let s = shapes[name],
               let n = SafeTensors.byteCount(s, width: 1), n == SafeTensors.byteCount(shape, width: 1) { shape = s }
            json[name] = ["dtype": dtype, "shape": shape, "data_offsets": [offset, end]]
        }
        json[SafeTensors.metadataKey] = said
        let base = (c.at + alignment - 1) / alignment * alignment
        guard base <= size else { throw c.refused("no data after it") }
        return (json, base, size - base)
    }
}

// MARK: - The values

extension GGUF.Blocks {
    /// **The block at `b` as the f32s it stands for**, each operation in the order llama.cpp's own `gguf-py` takes them: the
    /// same bits.
    @inline(__always) func unfold(_ b: UnsafePointer<UInt8>, into o: UnsafeMutablePointer<Float>) {
        func half(_ at: Int) -> Float { Float(Float16(bitPattern: UnsafeRawPointer(b + at).loadUnaligned(as: UInt16.self))) }
        switch self {
        case .q4_0:
            let d = half(0)
            for i in 0..<16 { o[i] = d * Float(Int32(b[2 + i] & 15) - 8); o[16 + i] = d * Float(Int32(b[2 + i] >> 4) - 8) }
        case .q4_1:
            let d = half(0), m = half(2)
            for i in 0..<16 { o[i] = d * Float(b[4 + i] & 15) + m; o[16 + i] = d * Float(b[4 + i] >> 4) + m }
        case .q5_0, .q5_1:
            let shifted = self == .q5_1, d = half(0), m = shifted ? half(2) : 0, h = shifted ? 4 : 2, q = b + h + 4
            let high = UnsafeRawPointer(b + h).loadUnaligned(as: UInt32.self)
            for i in 0..<16 {
                let lo = Int32(q[i] & 15) | Int32((high >> UInt32(i)) & 1) << 4, hi = Int32(q[i] >> 4) | Int32((high >> UInt32(16 + i)) & 1) << 4
                if shifted { o[i] = d * Float(lo) + m; o[16 + i] = d * Float(hi) + m } else { o[i] = d * Float(lo - 16); o[16 + i] = d * Float(hi - 16) }
            }
        case .q8_0:
            let d = half(0)
            for i in 0..<32 { o[i] = Float(Int8(bitPattern: b[2 + i])) * d }
        case .q2K:
            let q = b + 16, d = half(80), m = half(82)
            for s in 0..<16 {
                let scale = d * Float(b[s] & 15), low = m * Float(b[s] >> 4)
                let from = q + (s / 8) * 32 + (s % 2) * 16, shift = UInt8(s % 8 / 2 * 2)
                for i in 0..<16 { o[16 * s + i] = scale * Float((from[i] >> shift) & 3) - low }
            }
        case .q3K:
            let q = b + 32, k = b + 96, d = half(108)
            for s in 0..<16 {
                let six = Int32(s < 8 ? k[s] & 15 : k[s - 8] >> 4) | Int32((k[8 + s % 4] >> UInt8(s / 4 * 2)) & 3) << 4
                let scale = d * Float(six - 32), from = q + (s / 8) * 32 + (s % 2) * 16, shift = UInt8(s % 8 / 2 * 2)
                let mask = b + (s % 2) * 16, bit = UInt8(s / 2)
                for i in 0..<16 { o[16 * s + i] = scale * Float(Int32((from[i] >> shift) & 3) - Int32(1 - (mask[i] >> bit) & 1) * 4) }
            }
        case .q4K, .q5K:
            let five = self == .q5K, d = half(0), m = half(2), k = b + 4, h = b + 16, q = b + (five ? 48 : 16)
            for s in 0..<8 {
                let j = s & 3
                let scale = d * Float(s < 4 ? k[j] & 63 : (k[8 + j] & 15) | (k[j] >> 2) & 48)
                let low = m * Float(s < 4 ? k[4 + j] & 63 : (k[8 + j] >> 4) | (k[4 + j] >> 2) & 48)
                let from = q + (s / 2) * 32, shift = UInt8(s % 2 * 4), bit = UInt8(s)
                if five { for i in 0..<32 { o[32 * s + i] = scale * Float((from[i] >> shift) & 15 | ((h[i] >> bit) & 1) << 4) - low } }
                else { for i in 0..<32 { o[32 * s + i] = scale * Float((from[i] >> shift) & 15) - low } }
            }
        case .q6K:
            let h = b + 128, k = b + 192, d = half(208)
            for s in 0..<16 {
                let scale = d * Float(Int8(bitPattern: k[s])), part = s % 8 / 2
                let low = b + (s / 8) * 64 + (part % 2) * 32 + (s % 2) * 16, shift = UInt8(part / 2 * 4)
                let high = h + (s / 8) * 32 + (s % 2) * 16, two = UInt8(part * 2)
                for i in 0..<16 { o[16 * s + i] = scale * Float(Int32((low[i] >> shift) & 15 | ((high[i] >> two) & 3) << 4) - 32) }
            }
        case .iq4NL:
            let d = half(0)
            Self.uneven.withUnsafeBufferPointer { t in
                for i in 0..<16 { o[i] = d * t[Int(b[2 + i] & 15)]; o[16 + i] = d * t[Int(b[2 + i] >> 4)] }
            }
        case .iq4XS:
            let d = half(0), top = UnsafeRawPointer(b + 2).loadUnaligned(as: UInt16.self), k = b + 4
            Self.uneven.withUnsafeBufferPointer { t in
                for s in 0..<8 {
                    let six = Int32((k[s / 2] >> UInt8(s % 2 * 4)) & 15) | Int32((top >> UInt16(2 * s)) & 3) << 4
                    let scale = d * Float(six - 32), q = b + 8 + 16 * s, v = o + 32 * s
                    for i in 0..<16 { v[i] = scale * t[Int(q[i] & 15)]; v[16 + i] = scale * t[Int(q[i] >> 4)] }
                }
            }
        }
    }

    /// The values ggml's IQ4 types give their 16 codes.
    private static let uneven: [Float] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

    /// `count` values, whole blocks of them.
    func unfold(_ from: UnsafePointer<UInt8>, count: Int, into: UnsafeMutablePointer<Float>) {
        for k in 0..<count / values { unfold(from + k * bytes, into: into + k * values) }
    }
}

// MARK: - The codes

/// **Values quantized as ComfyUI writes its int8**, a row at a time: turned by ConvRot (256), a scale a row, its largest
/// magnitude over 127, each value rounded to nearest. What a file of 4-bit blocks is computed as: no product has a path on
/// a scale a block.
enum Requantized {
    /// The scales found, by the tensor's name: those of a file read again at every pass of the ring are its first pass's.
    final class Scales: @unchecked Sendable {
        private let lock = NSLock()
        private var held: [String: [Float]] = [:]
        func of(_ key: String) -> [Float]? { lock.withLock { held[key] } }
        func keep(_ key: String, _ scales: [Float]) { lock.withLock { held[key] = scales } }
    }

    /// `x` times H₂₅₆ / 16, in place: four passes of H₄ / 2, each output half the sum of four less one of them, two passes a
    /// reading of the registers. The first, within a register, on their 4 × 4 transposed and back.
    static func turn(_ x: UnsafeMutablePointer<Float>) {
        let v = UnsafeMutableRawPointer(x).assumingMemoryBound(to: SIMD4<Float>.self)
        for i in stride(from: 0, to: 64, by: 4) {
            let c = simd_transpose(simd_float4x4(v[i], v[i + 1], v[i + 2], v[i + 3])).columns
            let t = quarter(c.0, c.1, c.2, c.3), r = simd_transpose(simd_float4x4(t.0, t.1, t.2, t.3)).columns
            (v[i], v[i + 1], v[i + 2], v[i + 3]) = quarter(r.0, r.1, r.2, r.3)
        }
        for i in 0..<4 {
            let a = quarter(v[i], v[i + 4], v[i + 8], v[i + 12]), b = quarter(v[i + 16], v[i + 20], v[i + 24], v[i + 28])
            let c = quarter(v[i + 32], v[i + 36], v[i + 40], v[i + 44]), d = quarter(v[i + 48], v[i + 52], v[i + 56], v[i + 60])
            (v[i], v[i + 16], v[i + 32], v[i + 48]) = quarter(a.0, b.0, c.0, d.0)
            (v[i + 4], v[i + 20], v[i + 36], v[i + 52]) = quarter(a.1, b.1, c.1, d.1)
            (v[i + 8], v[i + 24], v[i + 40], v[i + 56]) = quarter(a.2, b.2, c.2, d.2)
            (v[i + 12], v[i + 28], v[i + 44], v[i + 60]) = quarter(a.3, b.3, c.3, d.3)
        }
    }

    /// H₄ / 2 of four values, four times. Written with the half taken first: on sums and differences of pairs, fewer
    /// operations on paper, the compiler falls back to a value at a time (twice as slow, read in its code).
    @inline(__always) private static func quarter(_ a: SIMD4<Float>, _ b: SIMD4<Float>, _ c: SIMD4<Float>, _ d: SIMD4<Float>)
        -> (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>) {
        let half = 0.5 * ((a + b) + (c + d))
        return (half - d, half - c, half - b, half - a)
    }

    /// The row `x`, on 64 bytes, turned, into codes; its scale, `known` where an earlier read found it. By sixteens: a value at a
    /// time, a model read again by the ring at every pass was read slower than the GPU computes it (M5 Pro, 12.5 G values: 4.9 s
    /// for a pass of 3.2 s).
    static func row(_ x: UnsafeMutablePointer<Float>, _ count: Int, known: Float?, into codes: UnsafeMutablePointer<Int8>?) -> Float {
        for g in stride(from: 0, to: count, by: 256) { turn(x + g) }
        let v = UnsafeMutableRawPointer(x).assumingMemoryBound(to: SIMD16<Float>.self)
        let scale: Float
        if let known { scale = known } else {
            // The magnitudes compared as integers, in the order their f32s have.
            var top = SIMD16<UInt32>()
            for i in 0..<count / 16 { top = pointwiseMax(top, unsafeBitCast(v[i], to: SIMD16<UInt32>.self) & 0x7fff_ffff) }
            scale = max(Float(bitPattern: top.max()) / 127, 1e-30)
        }
        guard let codes else { return scale }
        // At most 127 of them in magnitude: 1.5 · 2²³ added, the sum's last bits are the integer nearest, the even one of two.
        for i in 0..<count / 16 {
            let sum = v[i] / scale + 0x1.8p23
            UnsafeMutableRawPointer(codes + 16 * i).storeBytes(of: SIMD16<Int8>(truncatingIfNeeded: unsafeBitCast(sum, to: SIMD16<UInt32>.self)), as: SIMD16<Int8>.self)
        }
        return scale
    }
}

extension SafeTensors {
    /// `n` values of `t` from the one at `first`.
    func readBlocks(_ kind: Packed, _ t: Tensor, from first: Int, count n: Int, into: UnsafeMutablePointer<Float>) throws {
        guard n > 0 else { return }
        if case .ggml(let kind) = kind { return try readBlocks(kind, t, from: first, count: n, into: into) }
        let width = t.shape[1], end = (first + n + width - 1) / width
        for a in stride(from: first / width, to: end, by: NVFP4.rows) {
            try packed(kind, t, rows: a..<min(a + NVFP4.rows, end)) { r, from, line, x in
                kind.unfold(r, from, line: line, width: width, into: x)
                let at = r * width, low = max(at, first), high = min(at + width, first + n)
                (into + (low - first)).update(from: x + (low - at), count: high - low)
            }
        }
    }

    /// `n` values of `t`, blocks of `kind`, from the one at `first`: ggml's run on whatever the axes.
    private func readBlocks(_ kind: GGUF.Blocks, _ t: Tensor, from first: Int, count n: Int, into: UnsafeMutablePointer<Float>) throws {
        guard n > 0 else { return }
        let v = kind.values, begin = first / v, end = (first + n + v - 1) / v, chunk = 256
        var raw = [UInt8](repeating: 0, count: min(chunk, end - begin) * kind.bytes), whole = [Float](repeating: 0, count: v)
        for k0 in stride(from: begin, to: end, by: chunk) {
            let k1 = min(k0 + chunk, end)
            try raw.withUnsafeMutableBytes { try readStored(t, from: k0 * kind.bytes, count: (k1 - k0) * kind.bytes, into: $0.baseAddress!) }
            raw.withUnsafeBufferPointer { b in
                for k in k0..<k1 {
                    let from = b.baseAddress! + (k - k0) * kind.bytes, at = k * v - first
                    if at >= 0, at + v <= n { kind.unfold(from, into: into + at); continue }
                    whole.withUnsafeMutableBufferPointer { w in
                        kind.unfold(from, into: w.baseAddress!)
                        for i in 0..<v where (0..<n).contains(at + i) { into[at + i] = w[i] }
                    }
                }
            }
        }
    }

    /// **The codes of `t` from the one at `first`, quantized as they are read** (`Requantized`), on every core, the scales of
    /// a tensor read whole kept under `key`. `into` nil: its scales alone.
    @discardableResult
    func requantize(_ kind: Packed, _ t: Tensor, key: String, from first: Int = 0, count: Int? = nil, into: UnsafeMutablePointer<Int8>?) throws -> [Float] {
        let (rows, width) = (t.shape[0], t.shape[1]), n = count ?? rows * width
        guard n > 0 else { return [] }
        let r0 = first / width, r1 = (first + n + width - 1) / width
        // By 128 rows from the matrix's first: a line of NVFP4's scales is read once.
        let chunk = NVFP4.rows, c0 = r0 / chunk, chunks = (r1 + chunk - 1) / chunk - c0
        var scales = [Float](repeating: 0, count: r1 - r0)
        let failed = NSLock(), known = requantized.of(key)
        nonisolated(unsafe) var failure: (any Error)?
        scales.withUnsafeMutableBufferPointer { s in
            nonisolated(unsafe) let (s, into) = (s.baseAddress!, into)
            DispatchQueue.concurrentPerform(iterations: chunks) { c in
                let a = max(r0, (c0 + c) * chunk), b = min((c0 + c + 1) * chunk, r1)
                var part = [Int8](repeating: 0, count: width)
                do { try part.withUnsafeMutableBufferPointer { part in
                    try packed(kind, t, rows: a..<b) { r, from, line, x in
                        let at = r * width - first, whole = at >= 0 && at + width <= n
                        s[r - r0] = kind.quantize(r, from, line: line, width: width, x: x, known: known?[r], into: into.map { whole ? $0 + at : part.baseAddress! })
                        if let into, !whole { for i in 0..<width where (0..<n).contains(at + i) { into[at + i] = part[i] } }
                    }
                } } catch { failed.withLock { failure = error } }
            }
        }
        if let failure { throw failure }
        if known == nil, scales.count == rows { requantized.keep(key, scales) }
        return scales
    }
}
