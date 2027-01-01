import Foundation

/// **Codes of 3 to 6 bits at a scale a group, on an int8 grid at a scale a row** (ComfyUI's `asym_w4a8_int8`, `w3a8_int8`,
/// `w5a8_int8`, `w6a8_int8`; comfy-kitchen 0.2.45, `backends/eager/w4a8_int8.py`): the value of a code is its level times its
/// group's scale, rounded to the int8 ComfyUI's own product computes with, at the row's scale beside. Read so, a product takes it
/// as it takes a file's int8, and nothing is quantized a second time.
///
/// `<k>` I8 `[out, in · bits / 8]`, planes of bits; `<k>_s_rel` fp8 e4m3 `[out, in / group]` (typed U8 in some files); `<k>_s_channel`
/// F32 `[out]`; `<k>_codebook` F32, the levels of 3- and 4-bit codes, the codes about zero where there is none.
extension SafeTensors {
    public struct Grouped: Sendable, Equatable {
        let bits: Int, group: Int
        /// The groups' scales, as the file holds them.
        let start: Int
        /// What each code stands for, before its group's scale.
        let levels: [Float]
    }

    /// The matrix `k` of `file` if its codes are such, and its rows' scales; nil, no scale a group beside it.
    static func grouped(_ k: String, _ raw: Tensor, in file: [String: Tensor], fd: Int32, base: Int, path: String) throws -> (matrix: Tensor, scales: Tensor)? {
        guard raw.dtype == "I8", let relative = file[k + "_s_rel"] else { return nil }
        func refused(_ why: String) -> Failure { Failure("\(path): \(k), codes at a scale a group: \(why)") }
        guard raw.shape.count == 2, relative.shape.count == 2, relative.shape[0] == raw.shape[0], raw.shape[0] > 0, relative.shape[1] > 0,
              ["F8_E4M3", "U8"].contains(relative.dtype) else { throw refused("scales \(relative.dtype) \(relative.shape) for \(raw.shape)") }
        guard let rows = file[k + "_s_channel"], rows.dtype == "F32", rows.shape.reduce(1, *) == raw.shape[0] else { throw refused("no scale a row") }
        guard file[k + "_correction"] == nil else { throw refused("corrected a group, which no int8 grid holds") }
        // The width from the scales, by groups of 16 (every published file's), the bits from the width: ComfyUI's own reading of it.
        let group = 16, width = relative.shape[1] * group, bits = raw.shape[1] * 8 / width
        guard (3...6).contains(bits), width * bits == raw.shape[1] * 8, width % 64 == 0 || bits == 4 else { throw refused("\(raw.shape[1]) bytes a row of \(width)") }
        var levels = (0..<1 << bits).map { Float($0 - 1 << (bits - 1)) }
        if let table = file[k + "_codebook"] {
            guard bits <= 4, table.dtype == "F32", table.shape == [levels.count] else { throw refused("a table \(table.dtype) \(table.shape) for \(bits) bits") }
            let n = 4 * levels.count
            guard levels.withUnsafeMutableBytes({ pread(fd, $0.baseAddress!, n, off_t(base + table.start)) }) == n else { throw refused("unreadable table") }
        } else if bits == 3 { throw refused("3 bits without their table") }
        let n = raw.shape[0] * width
        return (Tensor(dtype: "I8", shape: [raw.shape[0], width], start: raw.start, end: raw.start + n, file: raw.file,
                       stored: .grouped(Grouped(bits: bits, group: group, start: relative.start, levels: levels))),
                Tensor(dtype: "F32", shape: [raw.shape[0]], start: rows.start, end: rows.end, file: raw.file))
    }

    /// `count` codes of `t` from the one at `first`, each the int8 it stands for, on every core.
    func readGrouped(_ g: Grouped, _ t: Tensor, from first: Int, count: Int, into: UnsafeMutablePointer<Int8>) throws {
        guard count > 0 else { return }
        let width = t.shape[1], packed = width * g.bits / 8, groups = width / g.group
        let r0 = first / width, r1 = (first + count + width - 1) / width, chunk = 32
        let scales = Tensor(dtype: "U8", shape: [t.shape[0], groups], start: g.start, end: g.start + t.shape[0] * groups, file: t.file)
        let failed = NSLock()
        nonisolated(unsafe) var failure: (any Error)?
        nonisolated(unsafe) let into = into
        DispatchQueue.concurrentPerform(iterations: (r1 - r0 + chunk - 1) / chunk) { c in
            let a = r0 + c * chunk, b = min(a + chunk, r1)
            var codes = [UInt8](repeating: 0, count: (b - a) * packed), relative = [UInt8](repeating: 0, count: (b - a) * groups), row = [Int8](repeating: 0, count: width)
            do {
                try codes.withUnsafeMutableBytes { try readStored(t, from: a * packed, count: $0.count, into: $0.baseAddress!) }
                try relative.withUnsafeMutableBytes { try readStored(scales, from: a * groups, count: $0.count, into: $0.baseAddress!) }
            } catch {
                failed.withLock { failure = error }
                return
            }
            codes.withUnsafeBufferPointer { codes in relative.withUnsafeBufferPointer { relative in row.withUnsafeMutableBufferPointer { row in
                for r in a..<b {
                    let at = r * width - first, whole = at >= 0 && at + width <= count
                    g.unfold(codes.baseAddress! + (r - a) * packed, relative.baseAddress! + (r - a) * groups, width: width, into: whole ? into + at : row.baseAddress!)
                    if !whole { for i in max(0, -at)..<min(width, count - at) { into[at + i] = row[i] } }
                }
            } } }
        }
        if let failure { throw failure }
    }
}

extension SafeTensors.Grouped {
    /// A row: a plane of the codes' low bits (4, or 2 of a 3-bit code), then one of those above it.
    func unfold(_ codes: UnsafePointer<UInt8>, _ relative: UnsafePointer<UInt8>, width: Int, into: UnsafeMutablePointer<Int8>) {
        let low = bits == 3 ? 2 : 4, high = bits - low, above = codes + width * low / 8
        func plane(_ p: UnsafePointer<UInt8>, _ i: Int, _ w: Int) -> Int { Int(p[i * w / 8] >> UInt8(i * w % 8)) & (1 << w - 1) }
        levels.withUnsafeBufferPointer { levels in SafeTensors.e4m3.withUnsafeBufferPointer { e4m3 in
            for k in 0..<width / group {
                var x = SIMD16<Float>()
                if bits == 4 {
                    for i in 0..<8 { let pair = codes[8 * k + i]; x[2 * i] = levels[Int(pair & 15)]; x[2 * i + 1] = levels[Int(pair >> 4)] }
                } else {
                    for i in 0..<16 { x[i] = levels[plane(codes, 16 * k + i, low) | plane(above, 16 * k + i, high) << low] }
                }
                let grid = (x * e4m3[Int(relative[k])]).rounded(.toNearestOrEven).clamped(lowerBound: SIMD16(repeating: -127), upperBound: SIMD16(repeating: 127))
                UnsafeMutableRawPointer(into + 16 * k).storeBytes(of: SIMD16<Int8>(truncatingIfNeeded: SIMD16<Int32>(grid)), as: SIMD16<Int8>.self)
            }
        } }
    }
}
