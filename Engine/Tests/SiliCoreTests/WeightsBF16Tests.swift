import Foundation
import Metal
import SiliCore
import Testing

private let metal = MTLCreateSystemDefaultDevice()
private func bytes<T>(_ values: [T]) -> [UInt8] { values.withUnsafeBytes { Array($0) } }

/// The transposed bf16 recipe: a bf16 file's tensor `[out, in]` as `[in, out]`; an f32 rounded once to nearest even.
@Test func bf16RecipesSayWhatTheWeightsTakeInTheArena() async throws {
    let (out, inn) = (48, 80)
    let path = try safetensors("bf16-recipes.safetensors", [
        ("w", "BF16", [out, inn], bytes([UInt16](repeating: 0x3f80, count: out * inn))),
        ("w32", "F32", [out, inn], bytes([Float](repeating: 1, count: out * inn))),
        ("gain", "BF16", [inn], bytes([UInt16](repeating: 0x3fc0, count: inn))),
    ])
    let file = try SafeTensors(path)
    let entries: [Weights.Entry] = [("w", "w", .bfloatTransposed), ("w32", "w32", .bfloatTransposed)]
    let slots = Dictionary(uniqueKeysWithValues: try Weights.layout(entries, in: file).map { ($0.name, $0) })
    #expect(slots["w"]!.shape == [inn, out] && slots["w"]!.type == .bfloat16 && slots["w"]!.bytes == 2 * out * inn)
    #expect(slots["w32"]!.shape == [inn, out] && slots["w32"]!.type == .bfloat16)
    // Through the staging: its bytes as the file holds them.
    #expect(try Weights.staging([("w", "w", .bfloatTransposed)], in: file) == 2 * out * inn)
    #expect(try Weights.staging([("w32", "w32", .bfloatTransposed)], in: file) == 4 * out * inn)
}

/// The bf16 weights read into the arena transposed, and an f32 rounded once to nearest even on the way.
@Test(.enabled(if: metal != nil)) func bf16RecipesReadTheWeightsIntoTheArena() async throws {
    let (out, inn) = (48, 80)
    let w = (0..<out * inn).map { UInt16(truncatingIfNeeded: 0x3c00 + $0 % 977) }
    // 1 + 2⁻⁸ is a tie between 1 and 1 + 2⁻⁷: even, 1; 1 + 3 · 2⁻⁸ ties up to 1 + 2⁻⁶; a value past the tie rounds up.
    let reals: [Float] = [1 + 0x1p-8, 1 + 3 * 0x1p-8, 1 + 0x1p-8 + 0x1p-20, -2.5]
    let path = try safetensors("bf16-read.safetensors", [("w", "BF16", [out, inn], bytes(w)), ("r", "F32", [1, 4], bytes(reals))])
    let file = try SafeTensors(path)
    let entries: [Weights.Entry] = [("wt", "w", .bfloatTransposed), ("r", "r", .bfloatTransposed)]
    let arena = try Arena(metal!, bytes: try Weights.size(entries, in: file))
    let placed = try await Weights.load(entries, from: file, into: arena)
    let wt = arena.pointer(placed["wt"]!.offset).assumingMemoryBound(to: UInt16.self)
    for o in 0..<out { for i in 0..<inn { #expect(wt[i * out + o] == w[o * inn + i]) } }
    let r = arena.pointer(placed["r"]!.offset).assumingMemoryBound(to: UInt16.self)
    #expect([r[0], r[1], r[2], r[3]] == [0x3f80, 0x3f82, 0x3f81, 0xc020])
}

/// An F16 tensor reads as the f32s it holds, exactly: listed F32, its rows read alone widened too (a fine-tune saved
/// in fp16, Kroma's globals).
@Test func anF16TensorReadsAsTheF32ItHolds() async throws {
    // 1, the smallest subnormal, the largest finite, −0.333 (rounded to f16), and a row more.
    let halves: [Float16] = [1, Float16(bitPattern: 0x0001), 65504, -0.333, 2, 0.5]
    let path = try safetensors("f16-read.safetensors", [("h", "F16", [2, 3], bytes(halves.map(\.bitPattern)))])
    let file = try SafeTensors(path)
    let t = try file.real("h")
    #expect(t.dtype == "F32" && t.shape == [2, 3] && t.end - t.start == 24)
    #expect(try file.floats("h") == halves.map(Float.init))
    var row = [Float](repeating: 0, count: 3)
    try row.withUnsafeMutableBytes { try file.read(t, at: 12, count: 12, into: $0.baseAddress!) }
    #expect(row == halves[3...].map(Float.init))
}

/// An F16 product weight joins the bf16 products, rounded once to nearest even; an f16 recipe gets the file's bits back.
@Test(.enabled(if: metal != nil)) func anF16ProductIsRoundedToBF16Once() async throws {
    let (out, inn) = (4, 64)
    let w = (0..<out * inn).map { Float16(Float($0 % 97) * 0.0137 - 0.6) }
    let path = try safetensors("f16-product.safetensors", [("p.weight", "F16", [out, inn], bytes(w.map(\.bitPattern))),
                                                            ("g", "F16", [inn], bytes(w.prefix(inn).map(\.bitPattern)))])
    let file = try SafeTensors(path)
    let entries: [Weights.Entry] = [("p", "p.weight", .bfloat16), ("g", "g", .half)]
    #expect(try Weights.staging(entries, in: file) == 4 * out * inn)
    let arena = try Arena(metal!, bytes: try Weights.size(entries, in: file))
    let placed = try await Weights.load(entries, from: file, into: arena)
    #expect(placed["p"]!.type == .bfloat16 && placed["p"]!.shape == [out, inn])
    let p = arena.pointer(placed["p"]!.offset).assumingMemoryBound(to: UInt16.self)
    for i in 0..<(out * inn) { #expect(p[i] == BFloat16Bits.rounded(Float(w[i]))) }
    let g = arena.pointer(placed["g"]!.offset).assumingMemoryBound(to: UInt16.self)
    for i in 0..<inn { #expect(g[i] == w[i].bitPattern) }
}

/// ComfyUI's « fp8 scaled »: an F8_E4M3 weight reads as its codes times its one scale, in f32, and joins the bf16
/// products rounded once more; a scale by rows leaves it F8_E4M3, refused by name.
@Test(.enabled(if: metal != nil)) func anF8WeightReadsAsItsCodesTimesItsScale() async throws {
    // 1, the smallest subnormal (2⁻⁹), 448 (the largest), −1.5, 0.
    let codes: [UInt8] = [0x38, 0x01, 0x7e, 0xbc, 0x00]
    let expected: [Float] = [1, 0x1p-9, 448, -1.5, 0].map { $0 * 0.75 }
    let (out, inn) = (2, 64)
    let w = (0..<out * inn).map { UInt8(truncatingIfNeeded: $0 * 37) & 0x7e | 0x08 }
    let path = try safetensors("f8-read.safetensors", [
        ("c.weight", "F8_E4M3", [5], codes), ("c.weight_scale", "F32", [], bytes([Float(0.75)])),
        ("p.weight", "F8_E4M3", [out, inn], w), ("p.weight_scale", "F32", [], bytes([Float(0.01)])),
        ("r.weight", "F8_E4M3", [2, 1], [0x38, 0x38]), ("r.weight_scale", "F32", [2, 1], bytes([Float(1), 2])),
    ])
    let file = try SafeTensors(path)
    #expect(try file.floats("c.weight") == expected)
    #expect(throws: (any Error).self) { try file.real("r.weight") }
    let arena = try Arena(metal!, bytes: try Weights.size([("p", "p.weight", .bfloat16)], in: file))
    let placed = try await Weights.load([("p", "p.weight", .bfloat16)], from: file, into: arena)
    let p = arena.pointer(placed["p"]!.offset).assumingMemoryBound(to: UInt16.self)
    // Positive normals and zero, as e4m3 writes them: (1 + m/8) · 2^(e − 7).
    func e4m3(_ b: UInt8) -> Float { b == 0 ? 0 : (1 + Float(b & 7) / 8) * Float(sign: .plus, exponent: Int(b >> 3) - 7, significand: 1) }
    for i in 0..<(out * inn) { #expect(p[i] == BFloat16Bits.rounded(e4m3(w[i]) * 0.01)) }
}

/// **A narrow tensor read by its codes** (`Weights.narrow`): each recipe that rounds a fine-tune's f32s to 16 bits gives,
/// from an F8's or an F16's codes transposed and looked up on every core, the bits of the f32 path — the codes widened
/// (`SafeTensors.read`), then rounded and transposed one by one —, every F8 code and NaNs included, at tiles' shapes and
/// at others.
@Test(.enabled(if: metal != nil)) func aNarrowTensorReadsByItsCodesAsTheF32PathWould() async throws {
    for (out, inn) in [(48, 80), (16, 32), (5, 7)] {
        let n = out * inn
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        let halves = (0..<n).map { _ -> UInt16 in state = state &* 6364136223846793005 &+ 1442695040888963407; return UInt16(truncatingIfNeeded: state >> 40) }
        let f8 = (0..<n).map { UInt8(truncatingIfNeeded: $0 * 101 + $0 / 256) }
        let path = try safetensors("narrow-\(out)x\(inn).safetensors", [
            ("a.weight", "F8_E4M3", [out, inn], f8), ("a.weight_scale", "F32", [], bytes([Float(0.37)])),
            ("b.weight", "F16", [out, inn], bytes(halves)),
        ])
        let file = try SafeTensors(path)
        for key in ["a", "b"] {
            let t = try file.real(key + ".weight")
            var wide = [Float](repeating: 0, count: n)
            try wide.withUnsafeMutableBytes { try file.read(t, into: $0.baseAddress!) }
            let entries: [Weights.Entry] = [("ht", key + ".weight", .halfTransposed), ("bt", key + ".weight", .bfloatTransposed),
                                            ("b16", key + ".weight", .bfloat16)]
            let arena = try Arena(metal!, bytes: try Weights.size(entries, in: file))
            let placed = try await Weights.load(entries, from: file, into: arena)
            func values(_ name: String) -> [UInt16] {
                Array(UnsafeBufferPointer(start: arena.pointer(placed[name]!.offset).assumingMemoryBound(to: UInt16.self), count: n))
            }
            let transposed = (0..<n).map { j in wide[(j % out) * inn + j / out] }
            #expect(values("ht") == transposed.map { Float16($0).bitPattern }, "\(key) [\(out), \(inn)] halfTransposed")
            #expect(values("bt") == transposed.map(BFloat16Bits.rounded), "\(key) [\(out), \(inn)] bfloatTransposed")
            #expect(values("b16") == wide.map(BFloat16Bits.rounded), "\(key) [\(out), \(inn)] bfloat16")
        }
    }
}

/// **Integer codes unfolded** (`SafeTensors.Unfolding`): a kernel's and a matrix's int8 codes and a matrix's 4-bit ones read,
/// where asked, as the f32s they stand for — every code times its row's scale, rounded once —, whole, by rows and from the
/// middle of a byte; each recipe of a stage of bands then gives what a file of those f32s gives, to the bit. Not asked,
/// they stay I8; without a scale a row, refused by name.
@Test(.enabled(if: metal != nil)) func codesUnfoldToTheValuesTheyStandFor() async throws {
    let (out, inn, k) = (6, 5, 3), wide = 16
    func scales(_ n: Int) -> [Float] { (0..<n).map { 0.0137 * Float($0 + 1) / 7 } }
    let kernel = (0..<out * inn * k * k).map { Int8(truncatingIfNeeded: $0 * 37 - 128) }
    let matrix = (0..<out * wide).map { Int8(truncatingIfNeeded: $0 * 91 + 5) }
    // All sixteen 4-bit codes, −8 to 7, in an order of their own at each row.
    let nibbles = (0..<out * wide).map { Int8(($0 * 7 + $0 / wide) % 16 - 8) }
    let packed = stride(from: 0, to: nibbles.count, by: 2).map { UInt8(bitPattern: nibbles[$0]) & 0xF | UInt8(bitPattern: nibbles[$0 + 1]) << 4 }
    let path = try safetensors("codes.safetensors", [
        ("c.weight", "I8", [out, inn, k, k], kernel.map { UInt8(bitPattern: $0) }), ("c.weight_scale", "F32", [out, 1, 1, 1], bytes(scales(out))),
        ("m.weight", "I8", [out, wide], matrix.map { UInt8(bitPattern: $0) }), ("m.scale", "BF16", [out, 1], bytes(scales(out).map(BFloat16Bits.rounded))),
        ("q.weight", "I8", [out, wide / 2], packed), ("q.weight_scale", "F32", [out, 1], bytes(scales(out))),
        ("o.weight", "I8", [2, 2], [1, 2, 3, 0xFF]), ("o.weight_scale", "F32", [], bytes([Float(0.25)])),
        ("n.weight", "I8", [2, 2], [1, 2, 3, 4]), ("r.weight", "I8", [2, 2], [1, 2, 3, 4]), ("r.weight_scale", "F32", [3], bytes(scales(3))),
        ("b", "BF16", [out], bytes([UInt16](repeating: 0x3f80, count: out))),
    ])
    func by(_ codes: [Int8], _ s: [Float]) -> [Float] { codes.enumerated().map { Float($1) * s[$0 / (codes.count / s.count)] } }
    let values = ["c.weight": by(kernel, scales(out)), "m.weight": by(matrix, scales(out).map { BFloat16Bits.widened(BFloat16Bits.rounded($0)) }),
                  "q.weight": by(nibbles, scales(out))]
    let file = try SafeTensors(path, unfolding: .init(fourBit: ["q.weight"]))
    let shapes = ["c.weight": [out, inn, k, k], "m.weight": [out, wide], "q.weight": [out, wide]]
    for (key, expected) in values {
        let t = try file.real(key)
        #expect(t.shape == shapes[key] && t.end - t.start == 4 * expected.count)
        #expect(try file.floats(key) == expected, "\(key)")
        #expect(try file.reopened(uncached: true).floats(key) == expected, "\(key), reopened")
        #expect(try file.rows(key, [4, 1]).values == [4, 1].flatMap { expected[($0 * expected.count / out)..<(($0 + 1) * expected.count / out)] })
        for (first, count) in [(1, 1), (3, 20), (wide - 1, 2), (7, expected.count - 7)] {
            var part = [Float](repeating: 0, count: count)
            try part.withUnsafeMutableBytes { try file.read(t, at: 4 * first, count: 4 * count, into: $0.baseAddress!) }
            #expect(part == Array(expected[first..<first + count]), "\(key) from \(first)")
        }
    }
    #expect(try file.floats("o.weight") == [0.25, 0.5, 0.75, -0.25])
    for key in ["n.weight", "r.weight"] { #expect(throws: (any Error).self) { try file.real(key) } }
    let lying = try SafeTensors(path)
    #expect(try lying.tensor("c.weight", "I8", [out, inn, k, k]).stored == .asListed && file.identity != lying.identity)

    let real = try SafeTensors(try safetensors("codes-unfolded.safetensors", values.map { ($0.key, "F32", shapes[$0.key]!, bytes($0.value)) } + [
        ("b", "BF16", [out], bytes([UInt16](repeating: 0x3f80, count: out)))]))
    var entries: [Weights.Entry] = [("last", "c.weight", .halfLast(axis: 2)), ("last32", "c.weight", .floatLast(axis: 2)), ("last16", "c.weight", .bfloatLast(axis: 2))]
    for key in values.keys.sorted() { entries += [(key + "h", key, .half), (key + "b", key, .bfloat16), (key + "f", key, .float)] }
    for key in ["m.weight", "q.weight"] {
        entries += [(key + "ht", key, .halfTransposed), (key + "bt", key, .bfloatTransposed), (key + "ft", key, .floatTransposed), (key + "bb", key, .bfloatBiased("b"))]
    }
    func loaded(_ file: SafeTensors) async throws -> [String: [UInt8]] {
        let arena = try Arena(metal!, bytes: try Weights.size(entries, in: file))
        let slots = try Weights.layout(entries, in: file), placed = try await Weights.load(entries, from: file, into: arena)
        return Dictionary(uniqueKeysWithValues: slots.map { ($0.name, Array(UnsafeRawBufferPointer(start: arena.pointer(placed[$0.name]!.offset), count: $0.bytes))) })
    }
    #expect(try await loaded(file) == loaded(real))
}

/// **4-bit codes read as the int8 codes they also are** (`SafeTensors.Unfolding`, `values` false): listed whole, typed I8, the same
/// bytes as a file of those codes in int8 — whole, by parts from the middle of a byte, reopened — and a product's codes and
/// scales then laid alike, in one piece and cut in several. Codes already in int8 lie as they did; the rotation is told by
/// either of ComfyUI's notes.
@Test(.enabled(if: metal != nil)) func halvedCodesAreReadAsTheInt8TheyAre() async throws {
    let out = 6, note = Array(#"{"format": "int4_tensorwise", "convrot": true, "convrot_groupsize": 256}"#.utf8)
    func codes(_ wide: Int) -> [Int8] { (0..<out * wide).map { Int8(($0 * 7 + $0 / wide + $0 / 16) % 16 - 8) } }
    func packed(_ q: [Int8]) -> [UInt8] { stride(from: 0, to: q.count, by: 2).map { UInt8(bitPattern: q[$0]) & 0xF | UInt8(bitPattern: q[$0 + 1]) << 4 } }
    let widths = ["a": 10, "b": 256, "c": 8192], scales = bytes((0..<out).map { 0.0137 * Float($0 + 1) })
    #expect(Set(codes(256)) == Set(-8...7))
    var narrow: [(String, String, [Int], [UInt8])] = [("e.weight", "I8", [out, 4], (0..<UInt8(out * 4)).map { $0 &* 11 }), ("e.weight_scale", "F32", [out, 1], scales)], wide = narrow
    for (key, n) in widths {
        narrow += [(key + ".weight", "I8", [out, n / 2], packed(codes(n))), (key + ".weight_scale", "F32", [out, 1], scales)]
        wide += [(key + ".weight", "I8", [out, n], codes(n).map { UInt8(bitPattern: $0) }), (key + ".weight_scale", "F32", [out, 1], scales)]
    }
    let named = Array(#"{"format": "convrot_w4a4", "convrot_groupsize": 256}"#.utf8)
    narrow += [("b.comfy_quant", "U8", [note.count], note), ("c.comfy_quant", "U8", [named.count], named)]
    let path = try safetensors("halved.safetensors", narrow), int8 = try SafeTensors(try safetensors("halved-int8.safetensors", wide))
    let file = try SafeTensors(path, unfolding: .init(fourBit: Set(widths.keys.map { $0 + ".weight" }), values: false))
    for (key, n) in widths {
        let t = try file.tensor(key + ".weight", "I8", [out, n]), expected = codes(n)
        #expect(try file.bytes(key + ".weight") == int8.bytes(key + ".weight"), "\(key)")
        #expect(try file.reopened(uncached: true).bytes(key + ".weight") == int8.bytes(key + ".weight"), "\(key), reopened")
        for (first, count) in [(0, 1), (1, 1), (1, 2), (3, 6), (n - 1, 2), (n, n), (7, out * n - 7), (out * n - 1, 1), (5, 0)] {
            var part = [Int8](repeating: 99, count: count + 1)
            try part.withUnsafeMutableBytes { try file.read(t, at: first, count: count, into: $0.baseAddress!) }
            #expect(part == Array(expected[first..<first + count]) + [99], "\(key) from \(first), \(count)")
        }
        #expect(throws: (any Error).self) { var past = [Int8](repeating: 0, count: 2); try past.withUnsafeMutableBytes { try file.read(t, at: out * n - 1, count: 2, into: $0.baseAddress!) } }
    }
    #expect(try file.bytes("e.weight") == int8.bytes("e.weight") && file.mapped("b.weight") == nil)
    #expect(try file.identity != SafeTensors(path).identity)
    #expect(try file.convrot("b") && file.convrot("c") && !file.convrot("a"))
    let entries: [Weights.Entry] = ["b", "c"].map { ($0, $0, .codes) }
    func loaded(_ file: SafeTensors) async throws -> [String: [UInt8]] {
        let arena = try Arena(metal!, bytes: try Weights.size(entries, in: file))
        let slots = try Weights.layout(entries, in: file), placed = try await Weights.load(entries, from: file, into: arena)
        return Dictionary(uniqueKeysWithValues: slots.map { ($0.name, Array(UnsafeRawBufferPointer(start: arena.pointer(placed[$0.name]!.offset), count: $0.bytes))) })
    }
    #expect(try await loaded(file) == loaded(int8))
}
