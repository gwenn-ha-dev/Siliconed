import Foundation
import Metal
import Testing
@testable import SiliCore

private let metal = MTLCreateSystemDefaultDevice()

/// Of `[4, 512]` values in each type (`blocks`), by llama.cpp's `gguf-py` 0.19 and numpy: the FNV-1a of the f32s it unfolds,
/// then of those turned by H₂₅₆ / 16 and quantized to int8 a row, each row's sum of magnitudes and its scale.
private let known: [(type: String, values: UInt64, sums: [Int], scales: [Float])] = [
    ("Q2_K", 0x4332839301a4f5c8, [24661, 25434, 30376, 26007], [0.10220111906528473, 0.0975276306271553, 0.08703171461820602, 0.09561794251203537]),
    ("Q3_K", 0x31cf2e678c9c5eb3, [14758, 12030, 14422, 13993], [0.10895375907421112, 0.11824847012758255, 0.10840414464473724, 0.11829370260238647]),
    ("Q4_K", 0x7d11ca350baa668b, [21835, 19863, 25574, 25062], [0.9026666879653931, 0.9581239819526672, 0.8475737571716309, 0.7484697699546814]),
    ("Q5_K", 0xf23829f1db39a563, [22396, 24526, 28004, 18868], [1.4603838920593262, 1.350420594215393, 1.169447660446167, 1.7082632780075073]),
    ("Q6_K", 0x6ecfff8dc150ffa6, [16014, 15231, 20240, 15286], [3.2986674308776855, 3.4085910320281982, 2.5758249759674072, 3.4790892601013184]),
    ("Q4_0", 0x5887ef3ba88c5959, [11777, 11919, 11948, 11034], [0.014181872829794884, 0.01454712264239788, 0.014476235024631023, 0.0154073815792799]),
    ("Q4_1", 0x0e983b0a909fd7f3, [15627, 18170, 15860, 17274], [0.012559995986521244, 0.010766547173261642, 0.01187578309327364, 0.0112685551866889]),
    ("Q5_0", 0x1fdd86f03f0a5cc5, [16646, 13939, 15940, 16380], [0.0213469248265028, 0.025979770347476006, 0.022832704707980156, 0.02180982567369938]),
    ("Q5_1", 0x732476129e3c38fd, [18657, 22334, 20448, 18976], [0.02988983504474163, 0.024749215692281723, 0.026613760739564896, 0.029133563861250877]),
    ("Q8_0", 0xaabe95d99126b940, [15979, 12944, 18816, 14606], [0.17709705233573914, 0.21719585359096527, 0.15618491172790527, 0.19596628844738007]),
    ("IQ4_XS", 0x83d26b04b0ff175e, [13028, 17256, 11875, 17327], [2.9676973819732666, 3.229393243789673, 2.7266743183135986, 3.0847220420837402]),
    ("IQ4_NL", 0x12e6e467442e295f, [12776, 12433, 12439, 11842], [0.19397227466106415, 0.20554310083389282, 0.20445512235164642, 0.2142062783241272]),
]

/// Bytes that go through every code, their scales set to finite f16s.
private func blocks(_ kind: GGUF.Blocks, values: Int) -> [UInt8] {
    let n = kind.bytes, k = values / kind.values
    var b = (0..<n * k).map { UInt8(($0 * 73 + $0 / 7 * 31 + $0 / 256 * 17 + 11) & 255) }
    let (scale, low): (Int, Int?) = switch kind {
    case .q4_0, .q5_0, .q8_0, .iq4NL, .iq4XS: (0, nil)
    case .q4_1, .q5_1, .q4K, .q5K: (0, 2)
    case .q2K: (80, 82)
    case .q3K: (108, nil)
    case .q6K: (208, nil)
    }
    for r in 0..<k {
        func put(_ at: Int, _ v: Int) { (b[r * n + at], b[r * n + at + 1]) = (UInt8(v & 255), UInt8(v >> 8)) }
        put(scale, 0x2E00 + r)
        if let low { put(low, 0xB800 + 3 * r) }
    }
    return b
}

private func fnv(_ bytes: UnsafeRawBufferPointer) -> UInt64 { bytes.reduce(0xcbf2_9ce4_8422_2325) { ($0 ^ UInt64($1)) &* 0x100_0000_01b3 } }

private func gguf(_ name: String, _ tensors: [(String, UInt32, [Int], [UInt8])], pairs: [(String, [UInt8])] = [], alignment: Int = 32) throws -> String {
    func le<T: FixedWidthInteger>(_ v: T) -> [UInt8] { withUnsafeBytes(of: v.littleEndian) { Array($0) } }
    func text(_ s: String) -> [UInt8] { le(UInt64(s.utf8.count)) + Array(s.utf8) }
    var head = GGUF.magic + le(UInt32(3)) + le(UInt64(tensors.count)) + le(UInt64(pairs.count)), data: [UInt8] = []
    for (key, value) in pairs { head += text(key) + value }
    for (key, type, shape, bytes) in tensors {
        head += text(key) + le(UInt32(shape.count)) + shape.reversed().flatMap { le(UInt64($0)) } + le(type) + le(UInt64(data.count))
        data += bytes
        data += [UInt8](repeating: 0, count: (alignment - data.count % alignment) % alignment)
    }
    head += [UInt8](repeating: 0, count: (alignment - head.count % alignment) % alignment)
    let path = scratch.appendingPathComponent("\(UUID().uuidString)-\(name)").path
    try Data(head + data).write(to: URL(fileURLWithPath: path))
    return path
}

private func number(_ kind: GGUF.Blocks) -> UInt32 { GGUF.Blocks.types.first { $0.value == kind }!.key }

/// **Every quantized type unfolds to llama.cpp's values, to the bit**: whole, by parts from the middle of a block, reopened, and
/// in the arena, in bf16 and in f16, transposed or not, as a file of those f32s.
@Test(.enabled(if: metal != nil)) func ggmlBlocksUnfoldToTheValuesTheyStandFor() async throws {
    #expect(Set(known.map(\.type)) == Set(GGUF.Blocks.allCases.map(\.rawValue)))
    for (type, values, _, _) in known {
        let kind = GGUF.Blocks(rawValue: type)!, n = 4 * 512
        let file = try SafeTensors(try gguf("\(type).gguf", [("pad", 0, [3], [UInt8](repeating: 7, count: 12)), ("w", number(kind), [4, 512], blocks(kind, values: n))]))
        #expect(file.tensors["w"]!.shape == [4, 512] && file.tensors["w"]!.dtype == "F32", "\(type)")
        let all = try file.floats("w")
        #expect(all.withUnsafeBytes(fnv) == values, "\(type)")
        #expect(try file.reopened(uncached: true).floats("w") == all, "\(type), reopened")
        for (first, count) in [(0, 1), (31, 2), (250, 300), (512, 512), (2047, 1), (5, 0)] {
            var part = [Float](repeating: 99, count: count + 1)
            try part.withUnsafeMutableBytes { try file.read(file.tensors["w"]!, at: 4 * first, count: 4 * count, into: $0.baseAddress!) }
            #expect(part == Array(all[first..<first + count]) + [99], "\(type) from \(first), \(count)")
        }
        let real = try SafeTensors(try safetensors("\(type)-f32.safetensors", [("w", "F32", [4, 512], all.withUnsafeBytes { Array($0) })]))
        let entries: [Weights.Entry] = [("t", "w", .bfloatTransposed), ("h", "w", .halfTransposed), ("b", "w", .bfloat16), ("f", "w", .float)]
        func loaded(_ file: SafeTensors) async throws -> [String: [UInt8]] {
            let arena = try Arena(metal!, bytes: try Weights.size(entries, in: file))
            let slots = try Weights.layout(entries, in: file), placed = try await Weights.load(entries, from: file, into: arena)
            return Dictionary(uniqueKeysWithValues: slots.map { ($0.name, Array(UnsafeRawBufferPointer(start: arena.pointer(placed[$0.name]!.offset), count: $0.bytes))) })
        }
        #expect(try await loaded(file) == loaded(real), "\(type)")
    }
}

/// **Blocks read as int8 codes**: turned by ConvRot, a scale a row, those numpy finds in f64; read whole, by parts, the scales
/// asked first or after, from the file reopened; and laid for a product as an int8 file's. Not by 256, refused.
@Test(.enabled(if: metal != nil)) func ggmlBlocksAreQuantizedAsTheyAreRead() async throws {
    for (type, _, sums, scales) in known {
        let kind = GGUF.Blocks(rawValue: type)!, path = try gguf("\(type)-codes.gguf", [("m.w.weight", number(kind), [4, 512], blocks(kind, values: 2048))])
        func open() throws -> SafeTensors { try SafeTensors(path, under: "m.", unfolding: .init(requantized: ["m.w.weight"])) }
        let file = try open(), codes = try file.bytes("w.weight").map { Int8(bitPattern: $0) }, found = try file.floats("w.weight_scale")
        for r in 0..<4 {
            let sum = codes[r * 512..<(r + 1) * 512].reduce(0) { $0 + Int($1.magnitude) }
            #expect(abs(sum - sums[r]) <= 2, "\(type) row \(r): \(sum) for \(sums[r])")
            #expect(abs(found[r] / scales[r] - 1) < 1e-5, "\(type) row \(r)")
        }
        #expect(try file.convrot("w"))
        let other = try open()
        #expect(try other.floats("w.weight_scale") == found && other.reopened(uncached: true).bytes("w.weight").map { Int8(bitPattern: $0) } == codes)
        var part = [Int8](repeating: 99, count: 601)
        try part.withUnsafeMutableBytes { try file.read(file.tensors["w.weight"]!, at: 500, count: 600, into: $0.baseAddress!) }
        #expect(part == Array(codes[500..<1100]) + [99], "\(type), a part")
        // Under other names, and in parts: the codes and the scales of the same blocks.
        for file in [try SafeTensors(path, under: "m.", unfolding: .init(requantized: ["m.w.weight"]), renaming: ["w.weight": "other.weight"], joining: ["two.weight": ["other.weight", "other.weight"]])] {
            for file in [file, try file.reopened(uncached: true)] {
                #expect(try file.floats("other.weight_scale") == found && file.bytes("other.weight").map { Int8(bitPattern: $0) } == codes, "\(type), renamed")
                #expect(try file.floats("two.weight_scale") == found + found && file.bytes("two.weight").map { Int8(bitPattern: $0) } == codes + codes, "\(type), joined")
            }
        }
        let arena = try Arena(metal!, bytes: try Weights.size([("w", "w", .codes)], in: file))
        let placed = try await Weights.load([("w", "w", .codes)], from: file, into: arena)
        #expect(Array(UnsafeBufferPointer(start: arena.pointer(placed["w"]!.offset).assumingMemoryBound(to: Int8.self), count: 2048)) == codes)
    }
    let narrow = try gguf("narrow.gguf", [("w.weight", 8, [2, 32], blocks(.q8_0, values: 64))])
    #expect(throws: (any Error).self) { try SafeTensors(narrow, unfolding: .init(requantized: ["w.weight"])) }
    let empty = try gguf("empty.gguf", [("w.weight", number(.q4K), [1 << 26, 0], [])])
    #expect(throws: (any Error).self) { try SafeTensors(empty, unfolding: .init(requantized: ["w.weight"])) }
}

/// The header: strings, an alignment and a shape its converter kept; and a file that lies or holds a type nobody reads, refused.
@Test func aGGUFHeaderIsReadAsASafetensors() throws {
    func le<T: FixedWidthInteger>(_ v: T) -> [UInt8] { withUnsafeBytes(of: v.littleEndian) { Array($0) } }
    func text(_ s: String) -> [UInt8] { le(UInt64(s.utf8.count)) + Array(s.utf8) }
    let pairs: [(String, [UInt8])] = [
        ("general.architecture", le(UInt32(8)) + text("any")), ("general.alignment", le(UInt32(4)) + le(UInt32(64))),
        ("tokens", le(UInt32(9)) + le(UInt32(8)) + le(UInt64(2)) + text("a") + text("bc")), ("ratio", le(UInt32(6)) + le(UInt32(0))),
        ("comfy.gguf.orig_shape.k", le(UInt32(9)) + le(UInt32(5)) + le(UInt64(3)) + le(Int32(2)) + le(Int32(1)) + le(Int32(3))),
    ]
    let reals = (0..<6).flatMap { withUnsafeBytes(of: Float($0)) { Array($0) } }
    let path = try gguf("header.gguf", [("k", 0, [2, 3], reals), ("half", 1, [2], [0, 0x3C, 0, 0xC0])], pairs: pairs, alignment: 64)
    let header = try #require(SafeTensors.header(path))
    #expect((header["__metadata__"] as? [String: String])?["general.architecture"] == "any")
    let file = try SafeTensors(path)
    #expect(try file.tensors["k"]!.shape == [2, 1, 3] && file.floats("k") == [0, 1, 2, 3, 4, 5] && file.floats("half") == [1, -2])
    #expect(throws: (any Error).self) { try SafeTensors(try gguf("type.gguf", [("w", 18, [1, 256], [UInt8](repeating: 0, count: 104))])) }
    #expect(throws: (any Error).self) { try SafeTensors(try gguf("part.gguf", [("w", 12, [1, 128], [UInt8](repeating: 0, count: 72))])) }
    #expect(throws: (any Error).self) { try SafeTensors(try gguf("short.gguf", [("w", 12, [4, 256], [UInt8](repeating: 0, count: 144))])) }
    // A width of no whole blocks, folded by its converter, unfolded to the shape it says: the values in their order.
    let folded = try gguf("folded.gguf", [("w", 8, [3, 64], blocks(.q8_0, values: 192))],
                          pairs: [("comfy.gguf.orig_shape.w", le(UInt32(9)) + le(UInt32(5)) + le(UInt64(2)) + le(Int32(4)) + le(Int32(48)))])
    let flat = try gguf("flat.gguf", [("w", 8, [3, 64], blocks(.q8_0, values: 192))])
    #expect(try SafeTensors(folded).tensors["w"]!.shape == [4, 48] && SafeTensors(folded).floats("w") == SafeTensors(flat).floats("w"))
    let cut = try Data(contentsOf: URL(fileURLWithPath: path)).prefix(60), short = path + ".cut"
    try cut.write(to: URL(fileURLWithPath: short))
    #expect(throws: (any Error).self) { try SafeTensors(short) }
}
