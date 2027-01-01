import Foundation
import Metal
import Testing
@testable import SiliCore

// MARK: - The frontier

/// The engine knows no word of a workload: a model writes its functions with the engine's tools, the engine holds the
/// memory and the units.
@Test func engineKnowsNoWorkload() throws {
    let forbidden = #"\b(dit|diffusion|sigma|σ|timesteps?|prompts?|latents?|denois\w*|vae|lora|adapters?|images?|pixels?|videos?|texts?|tokens?|llm|captions?|samplers?|schedulers?|cfg|guidance|qwen\w*|krea\w*|anima|moss|flux|z-image|siliconed|velocit\w*|decoders?|decod(?:ed|ing)(?!:)|render\w*|famil\w*|z's|z at|z compact\w*)\b"#
    let regex = try NSRegularExpression(pattern: forbidden, options: [.caseInsensitive])
    let sources = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .appendingPathComponent("../../Sources/SiliCore").standardizedFileURL
    let files = (FileManager.default.enumerator(at: sources, includingPropertiesForKeys: nil)?.compactMap { $0 as? URL } ?? [])
        .filter { $0.pathExtension == "swift" }
    #expect(!files.isEmpty)
    var hits: [String] = []
    for f in files {
        let text = try String(contentsOf: f, encoding: .utf8)
        for (i, line) in text.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
            let s = String(line)
            if let m = regex.firstMatch(in: s, range: NSRange(s.startIndex..., in: s)) {
                hits.append("\(f.lastPathComponent):\(i + 1): \((s as NSString).substring(with: m.range))")
            }
        }
    }
    #expect(hits.isEmpty, "\(hits)")
}

// MARK: - The arena

/// A tensor takes its pages: a page of 16 KiB on Apple silicon, every tensor starting on one.
@Test func aTensorTakesItsPages() {
    #expect(Arena.page == 16384)
    #expect(Arena.aligned(0) == 0)
    #expect(Arena.aligned(1) == 16384)
    #expect(Arena.aligned(16384) == 16384)
    #expect(Arena.aligned(16385) == 32768)
    #expect(Arena.allocation(bytes: 0) == 16384)
    #expect(Arena.allocation(bytes: 3 * 16384 + 7) == 4 * 16384)
    #expect(Pages.capacity(for: 0) == 16384 && Pages.capacity(for: 16385) == 32768)
}

private let device = MTLCreateSystemDefaultDevice()

/// Tensors placed one after the other, each on a page, the heap the sum of what they take to the byte; what is taken
/// apart (a buffer of its own, a surface) is counted apart, past the heap's offsets.
@Test(.enabled(if: device != nil)) func theArenaPlacesEachTensorOnAPage() throws {
    let sizes = [1, 16384, 16385, 100, 64 * 1024]
    let bytes = sizes.reduce(0) { $0 + Arena.aligned($1) }
    let apart = Arena.aligned(1000) + Arena.aligned(3 * 64 * 2)
    let arena = try Arena(device!, bytes: bytes + apart, apart: apart)
    #expect(arena.size == Arena.allocation(bytes: bytes))
    var expected = 0
    for n in sizes {
        let offset = arena.take(n)
        #expect(offset == expected && offset % Arena.page == 0, "a tensor of \(n) B at \(offset), expected \(expected)")
        #expect(arena.buffer(offset).length == Arena.aligned(n))
        expected += Arena.aligned(n)
    }
    #expect(arena.used == expected - Arena.aligned(sizes.last!) + sizes.last!)

    let heaps = arena.allocated
    let exit = arena.take(apart: 1000)
    #expect(exit == arena.size && arena.allocated - heaps == Arena.aligned(1000) && arena.buffer(exit).heap == nil)
    let s = arena.take(surface: [3, 64], element: 2)
    let surface = try #require(arena.surface(s))
    #expect(s == arena.size + Arena.aligned(1000) && arena.allocated - heaps == apart)
    #expect(surface.width == 64 && surface.height == 3 && surface.bytesPerRow == 128)
    #expect(arena.surface(exit) == nil)
    // The GPU's buffer over the surface is its bytes.
    arena.pointer(s).storeBytes(of: 0x3c00, as: UInt16.self)
    surface.lock(options: .readOnly, seed: nil)
    #expect(surface.baseAddress.load(as: UInt16.self) == 0x3c00)
    surface.unlock(options: .readOnly, seed: nil)
}

// MARK: - Weights

/// Where the tests write their files, `.build/tests/`: emptied when a run first asks for it, so that a run leaves its own
/// files only, whatever their names, a run that crashed included. Not each test's to remove: a file is read again by its
/// path as long as what was opened on it lives (`SafeTensors.reopened`), and `ThisMac.file` outlives its suite.
let scratch: URL = {
    let folder = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../.build/tests").standardizedFileURL
    try? FileManager.default.removeItem(at: folder)
    try! FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    return folder
}()

/// A safetensors file of the given tensors, under `scratch`.
func safetensors(_ name: String, _ tensors: [(String, String, [Int], [UInt8])]) throws -> String {
    var header: [String: Any] = [:], data: [UInt8] = [], at = 0
    for (key, dtype, shape, bytes) in tensors {
        header[key] = ["dtype": dtype, "shape": shape, "data_offsets": [at, at + bytes.count]]
        data += bytes; at += bytes.count
    }
    let json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
    var file = withUnsafeBytes(of: UInt64(json.count).littleEndian, Array.init) + [UInt8](json)
    file += data
    let url = scratch.appendingPathComponent(name)
    try Data(file).write(to: url)
    return url.path
}

private func bytes<T>(_ values: [T]) -> [UInt8] { values.withUnsafeBytes { Array($0) } }
private func bf16(_ x: Float) -> UInt16 { UInt16(x.bitPattern >> 16) }

extension Weights {
    /// `entries` read from `file` into `arena` as a stage reads them (`Weights.place`, then `Weights.read` through a
    /// staging), the staging in `Pages` of its own.
    static func load(_ entries: [Entry], from file: SafeTensors, into arena: Arena) async throws -> [String: Placed] {
        let placed = place(try layout(entries, in: file), in: arena)
        let staging = Pages(bytes: try Self.staging(entries, in: file))
        defer { withExtendedLifetime(staging) {} }
        try await read(entries, from: file, into: placed, arena: arena, staging: staging.base)
        return placed
    }
}

/// **The codes by pieces of k**: k cut in equal pieces of at most 4096, a multiple of 64 each (one piece where k is no
/// wider), every row's piece i after every row's piece i − 1; the
/// ANE's copy of them, `[k, out]`, the transpose of the file's rows (`Weights.transposedPieces`).
@Test func theCodesLieByPiecesOfK() async throws {
    #expect(try Weights.pieces(64) == (1, 64) && Weights.pieces(3) == (1, 3) && Weights.pieces(4096) == (1, 4096))
    #expect(try Weights.pieces(10240) == (4, 2560) && Weights.pieces(16384) == (4, 4096) && Weights.pieces(6912) == (2, 3456))
    let (out, inn) = (48, 8192)
    func code(_ o: Int, _ i: Int) -> Int8 { Int8(truncatingIfNeeded: o &* 31 &+ i &* 7) }
    let path = try safetensors("pieces.safetensors", [
        ("a.weight", "I8", [out, inn], (0..<out * inn).map { UInt8(bitPattern: code($0 / inn, $0 % inn)) }),
        ("a.weight_scale", "F32", [out, 1], bytes([Float](repeating: 0.01, count: out))),
    ])
    let file = try SafeTensors(path), entries: [Weights.Entry] = [("w", "a", .codes)]
    #expect(try Weights.layout(entries, in: file).map(\.shape) == [[2, out, 4096], [out]])
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    let arena = try Arena(device, bytes: try Weights.size(entries, in: file))
    let placed = try await Weights.load(entries, from: file, into: arena)
    let w = arena.pointer(placed["w"]!.offset).assumingMemoryBound(to: Int8.self)
    #expect((0..<2 * out * 4096).allSatisfy { j in let (p, o, i) = (j / (out * 4096), j / 4096 % out, j % 4096); return w[j] == code(o, p * 4096 + i) })
    let copy = UnsafeMutablePointer<Int8>.allocate(capacity: inn * out)
    defer { copy.deallocate() }
    await Weights.transposedPieces(w, count: 2, out: out, piece: 4096, into: copy)
    #expect((0..<inn * out).allSatisfy { j in copy[j] == code(j % out, j / out) })
}

/// **A file's codes no pieces cut are refused**: k past 4096 and no equal pieces of at most 4096 a multiple of 64 each
/// (4100 = 4 · 5 · 5 · 41) — an error said at the layout, never the process stopped; bf16 weights of that k laid as
/// they lie, which no piece reads.
@Test func codesNoPiecesCutAreRefused() throws {
    let (out, inn) = (2, 4100)
    #expect(throws: Failure.self) { try Weights.pieces(inn) }
    let path = try safetensors("uncut.safetensors", [
        ("a.weight", "I8", [out, inn], [UInt8](repeating: 1, count: out * inn)),
        ("a.weight_scale", "F32", [out, 1], bytes([Float](repeating: 0.01, count: out))),
        ("b.weight", "BF16", [out, inn], bytes([UInt16](repeating: bf16(1), count: out * inn))),
    ])
    let file = try SafeTensors(path)
    #expect(throws: Failure.self) { try Weights.layout([("w", "a", .codes)], in: file) }
    #expect(throws: Failure.self) { try Weights.staging([("w", "a", .codes)], in: file) }
    #expect(try Weights.layout([("w", "b.weight", .bfloat16)], in: file).map(\.shape) == [[out, inn]])
}

/// **A product's weight that is no matrix is refused**, by its name: a file that keeps it flat, its values all there.
@Test func aProductsWeightThatIsNoMatrixIsRefused() throws {
    let path = try safetensors("flat.safetensors", [
        ("flat", "F32", [6], bytes([Float](repeating: 1, count: 6))), ("bias", "F32", [2], bytes([Float](repeating: 1, count: 2))),
    ])
    let file = try SafeTensors(path)
    for recipe in [Recipe.halfTransposed, .floatTransposed, .bfloatTransposed, .bfloatBiased("bias")] {
        #expect(throws: Failure.self, "\(recipe)") { try Weights.layout([("flat", "flat", recipe)], in: file) }
    }
    #expect(try Weights.layout([("flat", "flat", .float)], in: file).map(\.shape) == [[6]])
}

/// What a file's weights become in the arena by their recipes, from its header alone: codes transposed with their
/// scales in f16, reals rounded to f16 or kept in f32, transposed or not, a target of one f16.
@Test func recipesSayWhatTheWeightsTakeInTheArena() throws {
    let (out, inn) = (48, 80)
    let path = try safetensors("recipes.safetensors", [
        ("a.weight", "I8", [out, inn], [UInt8](repeating: 1, count: out * inn)),
        ("a.weight_scale", "F32", [out, 1], bytes([Float](repeating: 0.01, count: out))),
        ("gain", "BF16", [inn], bytes([UInt16](repeating: bf16(1.5), count: inn))),
        ("bias", "F32", [out], bytes([Float](repeating: 0.25, count: out))),
        ("w", "F32", [out, inn], bytes((0..<out * inn).map { Float($0) })),
    ])
    let file = try SafeTensors(path)
    let entries: [Weights.Entry] = [("a", "a", .codes), ("gain", "gain", .half), ("gain32", "gain", .float), ("bias", "bias", .float),
                                    ("w", "w", .halfTransposed), ("w32", "w", .floatTransposed), ("e0", "", .target(["a"]))]
    let layout = try Weights.layout(entries, in: file)
    let slots = Dictionary(uniqueKeysWithValues: layout.map { ($0.name, $0) })
    #expect(layout.map(\.name) == ["a", "a_scale", "gain", "gain32", "bias", "w", "w32", "e0"])
    #expect(slots["a"]!.shape == [1, out, inn] && slots["a"]!.type == .int8 && slots["a"]!.bytes == out * inn)
    #expect(slots["a_scale"]!.shape == [out] && slots["a_scale"]!.type == .float16 && slots["a_scale"]!.bytes == 2 * out)
    #expect(slots["gain"]!.shape == [inn] && slots["gain"]!.type == .float16 && slots["gain"]!.bytes == 2 * inn)
    #expect(slots["gain32"]!.type == .float32 && slots["gain32"]!.bytes == 4 * inn)
    #expect(slots["w"]!.shape == [inn, out] && slots["w"]!.bytes == 2 * out * inn)
    #expect(slots["w32"]!.shape == [inn, out] && slots["w32"]!.type == .float32 && slots["w32"]!.bytes == 4 * out * inn)
    #expect(slots["e0"]!.shape == [1, 1, 1] && slots["e0"]!.bytes == 2)
    #expect(try Weights.size(entries, in: file) == layout.reduce(0) { $0 + Arena.aligned($1.bytes) })
    // The staging: the largest tensor converted; an f32 read as it is needs none.
    #expect(try Weights.staging(entries, in: file) == 4 * out * inn)
    #expect(try Weights.staging([("bias", "bias", .float)], in: file) == 0)
}

/// A file read under a prefix: its keys under it alone, named without it, their bytes where they were.
@Test func aFileReadUnderAPrefixNamesItsKeysWithoutIt() throws {
    let path = try safetensors("under.safetensors", [
        ("model.diffusion_model.a.weight", "F32", [2], bytes([Float(1), 2])), ("first_stage_model.b", "F32", [1], bytes([Float(3)])),
    ])
    let whole = try SafeTensors(path), dit = try SafeTensors(path, under: "model.diffusion_model.")
    #expect(Set(dit.tensors.keys) == ["a.weight"])
    #expect(dit.tensors["a.weight"]!.start == whole.tensors["model.diffusion_model.a.weight"]!.start)
    #expect(Set(try SafeTensors(path, under: "").tensors.keys) == Set(whole.tensors.keys))
    // The ring's reader reopens the file (past the cache): under the same prefix, or a weight kept under it is not found.
    #expect(Set(try dit.reopened(uncached: true).tensors.keys) == ["a.weight"])
}

/// The weights read into the arena by their recipes: the codes as the file lays them (one piece), the reals rounded once, the target
/// computed from the scales once read.
@Test(.enabled(if: device != nil)) func recipesReadTheWeightsIntoTheArena() async throws {
    let (out, inn) = (48, 80)
    let codes = (0..<out * inn).map { Int8(truncatingIfNeeded: $0 * 7 % 255 - 127) }
    let scales = (0..<out).map { Float($0 + 1) * 0x1p-12 }
    let w = (0..<out * inn).map { Float($0) / 3 }
    let path = try safetensors("read.safetensors", [
        ("a.weight", "I8", [out, inn], bytes(codes)), ("a.weight_scale", "F32", [out, 1], bytes(scales)),
        ("gain", "BF16", [inn], bytes((0..<inn).map { bf16(Float($0) / 8) })), ("w", "F32", [out, inn], bytes(w)),
    ])
    let file = try SafeTensors(path)
    let entries: [Weights.Entry] = [("a", "a", .codes), ("gain", "gain", .half), ("w", "w", .halfTransposed), ("e0", "", .target(["a"]))]
    let arena = try Arena(device!, bytes: try Weights.size(entries, in: file))
    let placed = try await Weights.load(entries, from: file, into: arena)
    let q = arena.pointer(placed["a"]!.offset).assumingMemoryBound(to: Int8.self)
    let s = arena.pointer(placed["a_scale"]!.offset).assumingMemoryBound(to: Float16.self)
    let g = arena.pointer(placed["gain"]!.offset).assumingMemoryBound(to: Float16.self)
    let wt = arena.pointer(placed["w"]!.offset).assumingMemoryBound(to: Float16.self)
    for o in 0..<out { for i in 0..<inn { #expect(q[o * inn + i] == codes[o * inn + i]); #expect(wt[i * out + o] == Float16(w[o * inn + i])) } }
    for o in 0..<out { #expect(s[o] == Float16(scales[o])) }
    for i in 0..<inn { #expect(g[i] == Float16(Float(i) / 8)) }
    let e0 = arena.pointer(placed["e0"]!.offset).assumingMemoryBound(to: Float16.self).pointee
    let told = await Weights.target16(codes: UnsafePointer(q), [1, out, inn], scales: UnsafePointer(s))
    #expect(Double(e0) == told)
}

/// The transposed bf16 recipe: a bf16 file's weight `[out, in]` as `[in, out]` bit for bit (by tiles of 8 and by the
/// loop past them), an f32 one rounded once to bf16 (nearest, ties to even).
@Test(.enabled(if: device != nil)) func aBF16WeightIsTransposedBitForBit() async throws {
    for (out, inn) in [(48, 80), (12, 20)] {
        let w = (0..<out * inn).map { bf16(Float($0) / 7 - 100) }
        let f = (0..<out * inn).map { Float($0) * 1.001 + 0x1p-9 }
        let path = try safetensors("bf16-\(out).safetensors", [("w", "BF16", [out, inn], bytes(w)), ("f", "F32", [out, inn], bytes(f))])
        let file = try SafeTensors(path)
        let entries: [Weights.Entry] = [("w", "w", .bfloatTransposed), ("f", "f", .bfloatTransposed)]
        let slots = Dictionary(uniqueKeysWithValues: try Weights.layout(entries, in: file).map { ($0.name, $0) })
        #expect(slots["w"]!.shape == [inn, out] && slots["w"]!.type == .bfloat16 && slots["w"]!.bytes == 2 * out * inn)
        let arena = try Arena(device!, bytes: try Weights.size(entries, in: file))
        let placed = try await Weights.load(entries, from: file, into: arena)
        func at(_ name: String) -> UnsafeMutablePointer<UInt16> { arena.pointer(placed[name]!.offset).assumingMemoryBound(to: UInt16.self) }
        for o in 0..<out {
            for i in 0..<inn {
                #expect(at("w")[i * out + o] == w[o * inn + i])
                #expect(at("f")[i * out + o] == BFloat16Bits.rounded(f[o * inn + i]))
            }
        }
    }
}

/// The target of codes: the largest e₀ with 2^e₀ · Σ|q| / 64 ≤ 32 752 for every output (the Neural Engine's sums are ∞
/// from 32 768 on) and 2^e₀ · Σ|q| · s ≤ 65 504, and at most 9.
@Test func theTargetOfCodesBoundsTheirSums() async {
    func t(_ code: Int8, _ scale: Float16, k: Int, pieces: Int = 1) async -> Double {
        // Output 1 holds the largest sum, over every piece; the others are small.
        let q = copied((0..<k * 3).map { ($0 / (k / pieces)) % 3 == 1 ? code : 1 }), s = copied([Float16(0.0001), scale, 0.0001])
        defer { q.deallocate(); s.deallocate() }
        return await Weights.target16(codes: q.baseAddress!, [pieces, 3, k / pieces], scales: s.baseAddress!)
    }
    #expect(await t(-128, 0.001, k: 4096) == 1)             // sums 8192: 2² would be 32 768
    #expect(await t(-128, 0.001, k: 4096, pieces: 2) == 1)
    #expect(await t(32, 0.001, k: 4096) == 3)               // sums 2048: the codes' own, not their worst
    #expect(await t(32, 0.5, k: 4096) == -1)                // the result: 65 536 at 2⁰
    #expect(await t(1, 0.001, k: 256) == 9)
    #expect(await t(0, 0, k: 256) == 9)
}

/// The codes transposed by NEON tiles are the byte loop's.
@Test func transposedTilesAreTheByteLoop() async {
    let (out, inn) = (48, 80)
    let codes = (0..<out * inn).map { Int8(truncatingIfNeeded: $0 * 31 % 251) }
    let c = copied(codes), (ta, tb) = (copied([Int8](repeating: 0, count: out * inn)), copied([Int8](repeating: 0, count: out * inn)))
    defer { c.deallocate(); ta.deallocate(); tb.deallocate() }
    await Weights.transposedTiles(c.baseAddress!, out, inn, into: ta.baseAddress!)
    await Weights.transposedRows(c.baseAddress!, out, inn, into: tb.baseAddress!)
    let a = Array(ta)
    #expect(a == Array(tb))
    #expect((0..<out).allSatisfy { o in (0..<inn).allSatisfy { i in a[i * out + o] == codes[o * inn + i] } })
}

/// The 16-bit values transposed by NEON tiles are the plain loop's.
@Test func transposedHalvesAreTheLoop() async {
    let (out, inn) = (40, 72)
    let values = (0..<out * inn).map { UInt16(truncatingIfNeeded: $0 &* 2654435761 >> 7) }
    let a = await halves(values, out, inn, rounding: false)
    #expect((0..<out).allSatisfy { o in (0..<inn).allSatisfy { i in a[i * out + o] == values[o * inn + i] } })
}

/// bf16 transposed and rounded to f16 in one pass is the plain loop's `Float16(Float(bf16))`, to the bit: normals,
/// f16's subnormals, ±0, and the values past 65 504 (∞, which `largestMagnitude` reports).
@Test func halvesFromBFloat16AreTheLoop() async {
    let (out, inn) = (48, 64)
    let values = (0..<out * inn).map { i -> UInt16 in
        let special: [UInt16] = [0x0000, 0x8000, 0x3f80, 0xbf80, 0x3880, 0x3780, 0x3380, 0x477f, 0x4780, 0x7f80]
        return i < special.count ? special[i] : UInt16(truncatingIfNeeded: (i &* 2654435761) >> 9) & 0xbfff | 0x3000
    }
    let a = await halves(values, out, inn, rounding: true)
    #expect((0..<out).allSatisfy { o in (0..<inn).allSatisfy { i in
        a[i * out + o] == Float16(Float(bitPattern: UInt32(values[o * inn + i]) << 16)).bitPattern
    } })
    let all = copied(a), finite = copied(a.map { $0 & 0x7fff >= 0x7c00 ? 0x3c00 : $0 })
    defer { all.deallocate(); finite.deallocate() }
    #expect(await Weights.largestMagnitude(all.baseAddress!, count: all.count) >= 0x7c00)
    #expect(await Weights.largestMagnitude(finite.baseAddress!, count: finite.count) < 0x7c00)
}

/// `values` `[out, in]` transposed by `transposedHalves`.
private func halves(_ values: [UInt16], _ out: Int, _ inn: Int, rounding: Bool) async -> [UInt16] {
    let v = copied(values), a = copied([UInt16](repeating: 0, count: out * inn))
    defer { v.deallocate(); a.deallocate() }
    await Weights.transposedHalves(v.baseAddress!, out, inn, into: a.baseAddress!, rounding: rounding)
    return Array(a)
}

/// A copy of `values` in memory of its own, held across a suspension (an array's buffer is lent only within a closure).
private func copied<T>(_ values: [T]) -> UnsafeMutableBufferPointer<T> {
    let p = UnsafeMutableBufferPointer<T>.allocate(capacity: values.count)
    _ = p.initialize(from: values)
    return p
}

/// The target of f16 weights `[in, out]`: the largest e₀ with 2^e₀ · Σ|w| ≤ 32 752 for every output, and at most 13; bf16's
/// the same, a kernel's over what each of its outputs reads.
@Test func theTargetOfHalvesBoundsTheirSums() async {
    let (inn, out) = (300, 7)
    let values = (0..<inn * out).map { i -> Float16 in i % out == 4 ? (i % 2 == 0 ? 2 : -2) : 0.125 }
    let w = copied(values), b = copied(values.map { BFloat16Bits.rounded(Float($0)) }), none = copied([Float16](repeating: 0, count: inn * out))
    let kernel = copied((0..<out).flatMap { o in (0..<inn).map { values[$0 * out + o] } })
    defer { w.deallocate(); b.deallocate(); none.deallocate(); kernel.deallocate() }
    // Output 4's sum is 600: 600 · 2⁵ = 19 200, 600 · 2⁶ = 38 400.
    #expect(await Weights.target16(weights: w.baseAddress!, inputs: inn, outputs: out) == 5)
    #expect(await Weights.target16(bfloat: b.baseAddress!, inputs: inn, outputs: out) == 5)
    #expect(await Weights.target16(kernel: kernel.baseAddress!, outputs: out, inputs: inn) == 5)
    #expect(await Weights.target16(weights: none.baseAddress!, inputs: inn, outputs: out) == 13)
}
