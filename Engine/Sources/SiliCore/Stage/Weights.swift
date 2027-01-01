import CoreAI
import Foundation

/// **A file's tensors into the arena**: their layout from its header alone, their reading, a product's codes, their
/// scales and targets.
public enum Weights {
    public typealias Entry = (name: String, key: String, recipe: Recipe)
    public typealias Slot = (name: String, shape: [Int], type: NDArray.ScalarType, bytes: Int)

    /// The tensors `entries` become in the arena, from the file's header alone: each argument's name, its shape and
    /// element as the functions read it, its bytes.
    public static func layout(_ entries: [Entry], in file: SafeTensors) throws -> [Slot] {
        try entries.flatMap { e -> [Slot] in
            switch e.recipe {
            case .codes:
                let t = try codesTensor(e.key, in: file), (out, inn) = (t.shape[0], t.shape[1])
                let (count, piece) = try pieces(inn)
                return [(e.name, [count, out, piece], .int8, out * inn), (e.name + "_scale", [out], .float16, out * 2)]
            case .half, .float:
                let t = try file.real(e.key), n = t.shape.reduce(1, *)
                return e.recipe == .half ? [(e.name, t.shape, .float16, n * 2)] : [(e.name, t.shape, .float32, n * 4)]
            case .halfLast(let axis), .floatLast(let axis), .bfloatLast(let axis):
                let t = try file.real(e.key)
                let (type, size): (NDArray.ScalarType, Int) = switch e.recipe { case .halfLast: (.float16, 2); case .bfloatLast: (.bfloat16, 2); default: (.float32, 4) }
                guard axis < t.shape.count else { throw Failure("\(e.key): \(t.shape) has no axis \(axis)") }
                var shape = t.shape
                shape.remove(at: axis)
                return [(e.name, shape, type, shape.reduce(1, *) * size)]
            case .target:
                return [(e.name, [1, 1, 1], .float16, 2)]
            case .bfloat16:
                let t = try file.real(e.key), shape = oneAxisAtLeast(t.shape)
                return [(e.name, shape, .bfloat16, shape.reduce(1, *) * 2)]
            case .halfTransposed, .floatTransposed:
                let t = try matrix(e.key, in: file)
                let half = e.recipe == .halfTransposed
                return [(e.name, [t.shape[1], t.shape[0]], half ? .float16 : .float32, t.shape[0] * t.shape[1] * (half ? 2 : 4))]
            case .bfloatTransposed:
                let t = try matrix(e.key, in: file)
                return [(e.name, [t.shape[1], t.shape[0]], .bfloat16, t.shape[0] * t.shape[1] * 2)]
            case .bfloatBiased(let bias):
                let (t, b) = (try file.real(e.key), try file.real(bias))
                guard t.shape.count == 2, b.shape == [t.shape[0]] else { throw Failure("\(e.name): a bias \(b.shape) for a weight \(t.shape)") }
                return [(e.name, [t.shape[1] + 2, t.shape[0]], .bfloat16, (t.shape[1] + 2) * t.shape[0] * 2)]
            case .used:
                preconditionFailure("\(e.name): a weight laid out before its use told its recipe (`Block.flowing`)")
            }
        }
    }

    /// What `entries` take in the arena.
    public static func size(_ entries: [Entry], in file: SafeTensors) throws -> Int {
        try layout(entries, in: file).reduce(0) { $0 + Arena.aligned($1.bytes) }
    }

    /// **The widest input a product on codes reads at once**: k cut in `count` equal pieces of `piece` inputs, at most
    /// 4096 and a multiple of 64 each (one piece where k is no wider). The ANE's rate falls past it (measured by the former
    /// engine, then on the M1 Pro, a block of width 6144 at 1024 rows on the ANE alone: its feed-forward
    /// 194 ms read whole, 82 cut in two, 3.2 → 7.5 TFLOP/s; the GPU's the same either way), and Core AI's int8 × int8 on a
    /// GPU without int8 units falls with k (on the M1 Pro, 4096 rows: 16 384 → 6144 at 2.17 TFLOP/s whole, 3.96 in
    /// pieces, q64 3.94; 10 240 → 3840 3.56 and 3.90; the M5 Pro 42.0 and 44.9 in pieces). The codes lie by these pieces
    /// (`layout`), each whole: x's pieces read as slices keep Core AI's fusion, the codes' as slices of their rows lose it
    /// (≈ 24 TFLOP/s against 45 on the M5 Pro). A file's codes of a k no such pieces cut are refused, not read: a model
    /// of other widths than its client's is a file's fault, said, never the worker stopped.
    public static func pieces(_ k: Int) throws -> (count: Int, piece: Int) {
        guard let p = cut(k) else { throw Failure("codes of \(k) inputs: no equal pieces of at most \(widest), a multiple of 64 each") }
        return p
    }

    /// **The same for a function's arguments** (`codesShape`, the products' graphs), written at its client's own widths:
    /// a k no pieces cut there is the client's fault, not a file's.
    static func written(_ k: Int) -> (count: Int, piece: Int) {
        guard let p = cut(k) else { preconditionFailure("a function of \(k) inputs: no equal pieces of at most \(widest), a multiple of 64 each") }
        return p
    }

    private static func cut(_ k: Int) -> (count: Int, piece: Int)? {
        guard k > widest else { return (1, k) }
        return ((k + widest - 1) / widest...(k / 64)).first(where: { k % $0 == 0 && (k / $0) % 64 == 0 }).map { ($0, k / $0) }
    }

    static let widest = 4096

    /// The shape a product's codes `[out, in]` take in the arena, and their argument: `[p, out, in / p]` (`pieces`).
    public static func codesShape(inn: Int, out: Int) -> [Int] {
        let (count, piece) = written(inn)
        return [count, out, piece]
    }

    /// What reading `entries` passes through before its recipe: the largest tensor converted (an f32 read as it is goes
    /// straight to its place).
    public static func staging(_ entries: [Entry], in file: SafeTensors) throws -> Int {
        try entries.map { e in
            switch e.recipe {
            case .codes:
                // Codes cut in pieces through the staging, as their scales.
                let t = try codesTensor(e.key, in: file), s = try scales(e.key, in: file, out: t.shape[0])
                return max(try pieces(t.shape[1]).count > 1 ? t.end - t.start : 0, s.end - s.start)
            case .float: let t = try file.real(e.key); return t.dtype == "F32" ? 0 : t.end - t.start
            case .target: return 0
            case .used: preconditionFailure("\(e.name): a weight staged before its use told its recipe (`Block.flowing`)")
            case .bfloat16: let t = try file.real(e.key); return t.dtype == "F32" ? t.end - t.start : 0
            default: let t = try file.real(e.key); return t.end - t.start
            }
        }.max() ?? 0
    }

    /// Every tensor of `layout` taken in `arena` (in its heap `heap`), by its argument's name; `surfaces`: each a surface
    /// of its own, at its shape (what the ANE reads, `Arena`).
    public static func place(_ layout: [Slot], in arena: Arena, heap: Int = 0, surfaces: Bool = false) -> [String: Placed] {
        Dictionary(uniqueKeysWithValues: layout.map {
            let key = surfaces ? arena.take(surface: $0.shape, element: $0.bytes / $0.shape.reduce(1, *)) : arena.take($0.bytes, in: heap)
            arena.wire(key, bytes: $0.bytes)
            return ($0.name, Placed(offset: key, shape: $0.shape, type: $0.type))
        })
    }

    /// Each entry of `file` read into its place in `placed` (taken before, by `place` on the same layout or another
    /// block's of the same shapes), through `staging`.
    public static func read(_ entries: [Entry], from file: SafeTensors, into placed: [String: Placed], arena: Arena,
                            staging: UnsafeMutableRawPointer) async throws {
        func place(_ name: String, _ shape: [Int]) -> UnsafeMutableRawPointer {
            guard let p = placed[name] else { preconditionFailure("no place for \(name)") }
            precondition(p.shape == shape, "\(name): \(shape) into a place of \(p.shape)")
            return arena.pointer(p.offset)
        }
        for e in entries {
            switch e.recipe {
            case .codes:
                let t = try codesTensor(e.key, in: file), (out, inn) = (t.shape[0], t.shape[1])
                let (count, piece) = try pieces(inn)
                let to = place(e.name, [count, out, piece])
                if count == 1 {
                    // The file's rows as they lie.
                    try file.read(t, into: to)
                } else {
                    // Each row cut in its pieces, piece i of every row after piece i − 1's: copies, on every core.
                    try file.read(t, into: staging)
                    nonisolated(unsafe) let (from, codes) = (UnsafeRawPointer(staging), to)
                    await everyCore(count) { i in
                        for o in 0..<out {
                            (codes + (i * out + o) * piece).copyMemory(from: from + o * inn + i * piece, byteCount: piece)
                        }
                    }
                }
                let s = try scales(e.key, in: file, out: out)
                let sto = place(e.name + "_scale", [out])
                try file.read(s, into: staging)
                if s.dtype == "F32" { half(staging, out, into: sto) } else { bf16(staging, out, into: sto.bindMemory(to: Float16.self, capacity: out)) { Float16($0) } }
            case .half:
                let t = try file.real(e.key), n = t.shape.reduce(1, *)
                let to = place(e.name, t.shape)
                try file.read(t, into: staging)
                if t.dtype == "F32" { half(staging, n, into: to) } else { bf16(staging, n, into: to.bindMemory(to: Float16.self, capacity: n)) { Float16($0) } }
            case .halfLast(let axis), .floatLast(let axis), .bfloatLast(let axis):
                let t = try file.real(e.key), (outer, steps) = (t.shape[..<axis].reduce(1, *), t.shape[axis])
                let inner = t.shape[(axis + 1)...].reduce(1, *), size = t.dtype == "F32" ? 4 : 2
                let (wide, bfloat) = (e.recipe == .floatLast(axis: axis), e.recipe == .bfloatLast(axis: axis))
                var shape = t.shape
                shape.remove(at: axis)
                let to = place(e.name, shape)
                try file.read(t, into: staging)
                for o in 0..<outer {
                    let from = staging + ((o * steps + steps - 1) * inner) * size, into = to + o * inner * (wide ? 4 : 2)
                    if bfloat {
                        if t.dtype == "F32" {
                            let (f, b) = (from.assumingMemoryBound(to: Float.self), into.assumingMemoryBound(to: UInt16.self))
                            for i in 0..<inner { b[i] = BFloat16Bits.rounded(f[i]) }
                        } else { into.copyMemory(from: from, byteCount: inner * 2) }
                        continue
                    }
                    switch (wide, t.dtype == "F32") {
                    case (true, true): into.copyMemory(from: from, byteCount: inner * 4)
                    case (true, false): bf16(from, inner, into: into.bindMemory(to: Float.self, capacity: inner)) { $0 }
                    case (false, true): half(from, inner, into: into)
                    case (false, false): bf16(from, inner, into: into.bindMemory(to: Float16.self, capacity: inner)) { Float16($0) }
                    }
                }
            case .float:
                let t = try file.real(e.key), n = t.shape.reduce(1, *)
                let to = place(e.name, t.shape)
                if t.dtype == "F32" { try file.read(t, into: to) }
                else {
                    try file.read(t, into: staging)
                    bf16(staging, n, into: to.bindMemory(to: Float.self, capacity: n)) { $0 }
                }
            case .target(let products):
                var e0 = Double.infinity
                for name in products {
                    guard let w = placed[name] else { preconditionFailure("\(e.name): no \(name) read before") }
                    guard let scales = placed[name + "_scale"] else {
                        if w.type == .bfloat16 && w.shape.count == 2 {
                            // bf16 `[in, out]` the ANE reads from its copy in f16 (`Block.copy`): its sums so rounded.
                            e0 = min(e0, await target16(bfloat: UnsafePointer(arena.pointer(w.offset).assumingMemoryBound(to: UInt16.self)),
                                                        inputs: w.shape[0], outputs: w.shape[1]))
                            continue
                        }
                        precondition(w.type == .float16 && (w.shape.count == 2 || w.shape.count == 4), "\(e.name): \(name) neither codes nor f16 [in, out] nor a kernel")
                        // A convolution's kernel `[O, C, kh, kw]`: each output reads C · kh · kw inputs.
                        let p = UnsafePointer(arena.pointer(w.offset).assumingMemoryBound(to: Float16.self))
                        e0 = min(e0, w.shape.count == 4 ? await target16(kernel: p, outputs: w.shape[0], inputs: w.shape.dropFirst().reduce(1, *))
                                                        : await target16(weights: p, inputs: w.shape[0], outputs: w.shape[1]))
                        continue
                    }
                    let s = UnsafePointer(arena.pointer(scales.offset).assumingMemoryBound(to: Float16.self))
                    e0 = min(e0, await target16(codes: UnsafePointer(arena.pointer(w.offset).assumingMemoryBound(to: Int8.self)), w.shape, scales: s))
                }
                precondition(!products.isEmpty, "\(e.name): no product to take its target from")
                place(e.name, [1, 1, 1]).assumingMemoryBound(to: Float16.self).pointee = Float16(e0)
            case .bfloatTransposed, .bfloatBiased:
                let t = try file.real(e.key)
                let (out, inn) = (t.shape[0], t.shape[1])
                let to: UnsafeMutablePointer<UInt16>
                if case .bfloatBiased(let bias) = e.recipe {
                    to = place(e.name, [inn + 2, out]).assumingMemoryBound(to: UInt16.self)
                    let b = try file.floats(bias)
                    for (o, v) in b.enumerated() {
                        let hi = BFloat16Bits.rounded(v)
                        (to[inn * out + o], to[(inn + 1) * out + o]) = (hi, BFloat16Bits.rounded(v - BFloat16Bits.widened(hi)))
                    }
                } else {
                    to = place(e.name, [inn, out]).assumingMemoryBound(to: UInt16.self)
                }
                if try await narrow(t, of: file, transposed: true, into: to, staging: staging, .bf16) { continue }
                try file.read(t, into: staging)
                if t.dtype == "BF16" {
                    let from = UnsafePointer(staging.assumingMemoryBound(to: UInt16.self))
                    if out % 8 == 0 && inn % 8 == 0 { await transposedHalves(from, out, inn, into: to, rounding: false) } else { transposed(from, out, inn, into: to) { $0 } }
                } else {
                    transposed(UnsafePointer(staging.assumingMemoryBound(to: Float.self)), out, inn, into: to) { BFloat16Bits.rounded($0) }
                }
            case .bfloat16:
                let t = try file.real(e.key)
                _ = try await file.readBFloat16(e.key, into: place(e.name, oneAxisAtLeast(t.shape)), staging: staging)
            case .halfTransposed, .floatTransposed:
                let t = try file.real(e.key)
                let (out, inn) = (t.shape[0], t.shape[1])
                let to = place(e.name, [inn, out])
                if e.recipe == .halfTransposed,
                   try await narrow(t, of: file, transposed: true, into: to.assumingMemoryBound(to: UInt16.self), staging: staging, .f16) { continue }
                try file.read(t, into: staging)
                if t.dtype == "F32" {
                    let from = UnsafePointer(staging.assumingMemoryBound(to: Float.self))
                    if e.recipe == .halfTransposed { transposed(from, out, inn, into: to.assumingMemoryBound(to: Float16.self)) { Float16($0) } }
                    else { transposed(from, out, inn, into: to.assumingMemoryBound(to: Float.self)) { $0 } }
                } else {
                    let from = UnsafePointer(staging.assumingMemoryBound(to: UInt16.self))
                    func wide(_ b: UInt16) -> Float { Float(bitPattern: UInt32(b) << 16) }
                    if e.recipe == .halfTransposed {
                        let h = to.assumingMemoryBound(to: UInt16.self)
                        if out % 8 == 0 && inn % 8 == 0 { await transposedHalves(from, out, inn, into: h, rounding: true) }
                        else { transposed(from, out, inn, into: h) { Float16(wide($0)).bitPattern } }
                        // f16's largest finite magnitude is 0x7bff: a bf16 past 65 504 rounds to ∞ (or was NaN).
                        guard await largestMagnitude(UnsafePointer(h), count: out * inn) < 0x7c00 else {
                            throw Failure("\(e.key): values past f16's range (65 504), which the ANE's f16 cannot hold")
                        }
                    }
                    else { transposed(from, out, inn, into: to.assumingMemoryBound(to: Float.self)) { wide($0) } }
                }
            case .used:
                preconditionFailure("\(e.name): a weight read before its use told its recipe (`Block.flowing`)")
            }
        }
    }

    /// A scalar lies as one value of one axis.
    private static func oneAxisAtLeast(_ shape: [Int]) -> [Int] { shape.isEmpty ? [1] : shape }

    /// A product's float weight, `[out, in]`.
    private static func matrix(_ key: String, in file: SafeTensors) throws -> SafeTensors.Tensor {
        let t = try file.real(key)
        guard t.shape.count == 2 else { throw Failure("\(key): \(t.shape), not a product's matrix") }
        return t
    }

    /// A product's codes (`Recipe.codes`): `<key>.weight`, int8 `[out, in]`.
    private static func codesTensor(_ key: String, in file: SafeTensors) throws -> SafeTensors.Tensor {
        guard let t = file.tensors[key + ".weight"] else { throw Failure("\(file.path): no tensor \(key).weight") }
        guard t.shape.count == 2, t.dtype == "I8" else { throw Failure("\(key).weight: \(t.dtype) \(t.shape), not a product's int8 codes") }
        return t
    }

    /// The scales of `key`'s `out` rows of codes: ComfyUI's `<key>.weight_scale` (f32) or SDNQ's `<key>.scale` (bf16),
    /// `[out, 1]` or `[out]`.
    public static func scales(_ key: String, in file: SafeTensors, out: Int) throws -> SafeTensors.Tensor {
        for suffix in [".weight_scale", ".scale"] {
            guard let t = file.tensors[key + suffix] else { continue }
            guard t.dtype == "F32" || t.dtype == "BF16", t.shape.reduce(1, *) == out, t.shape.count <= 2 else {
                throw Failure("\(key)\(suffix): \(t.dtype) \(t.shape) for \(out) rows")
            }
            return t
        }
        throw Failure("\(key): int8 codes without their scales (\(key).weight_scale, \(key).scale)")
    }

    /// **What a product's sums stay within in f16**: the largest f16 under 32 768. The Neural Engine's accumulator is ∞ from
    /// 32 768 on, a partial sum that comes back included, where the GPU's goes past 65 504 and only its result is held to
    /// it (the M5 Pro, k = 1024 and 3072: 32 704 exact, 32 768 ∞).
    static let sums = 32752.0

    /// **The exponent e₀ a product reads its input under** (`Recipe.target`): with |x| ≤ 2^e₀, every sum of output j, a
    /// partial one included, is within 2^e₀ · (|w₁ⱼ| + |w₂ⱼ| + …) — `largest`, the largest of the outputs' own, taken from the weights
    /// themselves —, so 2^e₀ · largest ≤ `sums` holds whatever the input. K · max|w|, the bound before, is 4 to 8 times
    /// that on three transformers' codes: the input lay two exponents lower, and the Neural Engine, whose terms are
    /// rounded to 2⁻¹⁶, lost it (a transformer's output 0.56 of its reference against 0.12).
    /// `most`: the low-rank path beside the product reads the same input, x · down within 2 · |x| (`LowRank.write`): 2¹³.
    private static func target16(largest: Double, most: Double = 13) -> Double {
        min(Foundation.log2(sums / max(largest, 0x1p-14)).rounded(.down), most)
    }

    /// Of codes `[p, out, in / p]` under their scales `[out]`: the sums are those of codes / 64 (`q64`, `w8a8`), the result
    /// the sums times 64 s within 65 504, its rounding left room for, 64 s · 2^e₀ alone too (`w8a8`). At most 2⁹: the
    /// rotation's input is up to 16 times what comes out of it, and the low-rank path reads it.
    public static func target16(codes q: UnsafePointer<Int8>, _ shape: [Int], scales s: UnsafePointer<Float16>) async -> Double {
        let (pieces, out, piece) = (shape[0], shape[1], shape[2])
        nonisolated(unsafe) let (q, s) = (q, s)
        return await largest(out) { o in
            var sum: UInt32 = 0
            for p in 0..<pieces {
                let row = q + (p * out + o) * piece
                for i in 0..<piece { sum &+= UInt32(row[i].magnitude) }
            }
            let scale = abs(Double(s[o]))
            return max(Double(sum) / 64, max(Double(sum), 64) * scale * sums / 65440)
        }.exponent(most: 9)
    }

    /// Of f16 weights `[in, out]`, the product's sums its result.
    public static func target16(weights w: UnsafePointer<Float16>, inputs: Int, outputs: Int) async -> Double {
        nonisolated(unsafe) let w = w
        return await columns(inputs, outputs) { i, sum in
            let row = w + i * outputs
            for o in 0..<outputs { sum[o] += Float(row[o].magnitude) }
        }
    }

    /// Of bf16 weights `[in, out]` the ANE reads rounded to f16: a rounding up is in `rounding`.
    public static func target16(bfloat w: UnsafePointer<UInt16>, inputs: Int, outputs: Int) async -> Double {
        nonisolated(unsafe) let w = w
        return await columns(inputs, outputs) { i, sum in
            let row = w + i * outputs
            for o in 0..<outputs { sum[o] += Float(bitPattern: UInt32(row[o] & 0x7fff) << 16) }
        }
    }

    /// Of an f16 convolution's kernel `[O, C, kh, kw]`, each output reading C · kh · kw inputs.
    public static func target16(kernel w: UnsafePointer<Float16>, outputs: Int, inputs: Int) async -> Double {
        nonisolated(unsafe) let w = w
        return await largest(outputs) { o in
            var sum: Float = 0
            for i in 0..<inputs { sum += Float(w[o * inputs + i].magnitude) }
            return Double(sum) * rounding
        }.exponent(most: 15)
    }

    /// What the sums of magnitudes, taken in f32, and a weight's rounding to f16 may lack.
    private static let rounding = 1 + 0x1p-9

    /// A largest sum on its way to an exponent.
    private struct Largest {
        let sum: Double
        func exponent(most: Double) -> Double { target16(largest: sum, most: most) }
    }

    /// The largest of `of` over `count` outputs, on every core.
    private static func largest(_ count: Int, _ of: @escaping @Sendable (Int) -> Double) async -> Largest {
        let chunk = 64, chunks = (count + chunk - 1) / chunk
        let tops = UnsafeMutableBufferPointer<Double>.allocate(capacity: max(chunks, 1))
        defer { tops.deallocate() }
        tops.initialize(repeating: 0)
        nonisolated(unsafe) let t = tops
        await everyCore(chunks) { c in
            var top = 0.0
            for o in (c * chunk)..<min((c + 1) * chunk, count) { top = max(top, of(o)) }
            t[c] = top
        }
        return Largest(sum: tops.max() ?? 0)
    }

    /// The exponent of weights laid an input a row: each row's magnitudes added to the outputs' sums (`add`), a run of
    /// rows a core, the runs' sums then added.
    private static func columns(_ inputs: Int, _ outputs: Int, _ add: @escaping @Sendable (Int, UnsafeMutablePointer<Float>) -> Void) async -> Double {
        let chunk = max(64, (inputs + 31) / 32), chunks = (inputs + chunk - 1) / chunk
        let all = UnsafeMutableBufferPointer<Float>.allocate(capacity: max(chunks * outputs, 1))
        defer { all.deallocate() }
        all.initialize(repeating: 0)
        nonisolated(unsafe) let sums = all
        await everyCore(chunks) { c in
            for i in (c * chunk)..<min((c + 1) * chunk, inputs) { add(i, sums.baseAddress! + c * outputs) }
        }
        var top = 0.0
        for o in 0..<outputs { top = max(top, (0..<chunks).reduce(0.0) { $0 + Double(all[$1 * outputs + o]) }) }
        return target16(largest: top * rounding)
    }

    /// The largest of `count` f16 magnitudes, as bits (sign cleared; past 0x7bff, an ∞ or a NaN), on every core.
    static func largestMagnitude(_ h: UnsafePointer<UInt16>, count: Int) async -> UInt16 {
        let chunk = 1 << 20, chunks = (count + chunk - 1) / chunk
        nonisolated(unsafe) let p = h
        let tops = UnsafeMutableBufferPointer<UInt16>.allocate(capacity: max(chunks, 1))
        defer { tops.deallocate() }
        tops.initialize(repeating: 0)
        nonisolated(unsafe) let t = tops
        await everyCore(chunks) { c in
            let (i0, i1) = (c * chunk, min((c + 1) * chunk, count))
            var top = SIMD8<UInt16>(repeating: 0), i = i0
            while i + 8 <= i1 {
                top = pointwiseMax(top, UnsafeRawPointer(p + i).loadUnaligned(as: SIMD8<UInt16>.self) & 0x7fff)
                i += 8
            }
            var m = top.max()
            while i < i1 { m = max(m, p[i] & 0x7fff); i += 1 }
            t[c] = m
        }
        return tops.max() ?? 0
    }
}
