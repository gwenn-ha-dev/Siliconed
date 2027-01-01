import Foundation

/// **A safetensors file, or the shards a model is published in**, read with `pread` straight into the arena: each file
/// `u64` header length · JSON header · raw tensors, the header's `data_offsets` relative to the end of the header. A
/// tensor knows its shard (`Tensor.file`): a group of weights may lie across two (a transformer's layers 15 and 35 cut
/// between two shards of its published files). Positional reads only: the ring's reader shares it. A tensor compared and
/// not loaded is seen through a mapping of its file (`SafeTensorsMapped.swift`).
///
/// **A header is judged before any of its numbers is used** (`SafeTensorsHeader.swift`): a file that lies is refused by
/// name.
///
/// **An F16 or F8 tensor is read as the F32 it holds** (`Tensor.Stored`): listed as F32, its bytes `[start, end)`
/// those of the f32s, widened as they are read. Every recipe then takes it as it takes a file's f32s — f16 where a
/// function reads f16, bf16 where it reads bf16, as torch loads a fine-tune saved in fp16 into a bf16 model.
///   - F16: exact (back to the file's values, to the bit, where a function reads f16). A fine-tune may keep its floats
///     in fp16: its author's int8 file with the unquantized weights in F16 is one.
///   - F8_E4M3 times its one scale (`<key>_scale`, ComfyUI's « fp8 scaled »: `.weight` F8_E4M3, `.weight_scale` F32
///     `[]`): the code exact in an f32, the product rounded once to f32 — then to bf16 by a bf16 recipe, where
///     ComfyUI rounds the scale and the product in bf16. A scale of more than one value (by rows) is not read: the
///     tensor stays F8_E4M3, refused by name (`real`). No third arithmetic: an fp8 file
///     is read as a file of f32s would be, by the bf16 or the f16 functions (decided).
///   - Integer codes, a scale a row or one for all, where whoever opens the file asks for it (`Unfolding`): each value its
///     code times its row's scale, rounded once to f32, as ComfyUI unfolds them. Not asked: they stay I8, what a product
///     computes as they are (`Recipe.codes`); 4-bit ones are then listed whole and read as the 8-bit codes they also are,
///     at the same scale: nothing is quantized again, and a product takes them as it takes a file's int8.
///   - Codes of 3 to 6 bits at a scale a group (`Grouped`): listed whole, as the int8 codes they stand for, their rows' scales
///     by an int8's name.
///   - ggml's blocks, a GGUF's (`GGUF`), and NVFP4's groups (`NVFP4`): each value unfolded to the f32 llama.cpp gives it, then bf16 or f16 by the recipe —
///     or, where whoever opens the file asks for it, quantized to int8 as they are read (`Unfolding.requantized`).
public final class SafeTensors: @unchecked Sendable {
    public struct Tensor: Sendable, Equatable {
        public let dtype: String
        public let shape: [Int]
        public let start: Int
        public let end: Int
        /// Its shard, by its rank in `paths`.
        public let file: Int
        /// What the file stores for a tensor listed as F32 or I8: that, or narrower values widened as they are read.
        public enum Stored: Sendable, Equatable {
            case asListed
            case f16
            case f8(scale: Float)
            /// Signed codes of `bits` bits (8, or 4: two a byte, the low half first), a scale a row of the first axis.
            case codes(bits: Int, scales: [Float])
            /// Signed 4-bit codes, two a byte, the low half first, listed as the I8 each is too.
            case halved
            /// ggml's blocks, or NVFP4's groups (`Packed`), each value unfolded.
            case blocks(Packed)
            /// The same quantized as they are read, listed as the I8 codes they become (`Requantized`), by its
            /// name; and those codes' scales a row, listed as F32, by the name of their tensor.
            case requantized(Packed, key: String), scales(of: String)
            /// Tensors of one element and one width, their rows one after the other (`init(_:joining:)`): each read as it is stored.
            case joined([Tensor])
            /// Codes at a scale a group, listed as the I8 each stands for at its row's scale.
            case grouped(Grouped)
            /// A real tensor and what other files add to it, summed as it is read (`adding(_:)`), listed as F32.
            indirect case added(Tensor, [Addition])
            /// Bits the file holds per value listed (32 as an f32), where each value has its own.
            var bits: Int {
                switch self {
                case .asListed: 32
                case .f16: 16
                case .f8: 8
                case .codes(let bits, _): bits
                case .halved: 4
                case .blocks, .requantized, .scales, .joined, .grouped, .added: preconditionFailure("no bits a value")
                }
            }
            /// **Bytes a value, where one table gives what each code reads as** (`codeTable`): nil, an f32's, and codes whose
            /// value is their row's too.
            var tabled: Int? { switch self { case .f16: 2; case .f8: 1; case .asListed, .codes, .halved, .blocks, .requantized, .scales, .joined, .grouped, .added: nil } }
        }
        /// `dtype` says F32 (or I8, `halved`), `end − start` the bytes so listed; the file holds `bits` a value from `start`.
        public let stored: Stored
        public init(dtype: String, shape: [Int], start: Int, end: Int, file: Int = 0, stored: Stored = .asListed) {
            self.dtype = dtype; self.shape = shape; self.start = start; self.end = end; self.file = file; self.stored = stored
        }
        /// The same under the name `key`: codes quantized as they are read, and their scales, are asked by it.
        func named(_ key: String) -> Tensor {
            let s: Stored = switch stored {
            case .requantized(let kind, _): .requantized(kind, key: key)
            case .scales: .scales(of: String(key.dropLast("_scale".count)))
            default: stored
            }
            return Tensor(dtype: dtype, shape: shape, start: start, end: end, file: file, stored: s)
        }
    }
    /// **What a file adds to a tensor of another**: `scale` times its real tensor `key`, of the same count.
    public struct Addition: Sendable, Equatable {
        public let file: SafeTensors, key: String, scale: Float
        public init(_ file: SafeTensors, _ key: String, scale: Float) { (self.file, self.key, self.scale) = (file, key, scale) }
        public static func == (a: Addition, b: Addition) -> Bool { a.file === b.file && a.key == b.key && a.scale == b.scale }
    }
    /// What is added to these files' tensors (`adding(_:)`), kept by a reopening.
    private let additions: [String: [Addition]]
    /// The shards, in order; `path`, the first (what a message names).
    public let paths: [String]
    public var path: String { paths[0] }
    let fds: [Int32]
    let bases: [Int]
    /// The files seen through a mapping (`mapped`), each mapped at the first tensor asked of it.
    let mappings = Mappings()
    public let tensors: [String: Tensor]
    private let uncached: Bool
    /// The prefix the keys were read under (`init(shards:uncached:under:)`), kept by a reopening.
    private let prefix: String

    /// **How a file's integer codes are read**: `values`, as the f32s they stand for (`Tensor.Stored.codes`), what a stage
    /// whose kernels have no path on codes opens its file with; else as 8-bit codes, the 4-bit ones widened (`halved`).
    /// `fourBit`: the tensors whose codes are 4 bits wide, by their key in the file — it types them I8, on half their last
    /// axis: only its notes tell them, and its client reads those.
    public struct Unfolding: Sendable, Hashable {
        public let fourBit: Set<String>
        public let values: Bool
        /// **The matrices of blocks, or in fp8, read as int8 codes** (`Requantized`), by their key in the file: a second quantization, its
        /// client's to say. Their rows by 256.
        public let requantized: Set<String>
        public init(fourBit: Set<String> = [], values: Bool = true, requantized: Set<String> = []) {
            (self.fourBit, self.values, self.requantized) = (fourBit, values, requantized)
        }
    }
    private let unfolding: Unfolding?
    /// What the headers' metadata say of their modules' codes (ComfyUI's `_quantization_metadata`), by the file's names.
    private let layers: [String: [String: Any]]
    /// The scales of the codes quantized here, shared with the same files reopened.
    let requantized: Requantized.Scales
    /// The other names its client gave (`init(_:renaming:)`), kept by a reopening, and those the files held.
    private let renaming: [String: String]
    private let renamed: [String]
    /// The matrices its client asks whole (`init(_:joining:)`), kept by a reopening, and those joined here, module by module.
    private let joining: [String: [String]]
    private let joined: [String: [String]]

    /// `uncached`: read past the system's file cache (`F_NOCACHE`): weights read again at every pass, on a Mac whose
    /// memory cannot hold the file, would only push other pages out.
    /// `renaming`: files that name their tensors otherwise, a tensor's name in them (less `prefix`) to the one it is asked
    /// by. A table, applied to what the headers list: a file that already holds the name asked is read by it. Codes are
    /// unfolded with their scales before, by the file's names; a tensor no entry names keeps its own.
    /// `joining`: matrices its client asks whole that a file may keep apart (a fused product's q, k and v), the parts in the
    /// order of their rows: listed as one where the file holds every part and not the whole, the scales of codes with them.
    public convenience init(_ path: String, uncached: Bool = false, under prefix: String = "", unfolding: Unfolding? = nil,
                            renaming: [String: String] = [:], joining: [String: [String]] = [:]) throws {
        try self.init(shards: [path], uncached: uncached, under: prefix, unfolding: unfolding, renaming: renaming, joining: joining)
    }

    /// The shards of one set of weights, every key in one of them (a key in two: the first's). `under`: the keys under
    /// this prefix alone, named without it (a checkpoint saved whole keeps one model's tensors under its own).
    /// `unfolding`: how its integer codes are read; nil, as they lie.
    public convenience init(shards paths: [String], uncached: Bool = false, under prefix: String = "", unfolding: Unfolding? = nil,
                            renaming: [String: String] = [:], joining: [String: [String]] = [:]) throws {
        try self.init(shards: paths, uncached: uncached, under: prefix, unfolding: unfolding, renaming: renaming, joining: joining,
                      requantized: Requantized.Scales())
    }

    private init(shards paths: [String], uncached: Bool, under prefix: String, unfolding: Unfolding?, renaming: [String: String],
                 joining: [String: [String]], requantized: Requantized.Scales, additions: [String: [Addition]] = [:]) throws {
        self.requantized = requantized
        (self.renaming, self.joining, self.additions) = (renaming, joining, additions)
        precondition(!paths.isEmpty, "no shard")
        self.paths = paths
        self.uncached = uncached
        self.prefix = prefix
        self.unfolding = unfolding
        var fds: [Int32] = [], bases: [Int] = [], t: [String: Tensor] = [:], layers: [String: [String: Any]] = [:]
        func module(_ key: String) -> String { key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key }
        do {
            for (i, path) in paths.enumerated() {
                let fd = try Self.opened(path)
                fds.append(fd)
                if uncached { _ = fcntl(fd, F_NOCACHE, 1) }
                let header = try Self.header(fd, path)
                bases.append(header.base)
                layers.merge(Self.layers(header.json)) { first, _ in first }
                var file: [String: Tensor] = [:]
                for (key, v) in header.json where key != Self.metadataKey {
                    let (dtype, shape, start, end) = try Self.entry(key, v, dataBytes: header.dataBytes, path)
                    guard key.hasPrefix(prefix) else { continue }
                    let k = String(key.dropFirst(prefix.count))
                    guard t[k] == nil else { continue }
                    file[k] = Tensor(dtype: dtype, shape: shape, start: start, end: end, file: i)
                }
                // What NVFP4's codes read beside them, no tensor of its own.
                var read = Set(file.filter { NVFP4.holds($0.key, $0.value.dtype, beside: { file[$0]?.dtype }) }.flatMap { [NVFP4.beside($0.key).groups, NVFP4.beside($0.key).whole] })
                // An fp8 matrix's scale, whose name the scales of its codes take.
                read.formUnion(file.keys.filter { file[$0]!.dtype == "F8_E4M3" && unfolding?.requantized.contains(prefix + $0) == true }.map { $0 + "_scale" })
                for (k, raw) in file where !read.contains(k) {
                    let stored: Tensor.Stored
                    var shape = raw.shape
                    let four = try Self.nvfp4(k, raw, in: file, fd: fd, base: bases[i], path: path)
                    if four != nil { shape[1] *= 2 }
                    var fp8: Packed?
                    if raw.dtype == "F8_E4M3", unfolding?.requantized.contains(prefix + k) == true {
                        guard let scale = try Self.scale(file[k + "_scale"] ?? file[module(k) + ".scale_weight"], fd: fd, base: bases[i]), scale.isFinite else {
                            throw Failure("\(path): \(k), fp8: no scale for the matrix")
                        }
                        fp8 = .fp8(scale: scale)
                    }
                    if let blocks = fp8 ?? four.map(Packed.nvfp4) ?? GGUF.Blocks(rawValue: raw.dtype).map(Packed.ggml) {
                        let n = shape.reduce(1, *)
                        guard unfolding?.requantized.contains(prefix + k) == true else {
                            t[k] = Tensor(dtype: "F32", shape: shape, start: raw.start, end: raw.start + 4 * n, file: i, stored: .blocks(blocks))
                            continue
                        }
                        guard shape.count == 2, shape[1] % 256 == 0, shape[0] > 0, shape[1] > 0 else { throw Failure("\(path): \(k) \(shape): not a matrix ConvRot turns by 256") }
                        t[k] = Tensor(dtype: "I8", shape: shape, start: raw.start, end: raw.start + n, file: i, stored: .requantized(blocks, key: k))
                        t[k + "_scale"] = Tensor(dtype: "F32", shape: [shape[0]], start: raw.start, end: raw.start + 4 * shape[0], file: i, stored: .scales(of: k))
                        continue
                    }
                    switch raw.dtype {
                    case "F16": stored = .f16
                    case "F8_E4M3":
                        guard let scale = try Self.scale(file[k + "_scale"] ?? file[module(k) + ".scale_weight"], fd: fd, base: bases[i]) else { t[k] = raw; continue }
                        stored = .f8(scale: scale)
                    case "I8":
                        if let g = try Self.grouped(k, raw, in: file, fd: fd, base: bases[i], path: path) {
                            guard unfolding?.values != true else { throw Failure("\(path): \(k): codes at a scale a group, read as values by no stage") }
                            (t[k], t[k + "_scale"]) = (g.matrix, g.scales)
                            continue
                        }
                        let fourBit = !shape.isEmpty && unfolding?.fourBit.contains(prefix + k) == true
                        if fourBit { shape[shape.count - 1] *= 2 }
                        if fourBit, unfolding?.values == false {
                            t[k] = Tensor(dtype: "I8", shape: shape, start: raw.start, end: raw.start + 2 * (raw.end - raw.start), file: i, stored: .halved)
                            continue
                        }
                        guard unfolding?.values == true, let scales = try Self.rowScales(of: k, raw, in: file, fd: fd, base: bases[i]) else { t[k] = raw; continue }
                        stored = .codes(bits: fourBit ? 4 : 8, scales: scales)
                    default: t[k] = raw; continue
                    }
                    let n = raw.end - raw.start
                    t[k] = Tensor(dtype: "F32", shape: shape, start: raw.start, end: raw.start + n * 32 / stored.bits, file: i, stored: stored)
                }
            }
        } catch {
            for fd in fds { close(fd) }
            throw error
        }
        // Judged on the names the files hold, never on one a renaming just gave.
        let moved = renaming.filter { t[$0.key] != nil && t[$0.value] == nil }.sorted { $0.key < $1.key }
        for (from, to) in moved {
            t[to] = t.removeValue(forKey: from)?.named(to)
            guard from.hasSuffix(".weight"), to.hasSuffix(".weight") else { continue }
            // What says how its codes read goes with it: their scales, their note.
            let (a, b) = (String(from.dropLast(".weight".count)), String(to.dropLast(".weight".count)))
            for beside in [".weight_scale", ".scale", ".comfy_quant"] where t[b + beside] == nil { t[b + beside] = t.removeValue(forKey: a + beside)?.named(b + beside) }
            layers[prefix + b] = layers.removeValue(forKey: prefix + a)
        }
        renamed = moved.map { "\($0.key) as \($0.value)" }
        var joined: [String: [String]] = [:]
        for (whole, names) in joining where t[whole] == nil {
            guard let rows = Self.joined(names.map { t[$0] }) else { continue }
            if rows.dtype == "I8" {
                // Codes without a scale a row of their own: left apart, the whole matrix missing by its name.
                guard let scales = Self.joined(names.map { t[$0 + "_scale"] ?? t[module($0) + ".scale"] }), scales.shape[0] == rows.shape[0] else { continue }
                t[whole + "_scale"] = scales
            }
            t[whole] = rows
            joined[module(whole)] = names.map(module)
        }
        self.joined = joined
        do {
            for (key, added) in additions {
                guard let to = t[key], ["F32", "BF16"].contains(to.dtype) else { throw Failure("\(paths[0]): nothing real named \(key) to add to") }
                for a in added where try a.file.real(a.key).shape.reduce(1, *) != to.shape.reduce(1, *) {
                    throw Failure("\(a.file.path): \(a.key) \(try a.file.real(a.key).shape) added to \(key) \(to.shape)")
                }
                t[key] = Tensor(dtype: "F32", shape: to.shape, start: to.start, end: to.start + 4 * to.shape.reduce(1, *), file: to.file, stored: .added(to, added))
            }
        } catch {
            for fd in fds { close(fd) }
            throw error
        }
        (self.fds, self.bases, self.layers, tensors) = (fds, bases, layers, t)
    }

    deinit { for fd in fds { close(fd) } }

    /// **`parts` as one tensor**, their rows one after the other; nil where one is missing, or of another element or width.
    private static func joined(_ parts: [Tensor?]) -> Tensor? {
        let all = parts.compactMap { $0 }
        guard all.count == parts.count, let first = all.first, !first.shape.isEmpty,
              all.allSatisfy({ $0.dtype == first.dtype && !$0.shape.isEmpty && $0.shape.dropFirst() == first.shape.dropFirst() }) else { return nil }
        return Tensor(dtype: first.dtype, shape: [all.reduce(0) { $0 + $1.shape[0] }] + first.shape.dropFirst(),
                      start: 0, end: all.reduce(0) { $0 + $1.end - $1.start }, file: first.file, stored: .joined(all))
    }

    /// An F8 tensor's one scale, its `<key>_scale` — or `<module>.scale_weight`, ComfyUI's first scaled fp8 —: 1 when there is none, nil when it holds more than one value.
    static func scale(_ t: Tensor?, fd: Int32, base: Int) throws -> Float? {
        guard let t else { return 1 }
        guard t.shape.reduce(1, *) == 1 else { return nil }
        var raw: UInt32 = 0
        let bytes = t.end - t.start
        guard bytes <= 4, pread(fd, &raw, bytes, off_t(base + t.start)) == bytes else { throw Failure("\(t): unreadable scale") }
        switch t.dtype {
        case "F32": return Float(bitPattern: raw)
        case "BF16": return Float(bitPattern: raw << 16)
        case "F16": return Float(Float16(bitPattern: UInt16(truncatingIfNeeded: raw)))
        default: return nil
        }
    }

    /// **The scales of the codes `key`, one a row of their first axis** — a matrix's or a kernel's outputs —: ComfyUI's
    /// `<module>.weight_scale` or SDNQ's `<module>.scale` (`Weights.scales`), one value for all repeated. nil where there is
    /// none, or of another count: the codes stay I8, refused by name (`real`).
    private static func rowScales(of key: String, _ codes: Tensor, in file: [String: Tensor], fd: Int32, base: Int) throws -> [Float]? {
        guard codes.shape.count >= 2, key.hasSuffix(".weight") else { return nil }
        let module = key.dropLast("weight".count), rows = codes.shape[0]
        guard let t = file[key + "_scale"] ?? file[module + "scale"], file[module + "zero_point"] == nil else { return nil }
        let count = t.shape.reduce(1, *), size = t.end - t.start
        guard count == rows || count == 1, ["F32", "BF16", "F16"].contains(t.dtype) else { return nil }
        var raw = [UInt8](repeating: 0, count: size)
        guard pread(fd, &raw, size, off_t(base + t.start)) == size else { throw Failure("\(key): unreadable scales") }
        let scales = raw.withUnsafeBytes { b in
            (0..<count).map { i -> Float in
                switch t.dtype {
                case "F32": b.loadUnaligned(fromByteOffset: 4 * i, as: Float.self)
                case "BF16": Float(bitPattern: UInt32(b.loadUnaligned(fromByteOffset: 2 * i, as: UInt16.self)) << 16)
                default: Float(Float16(bitPattern: b.loadUnaligned(fromByteOffset: 2 * i, as: UInt16.self)))
                }
            }
        }
        return count == 1 ? [Float](repeating: scales[0], count: rows) : scales
    }

    /// **These files as they are open**, for a key (`Kept`): each shard's volume, inode, size and date, the prefix and the
    /// names given otherwise — a file replaced under the same name is another.
    public var identity: [String] {
        fds.map { fd in
            var s = stat()
            guard fstat(fd, &s) == 0 else { return "unreadable \(ObjectIdentifier(self))" }
            return "\(s.st_dev) \(s.st_ino) \(s.st_size) \(s.st_mtimespec.tv_sec).\(s.st_mtimespec.tv_nsec)"
        } + ["under \(prefix)"] + (unfolding.map { [$0.values ? "unfolded" : "widened", "\($0.requantized.count) requantized"] } ?? [])
            + renamed + joined.map { "\($0.key) of \($0.value.joined(separator: ", "))" }.sorted()
            + additions.sorted { $0.key < $1.key }.flatMap { key, added in added.flatMap { ["\(key) + \($0.scale) \($0.key)"] + $0.file.identity } }
    }

    /// The same shards opened again, past the system's cache or not, under the same prefix and names: the ring's reader's own.
    public func reopened(uncached: Bool) throws -> SafeTensors {
        try SafeTensors(shards: paths, uncached: uncached, under: prefix, unfolding: unfolding, renaming: renaming, joining: joining, requantized: requantized, additions: additions)
    }

    /// **The same files, `additions` summed into their tensors as they are read**, by the tensor's name here: in f32,
    /// and listed so whatever the file stores — a change may lie under bf16's step (a modulation's bias of 0.46 changed by
    /// 0.0002, where bf16 steps by 0.002) and a sum so rounded would lose it. A tensor given nothing to add is listed as F32
    /// too: tensors that must lie alike are named together. For a small vector (a product's bias): each read goes through a
    /// buffer of its own, and nothing is held between two.
    public func adding(_ additions: [String: [Addition]]) throws -> SafeTensors {
        guard !additions.isEmpty else { return self }
        return try SafeTensors(shards: paths, uncached: uncached, under: prefix, unfolding: unfolding, renaming: renaming, joining: joining, requantized: requantized,
                               additions: self.additions.merging(additions) { $0 + $1 })
    }

    /// The tensor `key`, of `dtype` and, unless nil, `shape`.
    public func tensor(_ key: String, _ dtype: String, _ shape: [Int]?) throws -> Tensor {
        guard let t = tensors[key] else { throw Failure("\(path): no tensor \(key)") }
        guard t.dtype == dtype, shape == nil || t.shape == shape! else { throw Failure("\(key): \(t.dtype) \(t.shape), expected \(dtype) \(shape.map { "\($0)" } ?? "")") }
        return t
    }

    /// A real tensor `key`, f32 or bf16 (the recipes read both: a model may keep its floats in either).
    public func real(_ key: String) throws -> Tensor {
        guard let t = tensors[key] else { throw Failure("\(path): no tensor \(key)") }
        guard t.dtype == "F32" || t.dtype == "BF16" else { throw Failure("\(key): \(t.dtype), expected F32 or BF16") }
        return t
    }

    /// The tensor's bytes into `into` (an F16 or F8 tensor's as f32s, `Tensor.Stored`).
    public func read(_ t: Tensor, into: UnsafeMutableRawPointer) throws {
        try read(t, at: 0, count: t.end - t.start, into: into)
    }

    /// `count` bytes of `t` from its byte `offset` (a row of a table) into `into`.
    public func read(_ t: Tensor, at offset: Int, count: Int, into: UnsafeMutableRawPointer) throws {
        guard offset + count <= t.end - t.start else { throw Failure("\(paths[t.file]): read failed at \(t.start + offset)") }
        guard t.stored != .asListed else { return try readStored(t, from: offset, count: count, into: into) }
        if case .joined(let parts) = t.stored {
            var from = 0
            for p in parts {
                let to = from + p.end - p.start, low = max(offset, from), high = min(offset + count, to)
                if low < high { try read(p, at: low - from, count: high - low, into: into + (low - offset)) }
                from = to
            }
            return
        }
        if case .added(let to, let added) = t.stored { return try readAdded(to, added, from: offset, count: count, into: into) }
        if case .grouped(let g) = t.stored { return try readGrouped(g, t, from: offset, count: count, into: into.bindMemory(to: Int8.self, capacity: count)) }
        if t.stored == .halved { return try readHalved(t, from: offset, count: count, into: into) }
        if case .requantized(let kind, let key) = t.stored {
            try requantize(kind, t, key: key, from: offset, count: count, into: into.bindMemory(to: Int8.self, capacity: count))
            return
        }
        guard offset % 4 == 0, count % 4 == 0 else { throw Failure("\(paths[t.file]): a narrow tensor read at f32 byte \(offset), \(count) bytes") }
        switch t.stored {
        case .blocks(let kind): return try readBlocks(kind, t, from: offset / 4, count: count / 4, into: into.bindMemory(to: Float.self, capacity: count / 4))
        case .scales(let key):
            guard let codes = tensors[key], case .requantized(let kind, _) = codes.stored else { throw Failure("\(key): no codes") }
            let scales = try requantized.of(key) ?? requantize(kind, codes, key: key, into: nil)
            scales.withUnsafeBytes { into.copyMemory(from: $0.baseAddress! + offset, byteCount: count) }
            return
        default: break
        }
        // The stored values into the top of the place, then widened from the front: of n values narrower than an f32, the
        // f32 i overwrites stored values up to i at most (i < n): each already read. A 4-bit code read from the middle of
        // its byte has that byte whole.
        let bits = t.stored.bits, n = count / 4, first = offset / 4
        let begin = first * bits / 8, bytes = ((first + n) * bits + 7) / 8 - begin, top = into + 4 * n - bytes
        try readStored(t, from: begin, count: bytes, into: top)
        let from = UnsafeRawPointer(top)
        switch t.stored {
        case .asListed, .halved, .blocks, .requantized, .scales, .joined, .grouped, .added: break
        case .f16:
            for i in 0..<n {
                into.storeBytes(of: Float(Float16(bitPattern: from.loadUnaligned(fromByteOffset: 2 * i, as: UInt16.self))), toByteOffset: 4 * i, as: Float.self)
            }
        case .f8(let scale):
            let codes = Self.e4m3
            for i in 0..<n { into.storeBytes(of: codes[Int(from.load(fromByteOffset: i, as: UInt8.self))] * scale, toByteOffset: 4 * i, as: Float.self) }
        case .codes(let bits, let scales):
            let row = t.shape.dropFirst().reduce(1, *)
            var i = 0
            while i < n {
                let r = (first + i) / row, scale = scales[r], end = min(n, (r + 1) * row - first)
                if bits == 8 {
                    while i < end { into.storeBytes(of: Float(from.load(fromByteOffset: i, as: Int8.self)) * scale, toByteOffset: 4 * i, as: Float.self); i += 1 }
                } else {
                    while i < end {
                        let at = first + i, pair = from.load(fromByteOffset: at / 2 - begin, as: UInt8.self)
                        let code = Int8(bitPattern: at % 2 == 0 ? pair << 4 : pair) >> 4
                        into.storeBytes(of: Float(code) * scale, toByteOffset: 4 * i, as: Float.self)
                        i += 1
                    }
                }
            }
        }
    }

    /// `count` bytes of `to` from its byte `offset`, `added` summed into its values.
    private func readAdded(_ to: Tensor, _ added: [Addition], from offset: Int, count: Int, into: UnsafeMutableRawPointer) throws {
        guard offset % 4 == 0, count % 4 == 0 else { throw Failure("\(paths[to.file]): a sum read at f32 byte \(offset), \(count) bytes") }
        let (first, n) = (offset / 4, count / 4)
        var sum = try values(to, from: first, count: n)
        for a in added {
            let more = try a.file.values(try a.file.real(a.key), from: first, count: n)
            for i in 0..<n { sum[i] += a.scale * more[i] }
        }
        sum.withUnsafeBytes { if n > 0 { into.copyMemory(from: $0.baseAddress!, byteCount: count) } }
    }

    /// **`count` 4-bit codes from the one at `first`, each widened to the int8 it is**: the packed bytes into the top of the
    /// place, then widened from the front, a code never written over a byte not yet read (each byte left holds one of the
    /// codes left at least). By 32 where they lie whole: a transformer's 9 billion are read again at every pass of the ring.
    private func readHalved(_ t: Tensor, from first: Int, count: Int, into: UnsafeMutableRawPointer) throws {
        let begin = first / 2, bytes = (first + count + 1) / 2 - begin, top = into + count - bytes
        try readStored(t, from: begin, count: bytes, into: top)
        func one(_ i: Int) {
            let pair = top.load(fromByteOffset: (first + i) / 2 - begin, as: UInt8.self)
            into.storeBytes(of: Int8(bitPattern: (first + i) % 2 == 0 ? pair << 4 : pair) >> 4, toByteOffset: i, as: Int8.self)
        }
        var i = 0
        if first % 2 == 1, count > 0 { one(0); i = 1 }
        while i + 32 <= count {
            let pairs = top.loadUnaligned(fromByteOffset: (first + i) / 2 - begin, as: SIMD16<UInt8>.self)
            var codes = SIMD32<Int8>()
            codes.evenHalf = SIMD16<Int8>(truncatingIfNeeded: pairs &<< 4) &>> 4
            codes.oddHalf = SIMD16<Int8>(truncatingIfNeeded: pairs) &>> 4
            into.storeBytes(of: codes, toByteOffset: i, as: SIMD32<Int8>.self)
            i += 32
        }
        while i < count { one(i); i += 1 }
    }

    /// **A narrow tensor's codes as they lie** (`Tensor.Stored`: an F16's 2 bytes each, an F8's 1) into `into`, what
    /// `Weights.narrow` looks up in their table (`Stored.tabled`) rather than widening each to an f32.
    public func readCodes(_ t: Tensor, into: UnsafeMutableRawPointer) throws {
        guard let width = t.stored.tabled else { preconditionFailure("\(t.dtype) \(t.shape): no codes one table reads") }
        try readStored(t, from: 0, count: (t.end - t.start) / 4 * width, into: into)
    }

    /// **What each code of a narrow tensor reads as, through `rounded`**: the f32 `read` widens it to (an F8's code
    /// times its scale, an F16's value exactly), then `rounded` — indexed by the code: 256 entries for an F8, 65 536 for
    /// an F16.
    public static func codeTable(_ stored: Tensor.Stored, _ rounded: (Float) -> UInt16) -> [UInt16] {
        switch stored {
        case .asListed, .codes, .halved, .blocks, .requantized, .scales, .joined, .grouped, .added: preconditionFailure("no codes one table reads")
        case .f16: (0..<65536).map { rounded(Float(Float16(bitPattern: UInt16($0)))) }
        case .f8(let scale): e4m3.map { rounded($0 * scale) }
        }
    }

    /// The 256 values of float8 e4m3fn (1 sign, 4 exponent bits biased by 7, 3 mantissa bits; no infinity, S.1111.111 NaN),
    /// each exact in an f32.
    static let e4m3: [Float] = (0..<256).map { b in
        let sign: Float = b & 0x80 != 0 ? -1 : 1, e = (b >> 3) & 0xF, m = b & 7
        if e == 0xF && m == 7 { return .nan }
        return sign * (e == 0 ? Float(m) / 8 * 0x1p-6 : (1 + Float(m) / 8) * Float(sign: .plus, exponent: e - 7, significand: 1))
    }

    /// `count` bytes of the file from `t`'s byte `from`, as they lie.
    func readStored(_ t: Tensor, from: Int, count: Int, into: UnsafeMutableRawPointer) throws {
        var done = 0
        while done < count {
            let n = pread(fds[t.file], into + done, min(count - done, 1 << 30), off_t(bases[t.file] + t.start + from + done))
            guard n > 0 else { throw Failure("\(paths[t.file]): read failed at \(t.start + from + done)") }
            done += n
        }
    }


    /// **Rows `indices` of a table `[n, …]`** (f32, bf16, or narrower stored as f32), as f32, each read alone: what the
    /// CPU reads of a table it gathers by an index.
    public func rows(_ key: String, _ indices: [Int]) throws -> (shape: [Int], values: [Float]) {
        guard let t = tensors[key], let n = t.shape.first else { throw Failure("\(path): no table \(key)") }
        let width = t.shape.dropFirst().reduce(1, *), bf16 = t.dtype == "BF16"
        guard bf16 || t.dtype == "F32" || t.stored != .asListed else { throw Failure("\(key): \(t.dtype), rows read in f32 or bf16") }
        var out = [Float](repeating: 0, count: indices.count * width)
        try out.withUnsafeMutableBytes { b in
            for (k, i) in indices.enumerated() {
                guard (0..<n).contains(i) else { throw Failure("\(key): row \(i) of \(n)") }
                let at = b.baseAddress! + k * width * 4
                guard bf16 else { try read(t, at: i * width * 4, count: width * 4, into: at); continue }
                // Its bf16 into the top half of the row's place, then widened from the front.
                try read(t, at: i * width * 2, count: width * 2, into: at + width * 2)
                for j in 0..<width {
                    let h = (at + width * 2).loadUnaligned(fromByteOffset: 2 * j, as: UInt16.self)
                    at.storeBytes(of: Float(bitPattern: UInt32(h) << 16), toByteOffset: 4 * j, as: Float.self)
                }
            }
        }
        return ([indices.count] + t.shape.dropFirst(), out)
    }

    /// A small real tensor (f32 or bf16) as f32, exact: a gain, a scale vector the CPU reads.
    public func floats(_ key: String) throws -> [Float] {
        let t = try real(key)
        return try values(t, from: 0, count: t.shape.reduce(1, *))
    }

    /// `n` values of the real tensor `t` from its value `first`, as f32, exact.
    private func values(_ t: Tensor, from first: Int, count n: Int) throws -> [Float] {
        let size = t.dtype == "F32" ? 4 : 2
        var raw = [UInt8](repeating: 0, count: n * size)
        try raw.withUnsafeMutableBytes { if n > 0 { try read(t, at: first * size, count: n * size, into: $0.baseAddress!) } }
        return raw.withUnsafeBytes { b in
            t.dtype == "F32" ? Array(b.bindMemory(to: Float.self).prefix(n)) : b.bindMemory(to: UInt16.self).prefix(n).map { Float(bitPattern: UInt32($0) << 16) }
        }
    }

    /// **What the file says of the codes of `module`**: ComfyUI's note beside its weight (`<module>.comfy_quant`), else its
    /// entry in the header's metadata; nil, nothing.
    /// A matrix joined here has its parts', which must say the same.
    func note(_ module: String) throws -> [String: Any]? {
        if let parts = joined[module] {
            let said = try parts.map { try note($0) as NSDictionary? }
            guard said.allSatisfy({ $0 == said[0] }) else { throw Failure("\(path): \(parts.joined(separator: ", ")): codes noted otherwise from one to the next, read as one") }
            return said[0] as? [String: Any]
        }
        guard tensors[module + ".comfy_quant"] != nil else { return layers[prefix + module] }
        return try JSONSerialization.jsonObject(with: Data(try bytes(module + ".comfy_quant"))) as? [String: Any]
    }

    /// What a header's own metadata says of each module's codes (`_quantization_metadata`), by its name in the file.
    public static func layers(_ header: [String: Any]) -> [String: [String: Any]] {
        guard let metadata = header[metadataKey] as? [String: Any], let written = metadata["_quantization_metadata"] as? String,
              let said = try? JSONSerialization.jsonObject(with: Data(written.utf8)) as? [String: Any],
              let layers = said["layers"] as? [String: Any] else { return [:] }
        return layers.compactMapValues { $0 as? [String: Any] }
    }

    /// The bytes of a small tensor as they lie (a note a publisher writes beside a weight).
    public func bytes(_ key: String) throws -> [UInt8] {
        guard let t = tensors[key] else { throw Failure("\(path): no tensor \(key)") }
        var raw = [UInt8](repeating: 0, count: t.end - t.start)
        try raw.withUnsafeMutableBytes { try read(t, into: $0.baseAddress!) }
        return raw
    }

}
