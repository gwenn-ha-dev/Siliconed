import Foundation
import SiliCore

extension SafeTensors {
    /// **A file whose products are computed on its codes**: a DiT's, a text encoder's (`path`: a safetensors, or the index of
    /// its shards), `under` a checkpoint's prefix. Its 4-bit codes are read as the 8-bit ones they also are, at their scale:
    /// one path for both (`Unfolding`). `renaming`: the names it may hold in place of those asked; `joining`: the matrices
    /// it may keep in parts. A language model under llama.cpp's names is read by its publisher's (`LlamaNames`).
    package static func coded(_ path: String, under prefix: String = "", renaming: [String: String] = [:], joining: [String: [String]] = [:]) throws -> SafeTensors {
        let shards = MapWeights.files(path).filter { !$0.hasSuffix(".index.json") }
        guard !shards.isEmpty else { throw ProgramError("\(path): an index that names no shard") }
        let halved = CodeNotes(shards).halved, requantized = Set(shards.flatMap { requantized(SafeTensors.header($0) ?? [:]) })
        return try SafeTensors(shards: shards, under: prefix, unfolding: halved.isEmpty && requantized.isEmpty ? nil
            : Unfolding(fourBit: Set(halved.map { $0 + ".weight" }), values: false, requantized: requantized),
            renaming: LlamaNames.renaming(shards).merging(renaming) { _, asked in asked }, joining: joining)
    }

    /// **The matrices of a GGUF, in NVFP4 or in fp8 computed in int8, quantized a second time as they are read**: those of a list of layers
    /// stored mostly in 4 bits or less, a scale a block of values, which no product here computes (decided); the
    /// others unfold to bf16. A published file mixes its types from one layer to the next and within one (a Q4_K_M of
    /// 12/2026: 107 matrices in q4, 96 above), where the products that read one input are all on codes or all on floats
    /// (`Aicode.Flow.products`), and a function serves every layer alike: a list goes whole one way, by what holds most of
    /// its values. A matrix of no list (an edge, a table) unfolds, whatever its type. NVFP4's go the same way (`NVFP4`), and
    /// fp8's under one scale a matrix, alone or beside them (MOSS-FET, 12/2026: 168 in nvfp4, 144 in fp8): int8 is what a Mac computes
    /// fast, bf16 twice slower (Krea 2, M5 Pro). But where their layers keep other matrices in floats, all of them unfold.
    static func requantized(_ header: [String: Any]) -> Set<String> {
        struct Layers { var keys: [String] = [], places: [String: Int] = [:], low = 0, all = 0, small = false, floats: [String: Int] = [:] }
        var lists: [String: Layers] = [:]
        for (key, raw) in header where key.hasSuffix(".weight") {
            let names = key.split(separator: ".")
            guard let i = names.firstIndex(where: { Int($0) != nil }), let e = raw as? [String: Any], let dtype = e["dtype"] as? String,
                  var shape = e["shape"] as? [Int], shape.count == 2,
                  // A header nothing has judged yet: twice its values, summed over every matrix, must fit an `Int`.
                  let double = SafeTensors.byteCount(shape, width: 2), double <= 1 << 40 else { continue }
            let nvfp4 = NVFP4.holds(key, dtype, beside: { (header[$0] as? [String: Any])?["dtype"] as? String })
            if nvfp4 { shape[1] *= 2 }
            guard shape[1] % Aicode.rotationGroup == 0 else { continue }
            let list = names[..<i].joined(separator: "."), values = shape[0] * shape[1], place = names[(i + 1)...].joined(separator: ".") + " \(shape)"
            let fp8 = dtype == "F8_E4M3" && oneScale(key, header)
            guard let bits = nvfp4 || fp8 ? 4 : WeightFormat.blocks(dtype)?.bits else {
                if shape[0] >= Aicode.rotationGroup { lists[list, default: Layers()].floats[place, default: 0] += 1 }
                continue
            }
            if nvfp4 || fp8 { lists[list, default: Layers()].small = true }
            lists[list, default: Layers()].keys.append(key)
            lists[list]!.places[place, default: 0] += 1
            lists[list]!.all += values
            if bits <= 4 { lists[list]!.low += values }
        }
        return Set(lists.values.filter { l in l.places.values.contains { $0 > 1 } && 2 * l.low > l.all && !(l.small && l.floats.values.contains { $0 > 1 }) }.flatMap(\.keys))
    }

    /// Whether the fp8 matrix `key` has one scale, or none (the engine's `SafeTensors.scale`).
    private static func oneScale(_ key: String, _ header: [String: Any]) -> Bool {
        let beside = header[key + "_scale"] ?? header[key.dropLast("weight".count) + "scale_weight"]
        guard let beside else { return true }
        guard let e = beside as? [String: Any], let shape = e["shape"] as? [Int], let dtype = e["dtype"] as? String else { return false }
        return shape.allSatisfy { $0 == 1 } && ["F32", "BF16", "F16"].contains(dtype)
    }

    /// **A VAE's file, whatever its format**: its integer codes read as the f32s they stand for (`Unfolding`). A VAE is a
    /// second or two of a render: its kernels have no path on codes.
    /// `names`: what another tool calls the tensors of the graph that reads it (`PublishedGraph.otherNames`), its file
    /// read by the graph's names.
    package static func vae(_ path: String, renaming names: [String: String] = [:]) throws -> SafeTensors {
        try SafeTensors(path, unfolding: Unfolding(fourBit: Set(CodeNotes([path]).halved.map { $0 + ".weight" })), renaming: names)
    }
}

/// **What a quantized file says of its codes**, module by module, in ComfyUI's two forms: a JSON text stored as the tensor
/// `<module>.comfy_quant`, or one entry a module under `_quantization_metadata` in the header's metadata. An int8 file is
/// told by its type; a 4-bit one only here: its codes are stored two a byte, typed I8, on half the width of the matrix
/// they stand for, a scale a row (read on the published files of 12/2026 and in comfy-kitchen 0.2.45: `int4_tensorwise`, and
/// `convrot_w4a4`, turned by its name alone; its `quant_group_size` is a matter of ComfyUI's kernel, not of the file).
package struct CodeNotes: Sendable {
    /// The modules in 4 bits.
    package private(set) var halved: Set<String> = []
    /// The modules in codes at a scale a group (the engine's `SafeTensors.Grouped`, which lists them whole), 3 or 4
    /// bits wide (5 or 6: an int8's name, whose codes they are).
    package private(set) var grouped: Set<String> = []
    /// **The modules turned by ConvRot**, in groups of 256 (the engine's, `Aicode.rotationGroup`) or of another size. A VAE
    /// that holds one is refused: unfolded as they lie they would give a plausible, wrong weight.
    package private(set) var turned: Set<String> = [], turnedOtherwise: Set<String> = []
    /// **The modules in codes at a scale a row that say no rotation**: a DiT's products turn their input by 256 whatever the
    /// file says (`Aicode.Flow.products`), so that a DiT that holds one, or one turned otherwise, is refused.
    package private(set) var unturned: Set<String> = []

    /// The notes of a file, or of its shards together. A note that does not read says nothing here: `MapWeights` refuses it.
    package init(_ paths: [String]) {
        for path in paths {
            guard let header = SafeTensors.header(path) else { continue }
            var said = SafeTensors.layers(header)
            if header.keys.contains(where: { $0.hasSuffix(Self.suffix) }), let file = try? SafeTensors(path) {
                for key in header.keys where key.hasSuffix(Self.suffix) {
                    if let bytes = try? file.bytes(key), let note = try? JSONSerialization.jsonObject(with: Data(bytes)) as? [String: Any] {
                        said[String(key.dropLast(Self.suffix.count))] = note
                    }
                }
            }
            take(said)
        }
    }

    /// Those a header's own metadata says, alone.
    init(header: [String: Any]) { take(SafeTensors.layers(header)) }

    private mutating func take(_ layers: [String: [String: Any]]) {
        for (module, said) in layers {
            guard let format = said["format"] as? String else { continue }
            if Self.fourBit.contains(format) { halved.insert(module) }
            if ["w3a8_int8", "asym_w4a8_int8"].contains(format) { grouped.insert(module) }
            if let group = SafeTensors.rotation(said) {
                if group == Aicode.rotationGroup { turned.insert(module) } else { turnedOtherwise.insert(module) }
            } else if ["int4_tensorwise", "int8_tensorwise"].contains(format) {
                unturned.insert(module)
            }
        }
    }

    static let suffix = ".comfy_quant"
    /// The formats whose codes are 4 bits wide.
    static let fourBit: Set<String> = ["int4_tensorwise", "convrot_w4a4"]
    /// Every format read, by the name a note gives it.
    static let read: Set<String> = fourBit.union(["int8_tensorwise", "float8_e4m3fn", "w3a8_int8", "asym_w4a8_int8", "w5a8_int8", "w6a8_int8", "nvfp4"])

    /// The shape of the matrix `key` stands for, stored in `shape`.
    package func whole(_ key: String, _ shape: [Int]) -> [Int] {
        guard key.hasSuffix(".weight"), halved.contains(String(key.dropLast(".weight".count))), let last = shape.last else { return shape }
        // Beside a side of 0, any other passes the header's judgment.
        let (width, overflow) = last.multipliedReportingOverflow(by: 2)
        return overflow ? shape : shape.dropLast() + [width]
    }
}
