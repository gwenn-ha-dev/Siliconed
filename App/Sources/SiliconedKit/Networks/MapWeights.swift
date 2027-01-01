import Foundation
import SiliCore

// **A publisher's int8 safetensors is read as it is published** (ComfyUI's convention, the same at Comfy-Org and
// Bedovyy): `<module>.weight` I8 `[out, in]`, its scales a row in `<module>.weight_scale` F32 `[out, 1]`, and what
// they mean in `<module>.comfy_quant`, a JSON text stored as bytes — `{"format": "int8_tensorwise", "convrot": true,
// "convrot_groupsize": 256}`. ComfyUI's « fp8 scaled » is read too, in bf16: `<module>.weight` F8_E4M3, its one scale
// in `<module>.weight_scale`, `{"format": "float8_e4m3fn"}` (the engine's `SafeTensors` widens it). A 4-bit format is named
// (`CodeNotes`), its shapes those of the matrices its codes stand for, and computed as int8 is (`SafeTensors.coded`), codes at a
// scale a group too (`SafeTensors.Grouped`).
// Any other format is refused: codes read as another quantization give a plausible, wrong weight.

/// **A map's tensors, by the names a family gives them**: a safetensors, or the shards behind an index. Names and shapes
/// only — what an import is recognized by (`ModelImport`, `LoRAFile`); the values are the engine's to read.
package final class MapWeights {
    package let path: String
    private let file: SafeTensors
    private let notes: CodeNotes
    /// A vision model's language half, its tower in another file (`LlamaNames`).
    package let towerApart: Bool

    /// What a DiT's tensors may lie under: nothing in most publishers' files, a checkpoint's prefix in ComfyUI's,
    /// `net.` in Cosmos-Predict2's own files (Anima's base and what is trained from it).
    package static let checkpointPrefixes = ["model.diffusion_model.", "diffusion_model.", "net."]

    /// **The prefix `file` keeps a DiT's tensors under**: "" when none, else the first of `checkpointPrefixes` under which
    /// `marker`, a key of that DiT alone, lies, whole, under its `other` name or in its `parts`; nil when it lies under none.
    package static func checkpointPrefix(of file: SafeTensors, marker: String, other: String? = nil, parts: [String] = []) -> String? {
        ([""] + checkpointPrefixes).first { prefix in
            file.tensors[prefix + marker] != nil || other.map { file.tensors[prefix + $0] != nil } == true || !parts.isEmpty && parts.allSatisfy { file.tensors[prefix + $0] != nil }
        }
    }

    /// **A DiT's file read under its prefix** (`checkpointPrefix`, `SafeTensors(_:under:)`): its tensors by the names the
    /// family gives them, whether a publisher's file or a whole checkpoint keeps them. `marker` under no prefix: not the
    /// family's DiT. `parts`: those of the graph's fused matrices, joined where the file keeps them apart
    /// (`PublishedGraph.partNames`). `names`: the module's own names, to the graph's (`PublishedGraph.moduleNames`).
    package static func dit(_ path: String, marker: String, names: [String: String] = [:], parts: [String: [String]] = [:]) throws -> SafeTensors {
        let other = names.first { $0.value == marker }?.key
        guard let prefix = checkpointPrefix(of: try SafeTensors(path), marker: marker, other: other, parts: parts[marker] ?? []) else { throw EngineError.corruptMap(file: path) }
        return try .coded(path, under: prefix, renaming: names, joining: parts)
    }

    /// The same, `marker` a product of the graph `program`: what a render opens.
    package static func dit(_ path: String, marker: String, of program: String) throws -> SafeTensors {
        try dit(path, marker: marker, names: PublishedGraph.moduleNames(program), parts: PublishedGraph.partNames(program))
    }

    /// The prefixes a key is also looked up under, or without (none: the file is read as it is).
    private let prefixes: [String]

    /// **A DiT's file**: each tensor found by the name the family gives it, whether the file keeps it under that name,
    /// under a checkpoint's prefix, or without the prefix the publisher's own file carries.
    package convenience init(dit path: String) throws { try self.init(path, under: Self.checkpointPrefixes) }

    package init(_ path: String, under prefixes: [String] = []) throws {
        self.path = path
        self.prefixes = prefixes
        let paths = Self.files(path).filter { !$0.hasSuffix(".index.json") }
        if path.hasSuffix(".index.json"), paths.isEmpty { throw ProgramError("\(path): an index that names no shard") }
        file = try SafeTensors(shards: paths, renaming: LlamaNames.renaming(paths))
        towerApart = LlamaNames.apartFromItsTower(paths)
        notes = CodeNotes(paths)
        // An fp8 left as it lies (`SafeTensors`): a scale a row, which no stage reads.
        if let k = file.tensors.first(where: { $0.value.dtype == "F8_E4M3" })?.key { throw ProgramError("\(path): \(k) is in fp8 at several scales, which this app does not read") }
        for key in keys where key.hasSuffix(".comfy_quant") {
            guard file.tensors[key]?.dtype == "U8",
                  let said = try? JSONSerialization.jsonObject(with: Data(file.bytes(key))) as? [String: Any],
                  let format = said["format"] as? String else {
                throw ProgramError("\(path): \(key) is not an int8, fp8 or int4 quantization this app reads")
            }
            guard CodeNotes.read.contains(format) else {
                throw ProgramError("\(path): \(key) says « \(format) », a quantization this app does not read")
            }
            guard SafeTensors.rotation(said) ?? 1 > 0 else { throw ProgramError("\(path): \(key) rotates by no group") }
        }
    }

    /// **The files a map is made of**: itself, and behind a shards' index (`….index.json`) each shard it names, beside
    /// it. What weighs, moves or is checked as one map.
    package static func files(_ path: String) -> [String] {
        guard path.hasSuffix(".index.json"), let data = FileManager.default.contents(atPath: path),
              let map = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["weight_map"] as? [String: String] else {
            return [path]
        }
        let folder = (path as NSString).deletingLastPathComponent
        return [path] + Set(map.values).sorted().map { (folder as NSString).appendingPathComponent($0) }
    }

    package var keys: [String] { Array(file.tensors.keys) }
    /// The file's own key for `key`: itself, else without the prefix it carries, else under one.
    private func fileKey(_ key: String) -> String {
        if prefixes.isEmpty || file.tensors[key] != nil { return key }
        let bare = prefixes.first(where: key.hasPrefix).map { String(key.dropFirst($0.count)) } ?? key
        return ([bare] + prefixes.map { $0 + bare }).first { file.tensors[$0] != nil } ?? key
    }
    /// The shape of the matrix `key` stands for: the file's, but for 4-bit codes (`CodeNotes.whole`).
    package func shape(_ key: String) -> [Int]? { ownShape(fileKey(key)) }
    /// The same under the file's own name `key`, no prefix looked for: a text encoder's or a VAE's.
    package func ownShape(_ key: String) -> [Int]? { file.tensors[key].map { notes.whole(key, $0.shape) } }

    /// **A tensor's values in f32**, from f32, bf16 or f16 (exact): a LoRA's factors, as its trainer stored them. `nil`
    /// for another element.
    package func floats(_ key: String) -> [Float]? {
        let k = fileKey(key)
        if case .f8? = file.tensors[k]?.stored { return nil }
        return try? file.floats(k)
    }

    /// `scale` times the tensor `key`, to add to another file's (`SafeTensors.adding`).
    package func addition(_ key: String, scale: Float) -> SafeTensors.Addition { .init(file, fileKey(key), scale: scale) }

    /// Whether `floats` reads `key`: f32, bf16 or f16.
    package func reads(_ key: String) -> Bool {
        guard let t = file.tensors[fileKey(key)], ["F32", "BF16"].contains(t.dtype) else { return false }
        if case .f8 = t.stored { return false }
        return true
    }

    /// A scalar's value, whatever float it is stored in (a LoRA's `alpha`: f32, bf16 or f16 by the trainer).
    package func value(_ key: String) -> Double? {
        let k = fileKey(key)
        guard let t = file.tensors[k], t.shape.reduce(1, *) == 1 else { return nil }
        guard t.dtype == "F64" else { return floats(key)?.first.map(Double.init) }
        return (try? file.bytes(k))?.withUnsafeBytes { $0.loadUnaligned(as: Double.self) }
    }
}

/// A translation that cannot be written against what it was given (a weight missing from a map, an unknown layout).
package struct ProgramError: Error, CustomStringConvertible {
    package let description: String
    package init(_ description: String) { self.description = description }
}
