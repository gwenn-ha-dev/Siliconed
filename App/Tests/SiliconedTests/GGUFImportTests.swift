import XCTest
import SiliCore
@testable import SiliconedKit

/// **A GGUF brought by the user**: recognized as a safetensors is, copied under its own name, its format said by its bits, and
/// each of its stacks of blocks computed one way, by what holds most of its values. The files are names, shapes and a hole.
final class GGUFImportTests: XCTestCase {
    private var root: URL!
    private var library: Library { Library(root: root.appendingPathComponent("library")) }

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-gguf-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }
    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: root) }

    private static let types: [String: (number: UInt32, values: Int, bytes: Int)] = [
        "F32": (0, 1, 4), "Q8_0": (8, 32, 34), "Q4_K": (12, 256, 144), "Q5_K": (13, 256, 176), "Q6_K": (14, 256, 210)]

    /// `tensors`, each matrix whose rows are whole blocks in the type `type` says, the others in f32.
    private func file(_ name: String, _ tensors: [String: [Int]], said: [String: String] = [:], _ type: (String) -> String) throws -> String {
        func le<T: FixedWidthInteger>(_ v: T) -> Data { withUnsafeBytes(of: v.littleEndian) { Data($0) } }
        var head = Data("GGUF".utf8) + le(UInt32(3)) + le(UInt64(tensors.count)) + le(UInt64(said.count)), offset = 0
        for (key, value) in said { for s in [key, value] { if s == value { head += le(UInt32(8)) }; head += le(UInt64(s.utf8.count)) + Data(s.utf8) } }
        for (key, shape) in tensors.sorted(by: { $0.key < $1.key }) {
            let matrix = shape.count == 2 && shape[1] % 256 == 0, t = Self.types[matrix ? type(key) : "F32"]!
            head += le(UInt64(key.utf8.count)) + Data(key.utf8) + le(UInt32(shape.count))
            for d in shape.reversed() { head += le(UInt64(d)) }
            head += le(t.number) + le(UInt64(offset))
            offset = (offset + shape.reduce(1, *) / t.values * t.bytes + 31) / 32 * 32
        }
        let base = (head.count + 31) / 32 * 32, path = root.appendingPathComponent(name).path
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        try head.write(to: URL(fileURLWithPath: path))
        XCTAssertEqual(truncate(path, off_t(base + offset)), 0)
        return path
    }

    func testAModelInFourBitsIsReadAsInt8AndAboveUnfolded() async throws {
        let f = Family.zImage, dit = ModelImport.tensors(of: f), marker = try XCTUnwrap(f.traits.manifest.dit?.codes)
        let layer = { (key: String) in key.hasPrefix("layers.") ? Int(key.split(separator: ".")[1]) : nil }
        let edge = try XCTUnwrap(dit.first { $0.value.count == 2 && $0.value[1] % 256 == 0 && layer($0.key) == nil && !$0.key.contains("refiner") }?.key)
        func read(_ name: String, _ type: (String) -> String) throws -> (format: WeightFormat?, file: SafeTensors) {
            let path = try file(name, dit, type)
            return (WeightFormat.read(at: path), try MapWeights.dit(path, marker: marker))
        }
        let four = try read("four.gguf") { _ in "Q4_K" }
        XCTAssertEqual(four.format, .q4)
        XCTAssertTrue(Arithmetic.codes(four.file, marker: marker))
        XCTAssertTrue(try four.file.convrot(String(marker.dropLast(".weight".count))))
        XCTAssertEqual(try four.file.tensor(edge, "F32", dit[edge]).shape, dit[edge], "an edge unfolds")
        let six = try read("six.gguf") { _ in "Q6_K" }
        XCTAssertEqual(six.format, .q6)
        XCTAssertFalse(Arithmetic.codes(six.file, marker: marker))
        XCTAssertFalse(six.file.tensors.values.contains { $0.dtype == "I8" })
        // Mixed from a layer to the next, and within one: the stack goes the way of most.
        let most = try read("most.gguf") { layer($0).map { $0 % 3 == 0 ? "Q6_K" : "Q4_K" } ?? "Q8_0" }
        XCTAssertEqual(most.format, .q4)
        for key in dit.keys where layer(key) != nil && dit[key]!.count == 2 && dit[key]![1] % 256 == 0 { XCTAssertEqual(most.file.tensors[key]?.dtype, "I8", key) }
        XCTAssertFalse(most.file.tensors.contains { layer($0.key) == nil && $0.value.dtype == "I8" })
        let within = try read("within.gguf") { layer($0) == nil ? "Q8_0" : $0.contains("w1") ? "Q5_K" : "Q4_K" }
        for part in ["w1", "w2", "w3"] { XCTAssertEqual(within.file.tensors["layers.3.feed_forward.\(part).weight"]?.dtype, "I8", part) }
        let few = try read("few.gguf") { layer($0).map { $0 % 3 == 0 ? "Q4_K" : "Q6_K" } ?? "Q8_0" }
        XCTAssertEqual(few.format, .q6)
        XCTAssertFalse(few.file.tensors.values.contains { $0.dtype == "I8" })
    }

    /// **A text encoder under llama.cpp's names** (`LlamaNames`) is its family's, by its architecture where two share every
    /// shape, and opens under the names its graphs read; without the vision tower a family reads, it is that family's too, after those that
    /// read no tower (Ideogram 4.6 before Qwen-Image 2.1), and takes the tower of an encoder there: none there, it is refused
    /// by what to install.
    func testATextEncoderUnderLlamaCppsNamesIsRead() async throws {
        let table = ["embed_tokens": "token_embd", "norm": "output_norm", "lm_head": "output", "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm",
                     "q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output", "q_norm": "attn_q_norm", "k_norm": "attn_k_norm",
                     "gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"]
        func llama(_ key: String) throws -> String {
            let parts = key.split(separator: ".").map(String.init), layer = parts.first { Int($0) != nil }.map { "blk.\($0)." } ?? ""
            return layer + (try XCTUnwrap(table[parts[parts.count - 2]], key)) + "." + parts.last!
        }
        for (family, architecture) in [(Family.zImage, "qwen3"), (.anima, "qwen3"), (.krea2, "qwen3vl")] {
            let text = ModelImport.tensors(of: family, .text), named = Dictionary(uniqueKeysWithValues: try text.map { (try llama($0.key), $0.value) })
            XCTAssertEqual(named.count, text.count)
            let path = try file("\(family.rawValue).gguf", named, said: ["general.architecture": architecture]) { _ in "Q4_K" }
            let (kind, taken) = try await ModelImport.recognize(path)
            XCTAssertEqual([kind.rawValue, taken.rawValue], [ModelImport.Kind.text.rawValue, family.rawValue])
            let read = try SafeTensors.coded(path)
            for (key, shape) in text { XCTAssertEqual(read.tensors[key]?.shape, shape, key) }
            XCTAssertEqual(read.tensors["model.layers.0.mlp.up_proj.weight"]?.dtype, "I8")
            XCTAssertNoThrow(try read.floats("model.layers.0.self_attn.q_norm.weight"))
            XCTAssertNoThrow(try read.floats("model.layers.0.self_attn.k_proj.weight_scale"), "scales found from the codes under their new name")
            for other in ["qwen35", "llama"] {
                let path = try file("\(other).gguf", named, said: ["general.architecture": other]) { _ in "Q4_K" }
                do { _ = try await ModelImport.recognize(path); XCTFail(other) } catch {}
            }
        }
        let bare = ModelImport.tensors(of: .ideogram46, .text)
        let eight = try file("eight.gguf", Dictionary(uniqueKeysWithValues: try bare.map { (try llama($0.key), $0.value) }), said: ["general.architecture": "qwen3vl"]) { _ in "Q4_K" }
        let (_, taken) = try await ModelImport.recognize(eight)
        XCTAssertEqual(taken, .ideogram46)
        let towered = ModelImport.tensors(of: .h3Image, .text).filter { !$0.key.contains("visual") }
        let half = try file("half.gguf", Dictionary(uniqueKeysWithValues: try towered.map { (try llama($0.key), $0.value) }), said: ["general.architecture": "qwen3vl"]) { _ in "Q4_K" }
        let (_, first) = try await ModelImport.recognize(half)
        XCTAssertEqual(first, .h3Image)
        do { _ = try await ModelImport.importFile(half, in: library); XCTFail("read without its tower") } catch {
            XCTAssertEqual(error, .importNeedsTower(file: "half.gguf", model: ModelCard.of(.h3Image).id))
        }
        XCTAssertTrue(library.importedWeights().isEmpty)

        // Beside an encoder that has one: its own words, the other's eyes.
        let whole = try await ModelImport.importFile(try file("whole.gguf", ModelImport.tensors(of: .h3Image, .text)) { _ in "Q8_0" }, in: library)
        let outcome = try await ModelImport.importFile(half, in: library)
        XCTAssertEqual([outcome.families, outcome.borrowing], [[.h3Image, .h3], [.h3Image, .h3]])
        let (own, borrowed) = (try XCTUnwrap(whole.weights?.place), try XCTUnwrap(outcome.weights?.place))
        XCTAssertEqual(library.weights(.of(.h3Image), .text), own, "an import changes no render")
        XCTAssertEqual(Set(library.present(.of(.h3), .text).map(\.place)), [own, borrowed])
        XCTAssertEqual([try library.tower(.h3Image, beside: borrowed), try library.tower(.h3Image, beside: own)], [own, own])
        // The other gone, the half renders no more, and is listed still.
        try ModelImport.remove(try XCTUnwrap(library.importedWeights().first { $0.place == own }), in: library)
        XCTAssertTrue(library.present(.of(.h3Image), .text).isEmpty)
        XCTAssertEqual(library.importedWeights().map(\.place), [borrowed])
        XCTAssertThrowsError(try library.tower(.h3Image, beside: borrowed))

        // One of the families reads no tower: imported for it alone.
        let alone = try await ModelImport.importFile(eight, in: library)
        XCTAssertEqual([alone.families, alone.borrowing], [[.ideogram46], []])
    }

    /// Kept as it came, `.gguf` and all; beside a safetensors of its name, under another; removed by its identifier.
    func testAGGUFIsKeptUnderItsOwnName() async throws {
        let text = ModelImport.tensors(of: .zImage, .text), path = try file("a/qwen.gguf", text) { _ in "Q5_K" }
        let (kind, family) = try await ModelImport.recognize(path)
        XCTAssertEqual([kind.rawValue, family.rawValue], [ModelImport.Kind.text.rawValue, Family.zImage.rawValue])
        _ = try await ModelImport.importFile(path, in: library)
        let listed = try XCTUnwrap(library.importedWeights().first)
        XCTAssertEqual([listed.id, listed.place], ["z-image/text/qwen", "importes/z-image/text/qwen.gguf"])
        XCTAssertEqual(listed.format, .q5)
        XCTAssertTrue(FileManager.default.contentsEqual(atPath: path, andPath: library.map(listed.place)))
        _ = try await ModelImport.importFile(try file("b/qwen.gguf", text) { _ in "Q8_0" }, in: library)
        XCTAssertEqual(Set(library.importedWeights().map(\.id)), ["z-image/text/qwen", "z-image/text/qwen-q8"])
        XCTAssertEqual(WeightsFile(component: .text, place: listed.place, format: .q5).stem, "qwen")
        XCTAssertEqual(WeightsFile.parse("qwen.gguf:q5")?.format, .q5)
        try ModelImport.remove(listed, in: library)
        XCTAssertEqual(library.importedWeights().map(\.id), ["z-image/text/qwen-q8"])
    }
}
