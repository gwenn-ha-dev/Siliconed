import Foundation
import Testing
@testable import SiliCore

/// **A file that names its tensors otherwise** (`SafeTensors(_:renaming:)`), read by the names asked.
@Suite struct RenamedTensors {
    /// A file of `tensors` (dtype, shape, bytes), its metadata's `layers` if any.
    private func file(_ tensors: [(String, String, [Int], [UInt8])], layers: String? = nil) throws -> String {
        var header: [String: Any] = [:], data = Data()
        for (name, dtype, shape, bytes) in tensors {
            header[name] = ["dtype": dtype, "shape": shape, "data_offsets": [data.count, data.count + bytes.count]]
            data.append(contentsOf: bytes)
        }
        if let layers { header["__metadata__"] = ["_quantization_metadata": #"{"layers": \#(layers)}"#] }
        let json = try JSONSerialization.data(withJSONObject: header)
        let path = FileManager.default.temporaryDirectory.appendingPathComponent("renamed-\(UUID()).safetensors").path
        try (withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json + data).write(to: URL(fileURLWithPath: path))
        return path
    }

    private func floats(_ values: [Float]) -> [UInt8] { values.withUnsafeBytes { Array($0) } }

    private func read(_ f: SafeTensors, _ name: String) throws -> [Float] {
        let t = try f.real(name)
        var out = [Float](repeating: 0, count: t.shape.reduce(1, *))
        try out.withUnsafeMutableBytes { try f.read(t, into: $0.baseAddress!) }
        return out
    }

    private let renaming = ["their.a.weight": "a.weight", "their.b": "b"]

    @Test func aRenamedFileIsReadAsTheOriginal() throws {
        let a: [Float] = [1, 2, 3, 4], b: [Float] = [5, 6]
        let original = try file([("a.weight", "F32", [2, 2], floats(a)), ("b", "F32", [2], floats(b))])
        let other = try file([("their.a.weight", "F32", [2, 2], floats(a)), ("their.b", "F32", [2], floats(b)), ("c", "F32", [2], floats(b))])
        defer { for p in [original, other] { try? FileManager.default.removeItem(atPath: p) } }
        let read0 = try SafeTensors(original), renamed = try SafeTensors(other, renaming: renaming)
        #expect(Set(renamed.tensors.keys) == ["a.weight", "b", "c"], "a tensor no entry names keeps its own")
        for f in [renamed, try renamed.reopened(uncached: true)] {
            for name in ["a.weight", "b"] { #expect(try read(f, name) == read(read0, name)) }
            #expect(f.identity == renamed.identity)
        }
        #expect(try renamed.identity != SafeTensors(other).identity, "the same file under other names is another to what is kept")
    }

    @Test func aFileThatHoldsTheNamesIsReadByThem() throws {
        let path = try file([("a.weight", "F32", [2], floats([1, 2])), ("their.a.weight", "F32", [2], floats([3, 4])), ("b", "F32", [1], floats([5]))])
        defer { try? FileManager.default.removeItem(atPath: path) }
        let f = try SafeTensors(path, renaming: renaming)
        #expect(Set(f.tensors.keys) == ["a.weight", "their.a.weight", "b"])
        #expect(try read(f, "a.weight") == [1, 2])
        #expect(try f.identity == SafeTensors(path).identity)
    }

    /// Codes are unfolded with their scales under the file's names, the values asked by the new one; the module's note
    /// follows it.
    @Test func renamedCodesAreUnfolded() throws {
        let path = try file([("their.a.weight", "I8", [2, 2], [1, 2, 3, 255]), ("their.a.weight_scale", "F32", [2], floats([2, 10]))],
                            layers: #"{"their.a": {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}}"#)
        defer { try? FileManager.default.removeItem(atPath: path) }
        let f = try SafeTensors(path, unfolding: SafeTensors.Unfolding(), renaming: renaming)
        #expect(try read(f, "a.weight") == [2, 4, 30, -10])
        #expect(try f.convrot("a"), "the note under the new name")
    }

    /// Codes left as codes, under a checkpoint's prefix: their scales and their note go with them, by the names asked.
    @Test func renamedCodesKeepTheirScalesAndTheirNote() throws {
        let path = try file([("all.their.a.weight", "I8", [2, 2], [1, 2, 3, 255]), ("all.their.a.weight_scale", "F32", [2], floats([2, 10]))],
                            layers: #"{"all.their.a": {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}}"#)
        defer { try? FileManager.default.removeItem(atPath: path) }
        let f = try SafeTensors(path, under: "all.", renaming: renaming)
        #expect(try f.tensors["a.weight"]?.dtype == "I8" && read(f, "a.weight_scale") == [2, 10] && f.convrot("a"))
        #expect(f.tensors.keys.allSatisfy { !$0.hasPrefix("their") })
    }

    /// ComfyUI's first scaled fp8: the scale of `<module>.weight` in `<module>.scale_weight`.
    @Test func anFp8ReadsItsScaleUnderItsFirstName() throws {
        // 0x38 is 1 in E4M3, 0x40 is 2.
        let path = try file([("a.weight", "F8_E4M3", [1, 2], [0x38, 0x40]), ("a.scale_weight", "F32", [], floats([0.25])),
                             ("scaled_fp8", "F8_E4M3", [0], [])])
        defer { try? FileManager.default.removeItem(atPath: path) }
        #expect(try read(try SafeTensors(path), "a.weight") == [0.25, 0.5])
    }

    /// SDNQ's scales, `<module>.scale`, go with their codes too, renamed and joined.
    @Test func scalesUnderSDNQsNameFollow() throws {
        let path = try file([("their.a.weight", "I8", [2, 2], [1, 2, 3, 4]), ("their.a.scale", "F32", [2], floats([2, 10])),
                             ("their.c.weight", "I8", [1, 2], [5, 6]), ("their.c.scale", "F32", [1], floats([7]))])
        defer { try? FileManager.default.removeItem(atPath: path) }
        let f = try SafeTensors(path, renaming: ["their.a.weight": "a.weight", "their.c.weight": "c.weight"], joining: ["ac.weight": ["a.weight", "c.weight"]])
        #expect(try read(f, "a.scale") == [2, 10] && f.bytes("ac.weight") == [1, 2, 3, 4, 5, 6] && f.floats("ac.weight_scale") == [2, 10, 7])
    }
}
