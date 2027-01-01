import Foundation
import Metal
import Testing
@testable import SiliCore

/// **A matrix a file keeps in parts** (`SafeTensors(_:joining:)`), read as the whole its client asks: their rows one after
/// the other, their scales and their note with them.
@Suite struct JoinedTensors {
    private func file(_ tensors: [(String, String, [Int], [UInt8])], layers: String? = nil) throws -> String {
        var header: [String: Any] = [:], data = Data()
        for (name, dtype, shape, bytes) in tensors {
            header[name] = ["dtype": dtype, "shape": shape, "data_offsets": [data.count, data.count + bytes.count]]
            data.append(contentsOf: bytes)
        }
        if let layers { header["__metadata__"] = ["_quantization_metadata": #"{"layers": \#(layers)}"#] }
        let json = try JSONSerialization.data(withJSONObject: header)
        let path = FileManager.default.temporaryDirectory.appendingPathComponent("joined-\(UUID()).safetensors").path
        try (withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json + data).write(to: URL(fileURLWithPath: path))
        return path
    }
    private func floats(_ values: [Float]) -> [UInt8] { values.withUnsafeBytes { Array($0) } }
    private func halves(_ values: [Float16]) -> [UInt8] { values.withUnsafeBytes { Array($0) } }
    private func bytes(_ f: SafeTensors, _ name: String, at: Int = 0, count: Int? = nil) throws -> [UInt8] {
        let t = try #require(f.tensors[name]), n = count ?? t.end - t.start - at
        var out = [UInt8](repeating: 0, count: n)
        try out.withUnsafeMutableBytes { try f.read(t, at: at, count: n, into: $0.baseAddress!) }
        return out
    }
    private let joining = ["qkv.weight": ["q.weight", "k.weight", "v.weight"]]

    /// Each part as it is stored (here f16 beside f32), any range of the whole, across two parts too; the file reopened reads the same.
    @Test func thePartsAreReadAsTheWhole() throws {
        let path = try file([("v.weight", "F32", [1, 2], floats([7, 8])), ("q.weight", "F32", [1, 2], floats([1, 2])), ("k.weight", "F16", [2, 2], halves([3, 4, 5, 6]))])
        defer { try? FileManager.default.removeItem(atPath: path) }
        let f = try SafeTensors(path, joining: joining), whole: [Float] = [1, 2, 3, 4, 5, 6, 7, 8]
        #expect(f.tensors["qkv.weight"]?.shape == [4, 2] && f.tensors["qkv.weight"]?.dtype == "F32")
        for f in [f, try f.reopened(uncached: true)] {
            #expect(try f.floats("qkv.weight") == whole)
            for from in 0..<8 { for to in (from + 1)...8 { #expect(try bytes(f, "qkv.weight", at: 4 * from, count: 4 * (to - from)) == floats(Array(whole[from..<to]))) } }
            #expect(try f.rows("qkv.weight", [3, 0]).values == [7, 8, 1, 2])
        }
        #expect(try f.identity != SafeTensors(path).identity && f.identity == f.reopened(uncached: true).identity)
    }

    /// Codes in 4 bits, two a byte, widened part by part; a scale a row, and the note every part gives.
    @Test func theirCodesKeepTheirScalesAndTheirNote() throws {
        let note = #"{"format": "convrot_w4a4", "convrot_groupsize": 256}"#
        let parts: [(String, String, [Int], [UInt8])] = [("q.weight", "I8", [1, 1], [0x21]), ("k.weight", "I8", [1, 1], [0xF3]), ("v.weight", "I8", [1, 1], [0x54])]
        let scales = [("q.weight_scale", "F32", [1], floats([2])), ("k.weight_scale", "F32", [1], floats([3])), ("v.weight_scale", "F32", [1], floats([4]))]
        let path = try file(parts + scales, layers: "{\"q\": \(note), \"k\": \(note), \"v\": \(note)}")
        let torn = try file(parts + scales, layers: "{\"q\": \(note), \"k\": \(note), \"v\": {\"format\": \"int4_tensorwise\"}}")
        defer { for p in [path, torn] { try? FileManager.default.removeItem(atPath: p) } }
        let halved = SafeTensors.Unfolding(fourBit: ["q.weight", "k.weight", "v.weight"], values: false)
        let f = try SafeTensors(path, unfolding: halved, joining: joining)
        #expect(f.tensors["qkv.weight"]?.dtype == "I8" && f.tensors["qkv.weight"]?.shape == [3, 2])
        #expect(try bytes(f, "qkv.weight").map { Int8(bitPattern: $0) } == [1, 2, 3, -1, 4, 5])
        #expect(try f.floats("qkv.weight_scale") == [2, 3, 4])
        #expect(try Weights.scales("qkv", in: f, out: 3).shape == [3])
        #expect(try f.convrot("qkv"))
        #expect(throws: (any Error).self) { try SafeTensors(torn, unfolding: halved, joining: joining).convrot("qkv") }
    }

    /// Nothing is joined where the file holds the whole, lacks a part, or its parts do not go together.
    @Test func whatIsNoWholeStaysApart() throws {
        let q = ("q.weight", "F32", [1, 2], floats([1, 2])), k = ("k.weight", "F32", [1, 2], floats([3, 4])), v = ("v.weight", "F32", [1, 2], floats([5, 6]))
        let cases: [([(String, String, [Int], [UInt8])], [Float]?)] = [
            ([q, k, v, ("qkv.weight", "F32", [1, 2], floats([9, 9]))], [9, 9]), ([q, k], nil), ([q, k, ("v.weight", "F32", [2, 1], floats([5, 6]))], nil),
            ([q, k, ("v.weight", "BF16", [1, 2], [0, 0, 0, 0])], nil)]
        for (tensors, whole) in cases {
            let path = try file(tensors)
            defer { try? FileManager.default.removeItem(atPath: path) }
            let f = try SafeTensors(path, joining: joining)
            #expect(try f.tensors["qkv.weight"].map { _ in try f.floats("qkv.weight") } == whole)
            #expect(try f.identity == SafeTensors(path).identity)
        }
    }

    /// Narrow parts (f16 here, one of a width no tile divides) laid in the arena in 16 bits, transposed or not: what the same matrix kept whole gives.
    @Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil)) func narrowPartsAreLaidAsTheWhole() async throws {
        for width in [16, 10] {
            let values = (0..<8 * width).map { Float16($0 * 37 % 101) / 7 - 5 }, row = { (a: Int, b: Int) in self.halves(Array(values[a * width..<b * width])) }
            let whole = try file([("qkv.weight", "F16", [8, width], halves(values))])
            let apart = try file([("v.weight", "F16", [2, width], row(6, 8)), ("q.weight", "F16", [4, width], row(0, 4)), ("k.weight", "F16", [2, width], row(4, 6))])
            defer { for p in [whole, apart] { try? FileManager.default.removeItem(atPath: p) } }
            let entries: [Weights.Entry] = [("b", "qkv.weight", .bfloatTransposed), ("h", "qkv.weight", .halfTransposed), ("l", "qkv.weight", .bfloat16)]
            func laid(_ f: SafeTensors) async throws -> [String: [UInt8]] {
                let arena = try Arena(MTLCreateSystemDefaultDevice()!, bytes: try Weights.size(entries, in: f)), slots = try Weights.layout(entries, in: f)
                let placed = try await Weights.load(entries, from: f, into: arena)
                return Dictionary(uniqueKeysWithValues: slots.map { ($0.name, Array(UnsafeRawBufferPointer(start: arena.pointer(placed[$0.name]!.offset), count: $0.bytes))) })
            }
            #expect(try await laid(SafeTensors(apart, joining: joining)) == laid(SafeTensors(whole)), "\(width)")
        }
    }
}
