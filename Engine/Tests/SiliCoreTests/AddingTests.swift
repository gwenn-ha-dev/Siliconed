import Foundation
import Testing
@testable import SiliCore

/// **What other files add to a file's tensors** (`SafeTensors.adding`): summed in f32 as they are read, whatever the file stores.
struct AddingTests {
    private func file(_ tensors: [(key: String, dtype: String, values: [Float])]) throws -> String {
        var header: [String: Any] = [:], data = Data()
        for (key, dtype, values) in tensors {
            let raw: [UInt8] = switch dtype {
            case "F32": values.withUnsafeBytes { Array($0) }
            case "BF16": values.map(BFloat16Bits.rounded).withUnsafeBytes { Array($0) }
            default: values.map { Float16($0) }.withUnsafeBytes { Array($0) }
            }
            header[key] = ["dtype": dtype, "shape": [values.count], "data_offsets": [data.count, data.count + raw.count]]
            data.append(contentsOf: raw)
        }
        let json = try JSONSerialization.data(withJSONObject: header)
        let path = FileManager.default.temporaryDirectory.appendingPathComponent("silicore-adding-\(UUID().uuidString).safetensors").path
        try (withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json + data).write(to: URL(fileURLWithPath: path))
        return path
    }

    private let base: [Float] = [1, -2, 3.140625, 0.5, 0], more: [Float] = [0.0078125, 1, -1, 0.001953125, 8]

    @Test func aTensorIsReadWithWhatIsAdded() async throws {
        let a = try file([("f32", "F32", base), ("bf16", "BF16", base), ("f16", "F16", base), ("alone", "BF16", base), ("still", "BF16", base)]), b = try file([("m", "BF16", more), ("n", "F32", more)])
        defer { unlink(a); unlink(b) }
        let plain = try SafeTensors(a), other = try SafeTensors(b)
        let added: [SafeTensors.Addition] = [.init(other, "m", scale: 0.5), .init(other, "n", scale: -2)]
        let sum = zip(base, more).map { $0 + 0.5 * $1 - 2 * $1 }
        let s = try plain.adding(["f32": added, "bf16": added, "f16": added, "still": []])
        for file in [s, try s.reopened(uncached: true)] {
            #expect(try file.floats("f32") == sum)
            #expect(try file.floats("f16") == sum)
            #expect(try file.floats("bf16") == sum)
            #expect(try file.floats("still") == base)
            #expect(try file.floats("alone") == base)
        }
        // What is named is listed alike, the rest as before; a change under bf16's step is kept.
        for key in ["f32", "bf16", "f16", "still"] { #expect(s.tensors[key]?.dtype == "F32" && s.tensors[key]?.shape == [5]) }
        #expect(s.tensors["alone"] == plain.tensors["alone"])
        #expect(try plain.adding(["bf16": [.init(other, "m", scale: 0x1p-8)]]).floats("bf16")[0] == 1 + 0x1p-15)
        #expect(try s.mapped("f32") == nil)
        // A part of it, from its middle.
        var part = [Float](repeating: 0, count: 2)
        try part.withUnsafeMutableBytes { try s.read(s.tensors["f32"]!, at: 8, count: 8, into: $0.baseAddress!) }
        #expect(part == Array(sum[2..<4]))
        // Another file for whatever keeps by it, each strength its own; and added to again, both.
        #expect(s.identity != plain.identity)
        #expect(try s.identity != plain.adding(["f32": [.init(other, "m", scale: 1)]]).identity)
        #expect(try plain.adding(["f32": [added[0]]]).adding(["f32": [added[1]]]).floats("f32") == sum)
    }

    @Test func whatCannotBeAddedIsRefused() throws {
        let a = try file([("w", "F32", base)]), b = try file([("short", "F32", [1])])
        defer { unlink(a); unlink(b) }
        let plain = try SafeTensors(a), other = try SafeTensors(b)
        #expect(throws: (any Error).self) { try plain.adding(["w": [.init(other, "short", scale: 1)]]) }
        #expect(throws: (any Error).self) { try plain.adding(["w": [.init(other, "absent", scale: 1)]]) }
        #expect(throws: (any Error).self) { try plain.adding(["x": [.init(plain, "w", scale: 1)]]) }
    }
}
