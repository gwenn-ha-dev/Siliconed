import Foundation
import Testing
@testable import SiliCore

/// **Codes at a scale a group** (`SafeTensors.Grouped`) read as the int8 codes ComfyUI's own product computes with.
@Suite struct GroupedCodes {
    private func file(_ tensors: [(String, String, [Int], [UInt8])]) throws -> String {
        var header: [String: Any] = [:], data = Data()
        for (name, dtype, shape, bytes) in tensors {
            header[name] = ["dtype": dtype, "shape": shape, "data_offsets": [data.count, data.count + bytes.count]]
            data.append(contentsOf: bytes)
        }
        let json = try JSONSerialization.data(withJSONObject: header)
        let path = FileManager.default.temporaryDirectory.appendingPathComponent("grouped-\(UUID()).safetensors").path
        try (withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json + data).write(to: URL(fileURLWithPath: path))
        return path
    }
    private func floats(_ values: [Float]) -> [UInt8] { values.withUnsafeBytes { Array($0) } }

    /// `[3, 512]` codes of `bits` bits that go through every code, their scales by groups of 16 and by row, their table.
    private func tensors(_ bits: Int, _ k: String = "a.weight", scales: String = "F8_E4M3") -> [(String, String, [Int], [UInt8])] {
        let n = 3 * 512, levels = 1 << bits
        return [(k, "I8", [3, 64 * bits], (0..<n * bits / 8).map { UInt8(($0 * 73 + $0 / 7 * 31 + $0 / 256 * 17 + 11) & 255) }),
                (k + "_s_rel", scales, [3, 32], (0..<n / 16).map { UInt8(($0 * 29 + $0 / 5 * 7) % 0x4f + 0x30) }),
                (k + "_s_channel", "F32", [3], floats([2, 3, 4]))]
            + (bits <= 4 ? [(k + "_codebook", "F32", [levels], floats((0..<levels).map { Float((Double($0) - Double(levels - 1) / 2) * 2 / Double(levels) * 1.01) }))] : [])
    }

    /// comfy-kitchen 0.2.45's `_dequant_int4_grouped_to_int8` on the same bytes: the FNV-1a of its codes.
    @Test(arguments: [(3, 0xe57b8945f3c6c1e4 as UInt64), (4, 0x89600ca44b7db7e4), (5, 0x51f69b352ca0e5e4), (6, 0xd50355af20cf59e5)])
    func theyAreComfyUIsCodes(_ bits: Int, _ known: UInt64) throws {
        for scales in ["F8_E4M3", "U8"] {
            let path = try file(tensors(bits, scales: scales))
            defer { try? FileManager.default.removeItem(atPath: path) }
            let f = try SafeTensors(path)
            #expect(f.tensors["a.weight"]?.shape == [3, 512] && f.tensors["a.weight"]?.dtype == "I8")
            #expect(try f.floats("a.weight_scale") == [2, 3, 4])
            for f in [f, try f.reopened(uncached: true)] {
                let all = try f.bytes("a.weight")
                #expect(all.reduce(0xcbf2_9ce4_8422_2325) { ($0 ^ UInt64($1)) &* 0x100_0000_01b3 } == known)
                for (first, count) in [(0, 1), (5, 0), (511, 2), (100, 900), (1535, 1)] {
                    var part = [UInt8](repeating: 99, count: count + 1)
                    try part.withUnsafeMutableBytes { try f.read(f.tensors["a.weight"]!, at: first, count: count, into: $0.baseAddress!) }
                    #expect(part == all[first..<first + count] + [99], "from \(first), \(count)")
                }
            }
        }
    }

    /// In parts and under other names, as an int8 file's; their rotation said by their format's name alone.
    @Test func theyGoAsAnInt8FilesDo() throws {
        let parts = try file(tensors(4, "q.weight") + tensors(4, "k.weight")), one = try file(tensors(4))
        defer { for p in [parts, one] { try? FileManager.default.removeItem(atPath: p) } }
        let whole = try SafeTensors(parts, joining: ["qk.weight": ["q.weight", "k.weight"]]), codes = try SafeTensors(one).bytes("a.weight")
        #expect(try whole.bytes("qk.weight") == codes + codes && whole.floats("qk.weight_scale") == [2, 3, 4, 2, 3, 4])
        let renamed = try SafeTensors(one, renaming: ["a.weight": "b.weight"])
        #expect(try renamed.bytes("b.weight") == codes && renamed.floats("b.weight_scale") == [2, 3, 4])
        #expect(SafeTensors.rotation(["format": "asym_w4a8_int8", "group_size": 16]) == 256 && SafeTensors.rotation(["format": "int8_tensorwise"]) == nil)
    }

    /// What no int8 grid holds, or does not hold together, is refused at its opening.
    @Test func whatDoesNotReadIsRefused() throws {
        let good = tensors(4)
        let bad: [[(String, String, [Int], [UInt8])]] = [
            Array(good[..<2]), good + [("a.weight_correction", "F32", [32, 3], floats([Float](repeating: 0, count: 96)))],
            [good[0], ("a.weight_s_rel", "F32", [3, 32], floats([Float](repeating: 1, count: 96))), good[2]],
            [good[0], ("a.weight_s_rel", "F8_E4M3", [3, 20], [UInt8](repeating: 0x30, count: 60)), good[2]], Array(tensors(3)[..<3])]
        for t in bad {
            let path = try file(t)
            defer { try? FileManager.default.removeItem(atPath: path) }
            #expect(throws: (any Error).self) { try SafeTensors(path) }
        }
        let path = try file(good)
        defer { try? FileManager.default.removeItem(atPath: path) }
        #expect(throws: (any Error).self) { try SafeTensors(path, unfolding: .init()) }
    }
}
