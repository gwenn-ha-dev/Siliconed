import Foundation
import Testing
@testable import SiliCore

/// **NVFP4** (`NVFP4`) read as comfy-kitchen dequantizes it, its groups' scales in cuBLAS's tiles.
@Suite struct NVFP4Codes {
    private typealias Entry = (String, String, [Int], [UInt8])
    private func file(_ tensors: [Entry]) throws -> String {
        var header: [String: Any] = [:], data = Data()
        for (name, dtype, shape, bytes) in tensors {
            header[name] = ["dtype": dtype, "shape": shape, "data_offsets": [data.count, data.count + bytes.count]]
            data.append(contentsOf: bytes)
        }
        let json = try JSONSerialization.data(withJSONObject: header)
        let path = FileManager.default.temporaryDirectory.appendingPathComponent("nvfp4-\(UUID()).safetensors").path
        try (withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json + data).write(to: URL(fileURLWithPath: path))
        return path
    }

    private func tensors(_ rows: Int, _ width: Int, _ k: String = "a.weight") -> [Entry] {
        let (r, g) = ((rows + 127) / 128 * 128, (width / 16 + 3) / 4 * 4)
        return [(k, "U8", [rows, width / 2], (0..<rows * width / 2).map { UInt8(($0 * 73 + $0 / 7 * 31 + $0 / 256 * 17 + 11) & 255) }),
                (k + "_scale", "F8_E4M3", [r, g], (0..<r * g).map { UInt8(($0 * 29 + $0 / 5 * 7) % 0x4f + 0x30) }),
                (k + "_scale_2", "F32", [], withUnsafeBytes(of: Float(0.0078125)) { Array($0) })]
    }

    /// The same bytes through comfy-kitchen's `from_blocked`, `unpack_uint4` and table, in f32: the FNV-1a of the result. Rows
    /// and groups short of a tile, past one, and whole ones.
    @Test(arguments: [(3, 256, 0xe20c05590c04fc4b as UInt64), (130, 320, 0x21ed744221ea3432), (256, 512, 0x218c595fe0c3756d)])
    func theyAreComfyUIsValues(_ rows: Int, _ width: Int, _ known: UInt64) async throws {
        let path = try file(tensors(rows, width))
        defer { try? FileManager.default.removeItem(atPath: path) }
        let f = try SafeTensors(path), t = try #require(f.tensors["a.weight"]), n = rows * width
        #expect(t.shape == [rows, width] && t.dtype == "F32")
        #expect(f.tensors.count == 1, "what the codes read beside them is no tensor of its own")
        let all = try f.floats("a.weight")
        #expect(all.withUnsafeBytes { $0.reduce(0xcbf2_9ce4_8422_2325) { ($0 ^ UInt64($1)) &* 0x100_0000_01b3 } } == known)
        for (first, count) in [(0, 1), (5, 0), (width - 1, 2), (width + 7, n / 2), (n - 1, 1)] {
            var part = [Float](repeating: 99, count: count + 1)
            try part.withUnsafeMutableBytes { try f.read(t, at: 4 * first, count: 4 * count, into: $0.baseAddress!) }
            #expect(part == all[first..<first + count] + [99], "from \(first), \(count)")
        }
        // Into their 16 bits, as they lie and turned: each value of `all` rounded once.
        let staging = UnsafeMutableRawPointer.allocate(byteCount: 4 * n, alignment: 64), to = UnsafeMutablePointer<UInt16>.allocate(capacity: n)
        defer { staging.deallocate(); to.deallocate() }
        for transposed in [false, true] {
            #expect(try await Weights.narrow(t, of: f, transposed: transposed, into: to, staging: staging, .bf16))
            let wrong = (0..<n).count { to[transposed ? $0 % width * rows + $0 / width : $0] != BFloat16Bits.rounded(all[$0]) }
            #expect(wrong == 0, "transposed \(transposed)")
        }
    }

    /// A row turned and quantized a value at a time, as `Requantized` defines it: the bits its sixteens must give.
    private func oneByOne(_ row: [Float]) -> (codes: [Int8], scale: Float) {
        var x = row
        for g in stride(from: 0, to: x.count, by: 256) {
            for step in [1, 4, 16, 64] {
                for i in g..<g + 256 where (i - g) / step % 4 == 0 {
                    let (a, b, c, d) = (x[i], x[i + step], x[i + 2 * step], x[i + 3 * step]), half = 0.5 * ((a + b) + (c + d))
                    (x[i], x[i + step], x[i + 2 * step], x[i + 3 * step]) = (half - d, half - c, half - b, half - a)
                }
            }
        }
        let scale = max(x.reduce(0) { max($0, abs($1)) } / 127, 1e-30)
        return (x.map { Int8(($0 / scale).rounded(.toNearestOrEven)) }, scale)
    }

    /// Quantized to int8 as they are read, they are what their own values quantize to, whole or in parts, each row at its scale.
    @Test func quantizedAgainTheyAreTheirValuesCodes() throws {
        let path = try file(tensors(130, 512))
        defer { try? FileManager.default.removeItem(atPath: path) }
        let f = try SafeTensors(shards: [path], unfolding: SafeTensors.Unfolding(values: false, requantized: ["a.weight"])), t = try #require(f.tensors["a.weight"])
        #expect(t.dtype == "I8" && t.shape == [130, 512] && f.tensors["a.weight_scale"]?.shape == [130])
        #expect(try f.convrot("a"))
        let values = try SafeTensors(path).floats("a.weight"), rows = (0..<130).map { oneByOne(Array(values[512 * $0..<512 * $0 + 512])) }
        let codes = rows.flatMap(\.codes), scales = rows.map(\.scale)
        let bytes = try f.bytes("a.weight")
        #expect(bytes.map { Int8(bitPattern: $0) } == codes)
        #expect(try f.floats("a.weight_scale") == scales)
        var part = [UInt8](repeating: 0, count: 40_000)
        try part.withUnsafeMutableBytes { try f.read(t, at: 700, count: 40_000, into: $0.baseAddress!) }
        #expect(part[...] == bytes[700..<40_700])
        try part.withUnsafeMutableBytes { try f.read(t, at: 127 * 512 + 9, count: 1200, into: $0.baseAddress!) }
        #expect(part[..<1200] == bytes[127 * 512 + 9..<127 * 512 + 1209], "across two lines of tiles")
    }

    /// fp8 under one scale, every code but NaN's in it: quantized as it is read, it is what its values quantize to; its own scale is not
    /// left in place of its rows'. Left to itself it unfolds.
    @Test(arguments: [".weight_scale", ".scale_weight"]) func fp8IsQuantizedAsItsValuesAre(_ name: String) throws {
        let codes = (0..<130 * 512).map { i in let c = UInt8((i * 73 + i / 7 * 31 + i / 256 * 17) & 255); return c & 0x7f == 0x7f ? 0 : c }
        let path = try file([("a.weight", "F8_E4M3", [130, 512], codes), ("a" + name, "F32", [], withUnsafeBytes(of: Float(0.0013)) { Array($0) })])
        defer { try? FileManager.default.removeItem(atPath: path) }
        #expect(try SafeTensors(path).tensors["a.weight"]?.stored == .f8(scale: 0.0013))
        let f = try SafeTensors(shards: [path], unfolding: SafeTensors.Unfolding(values: false, requantized: ["a.weight"]))
        #expect(f.tensors["a.weight"]?.dtype == "I8" && f.tensors["a.weight_scale"]?.shape == [130])
        #expect(try f.convrot("a"))
        let values = try SafeTensors(path).floats("a.weight"), rows = (0..<130).map { oneByOne(Array(values[512 * $0..<512 * $0 + 512])) }
        #expect(try f.bytes("a.weight").map { Int8(bitPattern: $0) } == rows.flatMap(\.codes))
        #expect(try f.floats("a.weight_scale") == rows.map(\.scale))
    }

    /// An fp8 at a scale a row is not quantized as one at a scale a matrix.
    @Test func fp8AtSeveralScalesIsRefused() throws {
        let path = try file([("a.weight", "F8_E4M3", [2, 256], [UInt8](repeating: 0x30, count: 512)), ("a.weight_scale", "F32", [2], [UInt8](repeating: 0, count: 8))])
        defer { try? FileManager.default.removeItem(atPath: path) }
        #expect(throws: (any Error).self) { try SafeTensors(shards: [path], unfolding: SafeTensors.Unfolding(values: false, requantized: ["a.weight"])) }
    }

    @Test func whatDoesNotHoldTogetherIsRefused() throws {
        let good = tensors(130, 320)
        for bad in [[good[0], (good[1].0, "F8_E4M3", [130, 20], [UInt8](repeating: 0x30, count: 2600)), good[2]],
                    [good[0], good[1], (good[2].0, "F32", [2], [UInt8](repeating: 0, count: 8))],
                    [good[0], good[1], (good[2].0, "F32", [], withUnsafeBytes(of: Float.nan) { Array($0) })]] as [[Entry]] {
            let path = try file(bad)
            defer { try? FileManager.default.removeItem(atPath: path) }
            #expect(throws: (any Error).self) { try SafeTensors(path) }
        }
    }
}
