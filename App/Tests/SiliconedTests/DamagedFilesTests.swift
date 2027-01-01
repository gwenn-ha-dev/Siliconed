import XCTest
@testable import SiliCore
@testable import SiliconedKit

/// **A damaged weights file is refused, never a crash**: small files of each form the app reads, a few bytes of them changed
/// or cut off, opened by every path an import and a render take. A trap would end the test's process. `SILICONED_DAMAGES`:
/// how many of each (100 without it).
final class DamagedFilesTests: XCTestCase {
    private struct Draw { // splitmix64: the same damages at every run.
        var state: UInt64
        mutating func next(_ below: Int) -> Int {
            state &+= 0x9e37_79b9_7f4a_7c15
            var z = state
            z = (z ^ (z >> 30)) &* 0xbf58_476d_1ce4_e5b9
            z = (z ^ (z >> 27)) &* 0x94d0_49bb_1331_11eb
            return Int((z ^ (z >> 31)) % UInt64(below))
        }
    }

    private func safetensors(_ tensors: [(String, String, [Int], Int)], said: [String: Any] = [:]) throws -> Data {
        var header: [String: Any] = said, data = Data()
        for (name, dtype, shape, bytes) in tensors {
            let content = name.hasSuffix(".comfy_quant") ? Data(#"{"format":"asym_w4a8_int8","group_size":16}"#.utf8) : Data((0..<bytes).map { UInt8($0 * 37 & 127) })
            header[name] = ["dtype": dtype, "shape": name.hasSuffix(".comfy_quant") ? [content.count] : shape, "data_offsets": [data.count, data.count + content.count]]
            data += content
        }
        let json = try JSONSerialization.data(withJSONObject: header, options: .sortedKeys)
        return withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json + data
    }

    private func gguf() -> Data {
        func le<T: FixedWidthInteger>(_ v: T) -> Data { withUnsafeBytes(of: v.littleEndian) { Data($0) } }
        func text(_ s: String) -> Data { le(UInt64(s.utf8.count)) + Data(s.utf8) }
        let tensors: [(String, [Int], UInt32, Int)] = [("token_embd.weight", [2, 256], 12, 288), ("blk.0.attn_q.weight", [4, 256], 12, 576),
                                                       ("blk.1.attn_q.weight", [4, 256], 14, 840), ("blk.0.attn_norm.weight", [256], 0, 1024), ("x.weight", [4, 32], 20, 72)]
        var head = Data("GGUF".utf8) + le(UInt32(3)) + le(UInt64(tensors.count)) + le(UInt64(3)), data = Data()
        head += text("general.architecture") + le(UInt32(8)) + text("qwen3") + text("general.alignment") + le(UInt32(4)) + le(UInt32(32))
        head += text("comfy.gguf.orig_shape.x.weight") + le(UInt32(9)) + le(UInt32(5)) + le(UInt64(3)) + le(Int32(2)) + le(Int32(2)) + le(Int32(32))
        for (name, shape, type, bytes) in tensors {
            head += text(name) + le(UInt32(shape.count))
            for d in shape.reversed() { head += le(UInt64(d)) }
            head += le(type) + le(UInt64(data.count))
            data += Data((0..<bytes).map { UInt8($0 * 37 & 127) })
            data += Data(count: (32 - data.count % 32) % 32)
        }
        return head + Data(count: (32 - head.count % 32) % 32) + data
    }

    func testADamagedFileIsRefusedNotACrash() async throws {
        let n = ProcessInfo.processInfo.environment["SILICONED_DAMAGES"].flatMap(Int.init) ?? 100
        func grouped(_ k: String) -> [(String, String, [Int], Int)] {
            [(k, "I8", [3, 128], 384), (k + "_s_rel", "F8_E4M3", [3, 16], 48), (k + "_s_channel", "F32", [3], 12), (k + "_codebook", "F32", [16], 64)]
        }
        let layers = #"{"layers":{"q":{"format":"convrot_w4a4","convrot_groupsize":256},"k":{"format":"int8_tensorwise","convrot":true}}}"#
        let files = [
            try safetensors(grouped("a.weight") + [("a.comfy_quant", "U8", [0], 0), ("b.weight", "BF16", [2, 8], 32)]),
            try safetensors([("q.weight", "I8", [2, 128], 256), ("q.weight_scale", "F32", [2, 1], 8), ("k.weight", "I8", [2, 256], 512), ("k.weight_scale", "F32", [2], 8),
                             ("v.weight", "F8_E4M3", [2, 4], 8), ("v.weight_scale", "F32", [], 4)], said: ["__metadata__": ["_quantization_metadata": layers]]),
            gguf()]
        let path = FileManager.default.temporaryDirectory.appendingPathComponent("damaged-\(UUID()).safetensors").path
        defer { try? FileManager.default.removeItem(atPath: path) }
        for (f, whole) in files.enumerated() {
            try whole.write(to: URL(fileURLWithPath: path))
            XCTAssertNoThrow(try opened(path), "file \(f), whole")
            var draw = Draw(state: UInt64(f)), refused = 0
            for _ in 0..<n {
                var bytes = whole
                for _ in 0...draw.next(3) {
                    // The header mostly: numbers and names; a digit for a digit keeps the JSON readable, so that what it says is judged.
                    let at = draw.next(whole.count * 3 / 4), old = bytes[at]
                    bytes[at] = (48...57).contains(old) && f < 2 ? UInt8(48 + draw.next(10)) : draw.next(4) == 0 ? 255 : UInt8(draw.next(256))
                }
                if draw.next(8) == 0 { bytes = bytes.prefix(draw.next(bytes.count)) }
                try bytes.write(to: URL(fileURLWithPath: path))
                do { try opened(path) } catch { refused += 1 }
                _ = try? await ModelImport.recognize(path, sha256: "")
            }
            XCTAssertGreaterThan(refused, n / 10, "file \(f): the damages reach what is judged")
        }
    }

    /// Every tensor's values read, by the way a render opens a file and by the way an import does.
    private func opened(_ path: String) throws {
        _ = WeightFormat.read(at: path)
        let map = try MapWeights(path)
        for key in map.keys { _ = map.ownShape(key) }
        for file in [try SafeTensors.coded(path), try SafeTensors.coded(path, joining: ["qk.weight": ["q.weight", "k.weight"]])] {
            for t in file.tensors.keys.sorted() { _ = try file.bytes(t) }
        }
    }
}
