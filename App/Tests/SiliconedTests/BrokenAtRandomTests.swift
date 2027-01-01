import XCTest
import SiliCore
@testable import SiliconedKit

/// **A file broken at random is read or refused, never the end of the app**: the headers of what an import takes — a
/// safetensors' LoRA with quantization notes, a GGUF —, some of their bytes changed, their numbers put at the edges of the
/// integers, the file cut. A trap in a parser takes the whole test process with it. The draw is seeded: a failure is found
/// again (`SILICONED_BROKEN` draws more of them).
final class BrokenAtRandomTests: XCTestCase {
    private struct Draw: RandomNumberGenerator {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9e37_79b9_7f4a_7c15
            var z = state
            z = (z ^ (z >> 30)) &* 0xbf58_476d_1ce4_e5b9
            z = (z ^ (z >> 27)) &* 0x94d0_49bb_1331_11eb
            return z ^ (z >> 31)
        }
    }

    private func le<T: FixedWidthInteger>(_ v: T) -> Data { withUnsafeBytes(of: v.littleEndian) { Data($0) } }

    private func safetensors() throws -> Data {
        var header: [String: Any] = ["__metadata__": ["ss_network_module": "networks.lora", "modelspec.architecture": "x", "ss_network_args": "{\"alpha\": 4}"]], data = Data()
        func add(_ key: String, _ dtype: String, _ shape: [Int], _ bytes: Data) {
            header[key] = ["dtype": dtype, "shape": shape, "data_offsets": [data.count, data.count + bytes.count]]
            data += bytes
        }
        add("diffusion_model.layers.0.attention.to_q.lora_down.weight", "F32", [2, 8], Data(count: 64))
        add("diffusion_model.layers.0.attention.to_q.lora_up.weight", "BF16", [8, 2], Data(count: 32))
        add("diffusion_model.layers.0.attention.to_q.alpha", "F32", [], Data(count: 4))
        add("layers.1.w.weight", "I8", [8, 4], Data(count: 32))
        add("layers.1.w.weight_scale", "F32", [8, 1], Data(count: 32))
        let note = Data(#"{"format":"int8_tensorwise","convrot":true}"#.utf8)
        add("layers.1.w.comfy_quant", "U8", [note.count], note)
        add("layers.2.w.weight", "F8_E4M3", [8, 4], Data(count: 32))
        add("layers.2.w.scale_weight", "F32", [1], Data(count: 4))
        let json = try JSONSerialization.data(withJSONObject: header, options: .sortedKeys)
        return le(UInt64(json.count)) + json + data
    }

    private func gguf() -> Data {
        func said(_ s: String) -> Data { le(UInt64(s.utf8.count)) + Data(s.utf8) }
        var head = Data("GGUF".utf8) + le(UInt32(3)) + le(UInt64(3)) + le(UInt64(3))
        head += said("general.architecture") + le(UInt32(8)) + said("qwen3")
        head += said("general.alignment") + le(UInt32(4)) + le(UInt32(32))
        head += said("tokenizer.ggml.tokens") + le(UInt32(9)) + le(UInt32(8)) + le(UInt64(2)) + said("a") + said("b")
        for (i, (name, type)) in [("blk.0.attn_q.weight", UInt32(12)), ("blk.0.ffn_up.weight", 8), ("token_embd.weight", 14)].enumerated() {
            head += said(name) + le(UInt32(2)) + le(UInt64(256)) + le(UInt64(2)) + le(type) + le(UInt64(i * 1024))
        }
        return head + Data(count: 4096)
    }

    func testAFileBrokenAtRandomIsReadOrRefused() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-broken-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let count = ProcessInfo.processInfo.environment["SILICONED_BROKEN"].flatMap(Int.init) ?? 100
        let edges: [UInt64] = [0, 1, 7, 255, 1 << 31, 1 << 32, 1 << 62, UInt64(Int.max), 1 << 63, .max, .max - 7]
        let words = ["-1", "0", "9223372036854775807", "9223372036854775808", "-9223372036854775808", "1e400", "1.5", "null", "[]", "{}", "\"\"", "true", "4611686018427387904"]
        var read = 0
        for (name, whole) in [("a.safetensors", try safetensors()), ("a.gguf", gguf())] {
            let json = name.hasSuffix("safetensors"), head = json ? 8 + Int(whole.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }) : whole.count - 4096
            let path = root.appendingPathComponent(name).path
            try whole.write(to: URL(fileURLWithPath: path))
            XCTAssertNoThrow(try MapWeights(dit: path), "the file before it is broken")
            for n in 0..<count {
                var draw = Draw(state: UInt64(n)), bytes = whole
                for _ in 0..<Int.random(in: 1...3, using: &draw) where bytes.count > 8 {
                    let at = Int.random(in: 0..<head, using: &draw)
                    switch Int.random(in: 0..<10, using: &draw) {
                    case 0: bytes[min(at, bytes.count - 1)] = UInt8.random(in: .min ... .max, using: &draw)
                    case 4... where json:
                        // A number of the header, another in its place, the header's length kept true.
                        var text = String(decoding: bytes[8..<min(head, bytes.count)], as: UTF8.self)
                        let numbers = text.ranges(of: try Regex("[0-9]+"))
                        guard let r = numbers.randomElement(using: &draw) else { continue }
                        text.replaceSubrange(r, with: words.randomElement(using: &draw)!)
                        bytes = le(UInt64(text.utf8.count)) + Data(text.utf8) + bytes.dropFirst(head)
                        bytes = Data(bytes)
                    case 1, 4...:
                        let v = le(edges.randomElement(using: &draw)!)
                        let from = json ? 0 : min(at, bytes.count - 8)
                        guard from + 8 <= bytes.count else { continue }
                        bytes.replaceSubrange(from..<(from + 8), with: v)
                    case 2: bytes = Data(bytes.prefix(at))
                    // A name, a character off.
                    default: if at > 8, bytes.count > at { bytes[at] ^= 1 }
                    }
                }
                try bytes.write(to: URL(fileURLWithPath: path))
                _ = WeightFormat.read(at: path)
                if let map = try? MapWeights(dit: path) {
                    read += 1
                    for k in map.keys { _ = map.shape(k); _ = map.floats(k); _ = map.value(k) }
                }
                _ = try? LoRAFile(path)
                _ = try? SafeTensors.coded(path)
                _ = try? SafeTensors.vae(path)
                _ = HubImport.contentRanges(header: Data(bytes.prefix(head)), size: bytes.count)
                _ = try? await ModelImport.recognize(path)
            }
        }
        XCTAssertGreaterThan(read, 0, "nothing was left readable: the draw breaks too much to say anything")
    }
}
