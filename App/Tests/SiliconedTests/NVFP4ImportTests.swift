import XCTest
import SiliCore
@testable import SiliconedKit

/// **A model in nvfp4 or in fp8, ComfyUI's**: recognized, its format said, its layers computed one way — in int8 where they are all in it,
/// unfolded to bf16 where they keep other matrices in floats. The files are names, shapes and a hole.
final class NVFP4ImportTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-nvfp4-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }
    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: root) }

    /// `tensors`, each matrix of its layers as `type` says, the others in bf16; the notes ComfyUI leaves.
    private func file(_ name: String, _ tensors: [String: [Int]], format: String = "nvfp4", _ type: (String) -> String) throws -> String {
        var header: [String: Any] = [:], at = 0, notes: [(at: Int, text: Data)] = []
        func add(_ key: String, _ dtype: String, _ shape: [Int], _ width: Int) {
            let bytes = shape.reduce(width, *)
            header[key] = ["dtype": dtype, "shape": shape, "data_offsets": [at, at + bytes]]
            at += bytes
        }
        for (key, shape) in tensors.sorted(by: { $0.key < $1.key }) {
            let matrix = shape.count == 2 && shape[1] % 256 == 0 && key.hasPrefix("layers.")
            guard matrix, type(key) == "nvfp4" else { add(key, matrix ? type(key) : "BF16", shape, matrix && type(key) == "F8_E4M3" ? 1 : 2); continue }
            add(key, "U8", [shape[0], shape[1] / 2], 1)
            add(key + "_scale", "F8_E4M3", [(shape[0] + 127) / 128 * 128, (shape[1] / 16 + 3) / 4 * 4], 1)
            add(key + "_scale_2", "F32", [], 4)
            let note = Data("{\"format\": \"\(format)\"}".utf8)
            notes.append((at, note))
            add(String(key.dropLast("weight".count)) + "comfy_quant", "U8", [note.count], 1)
        }
        let json = try JSONSerialization.data(withJSONObject: header), path = root.appendingPathComponent(name).path
        try (withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json).write(to: URL(fileURLWithPath: path))
        XCTAssertEqual(truncate(path, off_t(8 + json.count + at)), 0)
        let handle = try FileHandle(forWritingTo: URL(fileURLWithPath: path))
        for n in notes { try handle.seek(toOffset: UInt64(8 + json.count + n.at)); try handle.write(contentsOf: n.text) }
        try handle.close()
        return path
    }

    func testItsLayersGoInInt8WholeOrUnfoldTogether() async throws {
        let f = Family.zImage, dit = ModelImport.tensors(of: f), marker = try XCTUnwrap(f.traits.manifest.dit?.codes)
        let whole = try file("whole.safetensors", dit) { _ in "nvfp4" }
        let (kind, family) = try await ModelImport.recognize(whole, sha256: "0")
        XCTAssertTrue(kind == .model && family == f)
        XCTAssertEqual(WeightFormat.read(at: whole), .nvfp4)
        let codes = try MapWeights.dit(whole, marker: marker)
        XCTAssertTrue(Arithmetic.codes(codes, marker: marker))
        XCTAssertTrue(try codes.convrot(String(marker.dropLast(".weight".count))))
        for (key, shape) in dit { XCTAssertEqual(codes.tensors[key]?.shape, shape, key) }
        // MOSS-FET's way, a matrix of every layer in fp8; and fp8 alone.
        for (name, format, type) in [("fet", WeightFormat.nvfp4, { $0.contains("feed_forward.w2") ? "F8_E4M3" : "nvfp4" }), ("fp8", .fp8, { _ in "F8_E4M3" })] as [(String, WeightFormat, (String) -> String)] {
            let path = try file(name + ".safetensors", dit, type)
            XCTAssertEqual(WeightFormat.read(at: path), format)
            let codes = try MapWeights.dit(path, marker: marker)
            XCTAssertTrue(Arithmetic.codes(codes, marker: marker), name)
            XCTAssertTrue(try codes.convrot(String(marker.dropLast(".weight".count))), name)
            for (key, shape) in dit { XCTAssertEqual(codes.tensors[key]?.shape, shape, "\(name) \(key)") }
        }
        // A matrix of every layer in bf16.
        let mixed = try file("mixed.safetensors", dit) { $0.contains("feed_forward.w2") ? "BF16" : "nvfp4" }
        let floats = try MapWeights.dit(mixed, marker: marker)
        XCTAssertFalse(Arithmetic.codes(floats, marker: marker))
        XCTAssertFalse(floats.tensors.values.contains { $0.dtype == "I8" })
        for (key, shape) in dit { XCTAssertEqual(floats.tensors[key]?.shape, shape, key) }
    }

    /// A format the app does not read is refused by its name.
    func testAFormatNotReadIsNamed() async throws {
        let path = try file("other.safetensors", ModelImport.tensors(of: .zImage), format: "mxfp4") { _ in "nvfp4" }
        do { _ = try await ModelImport.recognize(path); XCTFail("recognized") } catch { XCTAssertTrue("\(error)".contains("mxfp4"), "\(error)") }
    }
}
