import Darwin
import Foundation
import Testing
@testable import SiliCore

/// **A safetensors file that lies is refused by name, never trusted**: a header whose numbers point outside the file or
/// overflow, a file too short or absent, a type nobody knows; and the same file read, seen and described when it does not.
struct SafeTensorsHeaderTests {
    private func file(_ bytes: [UInt8]) throws -> String {
        let path = FileManager.default.temporaryDirectory.appendingPathComponent("silicore-header-\(UUID().uuidString).safetensors").path
        try Data(bytes).write(to: URL(fileURLWithPath: path))
        return path
    }

    /// The length (the header's own unless told), the JSON as given, then `data` bytes counted from 0.
    private func safetensors(_ header: String, data: Int, length: UInt64? = nil) throws -> String {
        let json = Array(header.utf8)
        return try file(withUnsafeBytes(of: (length ?? UInt64(json.count)).littleEndian) { Array($0) } + json + (0..<data).map { UInt8($0) })
    }

    private func expectRefused(_ path: String, _ fragment: String, _ here: SourceLocation = #_sourceLocation) {
        defer { unlink(path) }
        do {
            _ = try SafeTensors(path)
            Issue.record("read: \(fragment)", sourceLocation: here)
        } catch SafeTensors.Unreadable.header(path, let why) {
            #expect(why.contains(fragment), sourceLocation: here)
        } catch { Issue.record("\(error)", sourceLocation: here) }
    }

    @Test func aSoundFileIsReadSeenAndDescribed() throws {
        let path = try safetensors(#"{"w": {"dtype": "I32", "shape": [2, 3], "data_offsets": [0, 24]}, "h": {"dtype": "F16", "shape": [2], "data_offsets": [24, 28]}, "__metadata__": {"format": "pt"}}"#, data: 28)
        defer { unlink(path) }
        let s = try SafeTensors(path)
        #expect(Set(s.tensors.keys) == ["w", "h"] && s.tensors["w"]?.shape == [2, 3])
        #expect(try s.mapped("w").map(Array.init) == (0..<24).map { UInt8($0) })
        #expect(try s.mapped("w").map(Array.init) == s.bytes("w"))
        // Stored narrower than it is listed, or absent: nothing to see as it is.
        #expect(try s.mapped("h") == nil && s.mapped("x") == nil)
        #expect((SafeTensors.header(path)?["__metadata__"] as? [String: String]) == ["format": "pt"])
    }

    @Test func aFileTooShortOrAbsentIsSaidAsSuch() throws {
        for n in [0, 3, 8] { expectRefused(try file([UInt8](repeating: 1, count: n)), "too short") }
        #expect(throws: SafeTensors.Unreadable.absent("/nowhere/w.safetensors")) { try SafeTensors("/nowhere/w.safetensors") }
        #expect(SafeTensors.header("/nowhere/w.safetensors") == nil)
    }

    /// Beyond `Int`, beyond the file, beyond the format's 100 MB.
    @Test func theDeclaredLengthIsBounded() throws {
        for length in [UInt64.max, 3, 100_000_001] { expectRefused(try safetensors("{}", data: 0, length: length), "length") }
        expectRefused(try safetensors("[]", data: 0), "not a JSON object")
    }

    @Test func offsetsShapesAndTypesAreBounded() throws {
        let cases: [(String, String)] = [
            (#"{"w": {"dtype": "F32", "shape": [1], "data_offsets": [-4, 0]}}"#, "data_offsets"),
            (#"{"w": {"dtype": "F32", "shape": [1], "data_offsets": [8, 4]}}"#, "data_offsets"),
            (#"{"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}"#, "data_offsets"),    // past the 8 bytes
            (#"{"w": {"dtype": "F32", "shape": [1], "data_offsets": []}}"#, "incomplete"),
            (#"{"w": {"dtype": "F32", "shape": [-1, -1], "data_offsets": [0, 4]}}"#, "not a size"),
            (#"{"w": {"dtype": "U8", "shape": [4294967296, 4294967296, 4], "data_offsets": [0, 0]}}"#, "not a size"),
            (#"{"w": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}}"#, "8 bytes for [3]"),
            (#"{"w": {"dtype": "Q3", "shape": [8], "data_offsets": [0, 8]}}"#, "unknown dtype Q3"),
        ]
        for (header, fragment) in cases { expectRefused(try safetensors(header, data: 8), fragment) }
    }

    /// A side of 0 leaves no byte to hold the others to: they are bounded all the same, or a reader that doubles one
    /// (two codes a byte) or multiplies some of them traps. A tensor of no value is read.
    @Test func theSidesBesideAZeroAreBounded() throws {
        for shape in ["[0, 4611686018427387904]", "[0, 4294967296, 4294967296]", "[4294967296, 4294967296, 0]"] {
            let path = try safetensors(#"{"w": {"dtype": "I8", "shape": \#(shape), "data_offsets": [0, 0]}}"#, data: 0)
            defer { unlink(path) }
            do {
                _ = try SafeTensors(path, unfolding: .init(fourBit: ["w"], values: false))
                Issue.record("read: \(shape)")
            } catch SafeTensors.Unreadable.header(path, let why) { #expect(why.contains("not a size")) }
        }
        let path = try safetensors(#"{"w": {"dtype": "I8", "shape": [0, 4096], "data_offsets": [0, 0]}}"#, data: 0)
        defer { unlink(path) }
        #expect(try SafeTensors(path, unfolding: .init(fourBit: ["w"], values: false)).tensors["w"]?.shape == [0, 8192])
    }
}
