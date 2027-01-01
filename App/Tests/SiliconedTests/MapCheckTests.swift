import Foundation
import Testing
@testable import SiliconedKit
@testable import Verification

/// `silicheck` names the file it judges, reads its format, and skips one that is not of the golden's stack.
struct MapCheckTests {
    private func summary(_ format: WeightFormat?, _ dtypes: [String: Int] = [:]) -> MapSummary {
        MapSummary(path: "/tmp/x.safetensors", bytes: 3_900_000_000, dtypes: dtypes, format: format)
    }

    @Test func theStackFollowsTheFormatRead() {
        for format in [WeightFormat.bf16, .fp16, .fp32] { #expect(summary(format).stack == .float) }
        #expect(summary(.int8).stack == .int8)
        for format in [WeightFormat.fp8, .int4, nil] { #expect(summary(format).stack == nil) }
    }

    @Test func aFileIsJudgedAgainstItsOwnStackAlone() throws {
        #expect(summary(.bf16).mismatch(golden: .float) == nil && summary(.int8).mismatch(golden: .int8) == nil)
        #expect(try #require(summary(.int8).mismatch(golden: .float)).contains("--stack int8"))
        #expect(try #require(summary(.bf16).mismatch(golden: .int8)).contains("--stack float"))
    }

    @Test func aFormatNoStackIsInIsJudgedAgainstNone() throws {
        for golden in Stack.allCases { #expect(try #require(summary(.int4).mismatch(golden: golden)).contains("int4")) }
    }

    @Test func aFormatNoStackIsInIsJudgedOnReferencesOfItsOwn() throws {
        let blocks = try file("Q6_K", bytes: 4), codes = try file("I8", bytes: 4)
        defer { for path in [blocks, codes] { try? FileManager.default.removeItem(atPath: path) } }
        for golden in Stack.allCases {
            #expect(throws: Skip.self) { try MapCheck.use(blocks, golden: golden) }
            #expect(try MapCheck.use(blocks, golden: golden, own: true) == blocks)
        }
        // A file of the other stack stays refused, whatever the caller named.
        #expect(throws: Skip.self) { try MapCheck.use(codes, golden: .float, own: true) }
        #expect(Goldens(directory: "x").named && !Goldens(directory: nil).named)
    }

    @Test func lineNamesPathSizeAndTypes() {
        let line = summary(.bf16, ["bfloat16": 300, "float32": 4]).line
        #expect(line == "map /tmp/x.safetensors · 3.9 GB · bfloat16 ×300, float32 ×4 (bf16 weights)")
        #expect(summary(.bf16, ["bfloat16": 1]).line.contains("· bfloat16 (bf16"))
    }

    /// A file of `type` matrices, in a header a check reads.
    private func file(_ type: String, bytes: Int) throws -> String {
        let path = NSTemporaryDirectory() + "mapcheck-\(UUID().uuidString).safetensors"
        let json = #"{"a":{"dtype":"\#(type)","shape":[2,2],"data_offsets":[0,\#(bytes)]},"n":{"dtype":"BF16","shape":[2],"data_offsets":[\#(bytes),\#(bytes + 4)]}}"#
        var data = Data()
        withUnsafeBytes(of: UInt64(json.utf8.count).littleEndian) { data.append(contentsOf: $0) }
        data.append(Data(json.utf8)); data.append(Data(count: bytes + 4))
        try data.write(to: URL(fileURLWithPath: path))
        return path
    }

    @Test func theFileGivenSaysTheStackUnlessOneIsNamed() throws {
        let codes = try file("I8", bytes: 4), float = try file("BF16", bytes: 8)
        defer { for path in [codes, float] { try? FileManager.default.removeItem(atPath: path) } }
        func int8(_ arguments: [String]) throws -> Bool {
            try Invocation(arguments, accepted: ["--map", "--stack"], defaultSize: "1024").int8()
        }
        #expect(try int8(["--map", codes]))
        #expect(try !int8(["--map", float]))
        #expect(try !int8([]))
        #expect(try int8(["--stack", "int8"]))
        #expect(try !int8(["--stack", "float", "--map", codes]))
        #expect(throws: Skip.self) { try MapCheck.use(codes, golden: .float) }
        #expect(try MapCheck.use(codes, golden: .int8) == codes)
        #expect(throws: UsageError.self) { try int8(["--stack", "int4"]) }
    }

    @Test func headerOfARealFileIsRead() throws {
        let path = NSTemporaryDirectory() + "mapcheck-\(UUID().uuidString).safetensors"
        defer { try? FileManager.default.removeItem(atPath: path) }
        let json = #"{"a":{"dtype":"I8","shape":[2,1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[2,6]},"a.comfy_quant":{"dtype":"U8","shape":[2],"data_offsets":[6,8]}}"#
        var data = Data()
        withUnsafeBytes(of: UInt64(json.utf8.count).littleEndian) { data.append(contentsOf: $0) }
        data.append(Data(json.utf8)); data.append(Data(count: 8))
        try data.write(to: URL(fileURLWithPath: path))
        let s = try MapSummary(path: path)
        #expect(s.dtypes == ["int8": 1, "bfloat16": 1] && s.stack == .int8)
        #expect(throws: Skip.self) { try MapCheck.use(path, golden: .float) }
    }
}
