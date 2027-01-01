import Foundation
import Metal
import Testing
@testable import SiliCore

/// The shards of one set of weights: what the arena takes from the headers alone, and what it holds once read, the
/// codes of two products in two shards under either scales' convention, counted by hand.
@Suite struct ProductRecipes {
    static func le<T>(_ values: [T]) -> [UInt8] { values.withUnsafeBytes { Array($0) } }

    /// Part a: codes `[2, 3]` with SDNQ's bf16 scales, in the first shard; part b: codes `[1, 3]` with ComfyUI's f32 scales,
    /// and bf16 weights p `[2, 3]` and q `[1, 3]`, in the second (a group cut between two shards). `dup` in both.
    static let file: SafeTensors = {
        let first = try! safetensors("shard-1.safetensors", [
            ("a.weight", "I8", [2, 3], le([Int8(1), 2, 3, 4, 5, 6])),
            ("a.scale", "BF16", [2, 1], le([BFloat16Bits.rounded(0.5), BFloat16Bits.rounded(0.25)])),
            ("p.weight", "BF16", [2, 3], le([Float](arrayLiteral: 1, 2, 3, 4, 5, 6).map(BFloat16Bits.rounded))),
            ("dup", "F32", [1], le([Float(1)]))])
        let second = try! safetensors("shard-2.safetensors", [
            ("b.weight", "I8", [1, 3], le([Int8(-7), -8, -9])),
            ("b.weight_scale", "F32", [1, 1], le([Float(2)])),
            ("q.weight", "BF16", [1, 3], le([Float](arrayLiteral: 7, 8, 9).map(BFloat16Bits.rounded))),
            ("dup", "F32", [1], le([Float(2)]))])
        return try! SafeTensors(shards: [first, second])
    }()
    static let entries: [Weights.Entry] = [("w", "a", .codes), ("v", "b", .codes), ("p", "p.weight", .bfloat16), ("q", "q.weight", .bfloat16)]

    @Test func everyShardsTensorIsReadFromItsOwn() throws {
        #expect(Self.file.tensors["a.weight"]?.file == 0 && Self.file.tensors["b.weight"]?.file == 1)
        #expect(try Self.file.floats("b.weight_scale") == [2])
        #expect(try Self.file.floats("a.scale") == [0.5, 0.25])
        #expect(try Self.file.floats("dup") == [1], "a key in two shards: the first's")
        #expect(try Self.file.bytes("b.weight") == Self.le([Int8(-7), -8, -9]))
        let again = try Self.file.reopened(uncached: true)
        #expect(again.paths == Self.file.paths)
        #expect(try again.floats("q.weight") == [7, 8, 9])
    }

    @Test func codesAndScalesAreReadFromTheirShards() async throws {
        let slots = try Weights.layout(Self.entries, in: Self.file)
        #expect(slots.map(\.name) == ["w", "w_scale", "v", "v_scale", "p", "q"])
        #expect(slots.map(\.shape) == [[1, 2, 3], [2], [1, 1, 3], [1], [2, 3], [1, 3]] && slots.map(\.bytes) == [6, 4, 3, 2, 12, 6])
        // Through the staging: SDNQ's bf16 scales and ComfyUI's f32 ones; codes of one piece and bf16 straight to their place.
        #expect(try Weights.staging(Self.entries, in: Self.file) == 4)
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let arena = try Arena(device, bytes: try Weights.size(Self.entries, in: Self.file))
        let placed = try await Weights.load(Self.entries, from: Self.file, into: arena)
        func codes(_ name: String, _ n: Int) -> [Int8] { let p = arena.pointer(placed[name]!.offset).assumingMemoryBound(to: Int8.self); return (0..<n).map { p[$0] } }
        func scales(_ name: String, _ n: Int) -> [Float16] { let p = arena.pointer(placed[name]!.offset).assumingMemoryBound(to: Float16.self); return (0..<n).map { p[$0] } }
        func reals(_ name: String, _ n: Int) -> [Float] { let p = arena.pointer(placed[name]!.offset).assumingMemoryBound(to: UInt16.self); return (0..<n).map { BFloat16Bits.widened(p[$0]) } }
        #expect(codes("w", 6) == [1, 2, 3, 4, 5, 6] && codes("v", 3) == [-7, -8, -9])
        #expect(scales("w_scale", 2) == [0.5, 0.25] && scales("v_scale", 1) == [2])
        #expect(reals("p", 6) == [1, 2, 3, 4, 5, 6] && reals("q", 3) == [7, 8, 9])
    }

    @Test func codesOfARealWeightAreRefused() throws {
        let none: [Weights.Entry] = [("w", "p", .codes)]
        #expect(throws: Failure.self) { try Weights.layout(none, in: Self.file) }
    }

    /// A stage's group across both shards is planned as one: its layout from the two headers.
    @Test func aGroupAcrossTwoShardsIsPlanned() throws {
        var d = Stage.Declaration("shards")
        d.groups = ["g": Self.entries]
        d.once = ["g"]
        let plan = try Stage.plan(d, files: [Self.file], budget: 1 << 30, floor: 0, depth: 1)
        #expect(plan.kept == ["g"])
    }
}
