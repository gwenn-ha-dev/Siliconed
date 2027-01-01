import Foundation
import Metal
import Testing
@testable import SiliCore

/// The bf16 path's recipe on a file written here: a BF16 tensor as it lies, an F32 one rounded to nearest even.
@Test func theBFloat16RecipeKeepsAndRounds() async throws {
    let a: [UInt16] = [0x3F80, 0x4000, 0x4040, 0x4080]         // [2, 2] bf16: 1 2 3 4
    let b: [Float] = [5, 6, 1 + 0x1p-8, 1 + 3 * 0x1p-8, 7, 8]  // [3, 2] f32
    let header = #"{"a":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[3,2],"data_offsets":[8,32]}}"#
    var bytes = withUnsafeBytes(of: UInt64(header.utf8.count).littleEndian) { Array($0) } + Array(header.utf8)
    bytes += a.withUnsafeBytes { Array($0) } + b.withUnsafeBytes { Array($0) }
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("bf16-recipe-\(getpid()).safetensors")
    try Data(bytes).write(to: url)
    defer { try? FileManager.default.removeItem(at: url) }
    let file = try SafeTensors(url.path)
    let entries: [Weights.Entry] = [("a", "a", .bfloat16), ("b", "b", .bfloat16)]
    let layout = try Weights.layout(entries, in: file)
    #expect(layout.map(\.shape) == [[2, 2], [3, 2]])
    #expect(layout.map(\.bytes) == [8, 12])
    #expect(try Weights.staging(entries, in: file) == 24)
    guard let device = MTLCreateSystemDefaultDevice() else { return }
    let arena = try Arena(device, bytes: try Weights.size(entries, in: file))
    let placed = try await Weights.load(entries, from: file, into: arena)
    func values(_ name: String, _ n: Int) -> [Float] {
        let p = arena.pointer(placed[name]!.offset).assumingMemoryBound(to: UInt16.self)
        return (0..<n).map { BFloat16Bits.widened(p[$0]) }
    }
    #expect(values("a", 4) == [1, 2, 3, 4])
    #expect(values("b", 6) == [5, 6, 1, 1 + 0x1p-6, 7, 8])
}
