import Foundation
@testable import SiliCore
import Testing

/// **What is timed alone is the operation asked** (`Ceiling`): the function written for it executes that work and no other.
@Suite struct CeilingTests {
    static func work(_ kind: Aicode.Work.Kind, _ shape: [Int], _ elements: [Aicode.Element], masked: Bool = false, flops: Int) -> Aicode.Work {
        Aicode.Work(kind: kind, shape: shape, elements: elements, masked: masked, added: nil, flops: flops)
    }

    static let works: [Aicode.Work] = [
        // int8 × int8 on the GPU; q64 on the ANE, x in f16; a guard-free product; a rotation, one matrix for its batches.
        work(.product, [1, 64, 512, 128], [.si8, .si8], flops: 2 * 64 * 512 * 128),
        work(.product, [1, 64, 512, 128], [.f16, .si8], flops: 2 * 64 * 512 * 128),
        work(.product, [1, 1, 258, 1024], [.bf16, .bf16], flops: 2 * 258 * 1024),
        work(.product, [64, 15, 256, 256], [.bf16, .bf16], flops: 2 * 64 * 15 * 256 * 256),
        work(.attention, [1, 4, 64, 32, 1, 4, 80, 32, 32], [.bf16, .bf16, .bf16], masked: true, flops: 2 * 2 * 4 * 64 * 80 * 32),
        work(.attention, [1, 1, 64, 32, 1, 1, 64, 32, 32], [.f16, .f16, .f16], flops: 2 * 2 * 64 * 64 * 32),
        // A band's convolution, its padding in x; a stride of 2; a 1 × 1; by groups; over three axes.
        work(.convolution, [1, 128, 18, 1026, 3, 128, 3, 3, 1, 3, 16, 1024], [.f16, .f16], flops: 2 * 3 * 16 * 1024 * 128 * 9),
        work(.convolution, [1, 8, 33, 33, 16, 8, 3, 3, 1, 16, 16, 16], [.f16, .f16], flops: 2 * 16 * 16 * 16 * 8 * 9),
        work(.convolution, [1, 256, 16, 64, 128, 256, 1, 1, 1, 128, 16, 64], [.f16, .f16], flops: 2 * 128 * 16 * 64 * 256),
        work(.convolution, [1, 32, 34, 34, 32, 1, 3, 3, 1, 32, 32, 32], [.bf16, .bf16], flops: 2 * 32 * 32 * 32 * 9),
        work(.convolution, [1, 8, 5, 18, 18, 4, 8, 3, 3, 3, 1, 4, 3, 16, 16], [.f16, .f16], flops: 2 * 4 * 3 * 16 * 16 * 8 * 27),
    ]

    @Test(arguments: [false, true], works.indices)
    func theFunctionExecutesTheOperationAsked(neural: Bool, at i: Int) throws {
        let w = Self.works[i], m = try #require(Ceiling.module(.init(w, neural: neural), copies: 3))
        #expect(m.work == [w, w, w])
        #expect(m.trimmed().work == [w, w, w])
    }

    /// What says too little to be written is refused, never timed as another: a shape no stride gives, two floats.
    @Test func whatItsShapeDoesNotSayIsNotWritten() {
        #expect(Ceiling.module(.init(Self.work(.convolution, [1, 8, 8, 8, 8, 8, 3, 3, 1, 8, 8, 8], [.f16, .f16], flops: 1), neural: false), copies: 1) == nil)
        #expect(Ceiling.module(.init(Self.work(.product, [1, 8, 8, 8], [.f16, .bf16], flops: 1), neural: false), copies: 1) == nil)
        #expect(Ceiling.stride(130, 3, 128) == 1 && Ceiling.stride(33, 3, 16) == 2 && Ceiling.stride(8, 3, 8) == nil)
    }

    /// A small operation is repeated in its call, within the bytes there is room for; a large one runs once.
    @Test func aSmallOperationIsRepeated() {
        func copies(_ flops: Int, _ bytes: Int, room: Int = 1 << 40) -> Int {
            Ceiling.copies(.init(Self.work(.product, [1, 1, 1, 1], [.f16, .f16], flops: flops), neural: false), bytes: bytes, room: room)
        }
        #expect(copies(300_000_000_000, 1) == 1 && copies(5_000_000_000, 1) == 4 && copies(100, 1) == Ceiling.most)
        #expect(copies(100, 256 << 20) == 2 && copies(100, 1 << 30) == 1 && copies(100, 1 << 20, room: 3 << 20) == 3)
    }

    /// The same work asked by two functions is one operation, its runs summed; on another unit, another.
    @Test func theRunsOfAnOperationAreSummed() {
        let (a, b) = (Self.works[0], Self.works[1])
        let all = Ceiling.counted([([a, a, b], false, 3), ([a], false, 2), ([b], true, 5)])
        #expect(all == [.init(a, neural: false): 8, .init(b, neural: false): 3, .init(b, neural: true): 5])
        #expect(Set(all.keys.map(\.key)).count == 3)
        // A rotation's product is told apart from the model's, and timed as it.
        let turned = Ceiling.Operation(Aicode.Work(kind: a.kind, shape: a.shape, elements: a.elements, masked: false, added: .rotation, flops: a.flops), neural: false)
        #expect(turned != .init(a, neural: false) && turned.key == Ceiling.Operation(a, neural: false).key && turned.alone == .init(a, neural: false))
        #expect(Ceiling.Operation(a, neural: false).key == "gpu product si8,si8 1x64x512x128")
    }

    /// Kept under the system and the power source it was timed on: another source knows nothing of it.
    @Test func itsSecondsHoldForThePowerTheyWereTimedOn() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("ceiling-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        var m = ThisMac()
        m.keep(seconds: 0.0125, operation: "gpu product si8,si8 1x64x512x128")
        let rows = m.rows(since: ThisMac()), store = try Observations(at: folder.appendingPathComponent("m.sqlite"))
        #expect(rows.count == 1 && m.rows(since: m).isEmpty)
        for r in rows {
            store.note(r.key, kind: r.kind, observed: r.observed, predicted: r.predicted, detail: r.detail,
                       context: Observations.Context(system: ThisMac.system, power: "ac", engine: "any"))
        }
        try store.flush()
        let read = store.records(system: ThisMac.system)
        #expect(ThisMac.replayed(read, power: "ac").operations == m.operations)
        #expect(ThisMac.replayed(read, power: "battery").operations.isEmpty)
    }
}
