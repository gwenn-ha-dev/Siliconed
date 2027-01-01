import Foundation
import Metal
@testable import SiliCore
import Testing

/// **A last axis shorter than Core AI's 64-byte row is fused at the function's edge** (`Layout.fused`,
/// `Aicode.Module.trimmed`): a rule of the shapes alone, nothing of what the tensor holds. Built without Metal.
@Suite struct EdgeFusion {
    @Test func aShortLastAxisJoinsTheOneBeforeItUntilARowIs64Bytes() {
        #expect(Layout.fused([1, 16, 4, 64, 2], element: 4) == [1, 16, 4, 128])
        #expect(Layout.fused([1, 16, 4, 64, 2], element: 2) == [1, 16, 4, 128])
        #expect(Layout.fused([1, 8, 3], element: 4) == [1, 24])
        #expect(Layout.fused([5, 3], element: 4) == [15])
        #expect(Layout.fused([1, 512, 1], element: 2) == [1, 512])
        // A row of 64 bytes or more, a vector, a shape of no short axis: as they are.
        #expect(Layout.fused([1, 8, 16], element: 4) == [1, 8, 16])
        #expect(Layout.fused([1, 8, 32], element: 2) == [1, 8, 32])
        #expect(Layout.fused([6], element: 4) == [6])
    }

    /// An attention over heads of 128 whose query is offset by rotation pairs `[1, L, H, 64, 2]` in f32 (the shape that
    /// took 127 ms against 12 ms fused): the argument and the result are declared `[1, L, H, 128]`, reshaped back
    /// where the function reads the first and before it returns the second; the product's FLOP are the same.
    @Test func anAttentionFedRotationPairsIsDeclaredOnTheirFusedAxis() {
        let (L, H, D) = (16, 4, 128), T = Aicode.tensor
        var m = Aicode.Module(arguments: [("pairs", T([1, L, H, D / 2, 2], .f32)), ("q", T([1, H, L, D], .f16)),
                                          ("k", T([1, H, L, D], .f16)), ("v", T([1, H, L, D], .f16))])
        let b = m.body
        let pairs = b.transpose(b.reshape(b.cast(m.argument("pairs"), to: .f16), [1, L, H, D]), [0, 2, 1, 3])
        let attended = b.attention([b.binary(.add, m.argument("q"), pairs), m.argument("k"), m.argument("v")], scale: 0.1, symbol: "sdpa_edge")
        m.outputs = [("attended", attended), ("pairs_out", b.reshape(b.cast(b.transpose(attended, [0, 2, 1, 3]), to: .f32), [1, L, H, D / 2, 2]))]
        let t = m.trimmed()
        #expect(Aicode.shape(t.body.arguments[0]).shape == [1, L, H, D])
        #expect(Aicode.shape(t.body.arguments[1]).shape == [1, H, L, D])
        #expect(Aicode.shape(t.body.types[t.outputs[1].value]).shape == [1, L, H, D])
        #expect(Aicode.shape(t.body.types[t.outputs[0].value]).shape == [1, H, L, D])
        #expect(t.flops == m.flops)
        // A module whose plan lays its rows (a band's) keeps its shapes.
        var padded = m
        padded.fusing = false
        #expect(Aicode.shape(padded.trimmed().body.arguments[0]).shape == [1, L, H, D / 2, 2])
    }

    @Test func aViewOfPackedRowsIsDeclaredAsTheFunctionDeclaresIt() throws {
        let device = try #require(MTLCreateSystemDefaultDevice() as MTLDevice?)
        let buffer = try #require(device.makeBuffer(length: 4096) as MTLBuffer?)
        let packed = View(buffer: buffer, type: .float32, shape: [1, 16, 4, 64, 2])
        #expect(packed.shape == [1, 16, 4, 128])
        let laid = View(buffer: buffer, type: .float32, shape: [1, 4, 8, 3], strides: Layout.padded([1, 4, 8, 3], .float32))
        #expect(laid.shape == [1, 4, 8, 3])
    }
}
