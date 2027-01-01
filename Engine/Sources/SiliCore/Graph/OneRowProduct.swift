import Foundation
import Metal

/// **How a product of one row on int8 codes is written, by what this Mac computes faster**: a program run a row at a time
/// (`GraphState`) spends its call reading weights, and Core AI's kernels read them at rates that differ by Mac.
///
///     int8      int8 × int8 (`Block.w8a8`), the row brought to its codes: every other product's way
///     summed    the row's own values times the codes, summed (`Block.summed`)
///
/// On 252 products of 4096 to 12 288 a run: 26 ms against 32 on the M5 Pro, 362 against 104 on the M1 Pro.
public enum OneRowProduct: String, Sendable, CaseIterable {
    case int8, summed

    func written(_ b: Aicode.Block, _ x: Int, codes: Int, scale: Int, constants: inout Aicode.ScalingConstants) -> Int {
        self == .int8 ? b.w8a8(x, codes: codes, scale: scale, constants: &constants) : b.summed(x, codes: codes, scale: scale)
    }

    /// **The faster on this Mac**: one product of 4096 × 12 288 each way, 50 MB of codes, past the GPU's cache; timed once
    /// alone (`Ceiling.call`), the ratio kept (`ThisMac.formats`) under both functions' bytes. Asked before a stage opens.
    public static func measured() async throws -> OneRowProduct {
        var bytes = Data()
        for way in allCases { bytes += way.module().trimmed().bytecode() }
        let key = "format one row " + Block.digest(bytes)
        if let ratio = ThisMac.current.ratio(key) { return chosen(ratio: ratio) }
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { throw Failure("no Metal device") }
        let name = "a product of one row", start = DispatchTime.now().uptimeNanoseconds
        Stages.tell(.measuring(stage: name))
        defer { Stages.tell(.measured(stage: name, seconds: Functions.seconds(since: start))) }
        let stream = SerialStream(commandQueue: queue)
        let ratio = try await Block.Format.ratio(OneRowProduct.int8, over: .summed) { try await Ceiling.call($0.module(), neural: false, device, stream) }
        // Not written — a full disk —, it is measured again: no reason to refuse the run.
        try? ThisMac.update { $0.keep(ratio: ratio, under: key) }
        return chosen(ratio: ratio)
    }

    /// `ratio`: the time of `int8` over that of `summed`.
    static func chosen(ratio: Double) -> OneRowProduct { ratio > 1 ? .summed : .int8 }

    func module() -> Aicode.Module {
        let (k, n) = (4096, 12_288)
        var m = Aicode.Module(arguments: [("x", Aicode.tensor([1, 1, k], .bf16)), ("w", Aicode.tensor(Weights.codesShape(inn: k, out: n), .si8)),
                                          ("s", Aicode.tensor([n], .f16))])
        var constants = Aicode.ScalingConstants()
        m.outputs = [("y", written(m.body, m.argument("x"), codes: m.argument("w"), scale: m.argument("s"), constants: &constants))]
        return m
    }
}
