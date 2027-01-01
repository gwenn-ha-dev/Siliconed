import Foundation
import Metal
@testable import SiliCore
import Testing

/// **Is a block's ratio another when every run reads other weights?** (`Block.Format.cycleSeconds`, `groups`): a render reads
/// a stack's, the ratio's measure one group's over and over, which a cache might hold. Eight groups of 38 MB of codes each
/// (76 in f16), smaller than any published transformer's, where a cache would show the most, at 4096 rows: up, gelu, down,
/// a product. One group a form against the eight in turn, in each format, alternated three times, the fastest of each.
extension Runs {
    @Test(.enabled(if: metalEnabled && ProcessInfo.processInfo.environment["SILICORE_BENCH"] != nil))
    func benchTheRatioOnOtherWeights() async throws {
        let bench = try await Bench(), (rows, d, groups) = (4096, 2048, 8), before = ThisMac.file
        let measured = FileManager.default.temporaryDirectory.appendingPathComponent("this-mac-ratio-\(UUID().uuidString).sqlite")
        ThisMac.file = measured
        defer { ThisMac.file = before; removeDatabase(at: measured) }
        var state: UInt64 = 7
        func codes(_ n: Int) -> [UInt8] {
            (0..<n).map { _ in state = state &* 6364136223846793005 &+ 1442695040888963407; return UInt8(bitPattern: Int8(Int(state >> 40) % 255 - 127)) }
        }
        let scale = withUnsafeBytes(of: Float(1e-4).bitPattern.littleEndian) { Array($0) }
        let products = [("up", d, 4 * d), ("down", 4 * d, d), ("mix", d, d)]
        let file = try SafeTensors(try weightsFile("ratio-bench.safetensors", (0..<groups).flatMap { g in
            products.flatMap { name, k, n in [("G\(g).\(name).weight", "I8", [n, k], codes(n * k)),
                                              ("G\(g).\(name).weight_scale", "F32", [n], (0..<n).flatMap { _ in scale })] }
        }))
        func declaration(_ format: Block.Format) -> Block.Declaration {
            var b = Block.Declaration("ratio-bench", rows: rows)
            b.emission = format.emission
            b.perRow = [.values("x", width: d, next: "y")]
            b.groups = (0..<groups).map { g in Block.Group("G\(g)", form: "ffn", weights: products.map { ($0.0, "G\(g).\($0.0).weight", .used) }) }
            b.cycle = b.groups.map(\.name)
            b.passes = [Block.Pass("p", rows: 0..<rows, shareable: 0..<rows)]
            b.forms = [Block.Form("ffn", steps: [.init("ffn") { f in
                let n = f.rmsNorm(f.rows("x"), eps: 1e-6)
                f.write("y", f.update(f.rows("x"), plus: f.product(f.product(f.gelu(f.product(n, "up")), "down"), "mix")))
            }])]
            return b
        }
        var least: [String: Double] = [:]
        for _ in 0..<3 {
            for f in [Block.Format.file, .f16] {
                for n in [1, groups] {
                    let s = try await Block.Format.cycleSeconds(bench.device, declaration(f), files: [file], budget: 32 << 30, groups: n)
                    print("\(f) \(n) groups: \(s * 1e3) ms")
                    least["\(f) \(n)", default: .infinity] = min(least["\(f) \(n)", default: .infinity], s)
                }
            }
        }
        func ratio(_ n: Int) -> Double { least["\(Block.Format.file) \(n)"]! / least["\(Block.Format.f16) \(n)"]! }
        print("ratio: one group \(ratio(1)), \(groups) in turn \(ratio(groups)), apart \(ratio(1) / ratio(groups) - 1)")
    }
}
