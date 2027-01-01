import Foundation
import Testing
@testable import SiliCore

/// **What reading a matrix of 4-bit blocks as int8 codes takes the CPU**, the file in the system's cache: `[6144, 6144]` drawn,
/// in NVFP4 and in Q4_K, the median of 15 reads. Where the ring reads the weights again at every pass, a block of them has to be read in
/// less than the GPU computes one.
///
///     SILICORE_BENCH=1 swift test -c release --filter benchTheRequantization
///
/// `SILICORE_BENCH_FILE`, a model in NVFP4: every such matrix of it instead, one after the other past the system's cache, as the
/// ring reads them at each pass.
/// The CPU's seconds are said beside the wall's, the process's own and the kernel's: they are what the GPU and the ANE pay for beside them.
@Test(.enabled(if: ProcessInfo.processInfo.environment["SILICORE_BENCH"] != nil)) func benchTheRequantization() throws {
    let side = 6144, n = side * side
    func cpu() -> (own: Double, kernel: Double) {
        var u = rusage()
        getrusage(RUSAGE_SELF, &u)
        func s(_ t: timeval) -> Double { Double(t.tv_sec) + Double(t.tv_usec) / 1e6 }
        return (s(u.ru_utime), s(u.ru_stime))
    }
    func timed(_ file: SafeTensors, _ name: String) throws {
        let t = try #require(file.tensors["w.weight"]), to = UnsafeMutableRawPointer.allocate(byteCount: n, alignment: 64)
        defer { to.deallocate() }
        let before = cpu()
        let times = try (0..<16).map { _ in
            let from = DispatchTime.now().uptimeNanoseconds
            try file.read(t, into: to)
            return Double(DispatchTime.now().uptimeNanoseconds - from) / 1e6
        }.dropFirst().sorted()
        let after = cpu(), each = Double(16 * n) / 1e9
        print(String(format: "BENCH requantize %@: %.2f ms (%.2f to %.2f), %.2f G values/s; CPU %.3f s a G values, the kernel %.3f", name, times[7], times[0], times[14],
                     Double(n) / times[7] / 1e6, (after.own - before.own) / each, (after.kernel - before.kernel) / each))
    }
    if let path = ProcessInfo.processInfo.environment["SILICORE_BENCH_FILE"] {
        let keys = Set((SafeTensors.header(path) ?? [:]).keys.filter { $0.hasSuffix(".weight_scale_2") }.map { String($0.dropLast("_scale_2".count)) })
        let file = try SafeTensors(shards: [path], uncached: true, unfolding: .init(values: false, requantized: keys))
        let matrices = try keys.sorted().map { try #require(file.tensors[$0]) }, sizes = matrices.map { $0.shape.reduce(1, *) }
        let to = UnsafeMutableRawPointer.allocate(byteCount: try #require(sizes.max()), alignment: 64)
        defer { to.deallocate() }
        for pass in 1...2 {
            let from = DispatchTime.now().uptimeNanoseconds, before = cpu()
            for t in matrices { try file.read(t, into: to) }
            let s = Double(DispatchTime.now().uptimeNanoseconds - from) / 1e9
            let after = cpu()
            print(String(format: "BENCH requantize the file, pass %d: %.2f s, %.2f G values/s; CPU %.2f s, the kernel %.2f", pass, s, Double(sizes.reduce(0, +)) / s / 1e9,
                         after.own - before.own, after.kernel - before.kernel))
        }
        return
    }
    func drawn(_ count: Int) -> Data { Data((0..<count).map { UInt8(truncatingIfNeeded: ($0 &* 73 &+ $0 / 7 &* 31 &+ $0 / 256 &* 17) & 0x7f) }) }
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent("requantize-\(UUID())")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let asked = SafeTensors.Unfolding(values: false, requantized: ["w.weight"])

    let groups = side * side / 16, codes = n / 2
    let header = try JSONSerialization.data(withJSONObject: [
        "w.weight": ["dtype": "U8", "shape": [side, side / 2], "data_offsets": [0, codes]],
        "w.weight_scale": ["dtype": "F8_E4M3", "shape": [side, side / 16], "data_offsets": [codes, codes + groups]],
        "w.weight_scale_2": ["dtype": "F32", "shape": [Int](), "data_offsets": [codes + groups, codes + groups + 4]],
    ] as [String: Any])
    let nvfp4 = folder.appendingPathComponent("w.safetensors")
    try (withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) } + header + drawn(codes + groups) + withUnsafeBytes(of: Float(0.0078125)) { Data($0) }).write(to: nvfp4)
    try timed(SafeTensors(shards: [nvfp4.path], unfolding: asked), "NVFP4")

    let kind = GGUF.Blocks.q4K
    func le<T: FixedWidthInteger>(_ x: T) -> Data { withUnsafeBytes(of: x.littleEndian) { Data($0) } }
    var head = Data("GGUF".utf8) + le(UInt32(3)) + le(UInt64(1)) + le(UInt64(0)) + le(UInt64(8)) + Data("w.weight".utf8)
    head += le(UInt32(2)) + le(UInt64(side)) + le(UInt64(side)) + le(GGUF.Blocks.types.first { $0.value == kind }!.key) + le(UInt64(0))
    head += Data(count: (32 - head.count % 32) % 32)
    let gguf = folder.appendingPathComponent("w.gguf")
    try (head + drawn(n / kind.values * kind.bytes)).write(to: gguf)
    try timed(SafeTensors(shards: [gguf.path], unfolding: asked), "Q4_K")
}
