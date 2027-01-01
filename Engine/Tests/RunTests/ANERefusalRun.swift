import CoreAI
import Foundation
import SiliCore
import Synchronization
import Testing

/// **A function the ANE refuses is told** (`Functions.refusal`), Core AI computing it on the GPU without an error: in f32, which
/// no ANE computes; at its first load and from the cache; the same in f16 is not.
extension Runs {
    @Test(.enabled(if: metalEnabled))
    func aFunctionTheANERefusesIsTold() async throws {
        _ = try await Bench()
        let refused = Mutex([String]())
        let observation = Stages.observe { if case .refused(let f) = $0 { refused.withLock { $0.append(f) } } }
        defer { observation.cancel() }
        func asset(_ e: Aicode.Element) throws -> URL {
            var m = Aicode.Module(arguments: [("x", Aicode.tensor([1, 512, 512], e)), ("w", Aicode.tensor([1, 512, 512], e))])
            let b = m.body, c = Double(UInt32.random(in: 1...1_000_000)) / 1_000_000
            m.outputs = [("y", b.matmul(b.binary(.mul, m.argument("x"), b.scalar(c, e)), m.argument("w"), result: Aicode.tensor([1, 512, 512], e)))]
            return try Functions.asset(m, try Functions.named(m, prefix: "run-ane-refusal"))
        }
        let (taken, wide) = (try asset(.f16), try asset(.f32))
        for _ in 0..<2 { _ = try await Functions.load(taken, unit: .neuralEngine) }
        #expect(refused.withLock { $0 } == [], "f16 told refused")
        // Its program let go first: a load is judged on what the ANE holds before and after it.
        for _ in 0..<200 where Memory.neural() > 0 { try await Task.sleep(for: .milliseconds(10)) }
        for _ in 0..<2 { _ = try await Functions.load(wide, unit: .neuralEngine) }
        #expect(refused.withLock { $0 } == [wide.lastPathComponent], "told once")
    }
}
