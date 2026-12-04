import CoreAI
import Foundation
import SiliCore
import Testing

/// **Where a new function's first call pays** (`premier-appel-par-chemin`): a function of bytes never seen (a constant
/// drawn now), loaded by one of three paths — `AIModel(contentsOf:options:)` (`Functions.loaded`'s compilation), the
/// model `AIModel.specialize` returns, `AIModel.specialize` then the model Core AI's cache hands (`AIModelCache.model`) —,
/// its load timed, then its first and second calls; and the same asset loaded again from the cache, its first call.
/// The trivial function of 20/11 (`y = x · c + c`, 64 × 64 f16) on the GPU and the ANE, a product `[512, 2048] ·
/// [2048, 2048]` on the GPU; five draws a path, the paths in turn.
extension Runs {
    @Test(.enabled(if: benchEnabled))
    func benchAFirstCallByLoadingPath() async throws {
        let bench = try await Bench()
        enum Path: String, CaseIterable { case initialized = "init-contents-of", specialized = "specialize-returned", cached = "specialize-then-cache" }
        enum Kind: String { case trivial, product }

        func asset(_ kind: Kind) throws -> (URL, [String: [Int]]) {
            let c = Double(UInt32.random(in: 1...1_000_000)) / 1_000_000
            switch kind {
            case .trivial:
                var m = Aicode.Module(arguments: [("x", Aicode.tensor([64, 64], .f16))])
                let b = m.body
                m.outputs = [("y", b.binary(.add, b.binary(.mul, m.argument("x"), b.scalar(c, .f16)), b.scalar(c, .f16)))]
                return (try Functions.asset(m, try Functions.named(m, prefix: "run-first-call")), ["x": [64, 64], "y": [64, 64]])
            case .product:
                var m = Aicode.Module(arguments: [("x", Aicode.tensor([512, 2048], .f16)), ("w", Aicode.tensor([2048, 2048], .f16))])
                let b = m.body
                let p = b.matmul(m.argument("x"), m.argument("w"), result: Aicode.tensor([512, 2048], .f16))
                m.outputs = [("y", b.binary(.add, p, b.scalar(c, .f16)))]
                return (try Functions.asset(m, try Functions.named(m, prefix: "run-first-call")), ["x": [512, 2048], "w": [2048, 2048], "y": [512, 2048]])
            }
        }
        func main(_ model: AIModel) throws -> InferenceFunction {
            guard let f = try model.loadFunction(named: "main") else { throw Failure("no function main") }
            return f
        }
        func median(_ v: [Double]) -> Double { v.sorted()[v.count / 2] }

        for (kind, unit) in [(Kind.trivial, ComputeUnitKind.gpu), (.trivial, .neuralEngine), (.product, .gpu)] {
            let options = SpecializationOptions(preferredComputeUnitKind: unit)
            let ane = unit == .neuralEngine
            let shapes = try asset(kind).1
            let bytes = shapes.values.map { $0.reduce(1, *) * 2 }.reduce(0, +)
            let arena = try Arena(bench.device, bytes: 4 * Arena.aligned(bytes), apart: 2 * Arena.aligned(bytes))
            var views: [String: View] = [:]
            for (name, shape) in shapes.sorted(by: { $0.key < $1.key }) {
                let n = shape.reduce(1, *)
                let k = ane ? arena.take(surface: shape, element: 2) : arena.take(n * 2)
                memset(arena.pointer(k), 0, n * 2)
                views[name] = View(buffer: arena.buffer(k), type: .float16, shape: shape, surface: ane ? arena.surface(k) : nil)
            }
            func call(_ f: InferenceFunction) async throws -> Double {
                let inputs = views.filter { $0.key != "y" }, outputs = [("y", views["y"]!)]
                let t = DispatchTime.now().uptimeNanoseconds
                if ane { try await Run.neural(f, inputs: inputs, outputs: outputs) } else { try await Run.call(f, bench.stream, inputs: inputs, outputs: outputs) }
                return Functions.seconds(since: t)
            }
            var rows: [Path: [(load: Double, first: Double, second: Double, again: Double)]] = [:]
            for _ in 0..<5 {
                for path in Path.allCases {
                    let url = try asset(kind).0
                    #expect((try? AIModelCache.default.model(for: url, options: options)) == nil, "a drawn asset was in the cache")
                    let t = DispatchTime.now().uptimeNanoseconds
                    let f: InferenceFunction
                    switch path {
                    case .initialized: f = try main(try await AIModel(contentsOf: url, options: options))
                    case .specialized: f = try main(try await AIModel.specialize(contentsOf: url, options: options))
                    case .cached:
                        _ = try await AIModel.specialize(contentsOf: url, options: options)
                        guard let m = try AIModelCache.default.model(for: url, options: options) else { throw Failure("specialized, not in the cache") }
                        f = try main(m)
                    }
                    let load = Functions.seconds(since: t)
                    let first = try await call(f), second = try await call(f)
                    guard let m = try AIModelCache.default.model(for: url, options: options) else { throw Failure("loaded, not in the cache") }
                    let again = try await call(try main(m))
                    rows[path, default: []].append((load, first, second, again))
                    withExtendedLifetime(f) {}
                }
            }
            for path in Path.allCases {
                let r = rows[path]!
                Runs.report(["bench": "first-call", "kind": kind.rawValue, "unit": ane ? "ane" : "gpu", "path": path.rawValue,
                             "load_ms": median(r.map(\.load)) * 1e3, "first_ms": median(r.map(\.first)) * 1e3,
                             "second_ms": median(r.map(\.second)) * 1e3, "cached_first_ms": median(r.map(\.again)) * 1e3,
                             "first_ms_all": r.map { ($0.first * 1e4).rounded() / 10 }])
            }
        }
    }

    /// **A function read from Core AI's disk cache by a new process: does its first call pay?** (`premier-appel-processus-neuf`)
    /// Two runs of this test, two processes of one binary: `SILICORE_FIRST_CALL=specialize` specializes the functions
    /// of run `SILICORE_FIRST_CALL_RUN` (their constants drawn from it: the same bytes in both processes) and leaves,
    /// `warm` specializes them and calls each once (`premier-appel-deja-appele`); `call` reads each from the cache
    /// (none compiled here) and times its first and second calls.
    /// The two kinds of `benchAFirstCallByLoadingPath` on the GPU, the trivial one on the ANE; five functions each.
    @Test(.enabled(if: benchEnabled && ProcessInfo.processInfo.environment["SILICORE_FIRST_CALL"] != nil))
    func benchAFirstCallInANewProcess() async throws {
        let bench = try await Bench()
        let environment = ProcessInfo.processInfo.environment
        let step = environment["SILICORE_FIRST_CALL"]!, run = UInt32(environment["SILICORE_FIRST_CALL_RUN"] ?? "1")!
        for (kind, ane) in [("trivial", false), ("trivial", true), ("product", false)] {
            let options = SpecializationOptions(preferredComputeUnitKind: ane ? .neuralEngine : .gpu)
            let shapes: [String: [Int]] = kind == "trivial" ? ["x": [64, 64], "y": [64, 64]] : ["x": [512, 2048], "w": [2048, 2048], "y": [512, 2048]]
            var rows: [(load: Double, first: Double, second: Double)] = []
            for i in 0..<5 {
                let c = Double((run &* 7919 &+ UInt32(i) &* 104_729 &+ (ane ? 13 : 0) &+ (kind == "product" ? 31 : 0)) % 1_000_000 + 1) / 1_000_001
                var m = Aicode.Module(arguments: shapes.filter { $0.key != "y" }.sorted { $0.key < $1.key }.map { ($0.key, Aicode.tensor($0.value, .f16)) })
                let b = m.body
                if kind == "trivial" {
                    m.outputs = [("y", b.binary(.add, b.binary(.mul, m.argument("x"), b.scalar(c, .f16)), b.scalar(c, .f16)))]
                } else {
                    let p = b.matmul(m.argument("x"), m.argument("w"), result: Aicode.tensor([512, 2048], .f16))
                    m.outputs = [("y", b.binary(.add, p, b.scalar(c, .f16)))]
                }
                let url = try Functions.asset(m, try Functions.named(m, prefix: "run-first-process"))
                if step != "call" { _ = try await AIModel.specialize(contentsOf: url, options: options) }
                if step == "specialize" { continue }
                let t = DispatchTime.now().uptimeNanoseconds
                guard let model = try AIModelCache.default.model(for: url, options: options) else { throw Failure("run \(run): \(url.lastPathComponent) not in the cache") }
                guard let f = try model.loadFunction(named: "main") else { throw Failure("no function main") }
                let load = Functions.seconds(since: t)
                let bytes = shapes.values.map { $0.reduce(1, *) * 2 }.reduce(0, +)
                let arena = try Arena(bench.device, bytes: 4 * Arena.aligned(bytes), apart: 2 * Arena.aligned(bytes))
                var views: [String: View] = [:]
                for (name, shape) in shapes.sorted(by: { $0.key < $1.key }) {
                    let n = shape.reduce(1, *)
                    let k = ane ? arena.take(surface: shape, element: 2) : arena.take(n * 2)
                    memset(arena.pointer(k), 0, n * 2)
                    views[name] = View(buffer: arena.buffer(k), type: .float16, shape: shape, surface: ane ? arena.surface(k) : nil)
                }
                func call() async throws -> Double {
                    let inputs = views.filter { $0.key != "y" }, outputs = [("y", views["y"]!)]
                    let t = DispatchTime.now().uptimeNanoseconds
                    if ane { try await Run.neural(f, inputs: inputs, outputs: outputs) } else { try await Run.call(f, bench.stream, inputs: inputs, outputs: outputs) }
                    return Functions.seconds(since: t)
                }
                let first = try await call()
                if step == "warm" { withExtendedLifetime((f, arena)) {}; continue }
                let second = try await call()
                rows.append((load, first, second))
                withExtendedLifetime((f, arena)) {}
            }
            guard step == "call" else { continue }
            func median(_ v: [Double]) -> Double { v.sorted()[v.count / 2] }
            Runs.report(["bench": "first-call-new-process", "run": run, "kind": kind, "unit": ane ? "ane" : "gpu",
                         "load_ms": median(rows.map(\.load)) * 1e3, "first_ms": median(rows.map(\.first)) * 1e3,
                         "second_ms": median(rows.map(\.second)) * 1e3, "first_ms_all": rows.map { ($0.first * 1e4).rounded() / 10 }])
        }
    }
}
