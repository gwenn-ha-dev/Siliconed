import CoreAI
import Foundation
import Metal
import SiliCore
import Testing

// **The boundaries' bench**: what a cut between two functions costs, on which side of a cut a per-row op belongs, what
// reading every row inside one function costs, what a call and an op cost by rows, what Core AI holds for a function
// fused against its parts, what a compilation costs by ops. Synthetic shapes that span the families (widths 2048 to
// 4096, heads of 128, 1 to 16 384 rows), no family's word. Each question a test, each test run alone under the machine
// token, its lines read into `mesures.csv`:
//
//     SILICORE_METAL=1 SILICORE_BENCH=1 swift test -c release --filter <test>
//
// The regime is a block's in a render: `layers` layers chained, each its own weights (sets cycled past the system
// cache), the stream swapped between two buffers from layer to layer, every function waiting for its own call before
// it is called again (`BlockRun`), Core AI's values of the views made once (`Block.values`).

let benchEnabled = metalEnabled && ProcessInfo.processInfo.environment["SILICORE_BENCH"] != nil

extension Runs {
    typealias Flow = Aicode.Flow
    typealias Argument = Aicode.Flow.Argument

    static let hd = 128

    /// A synthetic block's names: per-row tensors of `d` columns over `rows` rows (`K`, `V` read whole, the same buffers
    /// as `k`, `v`), the RoPE tables in f32, weights `[d, d]` and a head gain, a gate.
    static func synthetic(rows: Int, d: Int) -> [String: Argument] {
        var t: [String: Argument] = [:]
        for n in ["x", "y", "p", "t", "q", "k", "v"] { t[n] = .rows(width: d, element: .bf16, count: rows, whole: false, factor: nil) }
        for n in ["K", "V"] { t[n] = .rows(width: d, element: .bf16, count: rows, whole: true, factor: nil) }
        for n in ["cos", "sin"] { t[n] = .rows(width: hd / 2, element: .f32, count: rows, whole: false, factor: nil) }
        for w in ["w", "w2", "wq", "wk", "wv"] { t[w] = .weight(shape: [d, d], element: .bf16, transposed: false) }
        t["g"] = .weight(shape: [hd], element: .bf16, transposed: false)
        t["gate"] = .tensor(bytes: d * 2)
        t["hg"] = .tensor(bytes: hd * 2)
        return t
    }
    static let aliases = ["K": "k", "V": "v"]

    /// **A chain**: its functions, each called once a layer in order over `layers` layers, built and bound.
    final class Chain {
        let functions: [InferenceFunction]
        let names: [String]
        let flops: Int
        /// Per weights' set, layer parity and function, Core AI's values of the inputs; per parity and function, the
        /// outputs' views.
        var valuesBySet: [[[[String: InferenceFunction.AsyncValue]]]] = []
        var outputs: [[[(String, View)]]] = [[], []]
        let arena: Arena, arenaBytes: Int
        let layers: Int, sets: Int

        init(_ bench: Bench, rows: Int, args: [String: Argument], layers: Int, sets: Int, label: String,
             _ bodies: [(Flow) -> Void]) async throws {
            let modules = bodies.map { Flow.module(rows: rows, emission: .plain(.bf16), context: .table(args), $0) }
            (self.layers, self.sets) = (layers, sets)
            flops = modules.map(\.flops).reduce(0, +)
            // Every name's shape and element, as the modules read or write it.
            var shapes: [String: (shape: [Int], element: Aicode.Element)] = [:]
            for m in modules {
                for (n, a) in zip(m.argumentNames, m.body.arguments) { let s = Aicode.shape(a); shapes[n] = (s.shape, s.element) }
                for o in m.outputs { let s = Aicode.shape(m.body.types[o.value]); shapes[o.name] = (s.shape, s.element) }
            }
            func isWeight(_ n: String) -> Bool { if case .weight? = args[n] { true } else { false } }
            // A buffer a name lies in (`K` in `k`); the stream's two buffers alike.
            var buffered: [String: (shape: [Int], element: Aicode.Element)] = [:]
            for (n, s) in shapes where !isWeight(n) { buffered[aliases[n] ?? n] = s }
            if let s = buffered["x"] ?? buffered["y"] { (buffered["x"], buffered["y"]) = (s, s) }
            func bytes(_ s: (shape: [Int], element: Aicode.Element)) -> Int { Arena.aligned(s.element.bytes(s.shape.reduce(1, *))) }
            let total = buffered.values.map(bytes).reduce(0, +) + shapes.filter { isWeight($0.key) }.values.map { sets * bytes($0) }.reduce(0, +)
            let arena = try Arena(bench.device, bytes: total)
            (self.arena, arenaBytes) = (arena, total)
            var rng = Seeded(state: 42)
            func fill(_ key: Int, _ e: Aicode.Element, _ count: Int, _ range: ClosedRange<Double>) {
                let p = arena.pointer(key), v = rng.uniform(count, range)
                for i in 0..<count {
                    switch e {
                    case .f32: p.assumingMemoryBound(to: Float.self)[i] = v[i]
                    default: p.assumingMemoryBound(to: UInt16.self)[i] = BFloat16Bits.rounded(v[i])
                    }
                }
            }
            var keys: [String: Int] = [:], weights: [String: [Int]] = [:]
            for (n, s) in buffered {
                keys[n] = arena.take(bytes(s))
                fill(keys[n]!, s.element, s.shape.reduce(1, *), n == "gate" ? 0...0.1 : -1...1)
            }
            for (n, s) in shapes where isWeight(n) {
                weights[n] = (0..<sets).map { _ in
                    let k = arena.take(bytes(s))
                    fill(k, s.element, s.shape.reduce(1, *), n == "g" ? 0.5...1.5 : -0.02...0.02)
                    return k
                }
            }
            var functions: [InferenceFunction] = [], names: [String] = []
            for (i, m) in modules.enumerated() {
                let name = try Functions.named(m, prefix: "bench-\(label)-\(i)")
                functions.append(try await Functions.load(Functions.folder.appendingPathComponent("\(name).aimodel")))
                names.append(name)
            }
            (self.functions, self.names) = (functions, names)
            // A layer's views: the stream x → y on even layers, y → x on odd ones; the weights of set `layer % sets`.
            func view(_ n: String, parity: Int, set: Int) -> View {
                let s = shapes[n]!
                let buffer = aliases[n] ?? n
                let swapped = parity == 1 && (buffer == "x" || buffer == "y") ? (buffer == "x" ? "y" : "x") : buffer
                let key = isWeight(n) ? weights[n]![set] : keys[swapped]!
                return View(buffer: arena.buffer(key), type: Runs.scalar(s.element), shape: s.shape)
            }
            outputs = [Array(repeating: [], count: modules.count), Array(repeating: [], count: modules.count)]
            // The values made once per weights' set and parity.
            for set in 0..<sets {
                var bySet: [[[String: InferenceFunction.AsyncValue]]] = [[], []]
                for parity in 0..<2 {
                    for m in modules {
                        var ins: [String: InferenceFunction.AsyncValue] = [:]
                        for n in m.argumentNames { ins[n] = Run.value(view(n, parity: parity, set: set)) }
                        bySet[parity].append(ins)
                    }
                }
                valuesBySet.append(bySet)
            }
            for parity in 0..<2 {
                for (i, m) in modules.enumerated() { outputs[parity][i] = m.outputs.map { ($0.name, view($0.name, parity: parity, set: 0)) } }
            }
        }
        convenience init(_ bench: Bench, rows: Int, args: [String: Argument], layers: Int, sets: Int, label: String,
                         _ body: @escaping (Flow) -> Void) async throws {
            try await self.init(bench, rows: rows, args: args, layers: layers, sets: sets, label: label, [body])
        }

        /// One pass: every layer's functions in order, each waiting for its own call before.
        func pass(_ stream: SerialStream) async throws {
            var marks: [Int: Task<UInt64, Never>] = [:]
            for layer in 0..<layers {
                let (parity, set) = (layer % 2, (layer / 2) % sets)
                for i in functions.indices {
                    if let m = marks[i] { _ = await m.value }
                    _ = try await Run.encode(functions[i], stream, inputs: [:], chained: valuesBySet[set][parity][i], outputs: outputs[parity][i])
                    marks[i] = stream.done()
                }
            }
            await Run.finish(stream)
        }
    }

    /// **A language model's pass** (`Layers.through`): one function over every layer, its stream `x` → `y` handed from
    /// call to call as Core AI's values, nothing waited for until the end.
    static func through(_ bench: Bench, _ c: Chain) async throws -> Double {
        try await median(5) {
            var x: InferenceFunction.AsyncValue?
            for layer in 0..<c.layers {
                var ins = c.valuesBySet[layer % c.sets][0][0]
                if let x { ins["x"] = x }
                x = try await Run.encode(c.functions[0], bench.stream, inputs: [:], chained: ins, outputs: [])["y"]
            }
            await Run.finish(bench.stream)
        } / Double(c.layers)
    }

    /// **A warm-up** before a bench's first shape: the first chains of a process ran up to 40 % slow (the same shape
    /// fused, 0.88 ms first against 0.63 ms later, 01/12 on the M5 Pro). Products at 4096 × 3840 for ≈ 3 s.
    static func warm(_ bench: Bench) async throws {
        let c = try await Chain(bench, rows: 4096, args: synthetic(rows: 4096, d: 3840), layers: 28, sets: 4, label: "warm") { f in
            f.write("y", f.product(f.rows("x"), "w"))
        }
        for _ in 0..<20 { try await c.pass(bench.stream) }
    }

    /// The median of a pass's seconds (`median`: two first dropped), per layer.
    static func perLayer(_ bench: Bench, _ c: Chain, passes: Int = 5) async throws -> Double {
        try await median(passes) { try await c.pass(bench.stream) } / Double(c.layers)
    }

    static func report(_ fields: [String: Any]) {
        let data = try! JSONSerialization.data(withJSONObject: fields, options: [.sortedKeys])
        print("BENCH " + String(decoding: data, as: UTF8.self))
    }

    // MARK: - The pieces

    static func normRope(_ f: Flow, _ p: Flow.Value, d: Int) -> Flow.Value {
        let r = f.rows
        let (cos, sin) = (f.rows("cos", shape: [r, 1, hd / 2]), f.rows("sin", shape: [r, 1, hd / 2]))
        return f.reshape(f.rope(f.headNorm(p, heads: d / hd, eps: 1e-5, gain: .weight("g")), cos: cos, sin: sin, .halves), [1, r, d])
    }
    static func headsFirst(_ f: Flow, _ t: Flow.Value, d: Int) -> Flow.Value {
        f.reshape(f.transpose(f.reshape(t, [f.rows, d / hd, hd]), [1, 0, 2]), [1, d / hd, f.rows, hd])
    }
    static func keysFirst(_ f: Flow, _ t: Flow.Value, d: Int) -> Flow.Value {
        f.transpose(f.reshape(t, [1, f.rows, d / hd, hd]), [0, 2, 1, 3])
    }
    static func rowsFirst(_ f: Flow, _ o: Flow.Value, d: Int) -> Flow.Value {
        f.reshape(f.transpose(f.reshape(o, [d / hd, f.rows, hd]), [1, 0, 2]), [1, f.rows, d])
    }
    static func gate(_ f: Flow, d: Int) -> Flow.Value { f.tensor("gate", [1, 1, d]) }

    /// A product's tail: `norm` the head norm alone, `rope` the RoPE alone (f32, `wide`), `ropeNarrow` the RoPE in the
    /// stream's element, `normRopeNarrow` both with the RoPE so; `headGain` read by heads and scaled by a head's gain (no
    /// reduction), `rowNorm` an RMS norm over the whole row (a reduction, no heads).
    enum Tail: String, CaseIterable { case add, gelu, normRope, norm, rope, ropeNarrow, normRopeNarrow, headGain, rowNorm }
    static func tail(_ f: Flow, _ p: Flow.Value, _ t: Tail, d: Int) -> Flow.Value {
        let r = f.rows
        func heads(_ v: Flow.Value) -> Flow.Value { f.reshape(v, [r, d / hd, hd]) }
        func rope(_ v: Flow.Value, wide: Bool) -> Flow.Value {
            f.rope(v, cos: f.rows("cos", shape: [r, 1, hd / 2]), sin: f.rows("sin", shape: [r, 1, hd / 2]), .halves, wide: wide)
        }
        func norm(_ v: Flow.Value) -> Flow.Value { f.headNorm(v, heads: d / hd, eps: 1e-5, gain: .weight("g")) }
        let y: Flow.Value
        switch t {
        case .add: return p
        case .gelu: return f.gelu(p)
        case .normRope: return normRope(f, p, d: d)
        case .norm: y = norm(p)
        case .rope: y = rope(heads(p), wide: true)
        case .ropeNarrow: y = rope(heads(p), wide: false)
        case .normRopeNarrow: y = rope(norm(p), wide: false)
        case .headGain: y = f.mul(heads(p), f.tensor("hg", [1, 1, hd]))
        case .rowNorm: return f.rmsNorm(p, eps: 1e-5)
        }
        return f.reshape(y, [1, r, d])
    }

    // MARK: - 1. A cut after a product

    /// **What a cut right after a product costs**: x · W then a tail (nothing, GELU, head norm and RoPE) added to the
    /// stream under a gate, in one function, or in two (the product written, read back by the tail's). Bars set before:
    /// a cut is worth avoiding wherever it costs ≥ 1 % of the layer at some shape; its cost per byte cut against the
    /// bytes it writes and reads again (a cost well past the traffic is lost fusion).
    @Test(.enabled(if: benchEnabled))
    func benchACutAfterAProduct() async throws {
        let bench = try await Bench()
        for d in [2048, 3840] {
            for rows in [256, 1024, 4096, 16384] {
                let args = Self.synthetic(rows: rows, d: d)
                for t in [Tail.add, .gelu, .normRope] {
                    let fused = try await Chain(bench, rows: rows, args: args, layers: 28, sets: 4, label: "cut1-f") { f in
                        f.write("y", f.update(f.rows("x"), plus: Self.tail(f, f.product(f.rows("x"), "w"), t, d: d), gate: Self.gate(f, d: d)))
                    }
                    let cut = try await Chain(bench, rows: rows, args: args, layers: 28, sets: 4, label: "cut1-c", [
                        { f in f.write("p", f.product(f.rows("x"), "w")) },
                        { f in f.write("y", f.update(f.rows("x"), plus: Self.tail(f, f.rows("p"), t, d: d), gate: Self.gate(f, d: d))) },
                    ])
                    let (a, b) = (try await Self.perLayer(bench, fused), try await Self.perLayer(bench, cut))
                    let traffic = Double(2 * rows * d * 2 + rows * d * 2)   // p written and read, x read again
                    Self.report(["bench": "cut-after-product", "d": d, "rows": rows, "tail": t.rawValue,
                                 "fused_ms": a * 1e3, "cut_ms": b * 1e3, "cut_over_fused": b / a - 1,
                                 "cut_cost_us": (b - a) * 1e6, "cut_gb_per_s": traffic / max(b - a, 1e-9) / 1e9,
                                 "fused_tflops": Double(fused.flops) / a / 1e12])
                }
            }
        }
    }

    /// **Where a fused tail loses** (`banc-queue-fondue-au-produit`): the head norm, the RoPE, the RoPE in the stream's
    /// element, fused in their product against cut after it. Bar set before: fused ≤ cut + 1 % at 1024 and 4096 rows of
    /// 2048 and 3840, for the tail the design would write.
    @Test(.enabled(if: benchEnabled))
    func benchAFusedTail() async throws {
        let bench = try await Bench()
        try await Self.warm(bench)
        for d in [2048, 3840] {
            for rows in [1024, 4096] {
                let args = Self.synthetic(rows: rows, d: d)
                for t in ProcessInfo.processInfo.environment["SILICORE_BENCH_TAILS"].map({ $0.split(separator: ",").map { Tail(rawValue: String($0))! } })
                    ?? [Tail.add, .norm, .rope, .ropeNarrow, .normRope, .normRopeNarrow] {
                    let fused = try await Chain(bench, rows: rows, args: args, layers: 28, sets: 4, label: "tail-f") { f in
                        f.write("y", f.update(f.rows("x"), plus: Self.tail(f, f.product(f.rows("x"), "w"), t, d: d), gate: Self.gate(f, d: d)))
                    }
                    let cut = try await Chain(bench, rows: rows, args: args, layers: 28, sets: 4, label: "tail-c", [
                        { f in f.write("p", f.product(f.rows("x"), "w")) },
                        { f in f.write("y", f.update(f.rows("x"), plus: Self.tail(f, f.rows("p"), t, d: d), gate: Self.gate(f, d: d))) },
                    ])
                    let (a, b) = (try await Self.perLayer(bench, fused), try await Self.perLayer(bench, cut))
                    Self.report(["bench": "fused-tail", "d": d, "rows": rows, "tail": t.rawValue,
                                 "fused_ms": a * 1e3, "cut_ms": b * 1e3, "fused_over_cut": a / b - 1])
                }
            }
        }
    }

    /// **A head before a product** (`banc-queue-fondue-au-produit`): what reads x before its product — an RMS norm over
    /// the row, a GELU, read by heads and scaled — fused with the product against cut before it. Bar set before: the
    /// same as the tail's, fused ≤ cut + 1 %.
    @Test(.enabled(if: benchEnabled))
    func benchAFusedHead() async throws {
        let bench = try await Bench()
        try await Self.warm(bench)
        for d in [2048, 3840] {
            for rows in [1024, 4096] {
                let args = Self.synthetic(rows: rows, d: d)
                for t in [Tail.rowNorm, .gelu, .headGain] {
                    let fused = try await Chain(bench, rows: rows, args: args, layers: 28, sets: 4, label: "head-f") { f in
                        f.write("y", f.update(f.rows("x"), plus: f.product(Self.tail(f, f.rows("x"), t, d: d), "w"), gate: Self.gate(f, d: d)))
                    }
                    let cut = try await Chain(bench, rows: rows, args: args, layers: 28, sets: 4, label: "head-c", [
                        { f in f.write("p", Self.tail(f, f.rows("x"), t, d: d)) },
                        { f in f.write("y", f.update(f.rows("x"), plus: f.product(f.rows("p"), "w"), gate: Self.gate(f, d: d))) },
                    ])
                    let (a, b) = (try await Self.perLayer(bench, fused), try await Self.perLayer(bench, cut))
                    Self.report(["bench": "fused-head", "d": d, "rows": rows, "head": t.rawValue,
                                 "fused_ms": a * 1e3, "cut_ms": b * 1e3, "fused_over_cut": a / b - 1])
                }
            }
        }
    }

    // MARK: - A whole block

    /// A transformer block's names: the stream, the tensors between its functions, the MLP's hidden `h` of `3 d`.
    static func block(rows: Int, d: Int) -> [String: Argument] {
        var t = synthetic(rows: rows, d: d)
        for n in ["a", "a2", "o", "x1", "q0", "k0"] { t[n] = .rows(width: d, element: .bf16, count: rows, whole: false, factor: nil) }
        t["h"] = .rows(width: 3 * d, element: .bf16, count: rows, whole: false, factor: nil)
        t["wo"] = .weight(shape: [d, d], element: .bf16, transposed: false)
        t["up"] = .weight(shape: [d, 3 * d], element: .bf16, transposed: false)
        t["down"] = .weight(shape: [3 * d, d], element: .bf16, transposed: false)
        for n in ["sc", "sh"] { t[n] = .tensor(bytes: d * 2) }
        return t
    }

    /// **A whole block, cut two ways** (`banc-bloc-entier`): a DiT's block — the norm modulated, q k v, q and k normed
    /// and rotated, the attention over every row, its projection added under a gate, the norm modulated, the MLP up, its
    /// GELU, down, added under a gate — in two functions cut before the attention (as `main` cuts a block), or each
    /// product alone with its elementwise tail, what lies between products in functions of their own, the attention
    /// alone. Bar set before: products alone ≤ two functions − 1 % at 1024 and 4096 rows, ≤ + 1 % at 16 384.
    @Test(.enabled(if: benchEnabled))
    func benchAWholeBlock() async throws {
        let bench = try await Bench()
        try await Self.warm(bench)
        let scale = 1 / Double(Self.hd).squareRoot()
        for d in [2048, 3840] {
            for rows in [1024, 4096, 16384] {
                let args = Self.block(rows: rows, d: d)
                func normed(_ f: Flow, _ x: Flow.Value) -> Flow.Value {
                    f.modulate(f.rmsNorm(x, eps: 1e-6), scale: f.tensor("sc", [1, 1, d]), shift: f.tensor("sh", [1, 1, d]))
                }
                func attended(_ f: Flow, _ q: Flow.Value) -> Flow.Value {
                    Self.rowsFirst(f, f.attention(Self.headsFirst(f, q, d: d), Self.keysFirst(f, f.rows("K", shape: [1, rows, d]), d: d),
                                                  Self.keysFirst(f, f.rows("V", shape: [1, rows, d]), d: d), scale: scale, symbol: "sdpa"), d: d)
                }
                func gated(_ f: Flow, _ x: Flow.Value, _ delta: Flow.Value) -> Flow.Value { f.update(x, plus: delta, gate: Self.gate(f, d: d)) }
                let two = try await Chain(bench, rows: rows, args: args, layers: 28, sets: 4, label: "block-2", [
                    { f in
                        let qkv = f.products(normed(f, f.rows("x")), ["wq", "wk", "wv"])
                        f.write("q", Self.normRope(f, qkv[0], d: d)); f.write("k", Self.normRope(f, qkv[1], d: d)); f.write("v", qkv[2])
                    },
                    { f in
                        let x1 = gated(f, f.rows("x"), f.product(attended(f, f.rows("q")), "wo"))
                        let h = f.gelu(f.product(normed(f, x1), "up"))
                        f.write("y", gated(f, x1, f.product(h, "down")))
                    },
                ])
                let alone = try await Chain(bench, rows: rows, args: args, layers: 28, sets: 4, label: "block-alone", [
                    { f in f.write("a", normed(f, f.rows("x"))) },
                    { f in let qkv = f.products(f.rows("a"), ["wq", "wk", "wv"]); f.write("q0", qkv[0]); f.write("k0", qkv[1]); f.write("v", qkv[2]) },
                    { f in f.write("q", Self.normRope(f, f.rows("q0"), d: d)); f.write("k", Self.normRope(f, f.rows("k0"), d: d)) },
                    { f in f.write("o", attended(f, f.rows("q"))) },
                    { f in f.write("x1", gated(f, f.rows("x"), f.product(f.rows("o"), "wo"))) },
                    { f in f.write("a2", normed(f, f.rows("x1"))) },
                    { f in f.write("h", f.gelu(f.product(f.rows("a2"), "up"))) },
                    { f in f.write("y", gated(f, f.rows("x1"), f.product(f.rows("h", shape: [1, rows, 3 * d]), "down"))) },
                ])
                let (a, b) = (try await Self.perLayer(bench, two), try await Self.perLayer(bench, alone))
                Self.report(["bench": "whole-block", "d": d, "rows": rows, "two_ms": a * 1e3, "alone_ms": b * 1e3, "alone_over_two": b / a - 1,
                             "two_tflops": Double(two.flops) / a / 1e12])
            }
        }
    }

    // MARK: - 2. The side of a cut a per-row op belongs to

    /// **Where a per-row tail goes, around a cut it does not force**: a product's output normed and rotated by heads
    /// (the RoPE), then read by a product (row by row) or by an attention (every key), the cut between them; the tail
    /// with its producer, or with its consumer. Bar set before: a side wins where it is ≥ 1 % of the layer faster at
    /// every shape, the same side for both consumers; else the side is no rule.
    @Test(.enabled(if: benchEnabled))
    func benchTheSideOfACut() async throws {
        let bench = try await Bench()
        for d in [2048, 3840] {
            for rows in [1024, 4096, 16384] {
                let args = Self.synthetic(rows: rows, d: d)
                for consumer in ["product", "attention"] {
                    func consume(_ f: Flow, _ t: Flow.Value) {
                        let delta: Flow.Value
                        if consumer == "product" {
                            delta = f.product(t, "w2")
                        } else {
                            let o = f.attention(Self.headsFirst(f, t, d: d), Self.keysFirst(f, f.rows("K", shape: [1, rows, d]), d: d),
                                                Self.keysFirst(f, f.rows("V", shape: [1, rows, d]), d: d), scale: 1 / Double(Self.hd).squareRoot(), symbol: "sdpa")
                            delta = Self.rowsFirst(f, o, d: d)
                        }
                        f.write("y", f.update(f.rows("x"), plus: delta, gate: Self.gate(f, d: d)))
                    }
                    let withProducer = try await Chain(bench, rows: rows, args: args, layers: 28, sets: 4, label: "side-p", [
                        { f in f.write("t", Self.normRope(f, f.product(f.rows("x"), "wq"), d: d)) },
                        { f in consume(f, f.rows("t")) },
                    ])
                    let withConsumer = try await Chain(bench, rows: rows, args: args, layers: 28, sets: 4, label: "side-c", [
                        { f in f.write("p", f.product(f.rows("x"), "wq")) },
                        { f in consume(f, Self.normRope(f, f.rows("p"), d: d)) },
                    ])
                    let (a, b) = (try await Self.perLayer(bench, withProducer), try await Self.perLayer(bench, withConsumer))
                    Self.report(["bench": "side-of-cut", "d": d, "rows": rows, "consumer": consumer,
                                 "with_producer_ms": a * 1e3, "with_consumer_ms": b * 1e3, "consumer_over_producer": b / a - 1])
                }
            }
        }
    }

    // MARK: - 3. Reading every row inside a function

    /// **An attention whose keys its own function computes**, against keys written by the function before and read
    /// whole: q, k, v the products of x, q and k normed and rotated, the attention over every row, its output added to
    /// the stream. One function (a call over every row), or two cut before the attention. Bar set before: one function
    /// is the rule where it is ≥ 1 % faster at every shape; two, where it is ≥ 1 % slower at some.
    @Test(.enabled(if: benchEnabled))
    func benchEveryRowInsideAFunction() async throws {
        let bench = try await Bench()
        let scale = 1 / Double(Self.hd).squareRoot()
        for d in [2048, 3840] {
            for rows in [1024, 4096, 16384] {
                let args = Self.synthetic(rows: rows, d: d)
                let one = try await Chain(bench, rows: rows, args: args, layers: 28, sets: 4, label: "whole-1") { f in
                    let qkv = f.products(f.rows("x"), ["wq", "wk", "wv"])
                    let o = f.attention(Self.headsFirst(f, Self.normRope(f, qkv[0], d: d), d: d), Self.keysFirst(f, Self.normRope(f, qkv[1], d: d), d: d),
                                        Self.keysFirst(f, qkv[2], d: d), scale: scale, symbol: "sdpa")
                    f.write("y", f.update(f.rows("x"), plus: Self.rowsFirst(f, o, d: d), gate: Self.gate(f, d: d)))
                }
                let two = try await Chain(bench, rows: rows, args: args, layers: 28, sets: 4, label: "whole-2", [
                    { f in
                        let qkv = f.products(f.rows("x"), ["wq", "wk", "wv"])
                        f.write("q", Self.normRope(f, qkv[0], d: d)); f.write("k", Self.normRope(f, qkv[1], d: d)); f.write("v", qkv[2])
                    },
                    { f in
                        let o = f.attention(Self.headsFirst(f, f.rows("q"), d: d), Self.keysFirst(f, f.rows("K", shape: [1, rows, d]), d: d),
                                            Self.keysFirst(f, f.rows("V", shape: [1, rows, d]), d: d), scale: scale, symbol: "sdpa")
                        f.write("y", f.update(f.rows("x"), plus: Self.rowsFirst(f, o, d: d), gate: Self.gate(f, d: d)))
                    },
                ])
                let (a, b) = (try await Self.perLayer(bench, one), try await Self.perLayer(bench, two))
                Self.report(["bench": "every-row-inside", "d": d, "rows": rows, "one_ms": a * 1e3, "two_ms": b * 1e3, "one_over_two": a / b - 1])
            }
        }
    }

    // MARK: - 4. A call and an op, by rows

    /// **What a call and an op cost, by rows**: 36 layers chained, each a function of `ops` RMS norms over x (each a
    /// reduction, a kernel of its own), from 1 row to 4096; and a product of `d` × `d` over a few rows, its weights
    /// read once a layer (36 sets, as a language model's layers). Read: a call's fixed cost (the ops' slope at 0), an
    /// op's (the slope), and the rows where they stop mattering beside the work; the product against its bytes. Bar set
    /// before: a regime is « of calls » where the fixed costs are ≥ half the layer.
    @Test(.enabled(if: benchEnabled))
    func benchACallAndAnOpByRows() async throws {
        let bench = try await Bench()
        let d = 4096
        for rows in [1, 16, 256, 4096] {
            let args = Self.synthetic(rows: rows, d: d)
            for ops in [1, 4, 16, 64] {
                let c = try await Chain(bench, rows: rows, args: args, layers: 36, sets: 1, label: "ops") { f in
                    var v = f.rows("x")
                    for _ in 0..<ops { v = f.rmsNorm(v, eps: 1e-6) }
                    f.write("y", v)
                }
                Self.report(["bench": "call-and-op", "d": d, "rows": rows, "ops": ops, "per_call_us": try await Self.perLayer(bench, c) * 1e6,
                             "through_us": try await Self.through(bench, c) * 1e6])
            }
            if rows <= 256 {
                // The weights `[in, out]` (x · W, as the engine lays a float product today) and `[out, in]` (x · Wᵀ, as the
                // file lays it). Bar set before: a layout is the rule at few rows where it is ≥ 10 % faster at 1 and 16 rows.
                for transposed in [false, true] {
                    var a = args
                    a["w"] = .weight(shape: [d, d], element: .bf16, transposed: transposed)
                    let c = try await Chain(bench, rows: rows, args: a, layers: 36, sets: 36, label: "row-product-\(transposed)") { f in
                        f.write("y", f.product(f.rows("x"), "w"))
                    }
                    let (s, t) = (try await Self.perLayer(bench, c), try await Self.through(bench, c))
                    Self.report(["bench": "row-product", "d": d, "rows": rows, "layout": transposed ? "out-in" : "in-out",
                                 "per_call_us": s * 1e6, "weights_gb_per_s": Double(d * d * 2) / s / 1e9,
                                 "through_us": t * 1e6, "through_gb_per_s": Double(d * d * 2) / t / 1e9])
                }
            }
        }
    }

    // MARK: - 5. What Core AI holds for a function fused against its parts

    /// **Core AI's share of a pass**, fused against cut (the attention's two shapes above, and the product's tail), at
    /// 4096 and 16 384 rows of 3840: what stays held between passes, the arena aside, and what a pass adds at its peak
    /// (`share`). Bar set before: a fused function can be bounded by its parts where its
    /// share is ≤ the cut's at every shape.
    @Test(.enabled(if: benchEnabled))
    func benchCoreAIsShareFusedAgainstCut() async throws {
        let bench = try await Bench()
        let d = 3840, scale = 1 / Double(Self.hd).squareRoot()
        for rows in [4096, 16384] {
            let args = Self.synthetic(rows: rows, d: d)
            let cases: [(String, [(Flow) -> Void])] = [
                ("attention-one", [{ f in
                    let qkv = f.products(f.rows("x"), ["wq", "wk", "wv"])
                    let o = f.attention(Self.headsFirst(f, Self.normRope(f, qkv[0], d: d), d: d), Self.keysFirst(f, Self.normRope(f, qkv[1], d: d), d: d),
                                        Self.keysFirst(f, qkv[2], d: d), scale: scale, symbol: "sdpa")
                    f.write("y", f.update(f.rows("x"), plus: Self.rowsFirst(f, o, d: d), gate: Self.gate(f, d: d)))
                }]),
                ("attention-two", [
                    { f in
                        let qkv = f.products(f.rows("x"), ["wq", "wk", "wv"])
                        f.write("q", Self.normRope(f, qkv[0], d: d)); f.write("k", Self.normRope(f, qkv[1], d: d)); f.write("v", qkv[2])
                    },
                    { f in
                        let o = f.attention(Self.headsFirst(f, f.rows("q"), d: d), Self.keysFirst(f, f.rows("K", shape: [1, rows, d]), d: d),
                                            Self.keysFirst(f, f.rows("V", shape: [1, rows, d]), d: d), scale: scale, symbol: "sdpa")
                        f.write("y", f.update(f.rows("x"), plus: Self.rowsFirst(f, o, d: d), gate: Self.gate(f, d: d)))
                    },
                ]),
                ("tail-fused", [{ f in
                    f.write("y", f.update(f.rows("x"), plus: Self.normRope(f, f.product(f.rows("x"), "w"), d: d), gate: Self.gate(f, d: d)))
                }]),
                ("tail-cut", [
                    { f in f.write("p", f.product(f.rows("x"), "w")) },
                    { f in f.write("y", f.update(f.rows("x"), plus: Self.normRope(f, f.rows("p"), d: d), gate: Self.gate(f, d: d))) },
                ]),
            ]
            // One case a process (`SILICORE_BENCH_CASE=<case>-<rows>`): what Core AI keeps of a case is let go during the next.
            let only = ProcessInfo.processInfo.environment["SILICORE_BENCH_CASE"]
            for (name, bodies) in cases where only == nil || only == "\(name)-\(rows)" {
                // Held: what stays between passes (the settled footprint after them, less the one before the chain and
                // its arena: the functions and their intermediates); share: what a pass adds at its peak over it.
                let before = Memory.settled(50)
                let c = try await Chain(bench, rows: rows, args: args, layers: 4, sets: 1, label: "share-\(name)", bodies)
                let transient = try await share { try await c.pass(bench.stream) }
                let held = Memory.settled(50) - before - c.arenaBytes
                Self.report(["bench": "core-ai-share", "d": d, "rows": rows, "case": name,
                             "held_mib": Double(held) / 1048576, "share_mib": Double(transient) / 1048576])
            }
        }
    }

    // MARK: - 6. A compilation, by ops

    /// **What Core AI's compilation costs by ops**: functions of 4, 64 and 256 RMS norms over 4096 rows of 3840, and the
    /// attention fused against its two parts, each compiled anew (its specializations erased first). Bar set before:
    /// fusing costs compilation where the fused function takes ≥ 1.2 × its parts' sum.
    @Test(.enabled(if: benchEnabled))
    func benchACompilationByOps() async throws {
        // 2048 rows of 3072: shapes no other bench compiles (Core AI's cache hands back the same bytes under any name).
        let rows = 2048, d = 3072, scale = 1 / Double(Self.hd).squareRoot()
        let args = Self.synthetic(rows: rows, d: d)
        func compiled(_ m: Aicode.Module, _ label: String) async throws -> Double {
            let name = try Functions.named(m, prefix: "bench-compile-\(label)")
            _ = Functions.eraseSpecializations(of: [name])
            let t = DispatchTime.now().uptimeNanoseconds
            let (_, fresh) = try await Functions.loaded(Functions.folder.appendingPathComponent("\(name).aimodel"))
            let seconds = Functions.seconds(since: t)
            if !fresh { Self.report(["bench": "compile-cached", "label": label, "seconds": seconds]) }
            return seconds
        }
        _ = try await Bench()
        for ops in [4, 64, 256] {
            let m = Flow.module(rows: rows, emission: .plain(.bf16), context: .table(args)) { f in
                var v = f.rows("x")
                for _ in 0..<ops { v = f.rmsNorm(v, eps: 1e-6) }
                f.write("y", v)
            }
            Self.report(["bench": "compile-by-ops", "ops": ops, "seconds": try await compiled(m, "ops\(ops)")])
        }
        let one = Flow.module(rows: rows, emission: .plain(.bf16), context: .table(args)) { f in
            let qkv = f.products(f.rows("x"), ["wq", "wk", "wv"])
            let o = f.attention(Self.headsFirst(f, Self.normRope(f, qkv[0], d: d), d: d), Self.keysFirst(f, Self.normRope(f, qkv[1], d: d), d: d),
                                Self.keysFirst(f, qkv[2], d: d), scale: scale, symbol: "sdpa")
            f.write("y", f.update(f.rows("x"), plus: Self.rowsFirst(f, o, d: d), gate: Self.gate(f, d: d)))
        }
        let first = Flow.module(rows: rows, emission: .plain(.bf16), context: .table(args)) { f in
            let qkv = f.products(f.rows("x"), ["wq", "wk", "wv"])
            f.write("q", Self.normRope(f, qkv[0], d: d)); f.write("k", Self.normRope(f, qkv[1], d: d)); f.write("v", qkv[2])
        }
        let second = Flow.module(rows: rows, emission: .plain(.bf16), context: .table(args)) { f in
            let o = f.attention(Self.headsFirst(f, f.rows("q"), d: d), Self.keysFirst(f, f.rows("K", shape: [1, rows, d]), d: d),
                                Self.keysFirst(f, f.rows("V", shape: [1, rows, d]), d: d), scale: scale, symbol: "sdpa")
            f.write("y", f.update(f.rows("x"), plus: Self.rowsFirst(f, o, d: d), gate: Self.gate(f, d: d)))
        }
        let (a, b, c) = (try await compiled(one, "fused"), try await compiled(first, "part1"), try await compiled(second, "part2"))
        Self.report(["bench": "compile-fused", "fused_s": a, "parts_s": b + c, "fused_over_parts": a / (b + c)])
    }
}
