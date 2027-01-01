import Foundation
@testable import SiliCore
import Testing

/// **A block of two ranges of rows, each of its own weights** (`NeutralGraph.joined`, `Block.Pass.frontier`), on a graph
/// written by hand: a class that computes q, k, v of `long` (`n` rows, no palier's) and of `short` (`m`, a palier's) apart,
/// puts them together short first for its attention, splits what comes out and updates each stream by a product and a gate
/// of its own. Two calls, the first range of the second read apart.
@Suite struct Frontier {
    static let w = 256

    /// `second`: the operation that ends the short stream's side, the long one's an `add.Tensor`.
    static func graph(second: String = "add.Tensor") throws -> NeutralGraph {
        func t(_ shape: String, _ rows: String) -> String { #"{"dtype": "bfloat16", "shape": [\#(shape)], "rows": [\#(rows)]}"# }
        func named(_ n: String, _ t: String) -> String { t.replacingOccurrences(of: "{", with: #"{"name": "\#(n)", "#) }
        let long = t(#"1, "n", 256"#, "1"), short = t(#"1, "m", 256"#, "1"), gate = t("1, 256", "")
        func node(_ name: String, _ op: String, _ args: String, _ out: String...) -> String {
            #"{"name": "\#(name)", "op": "\#(op)", "args": [\#(args)], "out": [\#(out.joined(separator: ", "))]}"#
        }
        func v(_ x: String) -> String { #"{"v": "\#(x)"}"# }
        var ops: [String] = []
        for (side, x, n, type) in [("a", "in0", "n", long), ("b", "in1", "m", short)] {
            for p in ["q", "k", "v"] {
                ops.append(node("\(side)\(p)", "linear.default", "\(v(x)), \(v("blocks.{i}.\(side).\(p).weight"))", type))
                ops.append(node("\(side)\(p)h", "view.default", #"\#(v("\(side)\(p)")), [1, {"e": "\#(n)"}, 2, 128]"#, t(#"1, "\#(n)", 2, 128"#, "1")))
            }
        }
        for p in ["q", "k", "v"] {
            ops.append(node("\(p)c", "cat.default", "[\(v("b\(p)h")), \(v("a\(p)h"))], 1", t(#"1, "m + n", 2, 128"#, "1")))
            ops.append(node("\(p)t", "transpose.int", "\(v("\(p)c")), 1, 2", t(#"1, 2, "m + n", 128"#, "2")))
        }
        ops.append(node("o", "scaled_dot_product_attention.default", "\(v("qt")), \(v("kt")), \(v("vt"))", t(#"1, 2, "m + n", 128"#, "2")))
        ops.append(node("ot", "transpose.int", "\(v("o")), 1, 2", t(#"1, "m + n", 2, 128"#, "1")))
        ops.append(node("of", "view.default", #"\#(v("ot")), [1, {"e": "m + n"}, 256]"#, t(#"1, "m + n", 256"#, "1")))
        ops.append(node("parts", "split_with_sizes.default", #"\#(v("of")), [{"e": "m"}, {"e": "n"}], 1"#, short, long))
        for (side, x, g, k, type, last) in [("a", "in0", "in2", 1, long, "add.Tensor"), ("b", "in1", "in3", 0, short, second)] {
            ops.append(node("\(side)o", "getitem", "\(v("parts")), \(k)", type))
            ops.append(node("\(side)p", "linear.default", "\(v("\(side)o")), \(v("blocks.{i}.\(side).o.weight"))", type))
            ops.append(node("\(side)u", "unsqueeze.default", "\(v(g)), 1", t("1, 1, 256", "")))
            ops.append(node("\(side)g", "mul.Tensor", "\(v("\(side)p")), \(v("\(side)u"))", type))
            ops.append(node("\(side)y", last, "\(v(x)), \(v("\(side)g"))", type))
        }
        let calls = (0..<2).flatMap { k in [
            #"{"name": "c\#(k)", "op": "call", "graph": "blocks", "index": \#(k), "args": [\#(v(k == 0 ? "long" : "l0")), \#(v(k == 0 ? "short" : "s0")), \#(v("ga")), \#(v("gb"))], "out": [\#(long), \#(short)]}"#,
            node("l\(k)", "getitem", "\(v("c\(k)")), 0", long), node("s\(k)", "getitem", "\(v("c\(k)")), 1", short)] }
        let weights = (0..<2).flatMap { k in ["a", "b"].flatMap { s in ["q", "k", "v", "o"].map { p in
            #"{"name": "blocks.\#(k).\#(s).\#(p).weight", "dtype": "bfloat16", "shape": [256, 256], "rows": [], "uses": [["linear.default", 1]]}"# } } }
        return try NeutralGraph(Data("""
        {"schema": 1, "name": "toy.two", "published": "bfloat16",
         "sizes": {"n": {"rows": true, "domain": [1, 1025, 1]}, "m": {"rows": true, "domain": [1, 1025, 1]}},
         "variants": [{"when": [[]],
          "inputs": [\(named("long", long)), \(named("short", short)), \(named("ga", gate)), \(named("gb", gate))],
          "weights": [\(weights.joined(separator: ", "))], "nodes": [\(calls.joined(separator: ", "))],
          "outputs": [{"name": "out", "v": "l1"}],
          "classes": {"blocks": {"inputs": [\(named("in0", long)), \(named("in1", short)), \(named("in2", gate)), \(named("in3", gate))],
           "nodes": [\(ops.joined(separator: ", "))], "outputs": [\(v("ay")), \(v("by"))]}}}]}
        """.utf8))
    }

    /// The weights' file: bf16, or int8 codes for the modules `coded` picks.
    static func file(coded: (String) -> Bool = { _ in false }) throws -> SafeTensors {
        var t: [(String, String, [Int], [UInt8])] = []
        for k in 0..<2 { for s in ["a", "b"] { for p in ["q", "k", "v", "o"] {
            let m = "blocks.\(k).\(s).\(p)"
            t.append((m + ".weight", coded(m) ? "I8" : "BF16", [w, w], [UInt8](repeating: 0, count: w * w * (coded(m) ? 1 : 2))))
            if coded(m) { t.append((m + ".weight_scale", "F32", [w, 1], [UInt8](repeating: 0, count: w * 4))) }
        } } }
        // A file a call, gone once its header is read: these tests read no byte of its weights.
        let path = try safetensors("frontier-\(UUID().uuidString).safetensors", t)
        defer { unlink(path) }
        return try SafeTensors(path)
    }

    /// 700 rows of the first range, 100 of the second at a palier of 128.
    static func block() throws -> GraphBlock { try GraphBlock(graph(), sizes: ["n": 700, "m": 100], paliers: ["m": 128], once: []) }

    static func declaration(_ emission: Aicode.Flow.Emission = .plain(.bf16), ranks: [String: LowRank.Layout] = [:]) throws -> Block.Declaration {
        try block().declaration("two", emission: emission, element: .float16, ranks: ranks)
    }

    /// **One stream of the rows of both**: the operations once, over `m + n` rows, by the names of the range no palier
    /// rounds; what the other reads in their place beside them; the second call on the first's result, the range read apart
    /// its slice.
    @Test func twoStreamsAreWrittenOverOne() throws {
        let g = try Self.graph().joined(paliers: ["m"]), v = g.variants[0], c = try #require(v.classes["blocks"])
        #expect(c.inputs.map(\.name) == ["in0", "in1", "in2"] && c.outputs.count == 1)
        #expect(try c.inputs[0].shape(["n": 700, "m": 100]) == [1, 800, 256])
        #expect(c.nodes.filter { $0.op == "linear.default" }.map { $0.args[1] } == ["q", "k", "v", "o"].map { .value("blocks.{i}.a.\($0).weight") })
        #expect(!c.nodes.contains { ["cat.default", "split_with_sizes.default", "getitem"].contains($0.op) })
        #expect(c.beyond.filter { $0.key.hasPrefix("blocks") }
            == Dictionary(uniqueKeysWithValues: ["q", "k", "v", "o"].map { ("blocks.{i}.a.\($0).weight", "blocks.{i}.b.\($0).weight") }))
        #expect(c.beyond["in1"] == "in2", "each range's gate")
        #expect(v.nodes.map(\.op) == ["cat.default", "call", "call", "slice.Tensor"])
        #expect(v.nodes[0].args[0] == .list([.value("short"), .value("long")]) && v.nodes[2].args[0] == .value("c0") && v.nodes[3].name == "l1")
        // Without a second stream, the graph as it was.
        #expect(try g.joined(paliers: ["m"]).variants[0].nodes.map(\.name) == v.nodes.map(\.name))
    }

    /// **Two ranges not computed alike are refused**, by the operations that differ.
    @Test func rangesNotComputedAlikeAreRefused() throws {
        let g = try Self.graph(second: "sub.Tensor")
        #expect { _ = try g.joined(paliers: ["m"]) } throws: { "\($0)".contains("ay, add.Tensor, and by, sub.Tensor") }
    }

    /// The pass over both, the first range's rows first, the frontier after them, the ANE's rows before it.
    @Test func theFrontierIsAfterTheFirstRangesRows() throws {
        let p = try Self.block().passes
        #expect(p.count == 1 && p[0].rows == 0..<800 && p[0].frontier == 700 && p[0].shareable == 0..<700)
    }

    /// **No call crosses the frontier**: the first range's last stops at it, not at its rows rounded up to 64; the
    /// second's begin there; the ANE's rows, and the call of the unit it waits for, are the first range's.
    @Test func noCallCrossesTheFrontier() throws {
        typealias T = Block.Tile
        let d = try Self.declaration(), f = d.forms[0], p = d.passes[0]
        let either = try #require(f.steps.firstIndex { $0.unit == .either }), gpu = try #require(f.steps.firstIndex { $0.unit == .gpu })
        func calls(_ s: Int, neural: Int = 0, cut: Int? = nil) -> [T] { Block.calls(d, f, s..<s + 1, p, neural: neural, unit: 128, cut: cut) }
        let past = T(start: 700, rows: 128, beyond: true)
        #expect(calls(either) == [T(start: 0, rows: 700), past])
        #expect(calls(either, neural: 256) == [T(start: 256, rows: 444), past])
        #expect(calls(either, cut: 256) == [T(start: 0, rows: 256), T(start: 256, rows: 256), T(start: 512, rows: 188), past])
        #expect(calls(gpu, neural: 256) == [T(start: 0, rows: 128), T(start: 128, rows: 572), past])
        // A form of one range is called over it as over any row.
        var one = f
        one.beyond = [:]
        #expect(Block.calls(d, one, either..<either + 1, p, neural: 0, unit: 128, cut: nil) == [T(start: 0, rows: 828)])
    }

    /// What a call past the frontier binds: a weight, its scales, its target and its low-rank factors with it.
    @Test func whatFollowsAWeightFollowsItPastTheFrontier() {
        var f = Block.Form("s", steps: [])
        f.beyond = ["a": "b", "c": "d"]
        #expect(["a", "a_scale", "a_down", "a_up", "x", Aicode.Flow.target(["a", "c"])].map(f.beyond)
            == ["b", "b_scale", "b_down", "b_up", "x", Aicode.Flow.target(["b", "d"])])
    }

    /// **The two ranges run the same functions**, each call bound to its range's weights and gate; the ANE's functions to
    /// the first range's alone.
    @Test func eachRangeIsBoundToItsOwnWeights() throws {
        for coded in [false, true] {
            let all = try Block.functions(Self.declaration(), files: [Self.file { _ in coded }], share: .told(512))
            let mine = all.filter { !$0.calls.isEmpty && !$0.name.hasPrefix("edge-") }
            #expect(mine.contains { $0.neural } && mine.contains { !$0.neural })
            for f in mine {
                #expect(f.calls.contains { $0.beyond } == !f.neural, "\(f.name)")
                for c in f.calls {
                    #expect(!c.bound.values.contains("unbound"), "\(f.name): \(c.bound)")
                    let read = c.bound.values.filter { $0.contains("blocks.") && !$0.hasPrefix("rows") }
                    #expect(!read.contains { $0.contains(c.beyond ? ".a." : ".b.") }, "\(f.name) \(c.beyond): \(read)")
                }
            }
            // The gates, a tensor each the block's edge writes: never one for both ranges.
            func gates(_ beyond: Bool) -> Set<String> { Set(mine.flatMap(\.calls).filter { $0.beyond == beyond }.flatMap { $0.bound.values.filter { $0.hasPrefix("tensor blocks.modulation") } }) }
            #expect(gates(false) == ["tensor blocks.modulation.0"] && gates(true) == ["tensor blocks.modulation.1"], "\(gates(false)) \(gates(true))")
        }
    }

    /// **A low-rank path follows its range**; two ranges' factors of other ranks are refused, one function reading both.
    @Test func lowRankPathsFollowTheirRange() throws {
        let products = try Self.block().adapted().flatMap(\.products)
        let a = try #require(products.first { $0.key == "blocks.0.a.o" }), b = try #require(products.first { $0.key == "blocks.0.b.o" })
        #expect(b.read == a.name && a.read == a.name)
        let file = try Self.file()
        let ranks = [a.name: LowRank.Layout(rank: 4), b.name: LowRank.Layout(rank: 4)]
        let calls = try Block.functions(Self.declaration(ranks: ranks), files: [file], share: .told(512)).flatMap(\.calls)
        for beyond in [false, true] {
            let factors = Set(calls.filter { $0.beyond == beyond }.flatMap { $0.bound.values.filter { $0.contains("_down") } })
            #expect(factors == Set((0..<2).map { "tensor blocks.\($0).\(beyond ? b.name : a.name)_down" }), "\(factors)")
        }
        for other in [[a.name: LowRank.Layout(rank: 4)], [a.name: LowRank.Layout(rank: 4), b.name: LowRank.Layout(rank: 8)]] {
            #expect(throws: Failure.self) { _ = try Block.flowing(Self.declaration(ranks: other), files: [file]) }
        }
    }

    /// **A file that lays the two ranges' weights otherwise is refused** by their names.
    @Test func rangesLaidOtherwiseAreRefused() throws {
        let file = try Self.file { $0.contains(".a.") }
        #expect { _ = try Block.flowing(Self.declaration(), files: [file]) } throws: { "\($0)".contains("the same function reads on other rows") }
    }
}
