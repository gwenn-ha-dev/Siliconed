import Foundation
@testable import SiliCore
import Testing

/// **A program of planes cut into layers of bands** (`GraphBands`), on a small graph as the reader writes one: a 3×3 on
/// the input, a resnet of one class called once, an ×2 by the CPU's tables and a 3×3, a padding and a 3×3 at stride 2, a
/// product of every row, a GroupNorm, two 3×3 in a row.
@Suite struct GraphBandsCut {
    static func conv(_ name: String, _ x: String, _ w: String, _ shape: [Any], stride: Int = 1, pad: Int = 1) -> String {
        """
        {"name": "\(name)", "op": "convolution.default", "args": [{"v": "\(x)"}, {"v": "\(w).weight"}, {"v": "\(w).bias"}, [\(stride), \(stride)], [\(pad), \(pad)], [1, 1], false, [0, 0], 1],
         "out": [{"dtype": "bfloat16", "shape": \(json(shape)), "rows": [2]}]}
        """
    }
    static func json(_ a: [Any]) -> String { "[" + a.map { $0 is String ? "\"\($0)\"" : "\($0)" }.joined(separator: ", ") + "]" }
    static func weight(_ name: String, _ shape: [Int]) -> String { "{\"name\": \"\(name)\", \"dtype\": \"bfloat16\", \"shape\": \(shape), \"rows\": []}" }
    static func node(_ name: String, _ op: String, _ args: String, _ out: String, kwargs: String = "{}") -> String {
        "{\"name\": \"\(name)\", \"op\": \"\(op)\", \"args\": \(args), \"kwargs\": \(kwargs), \"out\": [\(out)]}"
    }
    static func plane(_ c: Int, _ h: String = "h", _ w: String = "w", _ e: String = "bfloat16") -> String {
        "{\"dtype\": \"\(e)\", \"shape\": [1, \(c), \"\(h)\", \"\(w)\"], \"rows\": [2]}"
    }

    static let graph: String = {
        let hw = "h * w"
        let weights = [weight("conv_in.weight", [8, 4, 3, 3]), weight("conv_in.bias", [8]),
                       weight("blocks.0.norm1.weight", [8]), weight("blocks.0.norm1.bias", [8]),
                       weight("blocks.0.conv1.weight", [8, 8, 3, 3]), weight("blocks.0.conv1.bias", [8]),
                       weight("blocks.0.norm2.weight", [8]), weight("blocks.0.norm2.bias", [8]),
                       weight("blocks.0.conv2.weight", [8, 8, 3, 3]), weight("blocks.0.conv2.bias", [8]),
                       weight("up.weight", [8, 8, 3, 3]), weight("up.bias", [8]), weight("down.weight", [8, 8, 3, 3]), weight("down.bias", [8]),
                       weight("proj.weight", [8, 8]), weight("proj.bias", [8]), weight("norm.weight", [8]), weight("norm.bias", [8]),
                       weight("out1.weight", [8, 8, 3, 3]), weight("out1.bias", [8]), weight("out2.weight", [4, 8, 3, 3]), weight("out2.bias", [4])]
        func table(_ p: String, _ size: String, rows: Bool) -> [String] {
            let r = rows ? "[0]" : "[]"
            return [node("\(p)0", "arange.default", "[{\"e\": \"2 * \(size)\"}]", "{\"dtype\": \"float32\", \"shape\": [\"2 * \(size)\"], \"rows\": \(r)}", kwargs: "{\"dtype\": {\"dtype\": \"float32\"}}"),
                    node("\(p)1", "add.Tensor", "[{\"v\": \"\(p)0\"}, 0.0]", "{\"dtype\": \"float32\", \"shape\": [\"2 * \(size)\"], \"rows\": \(r)}"),
                    node("\(p)2", "mul.Tensor", "[{\"v\": \"\(p)1\"}, {\"e\": \"float(\(size)) / (2.0 * float(\(size)))\"}]", "{\"dtype\": \"float32\", \"shape\": [\"2 * \(size)\"], \"rows\": \(r)}"),
                    node("\(p)3", "_to_copy.default", "[{\"v\": \"\(p)2\"}]", "{\"dtype\": \"int64\", \"shape\": [\"2 * \(size)\"], \"rows\": \(r)}", kwargs: "{\"dtype\": {\"dtype\": \"int64\"}}")]
        }
        let nodes = [conv("c0", "x", "conv_in", [1, 8, "h", "w"]),
                     "{\"name\": \"call.blocks.0\", \"op\": \"call\", \"graph\": \"blocks\", \"index\": 0, \"args\": [{\"v\": \"c0\"}], \"out\": [\(plane(8))]}",
                     node("r", "getitem", "[{\"v\": \"call.blocks.0\"}, 0]", "null"),
                     node("f", "_to_copy.default", "[{\"v\": \"r\"}]", plane(8, "h", "w", "float32"), kwargs: "{\"dtype\": {\"dtype\": \"float32\"}}")]
            + table("a", "h", rows: true) + [node("a4", "unsqueeze.default", "[{\"v\": \"a3\"}, -1]", "{\"dtype\": \"int64\", \"shape\": [\"2 * h\", 1], \"rows\": [0]}")]
            + table("b", "w", rows: false)
            + [node("u", "_unsafe_index.Tensor", "[{\"v\": \"f\"}, [null, null, {\"v\": \"a4\"}, {\"v\": \"b3\"}]]", plane(8, "2 * h", "2 * w", "float32")),
               node("ub", "_to_copy.default", "[{\"v\": \"u\"}]", plane(8, "2 * h", "2 * w"), kwargs: "{\"dtype\": {\"dtype\": \"bfloat16\"}}"),
               conv("c1", "ub", "up", [1, 8, "2 * h", "2 * w"]),
               node("p", "constant_pad_nd.default", "[{\"v\": \"c1\"}, [0, 1, 0, 1], 0.0]", plane(8, "2 * h + 1", "2 * w + 1")),
               conv("c2", "p", "down", [1, 8, "h", "w"], stride: 2, pad: 0),
               node("v", "view.default", "[{\"v\": \"c2\"}, [1, 8, {\"e\": \"\(hw)\"}]]", "{\"dtype\": \"bfloat16\", \"shape\": [1, 8, \"\(hw)\"], \"rows\": [2]}"),
               node("t", "transpose.int", "[{\"v\": \"v\"}, 1, 2]", "{\"dtype\": \"bfloat16\", \"shape\": [1, \"\(hw)\", 8], \"rows\": [1]}"),
               node("l", "linear.default", "[{\"v\": \"t\"}, {\"v\": \"proj.weight\"}, {\"v\": \"proj.bias\"}]", "{\"dtype\": \"bfloat16\", \"shape\": [1, \"\(hw)\", 8], \"rows\": [1]}"),
               node("t2", "transpose.int", "[{\"v\": \"l\"}, -1, -2]", "{\"dtype\": \"bfloat16\", \"shape\": [1, 8, \"\(hw)\"], \"rows\": [2]}"),
               node("v2", "view.default", "[{\"v\": \"t2\"}, [1, 8, {\"e\": \"h\"}, {\"e\": \"w\"}]]", plane(8)),
               node("s", "add.Tensor", "[{\"v\": \"v2\"}, {\"v\": \"c2\"}]", plane(8)),
               node("g", "group_norm.default", "[{\"v\": \"s\"}, 2, {\"v\": \"norm.weight\"}, {\"v\": \"norm.bias\"}, 1e-06]", plane(8)),
               node("sl", "silu.default", "[{\"v\": \"g\"}]", plane(8)),
               conv("c3", "sl", "out1", [1, 8, "h", "w"]), conv("c4", "c3", "out2", [1, 4, "h", "w"])]
        let block = [node("v0", "group_norm.default", "[{\"v\": \"in0\"}, 2, {\"v\": \"blocks.{i}.norm1.weight\"}, {\"v\": \"blocks.{i}.norm1.bias\"}, 1e-06]", plane(8)),
                     node("v1", "silu.default", "[{\"v\": \"v0\"}]", plane(8)), conv("v2", "v1", "blocks.{i}.conv1", [1, 8, "h", "w"]),
                     node("v3", "group_norm.default", "[{\"v\": \"v2\"}, 2, {\"v\": \"blocks.{i}.norm2.weight\"}, {\"v\": \"blocks.{i}.norm2.bias\"}, 1e-06]", plane(8)),
                     node("v4", "silu.default", "[{\"v\": \"v3\"}]", plane(8)), node("v5", "clone.default", "[{\"v\": \"v4\"}]", plane(8)),
                     conv("v6", "v5", "blocks.{i}.conv2", [1, 8, "h", "w"]),
                     node("v7", "add.Tensor", "[{\"v\": \"in0\"}, {\"v\": \"v6\"}]", plane(8)), node("v8", "div.Tensor", "[{\"v\": \"v7\"}, 1.0]", plane(8))]
        return """
            {"schema": 1, "name": "toy.planes", "published": "bfloat16",
             "sizes": {"h": {"rows": true, "domain": [2, 65, 1]}, "w": {"rows": false, "domain": [2, 65, 1]}},
             "variants": [{"when": [["h >= 2"]], "inputs": [\(plane(4).dropLast() + ", \"name\": \"x\"}")],
               "weights": [\(weights.joined(separator: ", "))], "nodes": [\(nodes.joined(separator: ", "))],
               "outputs": [{"name": "y", "v": "c4"}],
               "classes": {"blocks": {"inputs": [\(plane(8).dropLast() + ", \"name\": \"in0\"}")], "nodes": [\(block.joined(separator: ", "))], "outputs": [{"v": "v8"}]}}}]}
            """
    }()

    /// A program of planes of one operation on a square plane, cut.
    static func one(_ node: String) throws -> GraphBands {
        try GraphBands(try NeutralGraph(Data("""
            {"schema": 1, "name": "toy.one", "published": "bfloat16", "sizes": {"h": {"rows": true, "domain": [2, 65, 1]}},
             "variants": [{"when": [[]], "inputs": [\(plane(8, "h", "8").replacingOccurrences(of: "\"8\"", with: "8").dropLast() + ", \"name\": \"x\"}")],
               "weights": [], "nodes": [\(node)], "outputs": [{"name": "y", "v": "z"}], "classes": {}}]}
            """.utf8)), sizes: ["h": 8])
    }

    /// **Two axes of one size exchanged are no view of their operand**: the shape says nothing of it, the order does.
    @Test func anExchangeOfTwoEqualAxesIsNoIdentity() throws {
        let square = "{\"dtype\": \"bfloat16\", \"shape\": [1, 8, 8, \"h\"], \"rows\": [3]}"
        let exchanged = Result { try Self.one(Self.node("z", "permute.default", "[{\"v\": \"x\"}, [0, 1, 3, 2]]", square)) }
        if case .success(let cut) = exchanged { #expect(cut.layers.flatMap(\.ops).contains { (o: GraphBands.Op) -> Bool in if case .transpose = o.kind { true } else { false } }) }
    }

    /// Each layer as it reads: its planes, their windows and statistics, whole or not.
    @Test func theCutFollowsWhatEachOperationDoesAlongTheRows() throws {
        let g = try GraphBands(try NeutralGraph(Data(Self.graph.utf8)), sizes: ["h": 12, "w": 10])
        func read(_ p: String, _ b: Bool, _ a: Bool, per: Int = 1, over: Int = 1, stats: Bool = false) -> GraphBands.Read {
            GraphBands.Read(plane: p, before: b, after: a, per: per, over: over, statistics: stats)
        }
        let expected: [(whole: Bool, reads: [GraphBands.Read], writes: [String])] = [
            (false, [read("x", true, true)], ["c0"]),
            (false, [read("c0", true, true, stats: true)], ["call.blocks.0/v2"]),
            (false, [read("call.blocks.0/v2", true, true, stats: true), read("c0", false, false)], ["call.blocks.0/v7"]),
            (false, [read("call.blocks.0/v7", true, true, over: 2)], ["c1"]),
            (false, [read("c1", false, true, per: 2)], ["c2"]),
            (true, [read("c2", false, false)], ["s"]),
            (false, [read("s", true, true, stats: true)], ["c3"]),
            (false, [read("c3", true, true)], ["c4"])]
        #expect(g.layers.count == expected.count)
        for (layer, e) in zip(g.layers, expected) {
            #expect(layer.whole == e.whole && layer.reads == e.reads && layer.writes == e.writes, "\(layer)")
        }
        #expect(g.layers[3].ops.map(\.kind) == [.nearest(2), .convolution(kernel: 3, stride: 1, padding: [1, 1])])
        #expect(g.layers[4].ops.map(\.kind) == [.padded(rows: [0, 1], columns: [0, 1]), .convolution(kernel: 3, stride: 2, padding: [0, 0])])
        #expect(g.statistics == ["c0": 2, "call.blocks.0/v2": 2, "s": 2])
        #expect(g.planes["c4"] == [1, 4, 12, 10] && g.output == "c4" && g.input == "x")
        #expect(g.layers[1].ops[2].weights == ["blocks.0.conv1.weight", "blocks.0.conv1.bias"])
        #expect(g.weights["blocks.0.conv2.weight"] == [8, 8, 3, 3])
    }

    /// **The cut as a stage of bands** (`GraphBands.plan`), in each arithmetic: every layer's module built, its weights
    /// residents, a target after the weights it reads; the plane the client writes in f32, the one it reads back apart.
    @Test func theCutIsAStageOfBandsInEachArithmetic() throws {
        let g = try GraphBands(try NeutralGraph(Data(Self.graph.utf8)), sizes: ["h": 12, "w": 10])
        for emission in [Aicode.Flow.Emission.plain(.f32), .plain(.bf16), .guarded(neural: false)] {
            let plan = g.plan(positions: 64, emission: emission)
            let modules = try plan.bands.modules()
            #expect(modules.count == plan.bands.functionCount && modules.count <= g.layers.count, "\(emission)")
            #expect(plan.input.element == .float32 && !plan.input.factors && plan.output.element == .float32, "\(emission)")
            #expect(plan.output.channels == 4 && plan.output.rows == 12 && plan.output.width == 10)
            let names = plan.residents.map(\.name)
            #expect(Set(names).count == names.count, "\(emission): a resident twice")
            for (k, r) in plan.residents.enumerated() {
                guard case .target(let read) = r.recipe else { continue }
                #expect(read.allSatisfy { names.prefix(k).contains($0) }, "\(emission): \(r.name) before \(read)")
            }
            #expect(plan.residents.contains { $0.key == "proj.weight" } && plan.residents.contains { $0.key == "blocks.0.conv2.weight" })
        }
    }

    /// **One frame of a causal VAE**, as the reader writes Qwen-Image's: the input `[1, 4, 1, h, w]`, a padding of two
    /// steps before it and a kernel of three, `F.normalize` over the channels (a norm of vectors, its floor, an expansion,
    /// a division), · √C, a gain `[C, 1, 1, 1]`, + 0, SiLU, a 1×1×1 on a padding of nothing, an ×2 then a 1×1 in the same
    /// layer, the clamp and the selection of the one step.
    static let causal: String = {
        func five(_ c: Int, _ h: String = "h", _ w: String = "w", _ t: Int = 1) -> String {
            "{\"dtype\": \"bfloat16\", \"shape\": [1, \(c), \(t), \"\(h)\", \"\(w)\"], \"rows\": [3]}"
        }
        let weights = [weight("k.weight", [8, 4, 3, 3, 3]), weight("k.bias", [8]), weight("g", [8, 1, 1, 1]),
                       weight("p.weight", [8, 8, 1, 1, 1]), weight("p.bias", [8]), weight("up.weight", [4, 8, 1, 1]), weight("up.bias", [4])]
        let nodes = [node("s", "slice.Tensor", "[{\"v\": \"x\"}, 3, 0, 9223372036854775807]", five(4)),
                     node("pad", "constant_pad_nd.default", "[{\"v\": \"s\"}, [1, 1, 1, 1, 2, 0], 0.0]", five(4, "h + 2", "w + 2", 3)),
                     node("c", "convolution.default", "[{\"v\": \"pad\"}, {\"v\": \"k.weight\"}, {\"v\": \"k.bias\"}, [1, 1, 1], [0, 0, 0], [1, 1, 1], false, [0, 0, 0], 1]", five(8)),
                     node("f", "_to_copy.default", "[{\"v\": \"c\"}]", five(8), kwargs: "{\"dtype\": {\"dtype\": \"float32\"}}"),
                     node("n", "linalg_vector_norm.default", "[{\"v\": \"f\"}, 2.0, [1], true]", five(1)),
                     node("m", "clamp_min.default", "[{\"v\": \"n\"}, 1e-12]", five(1)),
                     node("e", "expand.default", "[{\"v\": \"m\"}, [1, 8, 1, {\"e\": \"h\"}, {\"e\": \"w\"}]]", five(8)),
                     node("d", "div.Tensor", "[{\"v\": \"f\"}, {\"v\": \"e\"}]", five(8)),
                     node("r", "mul.Tensor", "[{\"v\": \"d\"}, 2.8284271247461903]", five(8)),
                     node("gm", "mul.Tensor", "[{\"v\": \"r\"}, {\"v\": \"g\"}]", five(8)),
                     node("z", "add.Tensor", "[{\"v\": \"gm\"}, 0.0]", five(8)),
                     node("a", "silu.default", "[{\"v\": \"z\"}]", five(8)),
                     node("q", "constant_pad_nd.default", "[{\"v\": \"a\"}, [0, 0, 0, 0, 0, 0], 0.0]", five(8)),
                     node("pc", "convolution.default", "[{\"v\": \"q\"}, {\"v\": \"p.weight\"}, {\"v\": \"p.bias\"}, [1, 1, 1], [0, 0, 0], [1, 1, 1], false, [0, 0, 0], 1]", five(8)),
                     node("pm", "permute.default", "[{\"v\": \"pc\"}, [0, 2, 1, 3, 4]]", "{\"dtype\": \"bfloat16\", \"shape\": [1, 1, 8, \"h\", \"w\"], \"rows\": [3]}"),
                     node("v", "view.default", "[{\"v\": \"pm\"}, [1, 8, {\"e\": \"h\"}, {\"e\": \"w\"}]]", plane(8)),
                     node("u", "constant_pad_nd.default", "[{\"v\": \"v\"}, [1, 1, 1, 1], 0.0]", plane(8, "h + 2", "w + 2"))]
        return """
            {"schema": 1, "name": "toy.causal", "published": "bfloat16",
             "sizes": {"h": {"rows": true, "domain": [2, 65, 1]}, "w": {"rows": false, "domain": [2, 65, 1]}},
             "variants": [{"when": [["h >= 2"]], "inputs": [\(five(4).dropLast() + ", \"name\": \"x\"}")],
               "weights": [\(weights.joined(separator: ", "))], "nodes": [\(nodes.dropLast().joined(separator: ", ")), \(Self.tail)],
               "outputs": [{"name": "y", "v": "sel"}], "classes": {}}]}
            """
    }()

    /// The causal graph's end: an ×2 by the CPU's tables, a 1×1 in the same layer, the clamp, the step selected.
    static let tail: String = {
        func table(_ p: String, _ size: String) -> [String] {
            [node("\(p)0", "arange.default", "[{\"e\": \"2 * \(size)\"}]", "{\"dtype\": \"float32\", \"shape\": [\"2 * \(size)\"], \"rows\": []}", kwargs: "{\"dtype\": {\"dtype\": \"float32\"}}"),
             node("\(p)1", "add.Tensor", "[{\"v\": \"\(p)0\"}, 0.5]", "{\"dtype\": \"float32\", \"shape\": [\"2 * \(size)\"], \"rows\": []}"),
             node("\(p)2", "mul.Tensor", "[{\"v\": \"\(p)1\"}, {\"e\": \"float(\(size)) / (2.0 * float(\(size)))\"}]", "{\"dtype\": \"float32\", \"shape\": [\"2 * \(size)\"], \"rows\": []}"),
             node("\(p)3", "_to_copy.default", "[{\"v\": \"\(p)2\"}]", "{\"dtype\": \"int64\", \"shape\": [\"2 * \(size)\"], \"rows\": []}", kwargs: "{\"dtype\": {\"dtype\": \"int64\"}}")]
        }
        let five = { (c: Int) in "{\"dtype\": \"bfloat16\", \"shape\": [1, \(c), 1, \"2 * h\", \"2 * w\"], \"rows\": [3]}" }
        let nodes = table("a", "h") + [node("a4", "unsqueeze.default", "[{\"v\": \"a3\"}, -1]", "{\"dtype\": \"int64\", \"shape\": [\"2 * h\", 1], \"rows\": []}")] + table("b", "w")
            + [node("up", "_unsafe_index.Tensor", "[{\"v\": \"v\"}, [null, null, {\"v\": \"a4\"}, {\"v\": \"b3\"}]]", plane(8, "2 * h", "2 * w")),
               node("o", "convolution.default", "[{\"v\": \"up\"}, {\"v\": \"up.weight\"}, {\"v\": \"up.bias\"}, [1, 1], [0, 0], [1, 1], false, [0, 0], 1]", plane(4, "2 * h", "2 * w")),
               node("ov", "view.default", "[{\"v\": \"o\"}, [1, 4, 1, {\"e\": \"2 * h\"}, {\"e\": \"2 * w\"}]]", five(4)),
               node("cl", "clamp.default", "[{\"v\": \"ov\"}, -1.0, 1.0]", five(4)),
               node("sel", "select.int", "[{\"v\": \"cl\"}, 2, 0]", plane(4, "2 * h", "2 * w"))]
        return nodes.joined(separator: ", ")
    }()

    /// **A step of a causal axis is planes**: the kernel of three steps read at its last, its padding of the rows and
    /// columns its own, the 1×1×1 as a 1×1; `F.normalize` one operation; the gain by channel; the moves of the one step
    /// aliases; the ×2's layer goes on past its convolution; and every module builds, in f32, in bf16 and under the guard.
    @Test func aStepOfACausalAxisIsPlanes() throws {
        let g = try GraphBands(try NeutralGraph(Data(Self.causal.utf8)), sizes: ["h": 12, "w": 10])
        #expect(g.layers.map { $0.ops.map(\.kind) } == [
            [.convolution(kernel: 3, stride: 1, padding: [1, 1]), .normalized(eps: 1e-12), .scaled(2.8284271247461903), .gained, .silu,
             .convolution(kernel: 1, stride: 1, padding: [0, 0])],
            [.nearest(2), .convolution(kernel: 1, stride: 1, padding: [0, 0]), .clamped(-1, 1)]])
        #expect(g.planes["x"] == [1, 4, 12, 10] && g.planes[g.output] == [1, 4, 24, 20])
        #expect(g.weights["k.weight"] == [8, 4, 3, 3] && g.weights["p.weight"] == [8, 8, 1, 1] && g.weights["up.weight"] == [4, 8, 1, 1])
        #expect(g.lastStep == ["k.weight": 2, "p.weight": 2])
        let kernels: [(Aicode.Flow.Emission, Recipe)] = [(.plain(.f32), .floatLast(axis: 2)), (.plain(.bf16), .bfloatLast(axis: 2)), (.guarded(neural: false), .halfLast(axis: 2))]
        for (emission, kernel) in kernels {
            let plan = g.plan(positions: 64, emission: emission)
            #expect(try plan.bands.modules().count == plan.bands.functionCount, "\(emission)")
            #expect(plan.residents.first { $0.key == "k.weight" }?.recipe == kernel)
        }
    }
}


/// **A movement read from its views** (`MovementTrace`, `Movement`): what diffusers' AvgDown3D and DupUp3D write for one
/// step of a causal axis, traced on channels and cells alone.
@Suite struct GraphMovementTrace {
    /// AvgDown3D of 2 channels to 4, a step of zeros before the one: a 2 × 2 averaged into channels, each after a zero.
    @Test func anAverageOfCellsIntoChannels() throws {
        var t = try MovementTrace(source: "x", plane: [1, 2, 8, 6], shape: [1, 2, 1, 8, 6])
        try t.pad([0, 0, 0, 0, 1, 0])
        try t.reshape([1, 2, 1, 2, 4, 2, 3, 2], kinds: [0, 0, 0, 0, 1, 0, 2, 0])
        try t.permute([0, 1, 3, 5, 7, 2, 4, 6])
        try t.reshape([1, 16, 1, 4, 3], kinds: [0, 0, 0, 1, 2])
        try t.reshape([1, 4, 4, 1, 4, 3], kinds: [0, 0, 0, 0, 1, 2])
        try t.mean([2], keep: false)
        let m = try #require(t.movement())
        #expect(m.from == [2, 2] && m.to == [1, 1] && m.channels == 4 && m.width == 4 && m.divisor == 4)
        #expect(m.terms == [-1, -1, -1, -1, 0, 1, 2, 3, -1, -1, -1, -1, 4, 5, 6, 7])
        #expect(t.base == [2, 3], "the rows in 4 cells of 2, the columns in 2 of 3")
    }

    /// DupUp3D of 4 channels to 2, two steps of which the last is kept: an ×2 whose rows alternate between two channels.
    @Test func aRepeatOfChannelsIntoCells() throws {
        var t = try MovementTrace(source: "x", plane: [1, 4, 6, 6], shape: [1, 4, 1, 6, 6])
        t.insert(2)
        try t.expand([1, 4, 4, 1, 6, 6], kinds: [0, 0, 0, 0, 1, 2])
        try t.reshape([1, 16, 1, 6, 6], kinds: [0, 0, 0, 1, 2])
        try t.reshape([1, 2, 2, 2, 2, 1, 6, 6], kinds: [0, 0, 0, 0, 0, 0, 1, 2])
        try t.permute([0, 1, 5, 2, 6, 3, 7, 4])
        try t.reshape([1, 2, 2, 12, 12], kinds: [0, 0, 0, 1, 2])
        try t.slice(2, start: 1, end: Int.max, step: 1)
        let m = try #require(t.movement())
        #expect(m.from == [1, 1] && m.to == [2, 2] && m.channels == 2 && m.width == 1)
        // Channel o at (i, j) reads ⌊(8o + 4 + 2i + j) / 4⌋ = 2o + 1, whatever the cell.
        #expect(m.terms == [1, 1, 1, 1, 3, 3, 3, 3])
        #expect(!m.isIdentity)
    }

    /// A slice inside the rows is no movement of cells.
    @Test func aSliceInsideTheRowsIsRefused() throws {
        var t = try MovementTrace(source: "x", plane: [1, 2, 8, 8], shape: [1, 2, 8, 8])
        #expect(throws: MovementTrace.Refusal.self) { try t.slice(2, start: 1, end: 8, step: 1) }
    }
}
