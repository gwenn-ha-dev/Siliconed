import Foundation
import Testing
@testable import SiliCore

// MARK: - The expressions of the sizes

/// Python's meaning, operation by operation: the floor of a division and a remainder of the divisor's sign, `**`
/// right-associative and above a unary minus, comparisons chained, `and`/`or` giving an operand.
@Test func anExpressionOfTheSizesHasPythonsMeaning() throws {
    func v(_ s: String, _ sizes: [String: Int] = [:]) throws -> SizeExpression.Value { try SizeExpression(s).value(sizes) }
    #expect(try v("-7 // 2") == .int(-4))
    #expect(try v("-7 % 32") == .int(25))
    #expect(try v("7 % -3") == .int(-2))
    #expect(try v("-2 ** 2") == .int(-4))
    #expect(try v("2 ** 3 ** 2") == .int(512))
    #expect(try v("1 + 2 * 3 - 4 // 3") == .int(6))
    #expect(try v("max(3, h // 2, 1)", ["h": 10]) == .int(5))
    #expect(try v("min(h, w)", ["h": 10, "w": 4]) == .int(4))
    #expect(try v("1 < h <= 10", ["h": 10]) == .bool(true))
    #expect(try v("1 < h < 10", ["h": 10]) == .bool(false))
    #expect(try v("not h == 3 and w > 1 or False", ["h": 2, "w": 2]) == .bool(true))
    #expect(try v("0 or h", ["h": 5]) == .int(5))
    #expect(try v("sqrt(float(h)) / 2", ["h": 16]) == .float(2))
    #expect(try v("1e-05 * 2") == .float(2e-5))
    // The rows of an image padded to 32, as the graph of a transformer writes them.
    let rows = try SizeExpression("height // 2 * (width // 2) + -(height // 2 * (width // 2)) % 32")
    #expect(try rows.int(["height": 128, "width": 128]) == 4096)
    #expect(try rows.int(["height": 10, "width": 12]) == 32)
    #expect(rows.names == ["height", "width"])
}

@Test func anExpressionTheLanguageCannotSayIsRefusedByName() {
    for (text, sizes) in [("h", [String: Int]()), ("1 // 0", [:]), ("2 ** -1", [:]), ("h[0]", ["h": 1]), ("(1 + 2", [:]), ("log(2)", [:])] {
        #expect(throws: SizeExpression.Unreadable.self) { _ = try SizeExpression(text).value(sizes) }
    }
    #expect(throws: SizeExpression.Unreadable.self) { _ = try SizeExpression("h / 2").int(["h": 4]) }
}

// MARK: - The graph

/// A graph of two variants and one class, as the reader writes it: rows that are a size, a condition on it.
private let twoVariants = """
{"schema": 1, "name": "toy.main", "published": "bfloat16",
 "sizes": {"n": {"rows": true, "domain": [1, 65, 1]}},
 "names": [{"match": "(.*)\\\\.q\\\\.weight", "source": "$1.qkv.weight", "part": 0, "of": 3}],
 "variants": [
  {"when": [["n % 2 == 0"]], "inputs": [{"name": "x", "dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}],
   "weights": [{"name": "layers.0.w", "dtype": "bfloat16", "shape": [8, 8], "rows": [], "uses": [["linear.default", 1]]}],
   "constants": [{"name": "constant0", "dtype": "float32", "shape": [1], "data": "AACAPw=="}],
   "nodes": [{"name": "call.layers.0", "op": "call", "graph": "layers", "index": 0, "args": [{"v": "x"}],
              "out": [{"dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}]},
             {"name": "getitem", "op": "getitem", "args": [{"v": "call.layers.0"}, 0], "out": [null]}],
   "outputs": [{"name": "y", "v": "getitem"}],
   "classes": {"layers": {"inputs": [{"name": "in0", "dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}],
     "nodes": [{"name": "v0", "op": "linear.default", "args": [{"v": "in0"}, {"v": "layers.{i}.w"}],
                "out": [{"dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}]},
               {"name": "v1", "op": "view.default", "args": [{"v": "v0"}, [1, {"e": "n // 2"}, 16]], "kwargs": {"dtype": {"dtype": "float32"}},
                "out": [{"dtype": "bfloat16", "shape": [1, "n // 2", 16], "rows": [1]}]},
               {"name": "v2", "op": "add.Tensor", "args": [{"v": "v1"}, 1.0, 2, true, null, {"float": "-inf"}, {"memory_format": "contiguous_format"}],
                "out": [{"size": "n + 1"}]}],
     "outputs": [{"v": "v1"}]}}},
  {"when": [["n % 2 == 1", "n > 1"], ["n == 1"]], "inputs": [], "weights": [], "constants": [], "nodes": [], "outputs": [], "classes": {}}
 ]}
"""

/// A rule's third name (`Rename.also`) opens another tool's file; a graph whose rules give none has none.
@Test func aThirdNameIsReadToThePublishedOne() throws {
    let rule = #""names": [{"match": "layers\\.(\\d+)\\.w", "source": "blocks.$1.scale", "also": "blocks.$1.weight"}],"#
    let lines = twoVariants.split(separator: "\n").map { $0.contains(#""names":"#) ? rule : String($0) }
    #expect(try NeutralGraph(Data(lines.joined(separator: "\n").utf8)).alsoNames() == ["blocks.0.weight": "blocks.0.scale"])
    #expect(try NeutralGraph(Data(twoVariants.utf8)).alsoNames().isEmpty)
}

@Test func aNeutralGraphIsReadWholeAndItsVariantChosenBySizes() throws {
    let g = try NeutralGraph(Data(twoVariants.utf8))
    #expect(g.name == "toy.main" && g.published == "bfloat16")
    #expect(g.sizes["n"]!.rows && Array(g.sizes["n"]!.domain) == Array(1...64))
    #expect(g.names == [NeutralGraph.Rename(match: #"(.*)\.q\.weight"#, source: "$1.qkv.weight", part: 0, of: 3)])
    let even = try g.variant(["n": 8])
    #expect(try even.inputs[0].rows == [1] && even.inputs[0].shape(["n": 8]) == [1, 8, 8])
    #expect(even.weights[0].uses == [.init(op: "linear.default", operand: 1)])
    #expect(even.constants[0].bytes == Data([0, 0, 0x80, 0x3f]))
    #expect(even.nodes[0].graph == "layers" && even.nodes[0].index == 0)
    #expect(even.outputs.map(\.name) == ["y"] && even.outputs[0].value == .value("getitem"))
    let c = even.classes["layers"]!
    #expect(c.outputs == [.value("v1")])
    #expect(c.nodes[1].args[1] == .list([.int(1), .size(try SizeExpression("n // 2")), .int(16)]))
    #expect(c.nodes[1].kwargs["dtype"] == .element("float32"))
    #expect(c.nodes[2].args.dropFirst() == [.float(1), .int(2), .bool(true), .none, .float(-.infinity), .other("memory_format", "contiguous_format")])
    #expect(c.nodes[2].results == [.size(try SizeExpression("n + 1"))])
    #expect(try g.variant(["n": 7]).inputs.isEmpty)
    #expect(try g.variant(["n": 1]).inputs.isEmpty)
    #expect(throws: Failure.self) { _ = try g.variant(["n": 65]) }
    #expect(throws: Failure.self) { _ = try g.variant([:]) }
}

@Test func aNeutralGraphOfAnotherSchemaIsRefused() {
    let other = twoVariants.replacingOccurrences(of: #""schema": 1"#, with: #""schema": 2"#)
    #expect(throws: Failure.self) { _ = try NeutralGraph(Data(other.utf8)) }
}

@Test func aNamesRuleThatIsNoExpressionIsRefusedWithIt() {
    let broken = twoVariants.replacingOccurrences(of: #""match": "(.*)"#, with: #""match": "(.*"#)
    #expect { _ = try NeutralGraph(Data(broken.utf8)) } throws: { "\($0)".contains("no expression: (.*") }
}

// MARK: - The operations of sense

/// A class of a model computing in f32: an RMS norm without casts nor gain, a product, the stream's update; `extra`, an
/// operation after them.
private func oneClass(_ extra: String = "") -> String {
    let rows = #"{"dtype": "float32", "shape": [1, "n", 8], "rows": [1]}"#, stat = #"{"dtype": "float32", "shape": [1, "n", 1], "rows": [1]}"#
    return """
    {"schema": 1, "name": "toy.main", "published": "float32", "sizes": {"n": {"rows": true, "domain": [1, 65, 1]}},
     "variants": [{"when": [[]], "inputs": [], "weights": [], "nodes": [], "outputs": [],
      "classes": {"blocks": {"inputs": [\(rows.replacingOccurrences(of: "{", with: #"{"name": "in0", "#))],
       "nodes": [{"name": "v0", "op": "pow.Tensor_Scalar", "args": [{"v": "in0"}, 2], "out": [\(rows)]},
                 {"name": "v1", "op": "mean.dim", "args": [{"v": "v0"}, [-1], true], "out": [\(stat)]},
                 {"name": "v2", "op": "add.Tensor", "args": [{"v": "v1"}, 1e-06], "out": [\(stat)]},
                 {"name": "v3", "op": "rsqrt.default", "args": [{"v": "v2"}], "out": [\(stat)]},
                 {"name": "v4", "op": "mul.Tensor", "args": [{"v": "in0"}, {"v": "v3"}], "out": [\(rows)]},
                 {"name": "v5", "op": "linear.default", "args": [{"v": "v4"}, {"v": "blocks.{i}.w"}], "out": [\(rows)]},
                 {"name": "v6", "op": "add.Tensor", "args": [{"v": "in0"}, {"v": "v5"}], "out": [\(rows)]}\(extra)],
       "outputs": [{"v": "\(extra.isEmpty ? "v6" : "v7")"}]}}}]}
    """
}

@Test func aClassIsReadAsOperationsOfSense() throws {
    let g = try NeutralGraph(Data(oneClass().utf8))
    let s = try g.senses(of: "blocks", in: g.variant(["n": 4]))
    #expect(s.senses.map(\.description) == ["v4 = rmsNorm[eps 1e-06](in0)", "v5 = products(v4, blocks.{i}.w)", "v6 = update(in0, v5)"])
    #expect(s.outputs == ["v6"])
}

@Test func anOperationNoRuleReadsIsRefusedByItsName() throws {
    let g = try NeutralGraph(Data(oneClass(#", {"name": "v7", "op": "erfinv.default", "args": [{"v": "v6"}], "out": [{"dtype": "float32", "shape": [1, "n", 8], "rows": [1]}]}"#).utf8))
    #expect { _ = try g.senses(of: "blocks", in: g.variant(["n": 4])) } throws: { "\($0)".contains("v7, erfinv.default") }
}

// MARK: - The order of a block's rows

/// A block over `cat([a, b])`, `a` of `n` rows (a palier's size), `b` of `m`; the positions of the CPU in the same order;
/// the stream's rows of `b` sliced after the call. `extra`, an operation of the class after its update.
private func twoGroups(_ extra: String = "") -> String {
    func rows(_ n: String) -> String { #"{"dtype": "float32", "shape": [1, "\#(n)", 8], "rows": [1]}"# }
    let all = rows("n + m")
    return """
    {"schema": 1, "name": "toy.main", "published": "float32",
     "sizes": {"n": {"rows": true, "domain": [1, 65, 1]}, "m": {"rows": true, "domain": [1, 65, 1]}},
     "variants": [{"when": [[]],
      "inputs": [{"name": "a", "dtype": "float32", "shape": [1, "n", 8], "rows": [1]}, {"name": "b", "dtype": "float32", "shape": [1, "m", 8], "rows": [1]}],
      "weights": [],
      "nodes": [{"name": "zn", "op": "zeros.default", "args": [[{"e": "n"}, 1]], "out": [{"dtype": "int64", "shape": ["n", 1], "rows": [0]}]},
                {"name": "om", "op": "ones.default", "args": [[{"e": "m"}, 1]], "out": [{"dtype": "int64", "shape": ["m", 1], "rows": [0]}]},
                {"name": "pos", "op": "cat.default", "args": [[{"v": "zn"}, {"v": "om"}]], "out": [{"dtype": "int64", "shape": ["n + m", 1], "rows": [0]}]},
                {"name": "x", "op": "cat.default", "args": [[{"v": "a"}, {"v": "b"}], 1], "out": [\(all)]},
                {"name": "call.blocks.0", "op": "call", "args": [{"v": "x"}], "graph": "blocks", "index": 0, "out": [\(all)]},
                {"name": "y", "op": "getitem", "args": [{"v": "call.blocks.0"}, 0], "out": [\(all)]},
                {"name": "s", "op": "slice.Tensor", "args": [{"v": "y"}, 1, {"e": "n"}, 9223372036854775807], "out": [\(rows("m"))]}],
      "outputs": [{"name": "out", "v": "s"}],
      "classes": {"blocks": {"inputs": [\(all.replacingOccurrences(of: "{", with: #"{"name": "in0", "#))],
       "nodes": [{"name": "v5", "op": "linear.default", "args": [{"v": "in0"}, {"v": "blocks.{i}.w"}], "out": [\(all)]},
                 {"name": "v6", "op": "add.Tensor", "args": [{"v": "in0"}, {"v": "v5"}], "out": [\(all)]}\(extra)],
       "outputs": [{"v": "\(extra.isEmpty ? "v6" : "v7")"}]}}}]}
    """
}

/// **The groups of no palier first** (`NeutralGraph.ordered`): the stream's concatenation and the CPU's of the same groups
/// put in that order, the slice of the call's rows of `b` that group where it now lies; nothing moves without a palier.
@Test func aBlocksRowsAreOrderedGroupsOfNoPalierFirst() throws {
    let g = try NeutralGraph(Data(twoGroups().utf8)), at = [["n": 5, "m": 12], ["n": 15, "m": 12]]
    let o = try g.ordered(paliers: ["n"], at: at)
    let nodes = Dictionary(uniqueKeysWithValues: try o.variant(at[0]).nodes.map { ($0.name, $0.args) })
    #expect(nodes["x"]?.first == .list([.value("b"), .value("a")]))
    #expect(nodes["pos"]?.first == .list([.value("om"), .value("zn")]))
    #expect(nodes["s"].map { "\($0[2]) \($0[3])" } == "int(0) size((m))")
    #expect(try g.ordered(paliers: [], at: at).variant(at[0]).nodes.first { $0.name == "x" }?.args.first == .list([.value("a"), .value("b")]))
    #expect(try g.ordered(paliers: ["m"], at: at).variant(at[0]).nodes.first { $0.name == "x" }?.args.first == .list([.value("a"), .value("b")]))
}

/// **An edge reading a group of a class's result past its first row reads it from there** (`Edge.from`,
/// `GraphEdges.starts`): a head on the rows of `b` after the call, from row n.
@Test func anEdgeReadsItsGroupFromItsFirstRow() throws {
    let m = #"{"dtype": "float32", "shape": [1, "m", 8], "rows": [1]}"#
    let doubled = twoGroups()
        .replacingOccurrences(of: #"[1, "m", 8], "rows": [1]}]}],"#, with: #"[1, "m", 8], "rows": [1]}]}, {"name": "h", "op": "linear.default", "args": [{"v": "s"}, {"v": "head"}], "out": [\#(m)]}],"#)
        .replacingOccurrences(of: #""weights": [],"#, with: #""weights": [{"name": "head", "dtype": "float32", "shape": [8, 8], "rows": [], "uses": [["linear.default", 1]]}],"#)
        .replacingOccurrences(of: #"{"name": "out", "v": "s"}"#, with: #"{"name": "out", "v": "h"}"#)
    let g = try NeutralGraph(Data(doubled.utf8)), sizes = ["n": 5, "m": 12]
    #expect(doubled.contains(#""v": "h""#))
    let p = try g.program(in: g.variant(sizes), at: sizes)
    let read = try p.parts.map { try g.edge($0, in: p) }.filter { $0.reads.values.contains(.rows) }
    #expect(read.map(\.from) == [5])
    let edges = try GraphEdges(g, sizes: sizes, places: ["blocks.out": .rows("x"), "a": .tensor("a"), "b": .tensor("b"), "x": .rows("x"), "out": .tensor("out")])
    #expect(edges.starts == ["out": 5])
}

/// **A class that depends on the order is refused**: a concatenation along its rows.
@Test func aClassThatDependsOnItsOrderIsRefused() throws {
    let cat = #", {"name": "v7", "op": "cat.default", "args": [[{"v": "v6"}, {"v": "v6"}], 1], "out": [{"dtype": "float32", "shape": [1, "2 * (n + m)", 8], "rows": [1]}]}"#
    let g = try NeutralGraph(Data(twoGroups(cat).utf8))
    #expect { _ = try g.ordered(paliers: ["n"], at: [["n": 5, "m": 12]]) } throws: { "\($0)".contains("depends on the order of the rows") }
}

// MARK: - An edge's values of no rows

/// A table of no rows `[1, 2, 8]`, the sum of an input of one row and a weight `[2, 8]`, split in its two parts.
private let tableSplit = """
{"schema": 1, "name": "toy.main", "published": "float32", "sizes": {"n": {"rows": true, "domain": [1, 65, 1]}},
 "variants": [{"when": [[]],
  "inputs": [{"name": "t", "dtype": "float32", "shape": [1, 1, 8], "rows": []}],
  "weights": [{"name": "table", "dtype": "float32", "shape": [2, 8], "rows": [], "uses": [["add.Tensor", 1]]}],
  "nodes": [{"name": "sum", "op": "add.Tensor", "args": [{"v": "t"}, {"v": "table"}], "out": [{"dtype": "float32", "shape": [1, 2, 8], "rows": []}]},
            {"name": "split", "op": "split.Tensor", "args": [{"v": "sum"}, 1, 1], "out": [{"dtype": "float32", "shape": [1, 1, 8], "rows": []}, {"dtype": "float32", "shape": [1, 1, 8], "rows": []}]},
            {"name": "g0", "op": "getitem", "args": [{"v": "split"}, 0], "out": [{"dtype": "float32", "shape": [1, 1, 8], "rows": []}]},
            {"name": "g1", "op": "getitem", "args": [{"v": "split"}, 1], "out": [{"dtype": "float32", "shape": [1, 1, 8], "rows": []}]}],
  "outputs": [{"name": "y0", "v": "g0"}, {"name": "y1", "v": "g1"}], "classes": {}}]}
"""

/// **An axis is the rows' where the graph says it is**: the parts of a table `[1, 2, 8]` of no rows are slices of it, not
/// a selection of rows pushed to what computes them (which gave each part the whole table: Krea 2's final modulation).
@Test func aTablesPartsAreSlicesNotRows() throws {
    let g = try NeutralGraph(Data(tableSplit.utf8))
    let p = try g.program(in: g.variant(["n": 1]), at: ["n": 1])
    let e = try g.edge(p.parts[0], in: p)
    #expect(e.senses.map(\.description) == ["sum = add(t, table)", "g0 = slice[axis 1, 0..<1](sum)", "g1 = slice[axis 1, 1..<2](sum)"])
}

/// **A split's last part is what is left** where the size does not divide the axis, and **a part of an unbind counted
/// from the end** is that part.
@Test func anUnevenSplitAndANegativePartAreReadWhereTheyLie() throws {
    func t(_ s: String) -> String { #"{"dtype": "float32", "shape": [\#(s)], "rows": []}"# }
    let json = """
    {"schema": 1, "name": "toy.main", "published": "float32", "sizes": {"n": {"rows": true, "domain": [1, 65, 1]}},
     "variants": [{"when": [[]],
      "inputs": [{"name": "t", "dtype": "float32", "shape": [1, 1, 5], "rows": []}],
      "weights": [{"name": "table", "dtype": "float32", "shape": [2, 5], "rows": [], "uses": [["add.Tensor", 1]]}],
      "nodes": [{"name": "sum", "op": "add.Tensor", "args": [{"v": "t"}, {"v": "table"}], "out": [\(t("1, 2, 5"))]},
                {"name": "split", "op": "split.Tensor", "args": [{"v": "sum"}, 3, 2], "out": [\(t("1, 2, 3")), \(t("1, 2, 2"))]},
                {"name": "g1", "op": "getitem", "args": [{"v": "split"}, 1], "out": [\(t("1, 2, 2"))]},
                {"name": "u", "op": "unbind.int", "args": [{"v": "sum"}, 1], "out": [\(t("1, 5")), \(t("1, 5"))]},
                {"name": "l", "op": "getitem", "args": [{"v": "u"}, -1], "out": [\(t("1, 5"))]}],
      "outputs": [{"name": "y0", "v": "g1"}, {"name": "y1", "v": "l"}], "classes": {}}]}
    """
    let g = try NeutralGraph(Data(json.utf8))
    let p = try g.program(in: g.variant(["n": 1]), at: ["n": 1])
    let read = try p.parts.flatMap { try g.edge($0, in: p).senses.map(\.description) }
    #expect(read.contains("g1 = slice[axis 2, 3..<5](sum)"), "\(read)")
    #expect(read.contains { $0.contains("slice[axis 1, 1..<2](sum)") }, "\(read)")
}

/// Positions `[2, 3]` read on the CPU by their parts: an unbind's along the axis of three, a split's of two by two.
private let parts = """
{"schema": 1, "name": "toy.parts", "published": "bfloat16", "sizes": {},
 "variants": [{"when": [[]], "inputs": [], "weights": [],
  "constants": [{"name": "c", "dtype": "float32", "shape": [2, 3], "data": "AAAAAAAAgD8AAABAAABAQAAAgEAAAKBA"}],
  "nodes": [{"name": "u", "op": "unbind.int", "args": [{"v": "c"}, 1], "out": [
              {"dtype": "float32", "shape": [2], "rows": []}, {"dtype": "float32", "shape": [2], "rows": []}, {"dtype": "float32", "shape": [2], "rows": []}]},
            {"name": "u2", "op": "getitem", "args": [{"v": "u"}, 2], "out": [{"dtype": "float32", "shape": [2], "rows": []}]},
            {"name": "s", "op": "split.Tensor", "args": [{"v": "c"}, 2, -1], "out": [
              {"dtype": "float32", "shape": [2, 2], "rows": []}, {"dtype": "float32", "shape": [2, 1], "rows": []}]},
            {"name": "s0", "op": "getitem", "args": [{"v": "s"}, 0], "out": [{"dtype": "float32", "shape": [2, 2], "rows": []}]},
            {"name": "s1", "op": "getitem", "args": [{"v": "s"}, 1], "out": [{"dtype": "float32", "shape": [2, 1], "rows": []}]}],
  "outputs": [{"name": "a", "v": "u2"}, {"name": "b", "v": "s0"}, {"name": "c", "v": "s1"}], "classes": {}}]}
"""

/// **A part of an operation of several results, on the CPU** (`getitem`): the operation is never computed whole, its
/// part is (H3-Image's positions, unbound by axis before their frequencies).
@Test func theCPUReadsAPartOfAnUnbindOrASplit() throws {
    let g = try NeutralGraph(Data(parts.utf8))
    let p = try g.program(in: g.variant([:]), at: [:])
    let t = try p.tables(["u2", "s0", "s1"])
    #expect(t["u2"]?.floats == [2, 5])
    #expect(t["s0"]?.floats == [0, 1, 3, 4] && t["s0"]?.shape == [2, 2])
    #expect(t["s1"]?.floats == [2, 5])
}

/// A table `[2, 3]` moved on the CPU: transposed, its axes permuted, times its transpose.
private let moved = """
{"schema": 1, "name": "toy.moved", "published": "bfloat16", "sizes": {},
 "variants": [{"when": [[]], "inputs": [], "weights": [],
  "constants": [{"name": "c", "dtype": "float32", "shape": [2, 3], "data": "AAAAAAAAgD8AAABAAABAQAAAgEAAAKBA"}],
  "nodes": [{"name": "t", "op": "transpose.int", "args": [{"v": "c"}, 0, 1], "out": [{"dtype": "float32", "shape": [3, 2], "rows": []}]},
            {"name": "u", "op": "unsqueeze.default", "args": [{"v": "c"}, 0], "out": [{"dtype": "float32", "shape": [1, 2, 3], "rows": []}]},
            {"name": "p", "op": "permute.default", "args": [{"v": "u"}, [2, 0, 1]], "out": [{"dtype": "float32", "shape": [3, 1, 2], "rows": []}]},
            {"name": "v", "op": "transpose.int", "args": [{"v": "u"}, 1, 2], "out": [{"dtype": "float32", "shape": [1, 3, 2], "rows": []}]},
            {"name": "m", "op": "bmm.default", "args": [{"v": "u"}, {"v": "v"}], "out": [{"dtype": "float32", "shape": [1, 2, 2], "rows": []}]}],
  "outputs": [{"name": "a", "v": "t"}, {"name": "b", "v": "p"}, {"name": "c", "v": "m"}], "classes": {}}]}
"""

/// **A table moved on the CPU** (`transpose.int`, `permute.default`, `bmm.default`): Anima's conditioner computes its
/// rotary angles so, the frequencies times the positions.
@Test func theCPUTransposesAndPermutes() throws {
    let g = try NeutralGraph(Data(moved.utf8))
    let p = try g.program(in: g.variant([:]), at: [:])
    let t = try p.tables(["t", "p", "m"])
    #expect(t["t"]?.floats == [0, 3, 1, 4, 2, 5] && t["t"]?.shape == [3, 2])
    #expect(t["p"]?.floats == [0, 3, 1, 4, 2, 5] && t["p"]?.shape == [3, 1, 2])
    #expect(t["m"]?.floats == [5, 14, 14, 50] && t["m"]?.shape == [1, 2, 2])
}

/// A point on a curve as the CPU reads one: `lerp` by each side of ½, `clamp`, `floor`, `where` with a number, a time held
/// at least at a floor (`maximum`, broadcast).
private let curve = """
{"schema": 1, "name": "toy.curve", "published": "bfloat16", "sizes": {},
 "variants": [{"when": [[]], "inputs": [], "weights": [],
  "constants": [{"name": "a", "dtype": "float32", "shape": [2], "data": "AAAAAAAAIEE="},
                {"name": "b", "dtype": "float32", "shape": [2], "data": "AACAQAAAoEE="},
                {"name": "w", "dtype": "float32", "shape": [2], "data": "AACAPgAAQD8="},
                {"name": "t", "dtype": "float32", "shape": [3], "data": "AACAvwAAAD8AAABA"},
                {"name": "p", "dtype": "float32", "shape": [2], "data": "mpnZPwAAAL8="},
                {"name": "c", "dtype": "bool", "shape": [2], "data": "AQA="},
                {"name": "h", "dtype": "float32", "shape": [1], "data": "AACAPw=="}],
  "nodes": [{"name": "l", "op": "lerp.Tensor", "args": [{"v": "a"}, {"v": "b"}, {"v": "w"}], "out": [{"dtype": "float32", "shape": [2], "rows": []}]},
            {"name": "k", "op": "clamp.default", "args": [{"v": "t"}, 0.0, 1.0], "out": [{"dtype": "float32", "shape": [3], "rows": []}]},
            {"name": "f", "op": "floor.default", "args": [{"v": "p"}], "out": [{"dtype": "float32", "shape": [2], "rows": []}]},
            {"name": "s", "op": "where.self", "args": [{"v": "c"}, {"v": "f"}, 5.0], "out": [{"dtype": "float32", "shape": [2], "rows": []}]},
            {"name": "x", "op": "maximum.default", "args": [{"v": "t"}, {"v": "h"}], "out": [{"dtype": "float32", "shape": [3], "rows": []}]}],
  "outputs": [{"name": "y0", "v": "l"}, {"name": "y1", "v": "k"}, {"name": "y2", "v": "s"}, {"name": "y3", "v": "x"}], "classes": {}}]}
"""

/// **A point on a curve, on the CPU** (a table's two rows around t blended): torch's `lerp` by the weight's side of ½,
/// then the bounds, the floor and a choice by a mask, as the time of a curve-form file is read at each step.
@Test func theCPUReadsAPointOnACurve() throws {
    let g = try NeutralGraph(Data(curve.utf8))
    let p = try g.program(in: g.variant([:]), at: [:])
    let t = try p.tables(["l", "k", "s", "x"])
    #expect(t["l"]?.floats == [1, 17.5])
    #expect(t["k"]?.floats == [0, 0.5, 1])
    #expect(t["s"]?.floats == [1, 5])
    #expect(t["x"]?.floats == [1, 1, 2])
}

/// A concatenation of a part of size `k` and a fixed part.
private let concatenated = """
{"schema": 1, "name": "toy.cat", "published": "bfloat16", "sizes": {"k": {"rows": false, "domain": [0, 3, 1]}},
 "variants": [{"when": [[]],
  "inputs": [{"name": "e", "dtype": "float32", "shape": [1, 4, "k"], "rows": []}, {"name": "x", "dtype": "float32", "shape": [1, 4, 2], "rows": []}],
  "weights": [], "constants": [],
  "nodes": [{"name": "c", "op": "cat.default", "args": [[{"v": "e"}, {"v": "x"}], 2], "out": [{"dtype": "float32", "shape": [1, 4, "k + 2"], "rows": []}]}],
  "outputs": [{"name": "y", "v": "c"}], "classes": {}}]}
"""

/// **A concatenation beside parts of no element is its one part** (a part of a size at 0): the
/// program reads no tensor of no element; with elements on both sides, it stays a concatenation.
@Test func aConcatenationOfOnePartBesideEmptyOnesIsThatPart() throws {
    let g = try NeutralGraph(Data(concatenated.utf8))
    #expect(try g.program(in: g.variant(["k": 0]), at: ["k": 0]).alias["c"] == "x")
    #expect(try g.program(in: g.variant(["k": 1]), at: ["k": 1]).alias["c"] == nil)
}

/// `keys` `[1, k, 8]` times a weight, k at 0: the projection of the images an edit holds, none given; beside it, a class
/// whose own product reads its stream `[1, k, 8]`.
private func emptied(call: Bool) -> String {
    let rows = #"{"dtype": "bfloat16", "shape": [1, "k", 8], "rows": [1]}"#
    let weight = { (n: String) in #"{"name": "\#(n)", "dtype": "bfloat16", "shape": [8, 8], "rows": [], "uses": [["linear.default", 1]]}"# }
    let product = { (n: String, x: String, w: String) in #"{"name": "\#(n)", "op": "linear.default", "args": [{"v": "\#(x)"}, {"v": "\#(w)"}], "out": [\#(rows)]}"# }
    let nodes = call ? #"{"name": "c", "op": "call", "graph": "blocks", "index": 0, "args": [{"v": "keys"}], "out": [\#(rows)]}, {"name": "y", "op": "getitem", "args": [{"v": "c"}, 0], "out": [\#(rows)]}"#
        : product("proj_in", "keys", "w")
    let classes = #"{"blocks": {"inputs": [{"name": "in0", "dtype": "bfloat16", "shape": [1, "k", 8], "rows": [1]}], "nodes": [\#(product("to_q", "in0", "blocks.{i}.w"))], "outputs": [{"v": "to_q"}]}}"#
    return """
    {"schema": 1, "name": "toy.empty", "published": "bfloat16", "sizes": {"k": {"rows": true, "domain": [0, 65, 1]}},
     "variants": [{"when": [[]], "inputs": [{"name": "keys", "dtype": "bfloat16", "shape": [1, "k", 8], "rows": [1]}],
      "weights": [\(weight(call ? "blocks.0.w" : "w"))], "constants": [], "nodes": [\(nodes)],
      "outputs": [{"name": "out", "v": "\(call ? "y" : "proj_in")"}], "classes": \(call ? classes : "{}")}]}
    """
}

/// **An operation of the GPU on a value of no element is refused by its name** (`refuseEmpty`), in an edge, in a class
/// and in a program written as traced, before any function is; the same graph at a size of one row passes.
@Test func anOperationOnAValueOfNoElementIsRefusedByItsName() throws {
    func refused(_ name: String, _ body: () throws -> Void) {
        #expect { try body() } throws: { "\($0)".contains(name) && "\($0)".contains("has no element") }
    }
    let edge = try NeutralGraph(Data(emptied(call: false).utf8)), called = try NeutralGraph(Data(emptied(call: true).utf8))
    func edges(_ k: Int) throws {
        let p = try edge.program(in: edge.variant(["k": k]), at: ["k": k])
        for part in p.parts { _ = try edge.edge(part, in: p) }
    }
    try edges(1)
    refused("proj_in") { try edges(0) }
    _ = try GraphTraced(edge, sizes: ["k": 1])
    refused("proj_in (linear.default)") { _ = try GraphTraced(edge, sizes: ["k": 0]) }
    _ = try GraphTraced(called, sizes: ["k": 1])
    refused("to_q (linear.default)") { _ = try GraphTraced(called, sizes: ["k": 0]) }
    _ = try GraphBlock(called, sizes: ["k": 1], once: [])
    refused("to_q (linear.default)") { _ = try GraphBlock(called, sizes: ["k": 0], once: []) }
}

// MARK: - Inputs of rows that are not data, a weight's rows the CPU reads

/// A program of a class's call over `x`, beside it: `q` of rows times a weight (data, an edge of rows computes it),
/// fractional positions `pos` of rows that only a cosine reads (the CPU's tables), a weight's rows by an index `t` the
/// CPU is given (the CPU's, those rows alone read from the file).
private let rowsNotData = """
{"schema": 1, "name": "toy.rows", "published": "bfloat16", "sizes": {"n": {"rows": true, "domain": [1, 65, 1]}},
 "variants": [{"when": [[]],
  "inputs": [{"name": "x", "dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]},
             {"name": "q", "dtype": "float32", "shape": [1, "n", 8], "rows": [1]},
             {"name": "pos", "dtype": "float32", "shape": ["n"], "rows": [0]},
             {"name": "t", "dtype": "int64", "shape": [2], "rows": []}],
  "weights": [{"name": "scale", "dtype": "bfloat16", "shape": [8], "rows": [], "uses": [["mul.Tensor", 1]]},
              {"name": "table", "dtype": "float32", "shape": [4, 8], "rows": [], "uses": [["index_select.default", 0]]},
              {"name": "blocks.0.w", "dtype": "bfloat16", "shape": [8, 8], "rows": [], "uses": [["linear.default", 1]]}],
  "nodes": [{"name": "c", "op": "cos.default", "args": [{"v": "pos"}], "out": [{"dtype": "float32", "shape": ["n"], "rows": [0]}]},
            {"name": "g", "op": "index_select.default", "args": [{"v": "table"}, 0, {"v": "t"}], "out": [{"dtype": "float32", "shape": [2, 8], "rows": []}]},
            {"name": "m", "op": "mul.Tensor", "args": [{"v": "q"}, {"v": "scale"}], "out": [{"dtype": "float32", "shape": [1, "n", 8], "rows": [1]}]},
            {"name": "call.blocks.0", "op": "call", "graph": "blocks", "index": 0, "args": [{"v": "x"}, {"v": "m"}, {"v": "c"}, {"v": "g"}],
             "out": [{"dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}]},
            {"name": "y", "op": "getitem", "args": [{"v": "call.blocks.0"}, 0], "out": [{"dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}]}],
  "outputs": [{"name": "out", "v": "y"}],
  "classes": {"blocks": {"inputs": [{"name": "in0", "dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]},
                                    {"name": "in1", "dtype": "float32", "shape": [1, "n", 8], "rows": [1]},
                                    {"name": "in2", "dtype": "float32", "shape": ["n"], "rows": [0]},
                                    {"name": "in3", "dtype": "float32", "shape": [2, 8], "rows": []}],
   "nodes": [{"name": "v0", "op": "linear.default", "args": [{"v": "in0"}, {"v": "blocks.{i}.w"}], "out": [{"dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}]}],
   "outputs": [{"v": "v0"}]}}}]}
"""

/// **An input of rows is data only where a weight reads what is computed from it, or a class takes it as its stream**
/// (`feeds`): `q`, read by a weight, goes to an edge of rows; `pos`, of rows but read by a cosine alone, to the CPU. **A
/// gather of a weight's rows by an index the CPU computes** (`gathersRows`) is the CPU's, not an edge's: it reads those
/// rows alone, from the reader it is given (`tables`'s `rows`), and is refused without one.
@Test func anInputOfRowsIsDataOnlyWhereAWeightOrAStreamReadsIt() throws {
    let g = try NeutralGraph(Data(rowsNotData.utf8))
    let p = try g.program(in: g.variant(["n": 4]), at: ["n": 4])
    #expect(p.cpu.map(\.name) == ["c", "g"])
    #expect(Set(p.crossing) == ["c", "g"])
    #expect(p.parts.map { $0.nodes.map(\.name) } == [["m"]] && p.parts[0].rows)
    let given = ["t": HostTensor(element: "int64", shape: [2], real: [3, 1]),
                 "pos": HostTensor(shape: [4], floats: [0, 0, 0, 0])]
    let t = try p.tables(["g"], given: given) { w, indices in
        guard w == "table" else { throw Failure("\(w): not the table") }
        return HostTensor(shape: [indices.count, 8], floats: indices.flatMap { k in (0..<8).map { Float(10 * k + $0) } })
    }
    #expect(t["g"]?.shape == [2, 8])
    let rows: [Float] = (0..<8).map { Float(30 + $0) } + (0..<8).map { Float(10 + $0) }
    #expect(t["g"]?.floats == rows)
    #expect { _ = try p.tables(["g"], given: given) } throws: { "\($0)".contains("no reader given") }
}

// MARK: - A table each row reads by its own index

/// A class whose rows each read a line of a table of no rows `in2` `[3, 8]` by their own index `in1` (a row's modality),
/// the table shifted first, that line scaling the row before a product and the update.
private let perRowTable = """
{"schema": 1, "name": "toy.table", "published": "bfloat16", "sizes": {"n": {"rows": true, "domain": [1, 65, 1]}},
 "variants": [{"when": [[]], "inputs": [], "weights": [], "nodes": [], "outputs": [],
  "classes": {"blocks": {"inputs": [{"name": "in0", "dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]},
                                    {"name": "in1", "dtype": "int64", "shape": ["n"], "rows": [0]},
                                    {"name": "in2", "dtype": "bfloat16", "shape": [3, 8], "rows": []}],
   "nodes": [{"name": "v0", "op": "index_select.default", "args": [{"v": "in2"}, 0, {"v": "in1"}], "out": [{"dtype": "bfloat16", "shape": ["n", 8], "rows": [0]}]},
             {"name": "v1", "op": "add.Tensor", "args": [{"v": "v0"}, 1.0], "out": [{"dtype": "bfloat16", "shape": ["n", 8], "rows": [0]}]},
             {"name": "v2", "op": "unsqueeze.default", "args": [{"v": "v1"}, 0], "out": [{"dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}]},
             {"name": "v3", "op": "mul.Tensor", "args": [{"v": "in0"}, {"v": "v2"}], "out": [{"dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}]},
             {"name": "v4", "op": "linear.default", "args": [{"v": "v3"}, {"v": "blocks.{i}.w"}], "out": [{"dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}]},
             {"name": "v5", "op": "add.Tensor", "args": [{"v": "in0"}, {"v": "v4"}], "out": [{"dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}]}],
   "outputs": [{"v": "v5"}]}}}]}
"""

/// **A table of no rows read by an index of rows the class is given** (`gather`), the shift it alone reads computed on
/// the table, each line once; **written by the lines the index reads** (`blend`): each line sliced apart, a tag 0/1 a row
/// for each line but the first, which takes the rest. Refused: the lines not given, one line for every row.
@Test func aTableReadByAnIndexOfRowsIsWrittenByTheLinesItReads() throws {
    let g = try NeutralGraph(Data(perRowTable.utf8))
    let s = try g.senses(of: "blocks", in: g.variant(["n": 4]))
    let read = s.senses.map(\.description)
    #expect(read.prefix(2) == ["v1.table = shifted[1.0](in2)", "v1 = gather(v1.table, in1)"])
    let b = try s.blended(["in1": [0, 2]])
    #expect(b.senses.map(\.description).prefix(4) == ["v1.table = shifted[1.0](in2)", "v1.table#0 = slice[axis 0, 0..<1](v1.table)",
                                                      "v1.table#2 = slice[axis 0, 2..<3](v1.table)", "v1 = blend[2 lines](v1.table#0, v1.table#2, in1.2)"])
    #expect(b.inputs.map(\.name).contains("in1.2") && !b.inputs.map(\.name).contains("in1.0"))
    #expect(b.types["in1.2"]?.element == "float16")
    #expect { _ = try s.blended([:]) } throws: { "\($0)".contains("not given") }
    #expect { _ = try s.blended(["in1": [1]]) } throws: { "\($0)".contains("one line read by every row") }
    let cut = try s.cut(form: "toy", lines: ["in1": [0, 1, 2]])
    #expect(cut.inputs.filter { $0.name.hasPrefix("in1.") } == [.init(name: "in1.1", width: 1, rows: true), .init(name: "in1.2", width: 1, rows: true)])
}

// MARK: - A weight the file fuses, read whole

/// A class of three products of one value whose weights the file stacks into one (`qkv`, parts 0, 1, 2 of 3); `order`,
/// the parts in the order the class reads them.
private func fusedParts(_ order: [String] = ["q", "k", "v"]) -> String {
    let rows = #"{"dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}"#
    let names = ["q", "k", "v"].enumerated().map { #"{"match": "(.*)\\.to_\#($0.element)\\.weight", "source": "$1.qkv.weight", "part": \#($0.offset), "of": 3}"# }
    let weights = ["q", "k", "v"].map { #"{"name": "blocks.0.to_\#($0).weight", "dtype": "bfloat16", "shape": [8, 8], "rows": [], "uses": [["linear.default", 1]]}"# }
    let products = order.map { #"{"name": "\#($0)", "op": "linear.default", "args": [{"v": "in0"}, {"v": "blocks.{i}.to_\#($0).weight"}], "out": [\#(rows)]}"# }
    let sums = order.dropFirst().enumerated().map { k, p in
        #"{"name": "s\#(k)", "op": "add.Tensor", "args": [{"v": "\#(k == 0 ? order[0] : "s\(k - 1)")"}, {"v": "\#(p)"}], "out": [\#(rows)]}"#
    }
    return """
    {"schema": 1, "name": "toy.fused", "published": "bfloat16", "sizes": {"n": {"rows": true, "domain": [1, 65, 1]}},
     "names": [\(names.joined(separator: ", "))],
     "variants": [{"when": [[]], "inputs": [{"name": "x", "dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}],
      "weights": [\(weights.joined(separator: ", "))],
      "nodes": [{"name": "call.blocks.0", "op": "call", "graph": "blocks", "index": 0, "args": [{"v": "x"}], "out": [\(rows)]},
                {"name": "y", "op": "getitem", "args": [{"v": "call.blocks.0"}, 0], "out": [\(rows)]}],
      "outputs": [{"name": "out", "v": "y"}],
      "classes": {"blocks": {"inputs": [\(rows.replacingOccurrences(of: "{", with: #"{"name": "in0", "#))],
       "nodes": [\((products + sums).joined(separator: ", "))], "outputs": [{"v": "s\(order.count - 2)"}]}}}]}
    """
}

/// **The products of one value on every part of a weight the file fuses, in order** (`GraphTraced.fusing`): one product
/// on the fused weight, under the file's name, each part's columns sliced from its result under its own name; the
/// function reads the fused weight alone, a low-rank path adapts it under that name. Refused: the parts out of order, or
/// not all of them.
@Test func theProductsOnAWeightsPartsReadTheFusedWeightWhole() throws {
    let g = try NeutralGraph(Data(fusedParts().utf8)), v = try g.variant(["n": 4])
    var fused: [String: NeutralGraph.Tensor] = [:]
    let nodes = try GraphTraced.fusing(v.classes["blocks"]!.nodes, rank: 0, g.names, v.weights, into: &fused)
    #expect(nodes.map(\.name) == ["q.fused", "q", "k", "v", "s0", "s1"])
    #expect(nodes[0].op == "linear.default" && nodes[0].args == [.value("in0"), .value("blocks.{i}.qkv.weight")])
    #expect(try nodes[0].tensor?.shape(["n": 4]) == [1, 4, 24])
    #expect(nodes[1...3].map(\.op) == ["slice.Tensor", "slice.Tensor", "slice.Tensor"])
    #expect(nodes[1...3].map { Array($0.args.dropFirst(2)) } == [[.int(0), .int(8)], [.int(8), .int(16)], [.int(16), .int(24)]])
    #expect(Array(fused.keys) == ["blocks.0.qkv.weight"])
    #expect(try fused["blocks.0.qkv.weight"]?.shape([:]) == [24, 8])
    let traced = try GraphTraced(g, sizes: ["n": 4])
    let read = try traced.declaration("toy").groups["blocks.0"]?.map(\.key) ?? []
    #expect(read == ["blocks.0.qkv.weight"])
    let products = try traced.products().flatMap(\.products)
    #expect(products.map { "\($0.name) \($0.key) \($0.inn) \($0.out)" } == ["qkv.weight blocks.0.qkv 8 24"])
    #expect(throws: Never.self) { _ = try traced.declaration("toy", ranks: ["qkv.weight": LowRank.Layout(rank: 4)]) }
    for order in [["k", "q", "v"], ["q", "k"]] {
        let o = try NeutralGraph(Data(fusedParts(order).utf8)), w = try o.variant(["n": 4])
        #expect { _ = try GraphTraced.fusing(w.classes["blocks"]!.nodes, rank: 0, o.names, w.weights, into: &fused) } throws: { "\($0)".contains("not all of it in order") }
    }
}

// MARK: - A class's weights the file holds in several ways

/// **A class called on weights the file lays otherwise has a function a laying** (`GraphTraced.laid`): four layers of one
/// class, bf16, int8 codes, int8 codes turned by ConvRot, bf16 again — three functions, each of its own arguments, the
/// first and the last calls' the same.
@Test func aClassHasAFunctionALayingOfItsWeights() throws {
    let rows = #"{"dtype": "bfloat16", "shape": [1, "n", 256], "rows": [1]}"#
    let weights = (0..<4).map { #"{"name": "blocks.\#($0).p.weight", "dtype": "bfloat16", "shape": [256, 256], "rows": [], "uses": [["linear.default", 1]]}"# }
    let nodes = (0..<4).flatMap { k in [
        #"{"name": "c\#(k)", "op": "call", "graph": "blocks", "index": \#(k), "args": [{"v": "\#(k == 0 ? "x" : "y\(k - 1)")"}], "out": [\#(rows)]}"#,
        #"{"name": "y\#(k)", "op": "getitem", "args": [{"v": "c\#(k)"}, 0], "out": [\#(rows)]}"#] }
    let g = try NeutralGraph(Data("""
    {"schema": 1, "name": "toy.mixed", "published": "bfloat16", "sizes": {"n": {"rows": true, "domain": [1, 65, 1]}},
     "variants": [{"when": [[]], "inputs": [{"name": "x", "dtype": "bfloat16", "shape": [1, "n", 256], "rows": [1]}],
      "weights": [\(weights.joined(separator: ", "))], "nodes": [\(nodes.joined(separator: ", "))],
      "outputs": [{"name": "out", "v": "y3"}],
      "classes": {"blocks": {"inputs": [\(rows.replacingOccurrences(of: "{", with: #"{"name": "in0", "#))],
       "nodes": [{"name": "v", "op": "linear.default", "args": [{"v": "in0"}, {"v": "blocks.{i}.p.weight"}], "out": [\(rows)]}], "outputs": [{"v": "v"}]}}}]}
    """.utf8))
    var header: [String: Any] = [:], data = Data()
    func add(_ name: String, _ dtype: String, _ shape: [Int], _ bytes: Int) {
        header[name] = ["dtype": dtype, "shape": shape, "data_offsets": [data.count, data.count + bytes]]
        data.append(Data(count: bytes))
    }
    for k in 0..<4 {
        let coded = k == 1 || k == 2
        add("blocks.\(k).p.weight", coded ? "I8" : "BF16", [256, 256], 256 * 256 * (coded ? 1 : 2))
        if coded { add("blocks.\(k).p.weight_scale", "F32", [256], 1024) }
    }
    header["__metadata__"] = ["_quantization_metadata": #"{"layers": {"blocks.2.p": {"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}}}"#]
    let json = try JSONSerialization.data(withJSONObject: header)
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("mixed-\(UUID()).safetensors")
    try (withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json + data).write(to: url)
    defer { try? FileManager.default.removeItem(at: url) }
    let traced = try GraphTraced(g, sizes: ["n": 4], files: [try SafeTensors(url.path)])
    #expect(traced.steps.map(\.function) == ["blocks", "blocks.1", "blocks.2", "blocks"])
    let d = try traced.declaration("toy")
    #expect(Set(d.functions.keys) == ["blocks", "blocks.1", "blocks.2"])
    #expect(Set(d.functions.values.map(\.asset)).count == 3, "three functions of three bodies")
    #expect(try traced.module(traced.steps[0], ranks: [:]).body.arguments.count == 2)
    #expect(try traced.module(traced.steps[1], ranks: [:]).body.arguments.count == 3)
}

// MARK: - The tensors of values whose lives do not meet

/// **A value whose last reader has run gives its tensor to the next of its bytes** (`GraphTraced.shared`): four calls of
/// one class in a chain hold the input, the output and two tensors between them, not one each; what a call reads is
/// never what it writes.
@Test func valuesWhoseLivesDoNotMeetShareATensor() throws {
    let rows = #"{"dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}"#
    let weights = (0..<4).map { #"{"name": "blocks.\#($0).w", "dtype": "bfloat16", "shape": [8, 8], "rows": [], "uses": [["linear.default", 1]]}"# }
    let calls = (0..<4).flatMap { k in [
        #"{"name": "call.blocks.\#(k)", "op": "call", "graph": "blocks", "index": \#(k), "args": [{"v": "\#(k == 0 ? "x" : "y\(k - 1)")"}], "out": [\#(rows)]}"#,
        #"{"name": "y\#(k)", "op": "getitem", "args": [{"v": "call.blocks.\#(k)"}, 0], "out": [\#(rows)]}"#] }
    let json = """
    {"schema": 1, "name": "toy.chain", "published": "bfloat16", "sizes": {"n": {"rows": true, "domain": [1, 65, 1]}},
     "variants": [{"when": [[]], "inputs": [{"name": "x", "dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}],
      "weights": [\(weights.joined(separator: ", "))], "nodes": [\(calls.joined(separator: ", "))],
      "outputs": [{"name": "out", "v": "y3"}],
      "classes": {"blocks": {"inputs": [\(rows.replacingOccurrences(of: "{", with: #"{"name": "in0", "#))],
       "nodes": [{"name": "p", "op": "linear.default", "args": [{"v": "in0"}, {"v": "blocks.{i}.w"}], "out": [\(rows)]},
                 {"name": "u", "op": "add.Tensor", "args": [{"v": "in0"}, {"v": "p"}], "out": [\(rows)]}],
       "outputs": [{"v": "u"}]}}}]}
    """
    let traced = try GraphTraced(try NeutralGraph(Data(json.utf8)), sizes: ["n": 4])
    #expect(try traced.declaration("toy").tensors.map(\.name).sorted() == ["call.blocks.0.out0", "call.blocks.1.out0", "call.blocks.3.out0", "x"])
    #expect(traced.storage["call.blocks.2.out0"] == "call.blocks.0.out0")
    for s in traced.steps { #expect(Set(s.reads.compactMap { traced.storage[$0] }).isDisjoint(with: s.writes.compactMap { traced.storage[$0] })) }
}

// MARK: - A concatenation along a row, casts in a class

/// A class that puts a head's first channels, through a `tanh`, back before the rest (a rotation of part of a head), then
/// computes in f32 and casts back to `back` before its product and update.
private func concatCast(back: String) -> String {
    func rows(_ e: String, _ w: Int) -> String { #"{"dtype": "\#(e)", "shape": [1, "n", \#(w)], "rows": [1]}"# }
    return """
    {"schema": 1, "name": "toy.concat", "published": "bfloat16", "sizes": {"n": {"rows": true, "domain": [1, 65, 1]}},
     "variants": [{"when": [[]], "inputs": [], "weights": [], "nodes": [], "outputs": [],
      "classes": {"blocks": {"inputs": [{"name": "in0", "dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}],
       "nodes": [{"name": "a", "op": "slice.Tensor", "args": [{"v": "in0"}, 2, 0, 6], "out": [\(rows("bfloat16", 6))]},
                 {"name": "b", "op": "slice.Tensor", "args": [{"v": "in0"}, 2, 6, 9223372036854775807], "out": [\(rows("bfloat16", 2))]},
                 {"name": "t", "op": "tanh.default", "args": [{"v": "a"}], "out": [\(rows("bfloat16", 6))]},
                 {"name": "c", "op": "cat.default", "args": [[{"v": "t"}, {"v": "b"}], -1], "out": [\(rows("bfloat16", 8))]},
                 {"name": "w", "op": "_to_copy.default", "args": [{"v": "c"}], "kwargs": {"dtype": {"dtype": "float32"}}, "out": [\(rows("float32", 8))]},
                 {"name": "s", "op": "mul.Tensor", "args": [{"v": "w"}, 2.0], "out": [\(rows("float32", 8))]},
                 {"name": "r", "op": "_to_copy.default", "args": [{"v": "s"}], "kwargs": {"dtype": {"dtype": "\(back)"}}, "out": [\(rows(back, 8))]},
                 {"name": "p", "op": "linear.default", "args": [{"v": "r"}, {"v": "blocks.{i}.w"}], "out": [\(rows("bfloat16", 8))]},
                 {"name": "u", "op": "add.Tensor", "args": [{"v": "in0"}, {"v": "p"}], "out": [\(rows("bfloat16", 8))]}],
       "outputs": [{"v": "u"}]}}}]}
    """
}

/// **A concatenation along an axis of the row, and the casts, as a step writes them** (`SenseWriter`), in the file's
/// format: the parts in the graph's order along the row's last axis; a cast to f32 the model's widening, one back to
/// bf16 or f16 the GPU's element, whatever the graph's (here bf16 both times).
@Test func aStepWritesAConcatenationAlongItsRowAndItsCasts() throws {
    for back in ["bfloat16", "float16"] {
        let g = try NeutralGraph(Data(concatCast(back: back).utf8))
        let s = try g.senses(of: "blocks", in: g.variant(["n": 4]))
        #expect(s.senses.map(\.description)[3...6] == ["c = concat[axis 2](t, b)", "w = cast[float32](c)", "s = scaled[2.0](w)", "r = cast[\(back)](s)"])
        let cut = try s.cut(form: "toy")
        #expect(cut.form.steps.count == 1)
        let context = Aicode.Flow.Context { _, use in
            use == .product ? .weight(shape: [8, 8], element: .bf16) : .rows(width: 8, element: .bf16, count: 4, whole: false, factor: nil)
        }
        let m = try Aicode.Flow.module(rows: 4, emission: .plain(.bf16), context: context) { try cut.form.steps[0].body($0) }
        // Each value by the op that makes it (the arguments, none).
        var maker: [Int: Aicode.Op] = [:], at = m.body.arguments.count
        for op in m.body.ops { for _ in op.results { maker[at] = op; at += 1 } }
        let ops = m.body.ops.map(\.name).filter { $0 != "primitive.constant_v1" }
        #expect(ops.prefix(6) == ["primitive.slice_v1", "primitive.slice_v1", "primitive.tanh_v1", "primitive.concat_v1", "primitive.cast_v1", "broadcasting_mul_v1"])
        let concat = try #require(m.body.ops.first { $0.name == "primitive.concat_v1" })
        #expect(concat.operands.dropFirst().map { maker[$0]?.name } == ["primitive.tanh_v1", "primitive.slice_v1"])
        #expect(Aicode.shape(concat.results[0]).shape == [1, 4, 8])
        let casts = m.body.ops.filter { $0.name == "primitive.cast_v1" }
        #expect(casts.map { Aicode.shape($0.results[0]).element } == [.f32, .bf16])
        #expect(casts.map { maker[$0.operands[0]]?.name } == ["primitive.concat_v1", "broadcasting_mul_v1"])
    }
}

// MARK: - A mask an input of indices gives, traced

/// A program that puts given rows `p` where the ids `ids` (an index of rows, int32) say a picture lies, the rest `e`,
/// before a class's call: the mask `ids == 7`, bool, sorted as the CPU's.
private let maskOfIds = """
{"schema": 1, "name": "toy.mask", "published": "bfloat16", "sizes": {"n": {"rows": true, "domain": [1, 65, 1]}},
 "variants": [{"when": [[]],
  "inputs": [{"name": "ids", "dtype": "int32", "shape": [1, "n"], "rows": [1]},
             {"name": "p", "dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}, {"name": "e", "dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}],
  "weights": [{"name": "blocks.0.w", "dtype": "bfloat16", "shape": [8, 8], "rows": [], "uses": [["linear.default", 1]]}],
  "nodes": [{"name": "eq", "op": "eq.Scalar", "args": [{"v": "ids"}, 7], "out": [{"dtype": "bool", "shape": [1, "n"], "rows": [1]}]},
            {"name": "m", "op": "unsqueeze.default", "args": [{"v": "eq"}, 2], "out": [{"dtype": "bool", "shape": [1, "n", 1], "rows": [1]}]},
            {"name": "x", "op": "where.self", "args": [{"v": "m"}, {"v": "p"}, {"v": "e"}], "out": [{"dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}]},
            {"name": "call.blocks.0", "op": "call", "graph": "blocks", "index": 0, "args": [{"v": "x"}], "out": [{"dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}]},
            {"name": "y", "op": "getitem", "args": [{"v": "call.blocks.0"}, 0], "out": [{"dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}]}],
  "outputs": [{"name": "out", "v": "y"}],
  "classes": {"blocks": {"inputs": [{"name": "in0", "dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}],
   "nodes": [{"name": "v0", "op": "linear.default", "args": [{"v": "in0"}, {"v": "blocks.{i}.w"}], "out": [{"dtype": "bfloat16", "shape": [1, "n", 8], "rows": [1]}]}],
   "outputs": [{"v": "v0"}]}}}]}
"""

/// **A value of the CPU's no argument carries, which an input gives** (a mask of the ids): neither folded before the call
/// (no fold knows the ids) nor crossing a function; the function that reads it computes it again from the ids, which
/// cross. Qwen3-VL's text with pictures was refused so once its ids became an index of the CPU's.
@Test func aMaskOfTheIdsIsComputedWhereItIsRead() throws {
    let g = try NeutralGraph(Data(maskOfIds.utf8))
    let traced = try GraphTraced(g, sizes: ["n": 5])
    let edge = try #require(traced.steps.first { $0.call == nil })
    #expect(edge.nodes.map(\.name) == ["eq", "m", "x"])
    #expect(Set(edge.reads) == ["ids", "p", "e"])
    #expect(traced.folded.isEmpty && traced.host.isEmpty)
    #expect(throws: Never.self) { _ = try traced.declaration("toy") }
}
