import Foundation

/// **Two streams of rows a class computes apart, one stream of two ranges** (`GraphBlock`), by rules of the engine that
/// name nothing of the module: where a class computes the same operations on two ranges of rows, each by weights and values
/// without rows of its own, and puts them together along the rows for its attention alone, the class is written again over
/// the rows of both, the operations once, what the second range reads in place of the first's said beside them
/// (`Graph.beyond`). A block's calls then stop at the frontier of the ranges (`Block.Pass.frontier`), the calls past it the
/// same functions bound to the second range's weights: nothing else of a block of one stream changes — its steps, its
/// attention over every key, the ANE's share of its first rows.
///
///     what the graph says                                   what the engine writes
///     a class of two inputs of rows, a concatenation of      one input of the rows of both, in the concatenation's order;
///       values of each along the rows, the split of what       the operations of the first range over those rows; the
///       was computed over both, two outputs                    operations without rows of each; one output
///     a call of it                                           a call on its two operands' concatenation, or on the call
///                                                              before's result where they are its two results
///     the concatenation of its two results in that order     its result
///     one result read apart                                  that range's slice of its result
///     two ranges that are not computed alike                 refused: by the first operation that differs
///
/// **The first range**, whose names the class keeps: the one the block's rows begin with (`ordered`), of rows no size
/// rounded to a palier tells — the ANE's share is taken there, on the first range's weights alone.
extension NeutralGraph {
    /// **The graph its classes of two streams written over one** (above), `paliers` the sizes rounded to a palier; itself
    /// where no class has two.
    public func joined(paliers: Set<String>) throws -> NeutralGraph {
        var g = self
        for (k, v) in variants.enumerated() {
            var classes: [String: JoinedClass] = [:]
            for (c, graph) in v.classes { classes[c] = try StreamJoiner.joined(graph, paliers: paliers, what: "\(name) \(c)") }
            if !classes.isEmpty { g.variants[k] = try joined(v, classes) }
        }
        return g
    }

    /// The variant's operations over its classes `joined`.
    private func joined(_ v: Variant, _ joined: [String: JoinedClass]) throws -> Variant {
        var nodes: [Node] = [], alias: [String: String] = [:]
        // The calls written again; their results: the call, which range, and what each was, for the slices of those read apart.
        var calls: [String: JoinedClass] = [:]
        var ranges: [String: (call: String, of: JoinedClass, first: Bool, type: Tensor)] = [:], sliced = Set<String>()
        func renamed(_ a: Argument) -> Argument { a.renamed { alias[$0] ?? $0 } }
        func slice(_ x: String) {
            guard let r = ranges[x], sliced.insert(x).inserted else { return }
            let leads = r.of.order[0] == (r.first ? r.of.first : r.of.second)
            let bounds: [Argument] = leads ? [.int(0), .init(r.of.order[0])] : [.init(r.of.order[0]), .init(r.of.rows)]
            nodes.append(Node(name: x, op: "slice.Tensor", args: [.value(r.call), .int(1)] + bounds, kwargs: [:], results: [.tensor(r.type)], graph: nil, index: nil))
        }
        for n in v.nodes {
            if n.op == "getitem", let c = n.args.first?.named, let j = calls[c], case .int(let k)? = n.args.dropFirst().first {
                guard case .tensor(let t)?? = n.results.first else { throw Failure("\(name): \(n.name), a result of no type") }
                ranges[n.name] = (c, j, k == j.outputs.first, t)
                continue
            }
            if n.op == "cat.default", case .list(let xs)? = n.args.first, xs.count == 2, n.args.count == 2, n.args[1] == .int(1),
               let a = xs[0].named.flatMap({ ranges[$0] }), let b = xs[1].named.flatMap({ ranges[$0] }), a.call == b.call, a.first != b.first,
               a.of.order[0] == (a.first ? a.of.first : a.of.second) {
                alias[n.name] = a.call
                continue
            }
            guard n.op == "call", let c = n.graph, let j = joined[c] else {
                n.operands.forEach(slice)
                nodes.append(Node(name: n.name, op: n.op, args: n.args.map(renamed), kwargs: n.kwargs.mapValues(renamed), results: n.results, graph: n.graph, index: n.index))
                continue
            }
            guard let x = n.args[j.inputs.first].named, let y = n.args[j.inputs.second].named else { throw Failure("\(name): \(n.name), a call on no values") }
            for (k, a) in n.args.enumerated() where k != j.inputs.first && k != j.inputs.second { a.operands.forEach(slice) }
            var stream: String
            if let a = ranges[x], let b = ranges[y], a.call == b.call, a.first, !b.first, a.of.order == j.order {
                stream = a.call
            } else {
                [x, y].forEach(slice)
                stream = n.name + ".rows"
                let parts = j.order[0] == j.first ? [x, y] : [y, x]
                nodes.append(Node(name: stream, op: "cat.default", args: [.list(parts.map { renamed(.value($0)) }), .int(1)], kwargs: [:],
                                  results: [.tensor(j.typed(stream))], graph: nil, index: nil))
            }
            var args = n.args.map(renamed)
            args[j.inputs.first] = .value(stream)
            args.remove(at: j.inputs.second)
            nodes.append(Node(name: n.name, op: n.op, args: args, kwargs: n.kwargs.mapValues(renamed), results: [.tensor(j.typed(n.name))], graph: c, index: n.index))
            calls[n.name] = j
        }
        v.outputs.flatMap(\.value.operands).forEach(slice)
        return Variant(when: v.when, inputs: v.inputs, weights: v.weights, constants: v.constants, nodes: nodes,
                       outputs: v.outputs.map { ($0.name, renamed($0.value)) }, classes: v.classes.merging(joined.mapValues(\.graph)) { $1 })
    }
}

/// A class of two streams written over one (`NeutralGraph.joined`): its graph; the two ranges' rows, those of both, and the
/// order the class puts them in; its inputs' and its outputs' indices, the first range's then the second's, as the calls of
/// the class as traced give them; the stream's type.
struct JoinedClass {
    let graph: NeutralGraph.Graph
    let first, second, rows: NeutralGraph.Dimension
    let order: [NeutralGraph.Dimension]
    let inputs: (first: Int, second: Int), outputs: (first: Int, second: Int)
    let stream: NeutralGraph.Tensor
    func typed(_ name: String) -> NeutralGraph.Tensor { .init(name: name, element: stream.element, shape: stream.shape, rows: stream.rows) }
}

/// The two ranges of one class paired operation by operation, back from its outputs.
private struct StreamJoiner {
    typealias G = NeutralGraph
    let what: String
    let nodes: [String: G.Node], types: [String: G.Tensor], inputs: Set<String>
    /// The two streams' inputs, the first range's then the second's; their rows, the rows of both.
    let a: String, b: String
    let first: G.Dimension, second: G.Dimension, rows: G.Dimension
    /// The first range's place in the concatenations and the splits.
    let place: Int
    /// What the second range reads where the first reads each; the values put together, by the first range's; the values
    /// computed over both ranges; the operations kept.
    var beyond: [String: String] = [:], alias: [String: String] = [:]
    var both = Set<String>(), kept = Set<String>()

    /// **`graph` over one stream**, or nil where it has not two: two inputs `[1, rows, width]` of other rows, two outputs,
    /// a split of rows computed over both.
    static func joined(_ graph: G.Graph, paliers: Set<String>, what: String) throws -> JoinedClass? {
        let streams = graph.inputs.indices.filter { graph.inputs[$0].rows == [1] && graph.inputs[$0].shape.count == 3 }
        guard streams.count == 2, graph.outputs.count == 2 else { return nil }
        let ends = streams.map { graph.inputs[$0].shape[1] }
        guard ends[0] != ends[1] else { return nil }
        var types: [String: G.Tensor] = [:]
        for t in graph.inputs { types[t.name] = t }
        for n in graph.nodes { if n.results.count == 1, case .tensor(let t)? = n.results[0] { types[n.name] = t } }
        guard let split = graph.nodes.first(where: { parts($0, types)?.allSatisfy(ends.contains) ?? false }), let order = parts(split, types), order[0] != order[1],
              let whole = split.args[0].named.flatMap({ types[$0] }) else { return nil }
        func names(_ d: G.Dimension) -> Set<String> { if case .size(let e) = d { e.names } else { [] } }
        let place = order.firstIndex { names($0).isDisjoint(with: paliers) } ?? 0
        let (x, y) = ends[0] == order[place] ? (streams[0], streams[1]) : (streams[1], streams[0])
        let (s, t) = (graph.inputs[x], graph.inputs[y])
        // Its rows are told from a width where a size says them.
        guard case .size = order[place] else { throw Failure("\(what): two streams of rows, the first's of no size: \(order[place])") }
        guard s.element == t.element, s.shape[2] == t.shape[2] else { throw Failure("\(what): its two streams of rows of other widths or elements") }
        var j = StreamJoiner(what: what, nodes: Dictionary(uniqueKeysWithValues: graph.nodes.map { ($0.name, $0) }), types: types, inputs: Set(graph.inputs.map(\.name)),
                             a: s.name, b: t.name, first: order[place], second: order[1 - place], rows: whole.shape[whole.rows[0]], place: place)
        let outs = try graph.outputs.map { o -> (name: String, first: Bool) in
            guard let v = o.named, let t = types[v], t.rows == [1] else { throw Failure("\(what): an output \(o) of no rows") }
            return (v, t.shape[1] == order[place])
        }
        guard let out = outs.firstIndex(where: \.first), let other = outs.firstIndex(where: { !$0.first }) else { throw Failure("\(what): two streams of rows, not an output each") }
        try j.pair(outs[out].name, outs[other].name)
        return try j.written(graph, inputs: (x, y), outputs: (out, other), order: order)
    }

    /// The rows of each part of a split of `n`'s operand along its one axis of rows, in two; nil, another operation.
    static func parts(_ n: G.Node, _ types: [String: G.Tensor]) -> [G.Dimension]? {
        guard n.op == "split_with_sizes.default", n.args.count >= 2, let t = n.args[0].named.flatMap({ types[$0] }), t.rows.count == 1,
              case .list(let xs) = n.args[1], xs.count == 2, axis(n, 2, t) == t.rows[0] else { return nil }
        let d = xs.compactMap(G.Dimension.init)
        return d.count == 2 ? d : nil
    }
    static func axis(_ n: G.Node, _ k: Int, _ t: G.Tensor) -> Int {
        guard k < n.args.count, case .int(let a) = n.args[k] else { return 0 }
        return a < 0 ? a + t.shape.count : a
    }

    func refuse(_ why: String) -> Failure { Failure("\(what): two streams of rows not computed alike: \(why)") }

    /// `v` past the copies that change nothing.
    func plain(_ v: String) -> String {
        guard let n = nodes[v], ["clone.default", "alias.default"].contains(n.op), let x = n.args.first?.named else { return v }
        return plain(x)
    }
    func final(_ v: String) -> String { let x = plain(v); return alias[x].map(final) ?? x }
    func rowless(_ v: String) -> Bool {
        guard let n = nodes[v] else { return types[v]?.rows.isEmpty ?? true }
        return n.results.allSatisfy { if case .tensor(let t)? = $0 { t.rows.isEmpty } else { true } }
    }

    /// **`x` of the first range and `y` of the second, one operation**: the same on operands that are, back to the streams,
    /// to what each reads of its own and to what was computed over both.
    mutating func pair(_ v: String, _ w: String) throws {
        let (x, y) = (plain(v), plain(w))
        if let had = beyond[x] {
            guard had == y else { throw refuse("\(x) is \(had) and \(y)") }
            return
        }
        if x == a, y == b { beyond[x] = y; return }
        guard ![x, y].contains(where: [a, b].contains) else { throw refuse("\(x) and \(y)") }
        guard let n = nodes[x] else {
            // A weight, or an input without rows: each range's own, or one both read.
            guard nodes[y] == nil, inputs.contains(x) == inputs.contains(y), rowless(x), rowless(y), types[x]?.shape == types[y]?.shape,
                  types[x]?.element == types[y]?.element else { throw refuse("\(x) and \(y)") }
            beyond[x] = y
            return
        }
        guard let m = nodes[y], n.op == m.op, n.args.count == m.args.count, Set(n.kwargs.keys) == Set(m.kwargs.keys), n.results.count == m.results.count,
              rowless(x) == rowless(y), x != y || rowless(x) else { throw refuse("\(x), \(n.op), and \(y), \(nodes[y]?.op ?? "no operation")") }
        beyond[x] = y
        if n.op == "getitem", let s = n.args[0].named, let split = nodes[s], Self.parts(split, types) != nil {
            guard m.args[0] == n.args[0], n.args[1] == .int(place), m.args[1] == .int(1 - place), let v = split.args[0].named else { throw refuse("\(x) and \(y), not a part each of one split") }
            alias[x] = plain(v)
            return try over(v)
        }
        kept.insert(x)
        if rowless(x) { kept.insert(y) }
        for (r, q) in zip(n.results, m.results) {
            guard case .tensor(let t)? = r, case .tensor(let u)? = q else { if r == q { continue }; throw refuse("\(x) and \(y), of other results") }
            guard t.element == u.element, t.rows == u.rows, t.shape.count == u.shape.count,
                  zip(t.shape, u.shape).allSatisfy({ $0 == $1 ? $0 != first : $0 == first && $1 == second }) else { throw refuse("\(x) of \(t.shape) and \(y) of \(u.shape)") }
        }
        for (p, q) in zip(n.args, m.args) { try same(p, q, "\(x) and \(y)") }
        for (k, p) in n.kwargs { try same(p, m.kwargs[k]!, "\(x) and \(y)") }
    }

    /// The two ranges' arguments: values paired, each its own rows, the rest equal.
    mutating func same(_ p: G.Argument, _ q: G.Argument, _ what: String) throws {
        switch (p, q) {
        case (.value(let x), .value(let y)): try pair(x, y)
        case (.list(let xs), .list(let ys)) where xs.count == ys.count: for (x, y) in zip(xs, ys) { try same(x, y, what) }
        default:
            if let d = G.Dimension(p), let e = G.Dimension(q), d == first, e == second { return }
            guard p == q, !p.sized else { throw refuse("\(what), at \(p) and \(q)") }
        }
    }

    /// **`v`, computed over both ranges**: a concatenation of a value of each, the first range's in its place; anything
    /// else, over such values and what holds no row of one range.
    mutating func over(_ v: String) throws {
        let x = plain(v)
        guard both.insert(x).inserted else { return }
        guard x != a, x != b else { throw refuse("\(x), one range's, read over both") }
        guard let n = nodes[x] else { return }
        if n.op == "cat.default", let t = types[x], t.rows.count == 1, Self.axis(n, 1, t) == t.rows[0], case .list(let xs)? = n.args.first {
            let parts = xs.compactMap(\.named)
            guard parts.count == 2, xs.count == 2, types[parts[place]]?.shape[t.rows[0]] == first, types[parts[1 - place]]?.shape[t.rows[0]] == second else {
                throw refuse("\(x), a concatenation of other rows than the two ranges'")
            }
            both.remove(x)
            alias[x] = plain(parts[place])
            return try pair(parts[place], parts[1 - place])
        }
        for case .tensor(let t)? in n.results where t.rows.contains(where: { t.shape[$0] == first || t.shape[$0] == second }) {
            throw refuse("\(x), \(n.op), of one range's rows, read over both")
        }
        kept.insert(x)
        for y in n.operands { try over(y) }
    }

    /// The class written over the rows of both.
    func written(_ graph: G.Graph, inputs at: (first: Int, second: Int), outputs: (first: Int, second: Int), order: [G.Dimension]) throws -> JoinedClass {
        // What is read over both ranges is one value there: never one the second range reads another in place of.
        if let x = both.sorted().first(where: { beyond[$0] != nil && beyond[$0] != $0 }) { throw refuse("\(x) read over both and by the first alone") }
        var renamed: [String: String] = [:], inputs: [G.Tensor] = []
        func over(_ t: G.Tensor, _ name: String) -> G.Tensor {
            G.Tensor(name: name, element: t.element, shape: t.shape.enumerated().map { t.rows.contains($0.offset) && $0.element == first ? rows : $0.element }, rows: t.rows)
        }
        for (k, t) in graph.inputs.enumerated() where k != at.second {
            renamed[t.name] = "in\(inputs.count)"
            inputs.append(over(t, "in\(inputs.count)"))
        }
        func name(_ v: String) -> String { let x = final(v); return renamed[x] ?? x }
        func argument(_ a: G.Argument) -> G.Argument {
            if G.Dimension(a) == first { return .init(rows) }
            if case .list(let xs) = a { return .list(xs.map(argument)) }
            return a.renamed(name)
        }
        let nodes = graph.nodes.filter { kept.contains($0.name) }.map { n in
            // The operations over both ranges and those without rows say no range's rows: theirs are as they were.
            let apart = !both.contains(n.name) && !rowless(n.name), write = apart ? argument : { $0.renamed(name) }
            return G.Node(name: n.name, op: n.op, args: n.args.map(write), kwargs: n.kwargs.mapValues(write),
                          results: n.results.map { r in if case .tensor(let t)? = r { .tensor(over(t, t.name)) } else { r } }, graph: n.graph, index: n.index)
        }
        var g = G.Graph(inputs: inputs, nodes: nodes, outputs: [.value(name(graph.outputs[outputs.first].named!))])
        for (x, y) in beyond where x != y && rowless(x) { g.beyond[name(x)] = name(y) }
        g.first = first
        let stream = inputs[at.first < at.second ? at.first : at.first - 1]
        return JoinedClass(graph: g, first: first, second: second, rows: rows, order: order, inputs: at, outputs: outputs, stream: stream)
    }
}

extension NeutralGraph.Dimension {
    init?(_ a: NeutralGraph.Argument) {
        switch a {
        case .int(let n): self = .fixed(n)
        case .size(let e): self = .size(e)
        default: return nil
        }
    }
}

extension NeutralGraph.Argument {
    init(_ d: NeutralGraph.Dimension) { self = switch d { case .fixed(let n): .int(n); case .size(let e): .size(e) } }
    /// An expression of the sizes, or a list that holds one.
    var sized: Bool {
        switch self {
        case .size: true
        case .list(let xs): xs.contains(where: \.sized)
        default: false
        }
    }
    /// It, each value it names under the name `name` gives.
    func renamed(_ name: (String) -> String) -> NeutralGraph.Argument {
        switch self {
        case .value(let v): .value(name(v))
        case .list(let xs): .list(xs.map { $0.renamed(name) })
        default: self
        }
    }
}
