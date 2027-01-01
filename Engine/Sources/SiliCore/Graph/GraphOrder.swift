import Foundation

/// **The order of a block's rows, a rule of the engine** (`GraphBlock`): in a block whose every operation computes each
/// row from its own or is an attention over every key, unmasked, the rows are a set — the order the graph puts its
/// groups in (`cat([a, b])`, a group of a palier's size first) is the module's, not the arithmetic's. The engine lays
/// the groups whose rows depend on no size rounded to a palier first, the others after: a group of a palier's size then
/// ends the block's rows, its real rows and its palier's from the same row, and the ANE's share, taken from a pass's
/// first rows (`Block.Pass.shareable`), counts rows that depend on no palier.
///
///     what the graph says                                    what the engine writes
///     the concatenation the first call's stream is made of   its parts, those of no palier first, in their order
///     a concatenation of parts of the same sizes, in the     the same order: the tables of the CPU that follow the
///       same order, along an axis of rows                      rows (their positions)
///     a slice of a call's result along its rows, one group   that group's rows where it now lies
///       whole
///     an operation of a class that depends on the order      refused: the graph as it is
///       (a slice, a concatenation, a repetition along rows,
///       a product or a norm over them, rows merged away)
///     any other reading of a call's rows by index            refused
extension NeutralGraph {
    /// **The graph its blocks' rows ordered** (above), `paliers` the sizes rounded to a palier, `at` the sizes it is read
    /// at (each variant that holds at one of them rewritten, its slices judged at each); itself where nothing moves.
    public func ordered(paliers: Set<String>, at all: [[String: Int]]) throws -> NeutralGraph {
        guard !paliers.isEmpty else { return self }
        var g = self
        for (k, v) in variants.enumerated() {
            let holding = try all.filter { try v.holds($0) }
            guard !holding.isEmpty else { continue }
            g.variants[k] = try ordered(v, paliers: paliers, at: holding)
        }
        return g
    }

    func ordered(_ v: Variant, paliers: Set<String>, at all: [[String: Int]]) throws -> Variant {
        func refuse(_ why: String) -> Failure { Failure("\(name): \(why), the order of its rows its own") }
        let p = try program(in: v, at: all[0])
        guard let first = p.layout.first(where: { $0.op == "call" }), let s = try p.stream(of: first),
              let at = try p.layoutConcatenation(of: s), let cat = v.nodes.first(where: { $0.name == at }),
              case .list? = cat.args.first else { return v }
        var types: [String: Tensor] = [:]
        for t in v.inputs { types[t.name] = t }
        for n in v.nodes { if n.results.count == 1, case .tensor(let t)? = n.results[0] { types[n.name] = t } }
        func axis(_ n: Node, rank: Int) -> Int {
            guard n.args.count > 1, case .int(let a) = n.args[1] else { return 0 }
            return a < 0 ? a + rank : a
        }
        func dims(_ n: Node) -> [Dimension]? {
            guard case .list(let xs)? = n.args.first, let r = types[n.name]?.shape.count else { return nil }
            let a = axis(n, rank: r)
            let ds = xs.compactMap { $0.named.flatMap { types[p.resolved($0)] ?? types[$0] }?.shape[a] }
            return ds.count == xs.count ? ds : nil
        }
        guard let sized = dims(cat) else { throw refuse("\(at), the stream's concatenation, of parts of no type") }
        func names(_ d: Dimension) -> Set<String> { if case .size(let e) = d { e.names } else { [] } }
        let order = sized.indices.filter { names(sized[$0]).isDisjoint(with: paliers) } + sized.indices.filter { !names(sized[$0]).isDisjoint(with: paliers) }
        guard order != Array(sized.indices) else { return v }

        // Every class the calls run computes each row from its own.
        for c in Set(p.layout.compactMap(\.graph)).sorted() { try orderFree(try senses(of: c, in: v), class: c) }

        // The groups' rows at each size, before and after.
        func rows(_ d: Dimension, _ sizes: [String: Int]) throws -> Int { try d.value(sizes) }
        func offsets(_ o: [Int], _ sizes: [String: Int]) throws -> [Int: Int] {
            var at = 0, r: [Int: Int] = [:]
            for k in o { r[k] = at; at += try rows(sized[k], sizes) }
            return r
        }
        func expression(_ ks: [Int]) throws -> Argument {
            let fixed = ks.compactMap { if case .fixed(let n) = sized[$0] { n } else { nil } }.reduce(0, +)
            let named = ks.compactMap { if case .size(let e) = sized[$0] { "(\(e.source))" } else { nil } }
            if named.isEmpty { return .int(fixed) }
            return .size(try SizeExpression((named + (fixed == 0 ? [] : ["\(fixed)"])).joined(separator: " + ")))
        }
        func same(_ a: [Dimension]) -> Bool { a.count == sized.count && zip(a, sized).allSatisfy { "\($0)" == "\($1)" } }

        var nodes = v.nodes
        for (i, n) in v.nodes.enumerated() {
            // The concatenations of the same groups: their parts in the new order.
            if n.op == "cat.default", let d = dims(n), same(d), case .list(let xs)? = n.args.first {
                var args = n.args
                args[0] = .list(order.map { xs[$0] })
                nodes[i] = Node(name: n.name, op: n.op, args: args, kwargs: n.kwargs, results: n.results, graph: n.graph, index: n.index)
                continue
            }
            // What reads a call's rows by index.
            let indexing: Set<String> = ["slice.Tensor", "select.int", "index_select.default", "split.Tensor", "split_with_sizes.default", "narrow.default"]
            guard indexing.contains(n.op), let x = n.args.first?.named, p.origin(x) != nil, let t = types[p.resolved(x)] ?? types[x],
                  t.rows.contains(axis(n, rank: t.shape.count)) else { continue }
            guard n.op == "slice.Tensor", n.args.count >= 4, n.args.count < 5 || n.args[4] == .int(1) else { throw refuse("\(n.name), \(n.op) of a call's rows") }
            // A slice of one group whole: that group where it now lies.
            var group: Int?
            for sizes in all {
                let total = try sized.reduce(0) { $0 + (try rows($1, sizes)) }
                func bound(_ a: Argument, _ none: Int) throws -> Int {
                    switch a {
                    case .none: return none
                    case .int(let k): return min(k < 0 ? k + total : k, total)
                    case .size(let e): return try e.int(sizes)
                    default: throw refuse("\(n.name), a slice of bounds \(a)")
                    }
                }
                let (lo, hi) = (try bound(n.args[2], 0), try bound(n.args[3], total)), before = try offsets(Array(sized.indices), sizes)
                guard let k = try sized.indices.first(where: { try before[$0] == lo && before[$0]! + rows(sized[$0], sizes) == hi }), group == nil || group == k
                else { throw refuse("\(n.name), a slice \(lo)..<\(hi) of a call's rows, no group whole") }
                group = k
            }
            guard let k = group, let j = order.firstIndex(of: k) else { continue }
            var args = n.args
            args[2] = try expression(Array(order[..<j]))
            args[3] = try expression(Array(order[...j]))
            nodes[i] = Node(name: n.name, op: n.op, args: args, kwargs: n.kwargs, results: n.results, graph: n.graph, index: n.index)
        }
        return Variant(when: v.when, inputs: v.inputs, weights: v.weights, constants: v.constants, nodes: nodes, outputs: v.outputs, classes: v.classes)
    }

    /// Refuses a class an operation of which depends on the order of its rows: a slice, a concatenation or a repetition
    /// along its rows, a product or a norm over them, a reshape that merges them away.
    func orderFree(_ s: Senses, class c: String) throws {
        func rows(_ v: String) -> [Int] { s.types[v]?.rows ?? [] }
        for x in s.senses {
            let a = x.args.first ?? "", r = rows(a), last = (s.types[a]?.shape.count ?? 0) - 1
            let depends: Bool
            switch x.kind {
            case .slice(let axis, _, _): depends = r.contains(axis)
            case .concat(let axis): depends = x.args.contains { rows($0).contains(axis) }
            case .repeated(let counts): depends = r.contains { $0 + counts.count - last - 1 >= 0 && counts[$0 + counts.count - last - 1] != 1 }
            case .products, .parts, .rmsNorm, .layerNorm, .rope: depends = r.contains(last)
            case .reshape, .rearrange, .permute: depends = !r.isEmpty && rows(x.values[0]).isEmpty
            default: depends = false
            }
            if depends { throw Failure("\(name) \(c): \(x) depends on the order of the rows") }
        }
    }
}

extension NeutralGraph.Program {
    /// **The concatenation of the layout a call's stream is made of**, by its name: back through the calls before it
    /// (each call's stream) and stacks of one part; nil where the stream is none (`layoutParts`).
    func layoutConcatenation(of v: String) throws -> String? {
        let made = self.made
        var x = resolved(v)
        while let n = made[x] {
            switch n.op {
            case "call":
                guard let s = try stream(of: n) else { return nil }
                x = s
            case "cat.default":
                return x
            case "stack.default":
                guard case .list(let parts)? = n.args.first, parts.count == 1, let v = parts[0].named else { return nil }
                x = resolved(v)
            default:
                return nil
            }
        }
        return nil
    }
}
