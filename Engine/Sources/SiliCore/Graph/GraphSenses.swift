import Foundation

/// **A class of the neutral graph read as operations of sense**, the vocabulary a step is written in (`Aicode.Flow`): the
/// runs of PyTorch's operations that compute a norm, a rotation, an attention, a SwiGLU, the stream's update are each
/// recognized as one, by their shape alone, never by a name of the module; the products of one input grouped, the parts
/// of one weight the file fuses read as that weight's. What no rule recognizes is refused by its operation's name.
///
///     the graph's operations            the operation of sense
///     [cast f32] pow 2, mean(−1),       rmsNorm(x, eps, gain)          the statistics in f32, one rounding back
///       + eps, rsqrt, x · r, [cast]       (heads: on a view splitting x's last axis in heads)
///       [· γ]
///     [cast f32] view (…, −1, 2),       rope(x, table)                 adjacent pairs times a complex table;
///       as complex, · table, as real,     (wide: in f32 where x is not)  `wide`, back to x's element at the end
///       view back [cast]
///     permute, sdpa, permute back       attention(q, k, v)             rows first in and out
///     silu(a) · b                       swiGLU(a, b)
///     x + g · Δ, x on the stream        update(x, Δ, g)                the stream: the class's rows input, and what
///                                                                      an update of it gives
///     linears of one input              products(x, W…)                the parts of one fused weight, in order:
///                                                                      parts(x, W, n)
///     n · s, s without rows             modulate(n, s)
///
///     layer_norm, no affine             layerNorm(x, eps)
///     reshape, permute, reshape         rearrange(x, shape, order)     the axes of size 1 dropped from the middle shape
///
/// The rest one to one: a reshape (view, unsqueeze, the one part of a stack, a part of an axis of size 1 by `select` or
/// `unbind`), a permutation, a slice (the slices of a split, a gather by a contiguous range of indices the CPU computes),
/// a cast, a repetition, a concatenation, `where`, `tanh`, `silu`, `+ c`, `· c`, `+`, `·`; a clone is its operand.
extension NeutralGraph {
    /// The name the file gives weight `w`, not a part of a fused one (`Rename`): the first rule's that matches.
    static func published(_ w: String, _ renames: [Rename]) -> String {
        for r in renames where r.part == nil {
            guard let re = r.expression,
                  let m = re.firstMatch(in: w, range: NSRange(w.startIndex..., in: w)) else { continue }
            return re.replacementString(for: m, in: w, offset: 0, template: r.source)
        }
        return w
    }

    /// **Where the file has weight `w`** (`Rename`): the first rule that matches, a part of a fused weight (`fused`, its
    /// `part` of `of`) or a weight of its own (none fused); no rule, none.
    static func located(_ w: String, _ renames: [Rename]) -> (fused: String?, part: Int?, of: Int?) {
        for r in renames {
            guard let re = r.expression,
                  let m = re.firstMatch(in: w, range: NSRange(w.startIndex..., in: w)) else { continue }
            guard r.part != nil else { return (nil, nil, nil) }
            return (re.replacementString(for: m, in: w, offset: 0, template: r.source), r.part, r.of)
        }
        return (nil, nil, nil)
    }

    /// **Every weight the program reads, by the name the published file gives it, at its shape there**, every variant's:
    /// a part of a fused weight, the fused one at `of` times its rows. A weight no operation reads (no `uses`: a module's
    /// weight another program computes from) is not.
    public func publishedWeights() throws -> [String: [Int]] {
        var all: [String: [Int]] = [:]
        for v in variants {
            for w in v.weights where !w.uses.isEmpty {
                let shape = try w.tensor.shape([:]), at = Self.located(w.name, names)
                if let fused = at.fused, let of = at.of, let rows = shape.first { all[fused] = [rows * of] + shape.dropFirst() }
                else { all[Self.published(w.name, names)] = shape }
            }
        }
        return all
    }

    /// **The other name a weight is read by**: the traced module's, by the published one (`Rename`), for each weight the two
    /// tell apart — a file that keeps the module's own names is read as it is (`GraphTraced`). A part of a fused one is not.
    public func tracedNames() -> [String: String] {
        var all: [String: String] = [:]
        for v in variants {
            for w in v.weights where !w.uses.isEmpty && Self.located(w.name, names).fused == nil {
                let published = Self.published(w.name, names)
                if published != w.name { all[published] = w.name }
            }
        }
        return all
    }

    /// **The published name of each weight a rule gives a third name** (`Rename.also`), by that one.
    public func alsoNames() -> [String: String] {
        let rules = names.compactMap { r in r.also.map { Rename(match: r.match, source: $0, part: nil, of: nil) } }
        guard !rules.isEmpty else { return [:] }
        var all: [String: String] = [:]
        for v in variants {
            for w in v.weights where !w.uses.isEmpty {
                let also = Self.published(w.name, rules)
                if also != w.name { all[also] = Self.published(w.name, names) }
            }
        }
        return all
    }

    /// **The parts of each fused weight**, by the module's names, in the order of their rows (`Rename`): what a file that keeps
    /// them apart holds in its place (`SafeTensors(_:joining:)`).
    public func partNames() -> [String: [String]] {
        var all: [String: [Int: String]] = [:], counts: [String: Int] = [:]
        for v in variants {
            for w in v.weights where !w.uses.isEmpty {
                let at = Self.located(w.name, names)
                if let fused = at.fused, let part = at.part, let of = at.of { (all[fused, default: [:]][part], counts[fused]) = (w.name, of) }
            }
        }
        return all.compactMapValues { parts in parts.sorted { $0.key < $1.key }.map(\.value) }.filter { counts[$0.key] == $0.value.count }
    }

    /// **A module a low-rank path may adapt**: its product's widths, and where its change lands — the rows `row ..< row +
    /// out` of the published product `product` (its name less `.weight`), the module's own name where `nil`.
    public struct LowRankModule: Sendable, Equatable {
        public let out, inn: Int
        public let product: String?
        public let row: Int
    }

    /// **The modules a low-rank path may adapt**, every product the program reads (a matrix `linear` reads, as
    /// `GraphBlock.adapted` finds them), by each name a trainer gives it: the published file's, less `.weight`, and the
    /// traced module's where it is another (`Rename`), landing on the published product — a part of a fused one on its rows.
    public func lowRankModules() throws -> [String: LowRankModule] {
        var all: [String: LowRankModule] = [:]
        func module(_ weight: String) -> String { weight.hasSuffix(".weight") ? String(weight.dropLast(".weight".count)) : weight }
        for v in variants {
            for w in v.weights where w.uses.contains(where: { $0.op == "linear.default" && $0.operand == 1 }) {
                let shape = try w.tensor.shape([:])
                guard shape.count == 2 else { throw Failure("\(name): \(w.name), a product of \(shape)") }
                let (out, inn) = (shape[0], shape[1]), traced = module(w.name), at = Self.located(w.name, names)
                if let fused = at.fused, let part = at.part, let of = at.of {
                    all[module(fused)] = LowRankModule(out: out * of, inn: inn, product: nil, row: 0)
                    all[traced] = LowRankModule(out: out, inn: inn, product: module(fused), row: part * out)
                } else {
                    let published = module(Self.published(w.name, names))
                    all[published] = LowRankModule(out: out, inn: inn, product: nil, row: 0)
                    if traced != published { all[traced] = LowRankModule(out: out, inn: inn, product: published, row: 0) }
                }
            }
        }
        return all
    }

    /// **The operations of sense of class `name`** in `variant`.
    /// **The list of blocks a class is of**: its name less the mark the reader gives each of several classes of one
    /// list (`layers#1`: a list whose blocks run in several passes, or compute apart).
    public static func list(of name: String) -> String { name.firstIndex(of: "#").map { String(name[..<$0]) } ?? name }

    public func senses(of name: String, in variant: Variant) throws -> Senses {
        guard let graph = variant.classes[name] else { throw Failure("\(self.name): no class \(name)") }
        let list = Self.list(of: name)
        var reader = SenseReader(graph, renames: names, what: "\(self.name) \(name)", prefix: list + ".{i}.")
        var s = try reader.read()
        let ranks = try Regex(#"^"# + NSRegularExpression.escapedPattern(for: list) + #"\.\d+\."#)
        for w in variant.weights where w.name.firstMatch(of: ranks) != nil {
            s.shapes[w.name.replacing(ranks, with: list + ".{i}.")] = try w.tensor.shape([:])
        }
        return s
    }

    /// **The operations of sense of edge `part` of `program`**, at the program's sizes: the operations its writes depend
    /// on, every shape and size fixed, each value under the name its identities resolve to; what it reads from outside
    /// its inputs (a class's result, an input of the program, a value the CPU computes); a gather by indices the CPU
    /// computes, contiguous, a slice.
    public func senses(of part: Program.Part, in program: Program) throws -> Senses {
        let sizes = program.sizes
        func resolved(_ v: String) -> String { program.alias[v].map(resolved) ?? v }
        func concrete(_ a: Argument) throws -> Argument {
            switch a {
            case .value(let v): .value(resolved(v))
            case .size(let e): .int(try e.int(sizes))
            case .list(let xs): .list(try xs.map(concrete))
            default: a
            }
        }
        func fixed(_ t: Tensor) throws -> Tensor {
            Tensor(name: t.name, element: t.element, shape: try t.shape(sizes).map { .fixed($0) }, rows: t.rows)
        }
        let byName = Dictionary(uniqueKeysWithValues: part.nodes.map { ($0.name, $0) })
        var live = Set<String>(), pending = part.writes
        while let v = pending.popLast() {
            guard live.insert(v).inserted, let n = byName[v] else { continue }
            pending += n.operands.map(resolved)
        }
        let nodes = try part.nodes.filter { live.contains($0.name) }.map { n in
            Node(name: n.name, op: n.op, args: try n.args.map(concrete), kwargs: try n.kwargs.mapValues(concrete),
                 results: try n.results.map { r in if case .tensor(let t)? = r { .tensor(try fixed(t)) } else { r } }, graph: n.graph, index: n.index)
        }
        let inputs = try part.reads.map { v in
            guard let t = program.types[v] else { throw Failure("\(name): \(v), read by an edge, has no type") }
            return Tensor(name: v, element: t.element, shape: try t.shape(sizes).map { .fixed($0) }, rows: t.rows)
        }
        var ranges: [String: Range<Int>] = [:], lines: [String: Int] = [:]
        let cpu = Set(program.cpu.map(\.name))
        for n in nodes where n.op == "index_select.default" {
            guard n.args.count == 3, let i = n.args[2].named, cpu.contains(i), let x = try? program.tables([i])[i]?.ints, let first = x.first else { continue }
            if x == Array(first..<first + x.count) { ranges[i] = first..<first + x.count }
            else if x.allSatisfy({ $0 == first }) { lines[i] = first }
        }
        let graph = Graph(inputs: inputs, nodes: nodes, outputs: part.writes.map { .value($0) })
        var reader = SenseReader(graph, renames: names, what: "\(name) edge \(part.writes)", prefix: "", ranges: ranges, lines: lines,
                                  weights: try Dictionary(variants.flatMap(\.weights).map { ($0.name, try fixed($0.tensor)) }) { a, _ in a })
        return try reader.read()
    }

    /// A class read as operations of sense: its inputs, its operations in an order that computes them, its outputs, every
    /// value's type by its name; each weight's name in the published file, less the class's prefix there (`prefix`): a
    /// part of a fused weight, that weight's; the class's prefix in the file, `{i}` its rank (`blocks.{i}.`).
    public struct Senses: Sendable {
        public let inputs: [Tensor]
        public let senses: [Sense]
        public let outputs: [String]
        public let types: [String: Tensor]
        public let files: [String: String]
        public let prefix: String
        /// A class's weights' shapes in the graph, by the graph's names (`{i}` for the rank): an edge's, none.
        public var shapes: [String: [Int]] = [:]
        /// **What a class of two ranges of rows reads on the second** (`Graph.beyond`), in place of what it reads on the
        /// first: weights by their names in the file less the prefix, values without rows by the graph's.
        public var beyond: [String: String] = [:]
    }

    /// **An operation of sense**: the values it gives (one but for the products of one input), what it is, the values
    /// it reads by their names (weights by the graph's names, `layers.{i}.…`).
    public struct Sense: Sendable, Equatable, CustomStringConvertible {
        public let values: [String]
        public let kind: Kind
        public let args: [String]

        public var description: String { "\(values.joined(separator: ", ")) = \(kind)(\(args.joined(separator: ", ")))" }

        /// The weights its kind names beside its arguments: a fused product's, a norm's gain, a product's biases.
        public var named: [String] {
            switch kind {
            case .parts(let w, _): [w]
            case .rmsNorm(_, let gain?, _, _, _): [gain]
            case .products(let biases): biases.compactMap { $0 }
            default: []
            }
        }

        /// An attention's keys' and values' parts, in order (none, another kind).
        public var attended: [String] {
            guard case .attention(_, let parts, _) = kind else { return [] }
            return Array(args[1...(2 * parts)])
        }
    }

    public enum Kind: Sendable, Equatable, CustomStringConvertible {
        /// `x · Wᵀ (+ b)` for each weight read by one input (args: x, the weights), a value each.
        case products(biases: [String?])
        /// The `count` parts of `weight`, which the file fuses along its rows, read by one input (args: x): a value a part.
        case parts(weight: String, count: Int)
        /// RMS over the last axis (its statistics in f32, one rounding back), times `gain` if any (`onePlus`, `1 + gain`);
        /// `heads`, over each head of x's last axis split so, or of its axis before the last (args: x); `wide`, x in f32,
        /// the norm and its gain in f32, one rounding back to x's element.
        case rmsNorm(eps: Double, gain: String?, heads: Int?, onePlus: Bool = false, wide: Bool = false)
        /// A rotation of the last axis broadcast over the heads; `wide`, in f32 where x is not, back to x's element at the
        /// end. By adjacent pairs, times a complex table (args: x, the table); `tables`, `x · cos + rotate(x) · sin` (args:
        /// x, cos, sin, each `[rows, last]`), rotate the pairs `(x₀, x₁)` made `(−x₁, x₀)`, or `halves`, the halves of the
        /// last axis swapped, the first negated.
        /// `packed`: cos and sin halves of one table `[rows, last]` (args: x, the table), by their index, each doubled
        /// over the last axis (`cat(h, h)`): the halves' tables (`halves`).
        case rope(wide: Bool, halves: Bool, tables: Bool = false, packed: [Int]? = nil)
        /// softmax(q · kᵀ · scale + mask) · v on `[batch, rows, heads, dim]`, rows first in and out (args: q, the keys'
        /// parts, the values' parts, the mask if any); `scale` nil, 1 / √dim. `parts`: the keys and the values each that
        /// many values put together along the rows (`cat` of a cache and the call's own); `masked`: a boolean mask
        /// `[rows, keys]` read last, true where a query sees a key.
        case attention(scale: Double?, parts: Int = 1, masked: Bool = false)
        /// silu(gate) · up (args: gate, up).
        case swiGLU
        /// The stream's update `x + g · Δ` (args: x, Δ, g), or `x + Δ` (args: x, Δ).
        case update
        /// A value of rows times one without rows, plus another without rows if any (args: n, s, shift).
        case modulate
        /// The exact GELU (erf) (args: x).
        case gelu
        /// The GELU's tanh form (args: x).
        case geluTanh
        /// A value of the type given, every element `value` (no args).
        case full(Double)
        /// `(x − mean) / √(var + eps)` over the last axis, no affine (args: x).
        case layerNorm(eps: Double)
        /// x reshaped to `shape`, its axes permuted by `order`, reshaped to the value's shape (args: x).
        case rearrange(shape: [Int], order: [Int])
        /// x converted to `element` (args: x).
        case cast(String)
        /// x repeated `counts` times along each axis, as PyTorch's `repeat` (args: x).
        case repeated([Int])
        /// The values put together along `axis` (args: each).
        case concat(axis: Int)
        /// b where the mask is false, a where it is true (args: mask, a, b).
        case choice
        /// The rows of a table of no rows `[k, width]` each row reads by its own index `[rows]` (args: the table, the
        /// index): `index_select(table, 0, index)`, the index the CPU's, of the class's inputs.
        case gather
        /// The sum along `axes`, dropped (args: x).
        case sum([Int])
        /// A gather written (`GraphCutter`): each row's line among `lines` the table's lines its index reads, by a tag
        /// 0/1 a row for each but the first, which takes the rest (args: the lines `[1, width]` in order, then the tags).
        case blend(lines: Int)
        case tanh, silu, sigmoid, add, mul
        case shifted(Double), scaled(Double)
        case reshape([Dimension])
        case permute([Int])
        case slice(axis: Int, start: Int, size: Int)

        public var description: String {
            switch self {
            case .products(let b): b.allSatisfy { $0 == nil } ? "products" : "products[biases \(b.map { $0 ?? "-" })]"
            case .parts(let w, let n): "parts[\(w) / \(n)]"
            case .rmsNorm(let eps, let g, let h, let one, let wide):
                "rmsNorm[eps \(eps)\(g.map { one ? ", γ 1 + \($0)" : ", γ \($0)" } ?? "")\(h.map { ", \($0) heads" } ?? "")\(wide ? ", f32" : "")]"
            case .rope(let wide, let halves, let tables, let packed): "rope[\(halves ? "halves" : "pairs")\(tables && !halves ? ", tables" : "")\(packed != nil ? ", packed" : "")\(wide ? ", f32" : "")]"
            case .attention(let s, let p, let m):
                { $0.isEmpty ? "attention" : "attention[\($0.joined(separator: ", "))]" }([s.map { "scale \($0)" }, p > 1 ? "\(p) parts" : nil, m ? "masked" : nil].compactMap { $0 })
            case .shifted(let c): "shifted[\(c)]"
            case .scaled(let c): "scaled[\(c)]"
            case .reshape(let d): "reshape[\(d.map { if case .fixed(let n) = $0 { "\(n)" } else { "rows" } }.joined(separator: ", "))]"
            case .permute(let p): "permute\(p)"
            case .slice(let a, let s, let n): "slice[axis \(a), \(s)..<\(s + n)]"
            case .swiGLU: "swiGLU"
            case .update: "update"
            case .modulate: "modulate"
            case .gelu: "gelu"
            case .geluTanh: "gelu[tanh]"
            case .full(let c): "full[\(c)]"
            case .layerNorm(let eps): "layerNorm[eps \(eps)]"
            case .rearrange(let s, let o): "rearrange[\(s), \(o)]"
            case .cast(let e): "cast[\(e)]"
            case .repeated(let c): "repeated\(c)"
            case .concat(let a): "concat[axis \(a)]"
            case .choice: "where"
            case .gather: "gather"
            case .sum(let axes): "sum\(axes)"
            case .blend(let n): "blend[\(n) lines]"
            case .tanh: "tanh"
            case .silu: "silu"
            case .sigmoid: "sigmoid"
            case .add: "add"
            case .mul: "mul"
            }
        }
    }
}
