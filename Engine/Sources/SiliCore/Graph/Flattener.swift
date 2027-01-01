import Foundation

/// The walker that lays a program's operations flat (`GraphBands.flattened`).
struct Flattener {
    typealias G = NeutralGraph
    let variant: G.Variant
    let sizes: [String: Int]
    /// The sizes doubled: those of rows alone, the others alone (which axes hold rows or columns: `kinds`).
    let doubled: [[String: Int]]
    let what: String
    /// Every weight of the program by its name, its shape.
    let weights: [String: [Int]]
    var ops: [GraphBands.Op] = []
    var alias: [String: String] = [:]
    /// The CPU's tables, by value.
    var host: [String: HostTensor] = [:]
    /// Each call's outputs; each split's parts (its operand, its axis, its parts' sizes).
    var calls: [String: [String]] = [:]
    var splits: [String: (x: String, axis: Int, sizes: [Int])] = [:]
    var shapes: [String: [Int]] = [:]
    /// Each value's shape as the graph gives it, before `planar`.
    var raw: [String: [Int]] = [:]
    var elements: [String: String] = [:]
    /// A padding of zeros before one step of a causal axis, its convolution to come: what it pads, the steps, the rows
    /// and columns each side.
    var causal: [String: (x: String, steps: Int, rows: [Int], columns: [Int])] = [:]
    /// A norm of vectors along the channels and its floor (`F.normalize`), its division to come: the value it is of.
    var norms: [String: (x: String, eps: Double)] = [:]
    /// The kernels read at their last step, their shape without it, and the axis dropped.
    var sliced: [String: [Int]] = [:]
    var lastStep: [String: Int] = [:]

    /// **A value of one step of a causal axis as the plane it is** (above): `[1, C, 1, R, W]` or `[1, 1, C, R, W]` without
    /// that axis, its rows' axes moved with it; any other shape as it is.
    static func planar(_ shape: [Int], rows: [Int]) -> (shape: [Int], rows: [Int]) {
        guard shape.count == 5, shape[0] == 1, let axis = [2, 1].first(where: { shape[$0] == 1 }) else { return (shape, rows) }
        var s = shape
        s.remove(at: axis)
        return (s, rows.filter { $0 != axis }.map { $0 > axis ? $0 - 1 : $0 })
    }

    /// A padding of zeros as much each side of the rows and of the columns, its stride-1 convolution to come: what it
    /// pads, the rows and columns each side, its result's type (any other reader reads it padded).
    var pads: [String: (x: String, rows: Int, columns: Int, t: G.Tensor)] = [:]
    /// The movements being read (`MovementTrace`), by value.
    var traces: [String: MovementTrace] = [:]

    init(variant: G.Variant, sizes: [String: Int], rowSizes: Set<String>, what: String) {
        (self.variant, self.sizes, self.what) = (variant, sizes, what)
        doubled = [Dictionary(uniqueKeysWithValues: sizes.map { ($0.key, rowSizes.contains($0.key) ? 2 * $0.value : $0.value) }),
                   Dictionary(uniqueKeysWithValues: sizes.map { ($0.key, rowSizes.contains($0.key) ? $0.value : 2 * $0.value) })]
        var w: [String: [Int]] = [:]
        for x in variant.weights { w[x.name] = (try? x.tensor.shape(sizes)) ?? [] }
        weights = w
        for t in variant.inputs {
            shapes[t.name] = Self.planar((try? t.shape(sizes)) ?? [], rows: t.rows).shape
            raw[t.name] = (try? t.shape(sizes)) ?? []
            elements[t.name] = t.element
        }
    }

    func refuse(_ n: G.Node, _ why: String) -> Failure { Failure("\(what): \(n.name) (\(n.op)): \(why)") }
    func resolved(_ v: String) -> String { alias[v].map(resolved) ?? v }

    /// `nodes` in order, under `prefix` (a call's name and `/`), `{i}` read as `index`, a class's inputs by `inputs`.
    mutating func walk(_ nodes: [G.Node], prefix: String, index: Int?, inputs: [String: String]) throws {
        func name(_ v: String) -> String {
            if let i = inputs[v] { return i }
            if let i = index, v.contains("{i}") { return v.replacingOccurrences(of: "{i}", with: "\(i)") }
            if weights[v] != nil || prefix.isEmpty { return v }
            return prefix + v
        }
        for n in nodes {
            let me = name(n.name), a = n.args
            func value(_ k: Int) throws -> String {
                guard k < a.count, let v = a[k].named else { throw refuse(n, "no value at \(k)") }
                return resolved(name(v))
            }
            func weight(_ k: Int) throws -> String? {
                guard k < a.count, case .value(let v) = a[k] else { return nil }
                let w = name(v)
                guard weights[w] != nil else { throw refuse(n, "\(w): not a weight") }
                return w
            }
            func number(_ k: Int) throws -> Double? { k < a.count ? try a[k].number(sizes) : nil }
            func ints(_ arg: G.Argument) throws -> [Int] {
                guard let xs = try arg.ints(sizes) else { throw refuse(n, "\(arg): no list of integers") }
                return xs
            }
            let result: G.Tensor? = if n.results.count == 1, case .tensor(let t)? = n.results[0] { t } else { nil }
            func emit(_ kind: GraphBands.Kind, _ args: [String], weights w: [String?] = []) throws {
                guard let t = result else { throw refuse(n, "no tensor") }
                let full = try t.shape(sizes), (shape, rows) = Self.planar(full, rows: t.rows)
                ops.append(GraphBands.Op(value: me, kind: kind, args: args, weights: w.compactMap { $0 }, shape: shape, element: t.element, rows: rows))
                (shapes[me], raw[me], elements[me]) = (shape, full, t.element)
            }
            /// Whether the result is its operand as it lies (one step of a causal axis moved or dropped), its name taken.
            func same(_ x: String) throws -> Bool {
                guard let t = result else { return false }
                let full = try t.shape(sizes)
                guard Self.planar(full, rows: t.rows).shape == shapes[x], full.reduce(1, *) == (shapes[x] ?? []).reduce(1, *) else { return false }
                alias[me] = x
                return true
            }
            // The CPU's: an operation of tables alone (`arange` reads none).
            let operands = n.operands.map { resolved(name($0)) }
            if n.op != "call", operands.allSatisfy({ host[$0] != nil }), operands.allSatisfy({ weights[$0] == nil }) {
                var given: [String: HostTensor] = [:]
                for o in n.operands { given[o] = host[resolved(name(o))] }
                if let t = try n.evaluated(given, sizes: sizes) {
                    host[me] = t
                    continue
                }
            }
            // A movement: its operations on a value it traces, or on a plane where they start one; any other operation
            // reads its operands moved.
            if Self.movements.contains(n.op), let x = operands.first, let t = result {
                if try trace(n, x, t, me: me) { continue }
            }
            if !["clone.default", "alias.default", "_to_copy.default"].contains(n.op) {
                for o in operands where traces[o] != nil { try materialize(o) }
            }
            for o in operands where pads[o] != nil && n.op != "convolution.default" { padded(o) }
            switch n.op {
            case "call":
                guard let c = n.graph, let g = variant.classes[c], let i = n.index else { throw refuse(n, "a call of no class") }
                var given: [String: String] = [:]
                for (k, input) in g.inputs.enumerated() { given[input.name] = try value(k) }
                let inner = me + "/"
                try walk(g.nodes, prefix: inner, index: i, inputs: given)
                calls[me] = try g.outputs.map { o in
                    guard let v = o.named else { throw refuse(n, "an output of no value") }
                    return resolved(given[v] ?? (weights[v] != nil ? v : inner + v))
                }
            case "getitem":
                let x = try value(0)
                guard case .int(let k)? = a.count > 1 ? a[1] : nil else { throw refuse(n, "no index") }
                if let outs = calls[x] {
                    guard k < outs.count else { throw refuse(n, "output \(k) of \(outs.count)") }
                    alias[me] = outs[k]
                } else if let s = splits[x] {
                    let start = s.sizes.prefix(k).reduce(0, +)
                    try emit(.slice(axis: s.axis, start: start, size: s.sizes[k]), [s.x])
                } else {
                    throw refuse(n, "an item of \(x)")
                }
            case "split.Tensor":
                let x = try value(0), shape = shapes[x] ?? []
                guard let size = try number(1).map(Int.init) else { throw refuse(n, "no size") }
                var axis = a.count > 2 ? Int(try number(2) ?? 0) : 0
                if axis < 0 { axis += shape.count }
                guard size > 0, shape.indices.contains(axis) else { throw refuse(n, "parts of \(size) on axis \(axis) of \(shape)") }
                let total = shape[axis]
                splits[me] = (x, axis, stride(from: 0, to: total, by: size).map { min(size, total - $0) })
            case "clone.default", "alias.default":
                alias[me] = try value(0)
            case "_to_copy.default":
                let x = try value(0)
                guard let t = result else { throw refuse(n, "no tensor") }
                let from = elements[x] ?? ""
                guard Self.float(from), Self.float(t.element) else { throw refuse(n, "\(from) to \(t.element)") }
                alias[me] = x
            case "div.Tensor", "mul.Tensor":
                let x = try value(0)
                if let c = try number(1) {
                    let factor = n.op == "div.Tensor" ? 1 / c : c
                    if factor == 1 { alias[me] = x } else { try emit(.scaled(factor), [x]) }
                } else if n.op == "div.Tensor" {
                    guard let norm = norms[try value(1)], norm.x == x else { throw refuse(n, "a division by a tensor") }
                    try emit(.normalized(eps: norm.eps), [x])
                } else {
                    let y = try value(1)
                    if weights[y] != nil {
                        guard let g = weights[y], g.dropFirst().allSatisfy({ $0 == 1 }), g.first == shapes[x]?[1] else { throw refuse(n, "\(y) \(weights[y]!): no gain by channel") }
                        try emit(.gained, [x], weights: [y])
                    } else {
                        try emit(.mul, [x, y])
                    }
                }
            case "linalg_vector_norm.default":
                let x = try value(0)
                guard try number(1) == 2, a.count > 2, try ints(a[2]) == [1], a.count > 3, a[3] == .bool(true) else { throw refuse(n, "a norm other than ‖·‖₂ over the channels, kept") }
                norms[me] = (x, 0)
            case "clamp_min.default":
                let x = try value(0)
                guard let norm = norms[x], let eps = try number(1) else { throw refuse(n, "a floor of no norm") }
                norms[me] = (norm.x, eps)
            case "expand.default":
                let x = try value(0)
                guard let norm = norms[x] else { throw refuse(n, "an expansion of rows") }
                norms[me] = norm
            case "clamp.default":
                guard let lo = try number(1), let hi = try number(2) else { throw refuse(n, "an open bound") }
                try emit(.clamped(lo, hi), [try value(0)])
            case "permute.default":
                let x = try value(0)
                guard a.count > 1 else { throw refuse(n, "no order") }
                let written = try ints(a[1]), order = written.map { $0 < 0 ? $0 + written.count : $0 }
                // Its operand as it lies only where the axes of more than one step keep their order: two axes of one
                // size exchanged give the same shape.
                let full = try result?.shape(sizes) ?? []
                let long = zip(order, full).filter { $0.1 != 1 }.map(\.0)
                if long == long.sorted(), try same(x) { break }
                let moved = order.enumerated().filter { $0.offset != $0.element }.map(\.offset)
                guard moved.count == 2, raw[x]?.count == shapes[x]?.count else { throw refuse(n, "a permutation \(order) of more than two axes") }
                try emit(.transpose(moved[0], moved[1]), [x])
            case "squeeze.dim", "unsqueeze.default", "select.int":
                let x = try value(0)
                if n.op == "select.int", let s = raw[x], let axis = try number(1).map(Int.init), let i = try number(2), !(s[axis < 0 ? axis + s.count : axis] == 1 && i == 0) {
                    throw refuse(n, "a selection inside an axis")
                }
                if try same(x) { break }
                guard let t = result else { throw refuse(n, "no tensor") }
                try emit(.reshape(Self.planar(try t.shape(sizes), rows: t.rows).shape), [x])
            case "slice.Tensor":
                // A slice of the whole axis, its operand (an open one ends at Int.max).
                let x = try value(0)
                guard try number(2) == 0, try same(x) else { throw refuse(n, "a slice inside an axis") }
            case "add.Tensor":
                if try number(1) == 0 { alias[me] = try value(0); break }
                guard try number(1) == nil else { throw refuse(n, "a constant added to rows") }
                if case .float(let alpha)? = n.kwargs["alpha"], alpha != 1 { throw refuse(n, "alpha \(alpha)") }
                try emit(.add, [try value(0), try value(1)])
            case "silu.default":
                try emit(.silu, [try value(0)])
            case "convolution.default":
                var x = try value(0)
                guard let w = try weight(1), var kernel = weights[w] else { throw refuse(n, "no kernel") }
                var stride = try ints(a[3]), padding = try ints(a[4]), dilation = try ints(a[5])
                if kernel.count == 5 {
                    // One step of a causal axis: the kernel's last step on the plane, what was padded before it the
                    // padding of its rows and columns.
                    let steps = kernel[2]
                    guard stride.first == 1, padding.first == 0, dilation.first == 1 else { throw refuse(n, "a step of a causal axis strided or padded") }
                    if let c = causal[x] {
                        guard c.steps == steps - 1, c.rows[0] == c.rows[1], c.columns[0] == c.columns[1], padding == [0, 0, 0] else {
                            throw refuse(n, "\(c.steps) steps padded before a kernel of \(steps)")
                        }
                        (x, padding) = (c.x, [c.rows[0], c.columns[0]])
                    } else {
                        guard steps == 1 else { throw refuse(n, "a kernel of \(steps) steps on one step, unpadded") }
                        padding = Array(padding.dropFirst())
                    }
                    (stride, dilation) = (Array(stride.dropFirst()), Array(dilation.dropFirst()))
                    kernel.remove(at: 2)
                    (sliced[w], lastStep[w]) = (kernel, 2)
                }
                guard kernel.count == 4, kernel[2] == kernel[3] else { throw refuse(n, "no square kernel") }
                // A padding of its own: as much each side, a stride of 1.
                if let q = pads[x] {
                    if stride == [1, 1], padding == [0, 0] { (x, padding) = (q.x, [q.rows, q.columns]) } else { padded(x) }
                }
                guard a[6] == .bool(false), dilation == [1, 1], try Int(number(8) ?? 0) == 1, stride[0] == stride[1] else {
                    throw refuse(n, "transposed, dilated, grouped or of unequal strides")
                }
                try emit(.convolution(kernel: kernel[2], stride: stride[0], padding: padding), [x], weights: [w, try weight(2)])
            case "group_norm.default":
                guard let groups = try number(1).map(Int.init), let eps = try number(4) else { throw refuse(n, "no groups or eps") }
                try emit(.groupNorm(groups: groups, eps: eps), [try value(0)], weights: [try weight(2), try weight(3)])
            case "constant_pad_nd.default":
                let x = try value(0), p = try ints(a[1])
                guard try (number(2) ?? 0) == 0, p.allSatisfy({ $0 >= 0 }) else { throw refuse(n, "a padding \(p) of no zeros") }
                if p.allSatisfy({ $0 == 0 }) { alias[me] = x; break }
                // One step of a causal axis padded (its result's third axis the steps added and the one it had).
                if p.count == 6, let r = try result?.shape(sizes), r.count == 5, r[2] == 1 + p[4] + p[5] {
                    guard p[5] == 0, p[4] > 0 else { throw refuse(n, "one step of a causal axis padded after it") }
                    causal[me] = (x, p[4], [p[2], p[3]], [p[0], p[1]])
                    break
                }
                guard p.count == 4 else { throw refuse(n, "a padding \(p) not on two axes") }
                if p[0] == p[1], p[2] == p[3], let t = result {
                    pads[me] = (x, p[2], p[0], t)
                    break
                }
                try emit(.padded(rows: [p[2], p[3]], columns: [p[0], p[1]]), [x])
            case "_unsafe_index.Tensor":
                let x = try value(0)
                guard case .list(let idx)? = a.count > 1 ? a[1] : nil, idx.count == 4, idx[0] == .none, idx[1] == .none,
                      let ri = idx[2].named.map({ resolved(name($0)) }), let ci = idx[3].named.map({ resolved(name($0)) }),
                      let rows = host[ri], let cols = host[ci], let s = shapes[x], s.count == 4 else { throw refuse(n, "no tables of rows and columns") }
                let k = rows.count / s[2]
                guard k > 1, rows.count == k * s[2], cols.count == k * s[3],
                      rows.ints.enumerated().allSatisfy({ $0.element == $0.offset / k }),
                      cols.ints.enumerated().allSatisfy({ $0.element == $0.offset / k }) else { throw refuse(n, "an index other than ×k nearest") }
                try emit(.nearest(k), [x])
            case "view.default", "reshape.default", "_unsafe_view.default":
                guard let t = result else { throw refuse(n, "no tensor") }
                let x = try value(0)
                if try same(x) { break }
                try emit(.reshape(Self.planar(try t.shape(sizes), rows: t.rows).shape), [x])
            case "transpose.int":
                let x = try value(0), rank = shapes[x]?.count ?? 0
                guard let d0 = try number(1).map(Int.init), let d1 = try number(2).map(Int.init) else { throw refuse(n, "no axes") }
                try emit(.transpose(d0 < 0 ? d0 + rank : d0, d1 < 0 ? d1 + rank : d1), [x])
            case "linear.default":
                guard let w = try weight(1) else { throw refuse(n, "no weight") }
                try emit(.linear, [try value(0)], weights: [w, try weight(2)])
            case "scaled_dot_product_attention.default":
                for k in n.kwargs.keys where k != "scale" { throw refuse(n, k) }
                if a.count > 3, a[3] != .none { throw refuse(n, "a mask") }
                if a.count > 4, try number(4) != 0 { throw refuse(n, "a dropout") }
                if a.count > 5, a[5] != .bool(false) { throw refuse(n, "a causal mask") }
                let scale: Double?
                switch n.kwargs["scale"] {
                case nil, .none?: scale = nil
                case .float(let s)?: scale = s
                case .int(let s)?: scale = Double(s)
                default: throw refuse(n, "a scale no number gives")
                }
                try emit(.attention(scale: scale), [try value(0), try value(1), try value(2)])
            default:
                throw refuse(n, "no operation of planes")
            }
        }
    }

    static func float(_ e: String) -> Bool { e.hasPrefix("float") || e.hasPrefix("bfloat") }

    /// The padding `v` waits as, an operation (`pads`).
    mutating func padded(_ v: String) {
        guard let q = pads.removeValue(forKey: v), let full = try? q.t.shape(sizes) else { return }
        let (shape, rows) = Self.planar(full, rows: q.t.rows)
        ops.append(GraphBands.Op(value: v, kind: .padded(rows: [q.rows, q.rows], columns: [q.columns, q.columns]), args: [q.x], weights: [],
                                 shape: shape, element: q.t.element, rows: rows))
        (shapes[v], raw[v], elements[v]) = (shape, full, q.t.element)
    }

    // MARK: Movements

    static let movements: Set<String> = ["unsqueeze.default", "squeeze.dim", "expand.default", "view.default", "reshape.default",
                                         "_unsafe_view.default", "permute.default", "slice.Tensor", "select.int",
                                         "constant_pad_nd.default", "mean.dim"]

    /// Each axis of `t`: 1 where it holds rows (its length doubles with the sizes of rows alone), 2 columns, 0 neither.
    func kinds(_ t: G.Tensor, _ n: G.Node) throws -> [Int] {
        try t.shape.map { d in
            let (v, r, c) = (try d.value(sizes), try d.value(doubled[0]), try d.value(doubled[1]))
            switch (r, c) {
            case (v, v): return 0
            case (2 * v, v): return 1
            case (v, 2 * v): return 2
            default: throw refuse(n, "an axis \(d) of rows and columns at once")
            }
        }
    }

    /// **`n` read as a step of a movement** of `x` (`MovementTrace`): one it traces, or one it starts — of a plane, its
    /// result of more axes than a plane's, an expansion, a mean, or of steps padded before a plane that no convolution
    /// reads. False where it is none.
    mutating func trace(_ n: G.Node, _ x: String, _ t: G.Tensor, me: String) throws -> Bool {
        let full = try t.shape(sizes), a = n.args, sizes = sizes
        func number(_ k: Int) throws -> Double? { k < a.count ? try a[k].number(sizes) : nil }
        func ints(_ arg: G.Argument) throws -> [Int] {
            guard let xs = try arg.ints(sizes) else { throw MovementTrace.Refusal(why: "\(arg): no list of integers") }
            return xs
        }
        var tr: MovementTrace
        if let known = traces[x] {
            tr = known
        } else if let c = causal[x] {
            guard c.rows == [0, 0], c.columns == [0, 0], let plane = shapes[c.x] else { throw refuse(n, "steps padded before rows padded") }
            tr = try traced(n) { try MovementTrace(source: c.x, plane: plane, shape: [1, plane[1], 1, plane[2], plane[3]]) }
            try traced(n) { try tr.pad([0, 0, 0, 0, c.steps, 0]) }
        } else {
            guard let plane = shapes[x], plane.count == 4, norms[x] == nil else { return false }
            let starts = n.op == "expand.default" || n.op == "mean.dim"
                || full.count > 5 && ["unsqueeze.default", "view.default", "reshape.default", "_unsafe_view.default"].contains(n.op)
            guard starts else { return false }
            // The operand laid on its own axes, as the operation reads them.
            var laid = raw[x] ?? plane
            if n.op == "unsqueeze.default", let d = try number(1).map(Int.init) {
                laid = full
                laid.remove(at: d < 0 ? d + full.count : d)
            }
            if laid.count < 4 || Array(laid.suffix(2)) != [plane[2], plane[3]] { laid = plane }
            tr = try traced(n) { try MovementTrace(source: x, plane: plane, shape: laid) }
        }
        let kinds = try kinds(t, n)
        func axis(_ k: Int, _ rank: Int) throws -> Int {
            guard let d = try number(k).map(Int.init) else { throw refuse(n, "no axis") }
            return d < 0 ? d + rank : d
        }
        try traced(n) {
            switch n.op {
            case "unsqueeze.default": tr.insert(try axis(1, tr.shape.count + 1))
            case "squeeze.dim": try tr.remove(try axis(1, tr.shape.count))
            case "expand.default": try tr.expand(full, kinds: kinds)
            case "view.default", "reshape.default", "_unsafe_view.default": try tr.reshape(full, kinds: kinds)
            case "permute.default": try tr.permute(try ints(a[1]).map { $0 < 0 ? $0 + tr.shape.count : $0 })
            case "slice.Tensor":
                let d = try axis(1, tr.shape.count), start = Int(try number(2) ?? 0)
                let end = try number(3).map { $0 >= Double(Int.max) ? Int.max : Int($0) } ?? Int.max
                try tr.slice(d, start: start, end: end, step: Int(try number(4) ?? 1))
            case "select.int": try tr.select(try axis(1, tr.shape.count), Int(try number(2) ?? 0))
            case "constant_pad_nd.default":
                guard try (number(2) ?? 0) == 0 else { throw MovementTrace.Refusal(why: "a padding of no zeros") }
                try tr.pad(try ints(a[1]))
            case "mean.dim":
                let keep = a.count > 2 && a[2] == .bool(true)
                try tr.mean(try ints(a[1]).map { $0 < 0 ? $0 + tr.shape.count : $0 }, keep: keep)
            default: throw MovementTrace.Refusal(why: "no movement")
            }
            guard try zip(full, kinds).map({ try tr.length($0, $1) }) == tr.shape, kinds == tr.kinds else {
                throw MovementTrace.Refusal(why: "a result \(full) traced as \(tr.shape)")
            }
        }
        tr.full = full
        traces[me] = tr
        return true
    }

    func traced<T>(_ n: G.Node, _ body: () throws -> T) throws -> T {
        do { return try body() } catch let r as MovementTrace.Refusal { throw refuse(n, "a movement: \(r.why)") }
    }

    /// **The movement `v` traces, an operation** (`Kind.moved`), or its plane where it moves nothing.
    mutating func materialize(_ v: String) throws {
        guard let tr = traces.removeValue(forKey: v) else { return }
        guard let m = tr.movement() else { throw Failure("\(what): \(v), a movement to \(tr.full), not a plane") }
        if m.isIdentity { alias[v] = tr.source; return }
        let plane = [1, m.channels, tr.base[0] * tr.shape[tr.shape.count - 2], tr.base[1] * tr.shape[tr.shape.count - 1]]
        let element = elements[tr.source] ?? "float32"
        ops.append(GraphBands.Op(value: v, kind: .moved(m), args: [tr.source], weights: [], shape: plane, element: element, rows: [2]))
        (shapes[v], raw[v], elements[v]) = (plane, tr.full, element)
    }
}
