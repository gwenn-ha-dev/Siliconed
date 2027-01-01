import Foundation

/// The reader of one class: its operations matched rule by rule (`NeutralGraph.senses`).
struct SenseReader {
    typealias G = NeutralGraph
    let graph: G.Graph
    let renames: [G.Rename]
    let what: String, prefix: String
    /// The operation that gives each value, by its index; who reads each value.
    var producer: [String: Int] = [:]
    var users: [String: [Int]] = [:]
    var types: [String: G.Tensor] = [:]
    var inputs: Set<String> = []
    /// What each operation became: absorbed into an operation of sense (`taken`), a sense placed at it.
    var taken: Set<Int> = []
    var placed: [(at: Int, sense: G.Sense)] = []
    var alias: [String: String] = [:]
    /// The layout of heads (`[1, rows, heads, dim]` against `[1, heads, rows, dim]`): a transposition of axes 1 and 2 by
    /// its input (`flips`); the values computed rows first that the graph has heads first (`flipped`), their type here
    /// the one computed. An operation that reads a value in the other layout than its type says refuses it (`misread`).
    var flips: [String: String] = [:]
    var flipped: Set<String> = []
    /// The repetitions of heads by more than one, by the value they give: the value repeated, the operations.
    var repeats: [String: (value: String, at: [Int])] = [:]
    var misread: [String] = []
    var stream: Set<String> = []
    /// The indices the CPU computes, or the class itself writes (`arange`), that are a contiguous range, by their value; those of one index repeated, that index.
    var ranges: [String: Range<Int>]
    let lines: [String: Int]
    /// An edge's weights as the graph types them, for the operations that take a part of one: typed (`types`) once so read.
    let weights: [String: G.Tensor]
    /// The values of one row broadcast over the rows the graph types them of (a line of a table every row reads): no
    /// rows, `[1, …]`.
    var broadcast: Set<String> = []

    init(_ graph: G.Graph, renames: [G.Rename], what: String, prefix: String, ranges: [String: Range<Int>] = [:], lines: [String: Int] = [:],
         weights: [String: G.Tensor] = [:]) {
        (self.graph, self.renames, self.what, self.prefix, self.ranges, self.lines, self.weights) = (graph, renames, what, prefix, ranges, lines, weights)
        for t in graph.inputs { types[t.name] = t; inputs.insert(t.name) }
        for (i, n) in graph.nodes.enumerated() {
            producer[n.name] = i
            if n.results.count == 1, case .tensor(let t)? = n.results[0] { types[n.name] = t }
            for v in n.operands { users[v, default: []].append(i) }
        }
    }

    mutating func read() throws -> G.Senses {
        stream = Set(graph.inputs.filter { !$0.rows.isEmpty }.map(\.name))
        layouts()
        for n in graph.nodes where n.op == "add.Tensor" {
            if n.args.count == 2, let a = n.args[0].named, let b = n.args[1].named, stream.contains(a) || stream.contains(b) { stream.insert(n.name) }
        }
        // The rules anchored on their characteristic operation, then the rest one to one.
        for (i, n) in graph.nodes.enumerated() where !taken.contains(i) {
            switch n.op {
            case "rsqrt.default": try norm(i)
            case "view_as_complex.default": try rope(i)
            case "unbind.int" where halves(i) || pairs(i): try ropeTables(i, pairs: pairs(i))
            case "split.Tensor" where split(i): try ropeTables(i, pairs: false)
            case "rms_norm.default": try rmsNorm(i)
            case "scaled_dot_product_attention.default": try attention(i)
            case "layer_norm.default": try layerNorm(i)
            case "silu.default": swiGLU(i)
            case "add.Tensor": update(i)
            case "clone.default", "alias.default": take(i); alias[n.name] = n.args.first?.named
            default: break
            }
        }
        for (i, n) in graph.nodes.enumerated() where !taken.contains(i) && n.op == "permute.default" { rearrange(i) }
        for (i, n) in graph.nodes.enumerated() where !taken.contains(i) && n.op == "linear.default" { try products(i) }
        for (i, n) in graph.nodes.enumerated() where !taken.contains(i) { try single(i, n) }
        if let v = misread.first { throw Failure("\(what): \(v) read heads first where it is computed rows first, or the other way") }
        // In the graph's order, each where its rule placed it (the products of one input at the last of them); one that
        // reads a value not yet given, after it is (a view of the first product, read before the last).
        var pending = placed.enumerated().sorted { ($0.element.at, $0.offset) < ($1.element.at, $1.offset) }.map(\.element.sense)
        var order: [G.Sense] = [], given = inputs
        func ready(_ s: G.Sense) -> Bool { s.args.allSatisfy { producer[$0] == nil || given.contains($0) } }
        while !pending.isEmpty {
            guard let k = pending.firstIndex(where: ready) else {
                let s = pending[0]
                throw Failure("\(what): \(s) reads \(s.args.first { producer[$0] != nil && !given.contains($0) }!) before it is given")
            }
            let s = pending.remove(at: k)
            order.append(s)
            given.formUnion(s.values)
        }
        let outputs = try graph.outputs.map { a in
            guard let v = a.named else { throw Failure("\(what): an output \(a)") }
            return resolved(v)
        }
        var files: [String: String] = [:], filePrefix = prefix
        /// `w`'s name in the file, less the class's prefix there. The class's prefix in the file: the published name of its own
        /// (a rank in place of `{i}`, as the file has it), the same for every weight of the class.
        func inFile(_ w: String, fused: Bool = false) throws -> String {
            // A fused product's weight is named as the file names it already.
            guard fused || w.hasPrefix(prefix) else { throw Failure("\(what): weight \(w) outside \(prefix)") }
            let f = fused ? w : Self.ranked(file(Self.ranked(w)).fused ?? published(Self.ranked(w)), back: true)
            if files.isEmpty, !prefix.isEmpty, let r = f.range(of: "{i}.") { filePrefix = String(f[..<r.upperBound]) }
            guard f.hasPrefix(filePrefix) else { throw Failure("\(what): weight \(w), \(f) in the file, outside \(filePrefix)") }
            return String(f.dropFirst(filePrefix.count))
        }
        for s in order {
            // The weights an operation reads: its arguments', and those its kind names (a fused product's, a norm's gain,
            // a product's biases).
            for w in s.args.filter(isWeight) + s.named {
                files[w] = try inFile(w, fused: { if case .parts(let whole, _) = s.kind { whole == w } else { false } }())
            }
        }
        // The second range's weights, by the file's names as the first's: the parts of one fused, in its order, one fused.
        var beyond: [String: String] = [:]
        for (x, y) in graph.beyond.sorted(by: { $0.key < $1.key }) {
            guard isWeight(x) else { beyond[resolved(x)] = resolved(y); continue }
            let (p, q) = (file(Self.ranked(x)), file(Self.ranked(y)))
            guard p.part == q.part, p.of == q.of else { throw Failure("\(what): weights \(x) and \(y) of two ranges, not one part of their fused") }
            let (f, g) = (try inFile(x), try inFile(y))
            guard beyond[f] == nil || beyond[f] == g else { throw Failure("\(what): weight \(f), \(beyond[f]!) and \(g) on the second range") }
            beyond[f] = g
            files[q.fused.map { Self.ranked($0, back: true) } ?? y] = g
        }
        var senses = G.Senses(inputs: graph.inputs, senses: order, outputs: outputs, types: types, files: files, prefix: filePrefix)
        senses.beyond = beyond
        return senses
    }

    // MARK: - Reading the graph

    func node(_ v: String) -> G.Node? { producer[v].map { graph.nodes[$0] } }
    func resolved(_ v: String) -> String { layout(v).value }
    /// Where `v` comes from, and whether the graph has it in the other layout of heads than that value is computed in.
    func layout(_ v: String) -> (value: String, flipped: Bool) {
        if let a = alias[v] { return layout(a) }
        if let x = flips[v] { let (r, f) = layout(x); return (r, !f) }
        return (v, flipped.contains(v))
    }
    func isWeight(_ v: String) -> Bool { producer[v] == nil && !inputs.contains(v) }
    /// The value of argument `k` of node `n`, if it names one.
    func arg(_ n: G.Node, _ k: Int) -> String? { k < n.args.count ? n.args[k].named : nil }
    /// The one operation that reads `v`, by its index.
    func onlyUser(_ v: String) -> Int? { users[v].flatMap { $0.count == 1 ? $0[0] : nil } }
    func element(_ v: String) -> String? { types[v]?.element }
    func rank(_ v: String) -> Int? { types[v]?.shape.count }
    /// A cast of nothing but its element: `_to_copy(x, dtype=e)`.
    func castElement(_ n: G.Node) -> String? {
        guard n.op == "_to_copy.default", n.args.count == 1, n.kwargs.count == 1, case .element(let e)? = n.kwargs["dtype"] else { return nil }
        return e
    }
    func float(_ a: G.Argument?) -> Double? {
        switch a {
        case .float(let d)?: d
        case .int(let n)?: Double(n)
        default: nil
        }
    }
    /// `v`'s shape, every dimension fixed.
    func fixed(_ v: String) -> [Int]? {
        guard let t = types[v] else { return nil }
        let r = t.shape.compactMap { if case .fixed(let n) = $0 { n } else { nil } }
        return r.count == t.shape.count ? r : nil
    }
    func ints(_ a: G.Argument?) -> [Int]? {
        guard case .list(let xs)? = a else { return nil }
        let r = xs.compactMap { if case .int(let n) = $0 { n } else { nil } }
        return r.count == xs.count ? r : nil
    }

    mutating func take(_ i: Int...) { taken.formUnion(i) }

    /// **`v`, one row broadcast** (`broadcast`): typed without rows, its rows axis at 1.
    mutating func lone(_ at: Int, _ v: String, _ kind: G.Kind, _ args: [String]) {
        if let t = types[v] {
            types[v] = G.Tensor(name: v, element: t.element, shape: t.shape.enumerated().map { t.rows.contains($0.offset) ? .fixed(1) : $0.element }, rows: [])
        }
        broadcast.insert(v)
        place(at, [v], kind, args)
    }
    /// `kind` placed at `at`; `layouts`, the arguments it reads in either layout of heads (it reads them so itself).
    mutating func place(_ at: Int, _ values: [String], _ kind: G.Kind, _ args: [String], layouts: Bool = false) {
        if !layouts { misread += args.filter { layout($0).flipped } }
        placed.append((at, G.Sense(values: values, kind: kind, args: args.map(resolved))))
    }

    // MARK: - The layouts

    /// **What moves no value**, read before the rules: a transposition of axes 1 and 2 of four (`flips`); an axis of 1
    /// added, expanded to itself, copied and taken away (a repetition of heads by 1, `repeat_interleave` of one): its
    /// input (`alias`). The same repetition by more, each head of `[1, rows, heads, d]` repeated in place, is noted
    /// (`repeats`): an attention reads it as its keys' heads, each the next queries' (`attention`).
    mutating func layouts() {
        for (i, n) in graph.nodes.enumerated() {
            if n.op == "transpose.int", n.args.count == 3, let x = arg(n, 0), rank(x) == 4,
               (n.args[1], n.args[2]) == (.int(1), .int(2)) || (n.args[1], n.args[2]) == (.int(2), .int(1)) {
                flips[n.name] = x
                take(i)
            }
            guard n.op == "unsqueeze.default", let x = arg(n, 0), let shape = types[n.name]?.shape,
                  let e = onlyUser(n.name), graph.nodes[e].op == "expand.default", let es = types[graph.nodes[e].name]?.shape,
                  let c = onlyUser(graph.nodes[e].name), graph.nodes[c].op == "clone.default",
                  let b = onlyUser(graph.nodes[c].name), graph.nodes[b].op == "view.default", let xs = types[x]?.shape, let bs = types[graph.nodes[b].name]?.shape
            else { continue }
            if es == shape, bs == xs {
                take(i, e, c, b)
                alias[graph.nodes[b].name] = x
            } else if xs.count == 4, bs.count == 4, es.count == 5, n.args.count == 2, n.args[1] == .int(3), Array(xs.prefix(2)) == Array(bs.prefix(2)),
                      Array(es.prefix(3)) == Array(shape.prefix(3)), es[4] == shape[4], shape[3] == .fixed(1),
                      xs[3] == bs[3], case .fixed(let h) = xs[2], case .fixed(let r) = bs[2], case .fixed(let g) = es[3], r == h * g {
                repeats[graph.nodes[b].name] = (x, [i, e, c, b])
            }
        }
    }

    /// `x`'s type with axes 1 and 2 swapped (its rows axis too).
    func swapped(_ x: G.Tensor) -> G.Tensor {
        var shape = x.shape
        shape.swapAt(1, 2)
        return G.Tensor(name: x.name, element: x.element, shape: shape, rows: x.rows.map { $0 == 1 ? 2 : $0 == 2 ? 1 : $0 })
    }

    /// `v`, computed from `x` in x's layout: flipped where x is.
    mutating func follows(_ v: String, _ x: String) {
        guard layout(x).flipped, let t = types[v] else { return }
        flipped.insert(v)
        types[v] = swapped(t)
    }

    // MARK: - The rules

    /// `[cast f32] pow 2 → mean(−1, keepdim) → + eps → rsqrt → x · r → [cast back] → [· γ]`, rsqrt at `i`.
    mutating func norm(_ i: Int) throws {
        let r = graph.nodes[i]
        func refuse(_ why: String) -> Failure { Failure("\(what): \(r.name), a reciprocal square root outside an RMS norm (\(why))") }
        guard let e = arg(r, 0), let add = node(e), add.op == "add.Tensor", let eps = float(add.args.count == 2 ? add.args[1] : nil),
              let m = arg(add, 0), let mean = node(m), mean.op == "mean.dim", ints(mean.args.count > 1 ? mean.args[1] : nil) == [-1],
              mean.args.count > 2, mean.args[2] == .bool(true),
              let p = arg(mean, 0), let pow = node(p), pow.op == "pow.Tensor_Scalar", float(pow.args.count == 2 ? pow.args[1] : nil) == 2,
              let c = arg(pow, 0) else { throw refuse("its statistics") }
        // x as the model has it, or its cast to f32 for the statistics.
        var (x, cast): (String, Int?) = (c, nil)
        if let n = node(c), castElement(n) == "float32", let source = arg(n, 0) { (x, cast) = (source, producer[c]) }
        guard let j = onlyUser(r.name), graph.nodes[j].op == "mul.Tensor", let mulled = arg(graph.nodes[j], 0),
              arg(graph.nodes[j], 1) == r.name else { throw refuse("its product") }
        // The product reads x, its cast, or a cast of its own of x to f32 (`x.float()` written twice).
        var again: Int?
        if mulled != x && mulled != c {
            guard cast != nil, let k = producer[mulled], castElement(graph.nodes[k]) == "float32", arg(graph.nodes[k], 0) == x,
                  onlyUser(mulled) == j else { throw refuse("its product") }
            again = k
        }
        var absorbed = [producer[p]!, producer[m]!, producer[e]!, i, j] + (cast.map { [$0] } ?? []) + (again.map { [$0] } ?? [])
        for v in [p, m, e, r.name] where onlyUser(v) == nil { throw refuse("\(v) read elsewhere") }
        if cast != nil, users[c]!.contains(where: { !absorbed.contains($0) }) { throw refuse("\(c) read elsewhere") }
        var out = graph.nodes[j].name
        if let k = onlyUser(out), let back = castElement(graph.nodes[k]), back == element(x) { absorbed.append(k); out = graph.nodes[k].name }
        var gain: String?
        if let k = onlyUser(out), graph.nodes[k].op == "mul.Tensor", arg(graph.nodes[k], 0) == out, let w = arg(graph.nodes[k], 1), isWeight(w) {
            (gain, out) = (w, graph.nodes[k].name)
            absorbed.append(k)
        }
        // Over the heads: x a view of y that splits y's last axis in two, read by the norm alone, or that view heads first
        // (a transposition between, read by the norm alone): its value rows first, flipped.
        var (input, heads): (String, Int?) = (x, nil)
        let (source, flip) = layout(x)
        let viewed = flip ? source : x
        if let v = producer[viewed], graph.nodes[v].op == "view.default", let y = arg(graph.nodes[v], 0),
           let ys = types[y]?.shape, let xs = types[viewed]?.shape, xs.count == ys.count + 1, Array(xs.prefix(ys.count - 1)) == Array(ys.dropLast()),
           case .fixed(let h) = xs[ys.count - 1], users[x]!.allSatisfy(absorbed.contains),
           !flip || users[viewed]!.allSatisfy({ flips[graph.nodes[$0].name] != nil }) {
            (input, heads) = (y, h)
            absorbed.append(v)
            if flip, let t = types[out] { flipped.insert(out); types[out] = swapped(t) }
        } else if flip {
            throw refuse("over heads first")
        }
        taken.formUnion(absorbed)
        place(absorbed.max()!, [out], .rmsNorm(eps: eps, gain: gain, heads: heads), [input])
    }

    /// `[cast f32] → view(…, −1, 2) → as complex → · table → as real → view back → [cast back]`, as complex at `i`.
    mutating func rope(_ i: Int) throws {
        let z = graph.nodes[i]
        func refuse(_ why: String) -> Failure { Failure("\(what): \(z.name), a complex view outside a rotation by pairs (\(why))") }
        guard let p = arg(z, 0), let pair = node(p), pair.op == "view.default", let paired = types[p]?.shape, paired.last == .fixed(2),
              let c = arg(pair, 0), onlyUser(p) == i else { throw refuse("its pairs") }
        var (x, absorbed) = (c, [producer[p]!, i])
        if let n = node(c), castElement(n) == "float32", let source = arg(n, 0), onlyUser(c) != nil { (x, absorbed) = (source, absorbed + [producer[c]!]) }
        guard let k = onlyUser(z.name), graph.nodes[k].op == "mul.Tensor", arg(graph.nodes[k], 0) == z.name, var table = arg(graph.nodes[k], 1)
        else { throw refuse("its table") }
        absorbed.append(k)
        if let u = producer[table], graph.nodes[u].op == "unsqueeze.default", onlyUser(table) == k, let t = arg(graph.nodes[u], 0) {
            absorbed.append(u)
            table = t
        }
        guard let a = onlyUser(graph.nodes[k].name), graph.nodes[a].op == "view_as_real.default",
              let b = onlyUser(graph.nodes[a].name), graph.nodes[b].op == "view.default", types[graph.nodes[b].name]?.shape == types[x]?.shape
        else { throw refuse("its way back") }
        absorbed += [a, b]
        var out = graph.nodes[b].name
        let wide = absorbed.contains(where: { castElement(graph.nodes[$0]) != nil })
        if wide, let k = onlyUser(out), castElement(graph.nodes[k]) == element(x) { absorbed.append(k); out = graph.nodes[k].name }
        taken.formUnion(absorbed)
        place(absorbed.max()!, [out], .rope(wide: wide, halves: false), [x, table])
    }

    /// `[cast f32] → rms_norm(x, [d], γ, eps) → [cast back]` over the last axis, at `i`: γ a weight, or `γ + 1` of one read
    /// by the norm alone (`onePlus`); x of four axes `[1, rows, heads, d]`, over each head. Cast, x's statistics and its gain
    /// in f32, one rounding back (`wide`).
    mutating func rmsNorm(_ i: Int) throws {
        let n = graph.nodes[i]
        func refuse(_ why: String) -> Failure { Failure("\(what): \(n.name), an RMS norm the engine knows not (\(why))") }
        // A trace leaves out PyTorch's default eps, that of the element the norm computes in.
        guard n.args.count == 4 || n.args.count == 3, let c = arg(n, 0), let d = ints(n.args[1]), d.count == 1, types[c]?.shape.last == .fixed(d[0]),
              let eps = n.args.count == 4 ? float(n.args[3]) : element(c) == "float32" ? Double(Float.ulpOfOne) : nil else { throw refuse("its arguments") }
        var absorbed = [i], gain: String?, onePlus = false
        if let g = arg(n, 2) {
            if isWeight(g) { gain = g }
            else if let a = producer[g], graph.nodes[a].op == "add.Tensor", let w = arg(graph.nodes[a], 0), isWeight(w),
                    float(graph.nodes[a].args.count == 2 ? graph.nodes[a].args[1] : nil) == 1, onlyUser(g) == i {
                (gain, onePlus) = (w, true)
                absorbed.append(a)
            } else { throw refuse("its gain \(g)") }
        } else if n.args[2] != .none { throw refuse("its gain") }
        var (x, out, wide) = (c, n.name, false)
        if let k = producer[c], castElement(graph.nodes[k]) == "float32", let source = arg(graph.nodes[k], 0), onlyUser(c) == i {
            guard let b = onlyUser(n.name), castElement(graph.nodes[b]) == element(source) else { throw refuse("cast to f32, not back") }
            (x, out, wide) = (source, graph.nodes[b].name, true)
            absorbed += [k, b]
        }
        guard !layout(x).flipped else { throw refuse("over heads first") }
        var heads: Int?
        if rank(x) == 4 {
            guard case .fixed(let h)? = types[x]?.shape[2] else { throw refuse("its heads") }
            heads = h
        }
        taken.formUnion(absorbed)
        place(absorbed.max()!, [out], .rmsNorm(eps: eps, gain: gain, heads: heads, onePlus: onePlus, wide: wide), [x])
    }

    /// Whether the unbind at `i` takes the two halves of a view of the last axis (`view(x, …, 2, d / 2)`, axis −2).
    func halves(_ i: Int) -> Bool {
        let n = graph.nodes[i]
        guard let p = arg(n, 0), let v = node(p), v.op == "view.default", let r = rank(p), let shape = types[p]?.shape, shape[r - 2] == .fixed(2),
              n.args.count == 2, case .int(let d) = n.args[1], d == -2 || d == r - 2 else { return false }
        return true
    }

    /// Whether the split at `i` takes the two halves of the last axis of a value of the class (`split(x, d / 2, −1)`), not
    /// of one of its inputs (a table's halves, which a rotation reads: `ropeTables`).
    func split(_ i: Int) -> Bool {
        let n = graph.nodes[i]
        guard let x = arg(n, 0), !inputs.contains(x), let r = rank(x), case .fixed(let d)? = types[x]?.shape.last, n.args.count == 3,
              case .int(let h) = n.args[1], 2 * h == d, case .int(let axis) = n.args[2], axis == -1 || axis == r - 1 else { return false }
        // A rotation's: its second half negated.
        return (users[n.name] ?? []).contains { j in
            graph.nodes[j].op == "getitem" && graph.nodes[j].args.last == .int(1) && onlyUser(graph.nodes[j].name).map { graph.nodes[$0].op == "neg.default" } == true
        }
    }

    /// Whether the unbind at `i` takes the two of each pair of a view of the last axis (`view(x, …, d / 2, 2)`, axis −1).
    func pairs(_ i: Int) -> Bool {
        let n = graph.nodes[i]
        guard let p = arg(n, 0), let v = node(p), v.op == "view.default", let r = rank(p), let shape = types[p]?.shape, shape[r - 1] == .fixed(2),
              n.args.count == 2, case .int(let d) = n.args[1], d == -1 || d == r - 1 else { return false }
        return true
    }

    /// `x · cos + rotate(x) · sin`: rotate_half `cat(−x₂, x₁)` of x's halves (`view(…, 2, d / 2)`, unbind at −2), or
    /// (`pairs`) each pair `(x₀, x₁)` made `(−x₁, x₀)` (`view(…, d / 2, 2)`, unbind at −1, stacked at −1, viewed back);
    /// each product `[cast f32]`, the sum `[cast back]`; the tables a class's inputs `[rows, d]`, broadcast over the heads
    /// (axes of 1 added, sliced whole), or both the halves of one input `[rows, d]` each doubled (`cat(h, h)` of a
    /// `split(t, d / 2, −1)`: `packed`). The unbind at `i`, or the split of x's halves (`split(x, d / 2, −1)`).
    mutating func ropeTables(_ i: Int, pairs: Bool) throws {
        let u = graph.nodes[i]
        func refuse(_ why: String) -> Failure { Failure("\(what): \(u.name), the halves of a value outside a rotation (\(why))") }
        let x: String
        var absorbed: [Int]
        if u.op == "split.Tensor" {
            guard let a = arg(u, 0) else { throw refuse("its value") }
            (x, absorbed) = (a, [i])
        } else {
            guard let p = arg(u, 0), let a = arg(node(p)!, 0), onlyUser(p) == i else { throw refuse("its view") }
            (x, absorbed) = (a, [producer[p]!, i])
        }
        var item: [Int: String] = [:]
        for j in users[u.name] ?? [] {
            guard graph.nodes[j].op == "getitem", case .int(let k)? = graph.nodes[j].args.last else { throw refuse("its parts") }
            item[k] = graph.nodes[j].name
            absorbed.append(j)
        }
        guard let first = item[0], let second = item[1], let neg = onlyUser(second), graph.nodes[neg].op == "neg.default",
              var c = onlyUser(graph.nodes[neg].name), onlyUser(first) == c, graph.nodes[c].op == (pairs ? "stack.default" : "cat.default"),
              case .list(let parts)? = graph.nodes[c].args.first, parts.map(\.named) == [graph.nodes[neg].name, first],
              graph.nodes[c].args.count == 2, case .int(let axis) = graph.nodes[c].args[1], axis == -1 || axis == rank(graph.nodes[c].name)! - 1
        else { throw refuse("its rotation") }
        absorbed += [neg, c]
        if pairs {
            guard let back = onlyUser(graph.nodes[c].name), graph.nodes[back].op == "view.default", types[graph.nodes[back].name]?.shape == types[x]?.shape
            else { throw refuse("its pairs viewed back") }
            absorbed.append(back)
            c = back
        }
        // A value read as it is or cast to f32 first, then times a table: the product's index and the table.
        func times(_ v: String) throws -> (at: Int, table: String, half: Int?) {
            let others = (users[v] ?? []).filter { !absorbed.contains($0) }
            var read = v
            if let k = others.first(where: { castElement(graph.nodes[$0]) == "float32" }), onlyUser(graph.nodes[k].name) != nil {
                absorbed.append(k)
                read = graph.nodes[k].name
            }
            guard let m = (users[read] ?? []).first(where: { graph.nodes[$0].op == "mul.Tensor" && !absorbed.contains($0) }),
                  graph.nodes[m].args.count == 2, arg(graph.nodes[m], 0) == read, var t = arg(graph.nodes[m], 1) else { throw refuse("its products") }
            // The table broadcast: axes of 1 added, sliced whole, cast to the element the rotation computes in (the
            // rotation casts its tables so: `_apply_rotary_emb`'s), each read by the next alone.
            var consumer = m
            while let k = producer[t], onlyUser(t) == consumer {
                let n = graph.nodes[k]
                let whole = n.op == "slice.Tensor" && n.args.count >= 4 && n.args[2] == .int(0)
                    && { if case .int(let e) = n.args[3] { e >= Int(Int32.max) } else { false } }()
                let cast = castElement(n) != nil && castElement(n) == element(read)
                guard n.op == "unsqueeze.default" || whole || cast, let source = arg(n, 0) else { break }
                absorbed.append(k)
                (consumer, t) = (k, source)
            }
            // A half of an input doubled: `cat(h, h)` over the last axis, h a part of `split(t, d / 2, −1)`.
            var half: Int?
            if let k = producer[t], onlyUser(t) == consumer, graph.nodes[k].op == "cat.default", case .list(let ps)? = graph.nodes[k].args.first,
               ps.count == 2, let h = ps[0].named, ps[1].named == h, (users[h] ?? []).allSatisfy({ $0 == k }),
               let g = producer[h], graph.nodes[g].op == "getitem", case .int(let which)? = graph.nodes[g].args.last,
               let parted = arg(graph.nodes[g], 0), let p = producer[parted], graph.nodes[p].op == "split.Tensor", graph.nodes[p].args.count == 3,
               let source = arg(graph.nodes[p], 0), case .fixed(let d)? = types[source]?.shape.last, graph.nodes[p].args[1] == .int(d / 2) {
                absorbed += [k, g, p]
                (half, t) = (which, source)
            }
            guard inputs.contains(t) else { throw refuse("its table \(t), no input of the class") }
            return (m, t, half)
        }
        // x read by its view, by the cosine's product (cast or not), and by nothing else.
        let cos = try times(x), sin = try times(graph.nodes[c].name)
        guard let s = onlyUser(graph.nodes[cos.at].name), onlyUser(graph.nodes[sin.at].name) == s, graph.nodes[s].op == "add.Tensor"
        else { throw refuse("its sum") }
        absorbed += [cos.at, sin.at, s]
        guard (users[x] ?? []).allSatisfy(absorbed.contains) else { throw refuse("\(x) read elsewhere") }
        var out = graph.nodes[s].name
        let wide = element(out) != element(x)
        if wide, let k = onlyUser(out), castElement(graph.nodes[k]) == element(x) { absorbed.append(k); out = graph.nodes[k].name }
        taken.formUnion(absorbed)
        follows(out, x)
        if cos.half != nil || sin.half != nil {
            guard let c = cos.half, let s = sin.half, cos.table == sin.table, c != s else { throw refuse("its tables, halves of one") }
            place(absorbed.max()!, [out], .rope(wide: wide, halves: true, tables: true, packed: [c, s]), [x, cos.table], layouts: true)
        } else {
            place(absorbed.max()!, [out], .rope(wide: wide, halves: !pairs, tables: true), [x, cos.table, sin.table], layouts: true)
        }
    }

    /// `permute(0, 2, 1, 3)` of q, k, v → sdpa → `permute(0, 2, 1, 3)`, sdpa at `i`. Keys and values whose heads are
    /// repeated (`repeats`), both alike, are read as they are: each of their heads the next queries' (a query head `h`
    /// reads key head `h / g`, `repeat_interleave`).
    mutating func attention(_ i: Int) throws {
        let s = graph.nodes[i]
        func refuse(_ why: String) -> Failure { Failure("\(what): \(s.name), an attention the engine knows not (\(why))") }
        let known: Set<String> = ["scale", "attn_mask"]
        let mask = s.args.count == 4 ? arg(s, 3) : s.kwargs["attn_mask"]?.named
        guard s.args.count == 3 || (s.args.count == 4 && mask != nil), Set(s.kwargs.keys).isSubset(of: known) else {
            throw refuse("its arguments \(s.args.count), \(s.kwargs.keys.sorted())")
        }
        let scale = try s.kwargs["scale"].map { a -> Double in guard let d = float(a) else { throw refuse("its scale") }; return d }
        // Rows and heads swapped: `permute(0, 2, 1, 3)`, or `transpose(1, 2)` of four axes.
        func swap(_ n: G.Node) -> Bool {
            if n.op == "permute.default" { return ints(n.args.count > 1 ? n.args[1] : nil) == [0, 2, 1, 3] }
            guard n.op == "transpose.int", n.args.count == 3, rank(n.name) == 4, case .int(let a) = n.args[1], case .int(let b) = n.args[2] else { return false }
            return Set([a < 0 ? a + 4 : a, b < 0 ? b + 4 : b]) == [1, 2]
        }
        // Keys and values put together along the rows (a cache, then the call's own), both or neither: values alone so (two
        // streams' own, whose keys are rotated once joined) are an operation like another, and the attention reads its result.
        func joined(_ k: Int) -> (at: Int, parts: [String])? {
            guard let v = arg(s, k), let n = node(v), let x = arg(n, 0), let c = producer[x], graph.nodes[c].op == "cat.default", onlyUser(x) == producer[v],
                  case .list(let ps)? = graph.nodes[c].args.first, ps.count > 1, let axis = graph.nodes[c].args.dropFirst().first, rank(x) == 4,
                  case .int(let a) = axis, a == 1 || a == -3 else { return nil }
            let parts = ps.compactMap(\.named)
            return parts.count == ps.count ? (c, parts) : nil
        }
        let cached = joined(1) != nil && joined(2) != nil
        var (qkv, absorbed, repeated, parted) = ([String](), [i], [Bool](), [[String]]())
        for k in 0..<3 {
            guard let v = arg(s, k), let n = node(v), swap(n),
                  onlyUser(v) == i, let x = arg(n, 0), !layout(x).flipped else { throw refuse("its operand \(k) not rows first") }
            if k > 0, cached, let j = joined(k) {
                guard j.parts.allSatisfy({ !layout($0).flipped && repeats[$0] == nil }) else { throw refuse("its parts of \(x)") }
                parted.append(j.parts.map(resolved))
                absorbed += [j.at, producer[v]!]
                repeated.append(false)
                continue
            }
            let r = k > 0 ? repeats[x] : nil
            qkv.append(r?.value ?? x)
            if k > 0 { parted.append([r?.value ?? x]) }
            absorbed += (r?.at ?? []) + [producer[v]!]
            repeated.append(r != nil)
        }
        guard parted[0].count == parted[1].count, repeated[1] == repeated[2],
              zip(parted[0], parted[1]).allSatisfy({ types[$0]?.shape == types[$1]?.shape }),
              case .fixed(let hq)? = types[qkv[0]]?.shape[2], case .fixed(let hk)? = types[parted[0][0]]?.shape[2], hq % hk == 0
        else { throw refuse("its keys' heads and its values' apart") }
        // The mask: an input of the class, read as it is.
        if let mask { guard inputs.contains(mask) else { throw refuse("its mask \(mask), no input of the class") } }
        guard let j = onlyUser(s.name), swap(graph.nodes[j]) else { throw refuse("its result not rows first") }
        absorbed.append(j)
        // Its transpositions are its own, no flip of a layout (`layouts`).
        for k in absorbed where graph.nodes[k].op == "transpose.int" { flips[graph.nodes[k].name] = nil }
        taken.formUnion(absorbed)
        place(j, [graph.nodes[j].name], .attention(scale: scale, parts: parted[0].count, masked: mask != nil),
              [qkv[0]] + parted[0] + parted[1] + (mask.map { [$0] } ?? []))
    }

    /// `layer_norm(x, [d], None, None, eps)` over the last axis, at `i`; a trace leaves out what is PyTorch's default, the
    /// two affines and an eps of 1e-5.
    mutating func layerNorm(_ i: Int) throws {
        let n = graph.nodes[i]
        guard n.args.count == 5 || n.args.count == 2, let x = arg(n, 0), let d = ints(n.args[1]), d.count == 1, types[x]?.shape.last == .fixed(d[0]),
              n.args.dropFirst(2).prefix(2).allSatisfy({ $0 == .none }), let eps = n.args.count == 2 ? 1e-5 : float(n.args[4]) else {
            throw Failure("\(what): \(n.name), a layer norm the engine knows not (an affine, or over more than the last axis)")
        }
        take(i)
        place(i, [n.name], .layerNorm(eps: eps), [x])
    }

    /// `reshape → permute → reshape`, the permutation at `i`, each read by the next alone, the shapes fixed: one
    /// rearrangement, the middle shape's axes of size 1 dropped (they move nothing).
    mutating func rearrange(_ i: Int) {
        let reshapes: Set<String> = ["view.default", "_unsafe_view.default", "reshape.default"]
        let n = graph.nodes[i]
        guard let p = arg(n, 0), let a = producer[p], reshapes.contains(graph.nodes[a].op), !taken.contains(a), onlyUser(p) == i,
              let x = arg(graph.nodes[a], 0), let order = ints(n.args.count > 1 ? n.args[1] : nil), let middle = fixed(p),
              let b = onlyUser(n.name), reshapes.contains(graph.nodes[b].op), fixed(graph.nodes[b].name) != nil else { return }
        let kept = middle.indices.filter { middle[$0] != 1 }
        take(a, i, b)
        place(b, [graph.nodes[b].name], .rearrange(shape: kept.map { middle[$0] }, order: order.filter(kept.contains).map { kept.firstIndex(of: $0)! }), [x])
    }

    /// `silu(a) · b`, silu at `i`, read by the product alone.
    mutating func swiGLU(_ i: Int) {
        let n = graph.nodes[i]
        guard let a = arg(n, 0), let j = onlyUser(n.name), graph.nodes[j].op == "mul.Tensor", graph.nodes[j].args.count == 2,
              let x = arg(graph.nodes[j], 0), let y = arg(graph.nodes[j], 1), x != y, x == n.name || y == n.name else { return }
        take(i, j)
        place(j, [graph.nodes[j].name], .swiGLU, [a, x == n.name ? y : x])
    }

    /// `x + g · Δ` or `x + Δ`, x on the stream, the add at `i`; g a value without rows, read by the update alone.
    mutating func update(_ i: Int) {
        let n = graph.nodes[i]
        guard n.args.count == 2, let a = arg(n, 0), let b = arg(n, 1), stream.contains(n.name) else { return }
        let (x, delta) = stream.contains(a) ? (a, b) : (b, a)
        guard types[delta]?.rows.isEmpty == false else { return }
        take(i)
        if let m = producer[delta], !taken.contains(m), onlyUser(delta) == i, graph.nodes[m].op == "mul.Tensor", let u = arg(graph.nodes[m], 0), let v = arg(graph.nodes[m], 1),
           let (g, d) = types[u]?.rows.isEmpty == true ? (u, v) : types[v]?.rows.isEmpty == true ? (v, u) : nil {
            take(m)
            return place(i, [n.name], .update, [x, d, g])
        }
        place(i, [n.name], .update, [x, delta])
    }

    /// The linears of the input of the one at `i`: products, or the parts of one fused weight, in order.
    mutating func products(_ i: Int) throws {
        let first = graph.nodes[i]
        guard let x = arg(first, 0).map(resolved) else { throw Failure("\(what): \(first.name), a linear of no value") }
        let group = graph.nodes.indices.filter { !taken.contains($0) && graph.nodes[$0].op == "linear.default" && arg(graph.nodes[$0], 0).map(resolved) == x }
        var weights: [String] = [], biases: [String?] = []
        for j in group {
            let n = graph.nodes[j]
            guard let w = arg(n, 1), isWeight(w), n.args.count <= 3 else { throw Failure("\(what): \(n.name), a linear of no weight") }
            let b = arg(n, 2)
            if let b, !isWeight(b) { throw Failure("\(what): \(n.name), a bias \(b) no weight") }
            weights.append(w); biases.append(b)
        }
        taken.formUnion(group)
        let values = group.map { graph.nodes[$0].name }
        // The names' rules read a file's names: a class's weights with a rank in place of `{i}`, the fused one's back.
        let files = weights.map { file(Self.ranked($0)) }.map { f in (fused: f.fused.map { Self.ranked($0, back: true) }, part: f.part, of: f.of) }
        if let whole = files[0].fused, files.allSatisfy({ $0.fused == whole }) {
            let parts = files.map(\.part!)
            guard parts == Array(0..<files[0].of!), biases.allSatisfy({ $0 == nil }) else {
                throw Failure("\(what): \(values), parts \(parts) of \(whole) not all of it in order")
            }
            return place(group.last!, values, .parts(weight: whole, count: parts.count), [x])
        }
        if let f = files.first(where: { $0.fused != nil }) { throw Failure("\(what): \(values), a part of \(f.fused!) beside other weights") }
        place(group.last!, values, .products(biases: biases), [x] + weights)
    }

    /// `w` with a rank in place of a class's `{i}` (`back`: the other way), as the names' rules read a file's names.
    static let rank = "8191"
    static func ranked(_ w: String, back: Bool = false) -> String {
        back ? w.replacingOccurrences(of: "." + rank + ".", with: ".{i}.") : w.replacingOccurrences(of: ".{i}.", with: "." + rank + ".")
    }

    /// Where the file has weight `w`: a weight of its own, or a part of one fused (`NeutralGraph.Rename`).
    func file(_ w: String) -> (fused: String?, part: Int?, of: Int?) { G.located(w, renames) }

    func published(_ w: String) -> String { G.published(w, renames) }

    /// An operation one to one.
    mutating func single(_ i: Int, _ n: G.Node) throws {
        let v = n.name
        func refuse() -> Failure { Failure("\(what): \(v), \(n.op): no operation of sense the engine knows") }
        func operand(_ k: Int) throws -> String { guard let a = arg(n, k) else { throw refuse() }; return a }
        func axis(_ k: Int, of x: String) throws -> Int {
            guard let r = rank(x) else { throw refuse() }
            var a = 0
            if k < n.args.count { guard case .int(let d) = n.args[k] else { throw refuse() }; a = d }
            return a < 0 ? a + r : a
        }
        switch n.op {
        case "view.default", "unsqueeze.default", "reshape.default", "_unsafe_view.default":
            guard let t = types[v] else { throw refuse() }
            place(i, [v], .reshape(t.shape), [try operand(0)])
        case "stack.default":
            // The one part of a stack: an axis of 1 more.
            guard case .list(let xs)? = n.args.first, xs.count == 1, let x = xs[0].named, let t = types[v] else { throw refuse() }
            place(i, [v], .reshape(t.shape), [x])
        case "select.int":
            // A part of an axis: its slice, an axis less (of an axis of 1, the part itself).
            let x = try operand(0)
            // Of a weight: a line of a table every row reads (an indicator's embedding).
            if types[x] == nil, isWeight(x) { types[x] = weights[x] }
            let d = try axis(1, of: x)
            guard let s = fixed(x), let t = types[v], let tx = types[x], n.args.count == 3, case .int(let k0) = n.args[2] else { throw refuse() }
            let k = k0 < 0 ? k0 + s[d] : k0
            guard (0..<s[d]).contains(k) else { throw refuse() }
            if s[d] == 1 { return place(i, [v], .reshape(t.shape), [x]) }
            var shape = tx.shape
            shape[d] = .fixed(1)
            let part = v + ".part"
            types[part] = G.Tensor(name: part, element: tx.element, shape: shape, rows: tx.rows)
            producer[part] = i
            place(i, [part], .slice(axis: d, start: k, size: 1), [x])
            place(i, [v], .reshape(t.shape), [part])
        case "unbind.int":
            // The parts along an axis, each read by `getitem`: its slice, an axis less (an axis of 1, the part itself).
            let x = try operand(0), d = try axis(1, of: x)
            guard let s = fixed(x), let tx = types[x] else { throw refuse() }
            for j in users[v] ?? [] {
                let g = graph.nodes[j]
                guard g.op == "getitem", g.args.count == 2, case .int(let k0) = g.args[1], let t = types[g.name] else { throw refuse() }
                let k = k0 < 0 ? k0 + s[d] : k0
                guard (0..<s[d]).contains(k) else { throw refuse() }
                taken.insert(j)
                if s[d] == 1 { place(j, [g.name], .reshape(t.shape), [x]); continue }
                var shape = tx.shape
                shape[d] = .fixed(1)
                let part = g.name + ".part"
                types[part] = G.Tensor(name: part, element: tx.element, shape: shape, rows: tx.rows)
                producer[part] = j
                place(j, [part], .slice(axis: d, start: k, size: 1), [x])
                place(j, [g.name], .reshape(t.shape), [part])
            }
        case "slice.Tensor" where n.args.count >= 4 && (n.args[2] == .int(0) || n.args[2] == .none)
                && { if case .int(let e) = n.args[3] { e >= Int(Int32.max) } else { false } }() && (n.args.count < 5 || n.args[4] == .int(1)):
            // The whole axis: the value itself.
            take(i)
            alias[v] = try operand(0)
        case "slice.Tensor":
            // Along an axis of fixed size (a value of rows, along another axis than its rows').
            let x = try operand(0), d = try axis(1, of: x)
            guard case .fixed(let length)? = types[x]?.shape[d], case .fixed(let size)? = types[v]?.shape[d], n.args.count < 5 || n.args[4] == .int(1)
            else { throw refuse() }
            var start = 0
            if n.args.count > 2, n.args[2] != .none { guard case .int(let b) = n.args[2] else { throw refuse() }; start = b < 0 ? b + length : b }
            place(i, [v], .slice(axis: d, start: start, size: size), [x])
        case "index_select.default":
            // A gather by a contiguous range the CPU computes: a slice. A table of no rows read by an index of rows the
            // class is given: each row its line (`gather`).
            let x = try operand(0), d = try axis(1, of: x)
            guard let idx = arg(n, 2) else { throw refuse() }
            if let r = ranges[idx] { return place(i, [v], .slice(axis: d, start: r.lowerBound, size: r.count), [x]) }
            if let k = lines[idx], d == 0, types[x]?.rows.isEmpty == true {
                // One line every row reads: that line, broadcast where it is read.
                return lone(i, v, .slice(axis: 0, start: k, size: 1), [x])
            }
            guard d == 0, rank(x) == 2, types[x]?.rows.isEmpty == true, inputs.contains(idx), types[idx]?.rows.isEmpty == false,
                  rank(idx) == 1 else { throw refuse() }
            place(i, [v], .gather, [x, idx])
        case "arange.start_step":
            // A run of indices the class itself writes, read by its gathers alone (`index_select`), each a slice.
            guard let b = ints(.list(n.args)), b.count == 2 || (b.count == 3 && b[2] == 1), b[0] >= 0, b[1] > b[0],
                  (users[v] ?? []).allSatisfy({ graph.nodes[$0].op == "index_select.default" }) else { throw refuse() }
            ranges[v] = b[0]..<b[1]
            taken.insert(i)
        case "_to_copy.default":
            guard let e = castElement(n) else { throw refuse() }
            let x = try operand(0)
            if broadcast.contains(x) { return lone(i, v, .cast(e), [x]) }
            place(i, [v], .cast(e), [x])
        case "sum.dim_IntList":
            guard let x = arg(n, 0), let r = rank(x), let axes = ints(n.args.count > 1 ? n.args[1] : nil),
                  n.args.count < 3 || n.args[2] == .bool(false), n.kwargs.isEmpty else { throw refuse() }
            place(i, [v], .sum(axes.map { $0 < 0 ? $0 + r : $0 }.sorted()), [x])
        case "repeat.default":
            guard let counts = ints(n.args.count > 1 ? n.args[1] : nil) else { throw refuse() }
            place(i, [v], .repeated(counts), [try operand(0)])
        case "cat.default":
            guard case .list(let xs)? = n.args.first, let first = xs.first?.named else { throw refuse() }
            let parts = xs.compactMap(\.named)
            guard parts.count == xs.count else { throw refuse() }
            place(i, [v], .concat(axis: try axis(1, of: first)), parts)
        case "where.self":
            place(i, [v], .choice, [try operand(0), try operand(1), try operand(2)])
        case "permute.default":
            guard let p = ints(n.args.count > 1 ? n.args[1] : nil) else { throw refuse() }
            place(i, [v], .permute(p), [try operand(0)])
        case "transpose.int":
            // Two axes swapped: the permutation that swaps them.
            let x = try operand(0), a = try axis(1, of: x), b = try axis(2, of: x)
            guard let r = rank(x) else { throw refuse() }
            var p = Array(0..<r)
            p.swapAt(a, b)
            place(i, [v], .permute(p), [x])
        case "split.Tensor":
            // Its parts, each a slice where it is read (`getitem`).
            guard case .int(let size)? = n.args.count > 1 ? n.args[1] : nil, let x = arg(n, 0), let r = rank(x) else { throw refuse() }
            var axis = 0
            if n.args.count > 2 { guard case .int(let a) = n.args[2] else { throw refuse() }; axis = a }
            if axis < 0 { axis += r }
            for j in users[v] ?? [] {
                let g = graph.nodes[j]
                guard g.op == "getitem", g.args.count == 2, case .int(let k) = g.args[1], k >= 0 else { throw refuse() }
                taken.insert(j)
                // The last part is what is left, less than `size` where it does not divide the axis: its traced length.
                let part = if case .fixed(let own)? = types[g.name]?.shape[axis] { own } else { size }
                place(j, [g.name], .slice(axis: axis, start: k * size, size: part), [x])
            }
        case "split_with_sizes.default":
            // Parts of a width each, the axis's lengths fixed: slices too. Along the rows, two streams' parts, written over one before (`joined`).
            guard n.args.count > 1, let sizes = ints(n.args[1]), let x = arg(n, 0), let r = rank(x) else { throw refuse() }
            var axis = 0
            if n.args.count > 2 { guard case .int(let a) = n.args[2] else { throw refuse() }; axis = a }
            if axis < 0 { axis += r }
            guard types[x]?.shape[axis] == .fixed(sizes.reduce(0, +)) else { throw refuse() }
            for j in users[v] ?? [] {
                let g = graph.nodes[j]
                guard g.op == "getitem", g.args.count == 2, case .int(let k) = g.args[1], sizes.indices.contains(k) else { throw refuse() }
                taken.insert(j)
                place(j, [g.name], .slice(axis: axis, start: sizes[..<k].reduce(0, +), size: sizes[k]), [x])
            }
        case "div.Tensor":
            // By a constant: the product by its inverse.
            guard n.args.count == 2, n.kwargs.isEmpty, let c = float(n.args[1]), c != 0 else { throw refuse() }
            place(i, [v], .scaled(1 / c), [try operand(0)])
        case "tanh.default": place(i, [v], .tanh, [try operand(0)])
        case "full.default":
            guard n.args.count == 2, let c = float(n.args[1]) else { throw refuse() }
            place(i, [v], .full(c), [])
        case "gelu.default":
            switch n.kwargs["approximate"] {
            case nil, .string("none")?: place(i, [v], .gelu, [try operand(0)])
            case .string("tanh")?: place(i, [v], .geluTanh, [try operand(0)])
            default: throw refuse()
            }
        case "silu.default": place(i, [v], .silu, [try operand(0)])
        case "sigmoid.default": place(i, [v], .sigmoid, [try operand(0)])
        case "add.Tensor", "mul.Tensor":
            guard n.args.count == 2, n.kwargs.isEmpty else { throw refuse() }
            let a = try operand(0)
            if let c = float(n.args[1]) {
                let kind: G.Kind = n.op == "add.Tensor" ? .shifted(c) : .scaled(c)
                if broadcast.contains(a) { return lone(i, v, kind, [a]) }
                // Of a gather this alone reads: the gather of the table so computed, each line once (exact).
                if onlyUser(a) == i, let k = placed.firstIndex(where: { $0.sense.values == [a] && $0.sense.kind == .gather }),
                   let t = types[placed[k].sense.args[0]], element(v) == t.element {
                    let (table, idx) = (placed[k].sense.args[0], placed[k].sense.args[1]), lifted = v + ".table"
                    types[lifted] = G.Tensor(name: lifted, element: t.element, shape: t.shape, rows: [])
                    producer[lifted] = i
                    placed.remove(at: k)
                    place(i, [lifted], kind, [table])
                    return place(i, [v], .gather, [lifted, idx])
                }
                return place(i, [v], kind, [a])
            }
            let b = try operand(1)
            // A modulation's shift: a value of rows a modulation gives and this add alone reads, plus one without rows.
            if n.op == "add.Tensor", let (m, shift) = types[a]?.rows.isEmpty == false && types[b]?.rows.isEmpty == true ? (a, b)
                : types[b]?.rows.isEmpty == false && types[a]?.rows.isEmpty == true ? (b, a) : nil,
               onlyUser(m) == i, let k = placed.firstIndex(where: { $0.sense.values == [m] && $0.sense.kind == .modulate && $0.sense.args.count == 2 }) {
                let args = placed[k].sense.args
                placed.remove(at: k)
                return place(i, [v], .modulate, args + [shift])
            }
            if n.op == "mul.Tensor", let (rows, free) = types[a]?.rows.isEmpty == false && types[b]?.rows.isEmpty == true ? (a, b)
                : types[b]?.rows.isEmpty == false && types[a]?.rows.isEmpty == true ? (b, a) : nil {
                return place(i, [v], .modulate, [rows, free])
            }
            place(i, [v], n.op == "add.Tensor" ? .add : .mul, [a, b])
        default: throw refuse()
        }
    }
}
