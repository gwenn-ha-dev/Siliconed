import Foundation

/// **PyTorch's operations one by one** into a function's block: each result in the type the graph gives it.
///
/// What reads no value of the function (an index, a mask, a state of zeros) is known when the function is written: the
/// CPU computes it (`Node.evaluated`), an operation that takes it as such reads it so (the indices of `index_select`, the
/// mask of `masked_fill`), one that reads it as a tensor reads a constant of the function, a splat where every element
/// is the same. A tensor whose places along an axis `select_scatter` replaces one by one is written whole only where
/// read: the places put together once, never a copy a place.
struct TracedWriter {
    var m: Aicode.Module
    var b: Aicode.Block { m.body }
    let sizes: [String: Int]
    var env: [String: Int]
    let alias: [String: String]
    let lowRank: [String: (down: Int, up: Int, bands: Int)]
    /// The weights whose low-rank path a product read (`lowRank`).
    var adapted: Set<String> = []
    /// The products on int8 codes, by the weight's graph name: their scales' argument, whether rotated.
    let codes: [String: (scale: Int, rotated: Bool)]
    /// How a product of one row is written on codes carrying ConvRot's rotation.
    let oneRow: OneRowProduct
    let what: String
    /// The values known when the function is written, by name.
    var known: [String: HostTensor]
    /// The tensors `select_scatter` made, not yet written: the axis, the shape, the element, each place along the axis
    /// (a value and its index along the axis; nil, a value of no such axis, the place whole).
    var scattered: [String: Scattered] = [:]
    var constants = Aicode.ScalingConstants()
    var attentions = 0
    /// The causal masks written, by their rows: −10⁴ past each row's own position, as the module's constant.
    var causal: [Int: Int] = [:]
    /// The module's constants of known values, by what they hold; the inverses of a unit lower triangular system, by
    /// the system.
    var tables: [String: Int] = [:]
    var inverses: [Int: Int] = [:]
    /// The values a zero padding made before the frames of one (`[N, C, 1, H, W]` padded on its third axis alone): the
    /// value padded, the frames put before it, the padded value's shape and element. A convolution reads of it its
    /// kernel's one slice that meets the frame; the padded value is written only where something else reads it
    /// (`materialized`): kept unread in a function, Core AI held it all the same.
    var framed: [String: (source: Int, before: Int, shape: [Int], element: Aicode.Element)] = [:]
    /// The kernels held at their last slice (`GraphTraced.sliced`), by the graph's names; those a one-frame convolution
    /// read at its last slice (`lastSliced`).
    let presliced: Set<String>
    var lastSliced: Set<String> = []

    struct Scattered {
        let axis: Int, shape: [Int], element: Aicode.Element
        var places: [(value: String, index: Int?)]
    }

    init(m: Aicode.Module, sizes: [String: Int], env: [String: Int], alias: [String: String], lowRank: [String: (down: Int, up: Int, bands: Int)],
         codes: [String: (scale: Int, rotated: Bool)], what: String, known: [String: HostTensor], presliced: Set<String> = [],
         oneRow: OneRowProduct = .int8) {
        (self.m, self.sizes, self.env, self.alias, self.lowRank, self.codes, self.what, self.known) = (m, sizes, env, alias, lowRank, codes, what, known)
        (self.presliced, self.oneRow) = (presliced, oneRow)
    }

    func resolved(_ v: String) -> String { alias[v].map(resolved) ?? v }

    func value(_ a: NeutralGraph.Argument) throws -> Int {
        guard let v = a.named, let x = env[v] ?? alias[v].flatMap({ env[$0] }) else { throw Failure("\(what): \(a), no value") }
        return x
    }

    func shape(_ x: Int) -> [Int] { Aicode.shape(b.types[x]).shape }
    func element(_ x: Int) -> Aicode.Element { Aicode.shape(b.types[x]).element }

    /// **Value `v` as a tensor of the function**: computed, or a known one's constant, or a scattered one put together.
    mutating func materialized(_ v: String) throws -> Int {
        if let x = env[v] ?? alias[v].flatMap({ env[$0] }) { return x }
        let r = resolved(v)
        if let t = known[r] {
            guard t.imaginary == nil else { throw Failure("\(what): \(v), a complex value read by a function") }
            let x = try constant(t.real, t.shape, try GraphTraced.element(t.element))
            env[r] = x
            return x
        }
        if let f = framed[r] {
            var s = f.shape
            s[2] = f.before
            let x = b.concat([try splat(0, s, f.element), f.source], axis: 2)
            env[r] = x
            return x
        }
        guard let s = scattered[r] else { throw Failure("\(what): \(v), no value") }
        // Each run of places of one value at consecutive indices a slice of it, a whole place its value given the axis.
        var parts: [Int] = [], k = 0
        while k < s.places.count {
            let (name, index) = s.places[k]
            var x = try materialized(name)
            if let i = index {
                var end = k + 1
                while end < s.places.count, s.places[end].value == name, s.places[end].index == i + end - k { end += 1 }
                x = b.slice(x, axis: s.axis, start: i, size: end - k)
                k = end
            } else {
                var lifted = shape(x)
                lifted.insert(1, at: s.axis)
                x = b.reshape(x, lifted)
                k += 1
            }
            parts.append(b.castUnlessSame(x, to: s.element))
        }
        let x = parts.count == 1 ? parts[0] : b.concat(parts, axis: s.axis)
        env[r] = x
        return x
    }

    /// **A constant of `values`** of `shape` in `e`, each rounded once to it: a splat where they are all the same.
    mutating func constant(_ values: [Double], _ shape: [Int], _ e: Aicode.Element) throws -> Int {
        let count = shape.reduce(1, *)
        if count > 0, values.allSatisfy({ $0 == values[0] }) { return try splat(values[0], shape, e) }
        var bytes = [UInt8](repeating: 0, count: e.bytes(count))
        try bytes.withUnsafeMutableBytes { try GraphTraced.write(values, e, into: $0.baseAddress!) }
        let key = "known\(tables.count)"
        let x = m.constant(key, bytes, Aicode.tensor(shape, e))
        tables[key] = x
        return x
    }

    /// `x` repeated over `shape`, in `e`.
    func splat(_ x: Double, _ shape: [Int], _ e: Aicode.Element) throws -> Int {
        var bytes = [UInt8](repeating: 0, count: e.size)
        try bytes.withUnsafeMutableBytes { try GraphTraced.write([x], e, into: $0.baseAddress!) }
        return b.constant(Aicode.dense(bytes, splat: true), Aicode.tensor(shape, e))
    }

    /// A constant `[n, n]` in `e`, 1 where `f(row, column)`, 0 elsewhere, written once.
    mutating func mask(_ name: String, _ n: Int, _ e: Aicode.Element, _ f: (Int, Int) -> Bool) throws -> Int {
        let key = "\(name)\(n)\(e)"
        if let x = tables[key] { return x }
        let x = try constant((0..<(n * n)).map { f($0 / n, $0 % n) ? 1 : 0 }, [n, n], e)
        tables[key] = x
        return x
    }

    /// `x` broadcast to `shape` (numpy's rule, its axes aligned to the right): plus zeros of that shape.
    func broadcast(_ x: Int, to out: [Int]) throws -> Int {
        let s = shape(x)
        if s == out { return x }
        let lifted = b.reshape(x, [Int](repeating: 1, count: out.count - s.count) + s)
        return b.binary(.add, lifted, try splat(0, out, element(x)))
    }

    /// `(I + strictly lower part of a)⁻¹` over a's last two axes, in a's element: by doubling blocks, X exact on
    /// diagonal blocks of s, then of 2s — `[[A, 0], [C, D]]⁻¹` is `[[A⁻¹, 0], [−D⁻¹ C A⁻¹, D⁻¹]]`, that is X − X C̃ X with
    /// C̃ the lower-left blocks of the strictly lower part alone; every intermediate is an entry of a true inverse. The
    /// series `(I − L)(I + L²)(I + L⁴)…` is the same matrix on paper and is not it in f32: on a gated delta rule's chunk of
    /// 64 its powers grow and cancel (one layer off by 0.38, an `inf` five layers on). nil, a side of one.
    mutating func unitLowerInverse(_ a: Int) throws -> Int? {
        if let x = inverses[a] { return x }
        let s = shape(a), n = s[s.count - 1], e = element(a)
        guard n > 1 else { return nil }
        let below = try mask("below", n, e) { i, j in j < i }, identity = try mask("identity", n, e) { i, j in i == j }
        let lower = b.binary(.mul, a, below)
        func product(_ x: Int, _ y: Int) -> Int { b.matmul(x, y, result: Aicode.tensor(shape(x), e)) }
        var inverse: Int?, side = 1
        while side < n {
            let h = side
            let c = b.binary(.mul, lower, try mask("level\(h)-", n, e) { i, j in i / (2 * h) == j / (2 * h) && i % (2 * h) >= h && j % (2 * h) < h })
            inverse = inverse.map { x in b.binary(.sub, x, product(product(x, c), x)) } ?? b.binary(.sub, identity, c)
            side *= 2
        }
        inverses[a] = inverse!
        return inverse!
    }

    /// **A transposed convolution, 1-D, by phases** (Core AI has none): output `m = j·s + q` of phase q reads input `j − d`
    /// through tap `d·s + q + p` of the kernel, for each d whose tap lies in it. Each phase is then a convolution of the
    /// input padded with zeros by the extent of those d, its kernel laid `[O·s, C/g, taps]` (tap u of phase q the kernel's
    /// `(dmax − u)·s + q + p`, zero past it), all phases one convolution of `O·s` channels; the phases interleaved, cut
    /// to the traced length (its output padding included), the bias added after. `x` `[N, C, L]`, `w` `[C, O/g, k]`.
    func transposed(_ x: Int, _ w: Int, bias: Int?, stride: [Int], padding: [Int], dilation: [Int], groups g: Int, out: [Int],
                    e: Aicode.Element, refuse: (String) -> Failure) throws -> Int {
        let xs = shape(x), ws = shape(w)
        guard xs.count == 3, ws.count == 3, stride.count == 1, padding.count == 1, dilation == [1], ws[0] == xs[1] else {
            throw refuse("a transposed convolution other than 1-D without dilation")
        }
        let (n, c, l) = (xs[0], xs[1], xs[2]), (og, k, s, p) = (ws[1], ws[2], stride[0], padding[0]), o = og * g, length = out[2]
        let reach = (-(k + s)...(k + s)).filter { d in (0..<s).contains { q in (0..<k).contains(d * s + q + p) } }
        guard let low = reach.first, let high = reach.last, high >= 0, out == [n, o, length] else { throw refuse("a transposed convolution to \(out)") }
        let taps = high - low + 1, j = (length + s - 1) / s, right = j - l - low
        // The input padded: `high` zeros before, `right` after (a negative `right`: the convolution's last outputs cut).
        var parts = [x]
        if high > 0 { parts.insert(try splat(0, [n, c, high], e), at: 0) }
        if right > 0 { parts.append(try splat(0, [n, c, right], e)) }
        let padded = parts.count == 1 ? x : b.concat(parts, axis: 2)
        let zero = try splat(0, [c, og, 1], e)
        let phases = (0..<s).map { q in
            b.reshape(b.concat((0..<taps).map { u in
                let t = (high - u) * s + q + p
                return (0..<k).contains(t) ? b.slice(w, axis: 2, start: t, size: 1) : zero
            }, axis: 2), [c, og, 1, taps])
        }
        // `[g, C/g, O/g, s, taps]` to `[g, O/g, s, C/g, taps]`: a reshape where only axes of one move (a depthwise kernel).
        let laid = b.reshape(b.concat(phases, axis: 2), [g, c / g, og, s, taps]), order = [0, 2, 3, 1, 4], sizes = [g, c / g, og, s, taps]
        let moved = order.filter { sizes[$0] != 1 }
        let kernel = b.reshape(moved == moved.sorted() ? laid : b.transpose(laid, order), [o * s, c / g, taps])
        let count = l + max(right, 0) + low
        var y = b.convolution(padded, kernel, stride: [1], padding: [0], dilation: [1], groups: g, result: Aicode.tensor([n, o * s, count], e))
        if count != j { y = b.slice(y, axis: 2, start: 0, size: j) }
        y = b.reshape(b.transpose(b.reshape(y, [n, o, s, j]), [0, 1, 3, 2]), [n, o, j * s])
        if j * s != length { y = b.slice(y, axis: 2, start: 0, size: length) }
        if let bias { y = b.binary(.add, y, b.reshape(bias, [1, o, 1])) }
        return y
    }

    mutating func write(_ n: NeutralGraph.Node) throws {
        func refuse(_ why: String = "no operation the traced path writes") -> Failure { Failure("\(what): \(n.name), \(n.op): \(why)") }
        let a = n.args
        let read = n.operands.map(resolved)
        // Known operands alone: the CPU's, where it computes the operation.
        if read.allSatisfy({ known[$0] != nil }), let x = try n.evaluated(known, sizes: sizes) {
            known[n.name] = x
            return
        }
        // The operands read as tensors written; those read as known values, or written later, left.
        let deferred: Set<Int> = switch n.op {
        case "copy.default", "getitem": [0]
        case "select_scatter.default": [0, 1]
        case "index_select.default": [2]
        case "masked_fill.Scalar": [1]
        case "convolution.default": a[0].named.map(resolved).flatMap { framed[$0] } != nil ? [0] : []
        default: []
        }
        for (k, arg) in a.enumerated() where !deferred.contains(k) { for v in arg.operands { _ = try materialized(v) } }
        for arg in n.kwargs.values { for v in arg.operands { _ = try materialized(v) } }

        func int(_ arg: NeutralGraph.Argument) throws -> Int {
            guard let i = try arg.int(sizes) else { throw refuse("\(arg), no integer") }
            return i
        }
        func number(_ arg: NeutralGraph.Argument) throws -> Double {
            guard let x = try arg.number(sizes) else { throw refuse("\(arg), no number") }
            return x
        }
        /// The number argument `k` gives, `standard` where the trace leaves it out; one no number reads is refused, never
        /// taken for the standard.
        func number(_ k: Int, or standard: Double) throws -> Double {
            guard a.count > k, a[k] != .none else { return standard }
            return try number(a[k])
        }
        func ints(_ arg: NeutralGraph.Argument) throws -> [Int] {
            guard let xs = try arg.ints(sizes) else { throw refuse("\(arg), no list of integers") }
            return xs
        }
        func axis(_ arg: NeutralGraph.Argument, rank: Int) throws -> Int { let i = try int(arg); return i < 0 ? i + rank : i }

        // The operations of several results, and the one that takes a result of them.
        switch n.op {
        case "split_with_sizes.default", "split.Tensor":
            let v = try value(a[0]), s = shape(v), d = try axis(a.count > 2 ? a[2] : .int(0), rank: s.count)
            let parts: [Int]
            if n.op == "split.Tensor" {
                let size = try int(a[1])
                guard size > 0 else { throw refuse("parts of \(size)") }
                parts = stride(from: 0, to: s[d], by: size).map { min(size, s[d] - $0) }
            } else { parts = try ints(a[1]) }
            guard parts.reduce(0, +) == s[d] else { throw refuse("parts \(parts) of \(s[d])") }
            var start = 0
            for (k, size) in parts.enumerated() {
                env["\(n.name)#\(k)"] = b.slice(v, axis: d, start: start, size: size)
                start += size
            }
            return
        case "unbind.int":
            // Each index along the axis, the axis dropped.
            let v = try value(a[0]), s = shape(v), d = try axis(a.count > 1 ? a[1] : .int(0), rank: s.count)
            var rest = s
            rest.remove(at: d)
            for k in 0..<s[d] { env["\(n.name)#\(k)"] = b.reshape(b.slice(v, axis: d, start: k, size: 1), rest) }
            return
        case "getitem":
            guard let p = a[0].named, case .int(let k) = a[1], let y = env["\(resolved(p))#\(k)"] else { throw refuse("an item of no split") }
            env[n.name] = y
            return
        default: break
        }

        guard let t = n.tensor else { throw refuse("no tensor result") }
        let out = try t.shape(sizes), e = try GraphTraced.element(t.element)
        func x(_ k: Int) throws -> Int { try value(a[k]) }
        func at(_ k: Int) throws -> Int { b.castUnlessSame(try x(k), to: e) }
        /// A binary operation of two tensors, or of a tensor and a number (`alpha` times the second for `add`, `sub`).
        func binary(_ kind: Aicode.Binary) throws -> Int {
            if case .value = a[1] {
                var y = try at(1)
                if a.count > 2, case .float(let alpha) = a[2], alpha != 1 { y = b.scale("mul", y, alpha) }
                return b.binary(kind, try at(0), y)
            }
            let c: Double = switch a[1] {
            case .float(let f): f
            case .int(let i): Double(i)
            default: throw refuse("an operand \(a[1])")
            }
            return b.scale(kind.rawValue, try at(0), c)
        }

        var y: Int
        switch n.op {
        case "select_scatter.default":
            // Base's places along the axis, place k src's: written where read (`materialized`).
            guard let base = a[0].named.map(resolved), let src = a[1].named.map(resolved) else { throw refuse("a base or a source not a value") }
            let d = try axis(a[2], rank: out.count)
            var k = try int(a[3])
            if k < 0 { k += out[d] }
            var s = scattered[base].flatMap { $0.axis == d ? $0 : nil } ?? Scattered(axis: d, shape: out, element: e, places: (0..<out[d]).map { (base, $0) })
            guard s.shape == out else { throw refuse("a base of \(s.shape)") }
            s.places[k] = (src, nil)
            scattered[n.name] = Scattered(axis: d, shape: out, element: e, places: s.places)
            return
        case _ where GraphTraced.views.contains(n.op):
            let v = try x(0)
            y = shape(v) == out ? v : b.reshape(v, out)
        case "_to_copy.default": y = try x(0)
        case "expand.default": y = try broadcast(try x(0), to: out)
        case "copy.default":
            // `copy_(dst, src)` made functional: src broadcast to dst's shape, in dst's element.
            y = try broadcast(try at(1), to: out)
        case "exp.default": y = b.exp(try at(0))
        case "sin.default": y = b.primitive("sin", try at(0))
        case "reciprocal.default": y = b.scale("divide", try at(0), 1, scalarFirst: true)
        case "clamp.default":
            // Either bound may be absent.
            y = try at(0)
            if a.count > 1, a[1] != .none { y = b.scale("maximum", y, try number(a[1])) }
            if a.count > 2, a[2] != .none { y = b.scale("minimum", y, try number(a[2])) }
        case "softplus.default":
            // PyTorch's of beta 1 and threshold 20 (the identity past it): log(1 + exp(min(x, 20))) + max(x − 20, 0).
            let beta = a.count > 1 ? try number(a[1]) : 1, threshold = a.count > 2 ? try number(a[2]) : 20
            guard beta == 1, threshold == 20 else { throw refuse("a beta or a threshold") }
            let v = try at(0)
            y = b.binary(.add, b.primitive("log", b.scale("add", b.exp(b.scale("minimum", v, 20)), 1)), b.scale("maximum", b.scale("sub", v, 20), 0))
        case "bmm.default": y = b.matmul(try at(0), try at(1), result: Aicode.tensor(out, e))
        case "cumsum.default":
            // Along the axis moved last, times the matrix of ones on and above the diagonal (U[j, i] = j ≤ i).
            let v = try at(0), s = shape(v), d = try axis(a[1], rank: s.count), length = s[d]
            var order = Array(0..<s.count)
            order.remove(at: d)
            order.append(d)
            let moved = d == s.count - 1 ? v : b.transpose(v, order), ms = shape(moved), rows = ms.dropLast().reduce(1, *)
            let sums = b.matmul(b.reshape(moved, [rows, length]), try mask("onAndAbove", length, e) { i, j in i <= j }, result: Aicode.tensor([rows, length], e))
            y = b.reshape(sums, ms)
            if d != s.count - 1 { y = b.transpose(y, (0..<s.count).map { order.firstIndex(of: $0)! }) }
        case "masked_fill.Scalar":
            // A mask known: x plus the fill where masked (an infinite one), x times 0 plus it otherwise.
            guard let mv = a[1].named, let mask = known[resolved(mv)] else { throw refuse("a mask computed") }
            let v = try at(0), fill = try number(a[2])
            if mask.real.allSatisfy({ $0 == 0 }) { y = v; break }
            let put = try constant(mask.real.map { $0 != 0 ? fill : 0 }, mask.shape, e)
            y = fill.isInfinite ? b.binary(.add, v, put)
                : b.binary(.add, b.binary(.mul, v, try constant(mask.real.map { $0 != 0 ? 0 : 1 }, mask.shape, e)), put)
        case "index_select.default":
            // Indices known: each run of consecutive ones a slice.
            guard let iv = a[2].named, let index = known[resolved(iv)]?.ints else { throw refuse("indices computed") }
            let v = try at(0), s = shape(v), d = try axis(a[1], rank: s.count)
            var runs: [(start: Int, size: Int)] = []
            for i in index.map({ $0 < 0 ? $0 + s[d] : $0 }) {
                if let last = runs.last, last.start + last.size == i { runs[runs.count - 1].size += 1 } else { runs.append((i, 1)) }
            }
            let parts = runs.map { b.slice(v, axis: d, start: $0.start, size: $0.size) }
            y = runs.count == 1 && runs[0] == (0, s[d]) ? v : parts.count == 1 ? parts[0] : b.concat(parts, axis: d)
        case "constant_pad_nd.default":
            // Pairs (before, after) from the last axis back, each a splat of the value put on either side.
            let p = try ints(a[1]), fill = a.count > 2 ? try number(a[2]) : 0
            y = try at(0)
            if fill == 0, out.count == 5, shape(y)[2] == 1, p.count == 6, p[0] == 0, p[1] == 0, p[2] == 0, p[3] == 0, p[5] == 0, p[4] > 0 {
                framed[n.name] = (y, p[4], out, e)
                return
            }
            for k in 0..<(p.count / 2) {
                let d = out.count - 1 - k
                guard p[2 * k] >= 0, p[2 * k + 1] >= 0 else { throw refuse("a negative padding") }
                var parts = [y]
                for (side, size) in [(0, p[2 * k]), (1, p[2 * k + 1])] where size > 0 {
                    var s = shape(y)
                    s[d] = size
                    let z = try splat(fill, s, e)
                    if side == 0 { parts.insert(z, at: 0) } else { parts.append(z) }
                }
                if parts.count > 1 { y = b.concat(parts, axis: d) }
            }
        case "convolution.default":
            // One channel a group, along one axis, stride and dilation 1: x padded with zeros, each tap's shifted rows
            // times its column of the kernel, summed in f32 with the bias, rounded once.
            let input = a[0].named.map(resolved), framing = input.flatMap { framed[$0] }
            let w = try x(1), ws = shape(w), xs = try framing?.shape ?? shape(x(0))
            let groups = try int(a[8]), stride = try ints(a[3]), dilation = try ints(a[5])
            if a[6] == .bool(true) {
                y = try transposed(try at(0), w, bias: a[2] == .none ? nil : try at(2), stride: stride, padding: try ints(a[4]), dilation: dilation,
                                   groups: groups, out: out, e: e, refuse: refuse)
                break
            }
            if xs.count == 5, out[2] == 1 {
                // One frame through a kernel of several, zeros before it (a causal padding) or none: the frame meets the
                // kernel's slice at its padding alone, a 2-D convolution (`[O, I, 1, …]` against `[O, I, 3, …]`: a
                // third of the products, and none of the padded tensor written).
                let (frame, before) = try framing.map { ($0.source, $0.before) } ?? (x(0), 0)
                let kernel = a[1].named, held = kernel.map(presliced.contains) ?? false
                let k = held ? before + 1 : ws[2], fs = shape(frame), padding = try ints(a[4])
                if fs[2] == 1, padding[0] == 0, before < k {
                    let plane = b.reshape(b.castUnlessSame(frame, to: e), [fs[0], fs[1], fs[3], fs[4]])
                    if before == k - 1, let kernel { lastSliced.insert(kernel) }
                    let slice = held ? b.castUnlessSame(w, to: e)
                        : b.reshape(b.castUnlessSame(b.slice(w, axis: 2, start: before, size: 1), to: e), [ws[0], ws[1], ws[3], ws[4]])
                    y = b.convolution(plane, slice, stride: Array(stride.suffix(2)), padding: Array(padding.suffix(2)),
                                      dilation: Array(dilation.suffix(2)), groups: groups, result: Aicode.tensor([out[0], out[1], out[3], out[4]], e))
                    if a[2] != .none { y = b.binary(.add, y, b.reshape(b.castUnlessSame(try x(2), to: e), [1, ws[0], 1, 1])) }
                    y = b.reshape(y, out)
                    break
                }
            }
            let v = try input.map { try materialized($0) } ?? x(0)
            guard xs.count == 3, ws.count == 3, groups == xs[1], ws[0] == xs[1], ws[1] == 1, stride == [1], dilation == [1] else {
                // Any other: Core AI's, in the graph's type (`convolution`), the bias added after it.
                y = b.convolution(b.castUnlessSame(v, to: e), b.castUnlessSame(w, to: e), stride: stride, padding: try ints(a[4]),
                                  dilation: dilation, groups: groups, result: Aicode.tensor(out, e))
                if a[2] != .none {
                    y = b.binary(.add, y, b.reshape(b.castUnlessSame(try x(2), to: e), [1, ws[0]] + [Int](repeating: 1, count: xs.count - 2)))
                }
                break
            }
            let pad = try ints(a[4])[0], taps = ws[2], length = out[2]
            var padded = b.castUnlessSame(v, to: .f32)
            if pad > 0 { let z = try splat(0, [xs[0], xs[1], pad], .f32); padded = b.concat([z, padded, z], axis: 2) }
            let kernel = b.castUnlessSame(b.reshape(w, [1, xs[1], taps]), to: .f32)
            var sum: Int?
            for j in 0..<taps {
                let term = b.binary(.mul, b.slice(padded, axis: 2, start: j, size: length), b.slice(kernel, axis: 2, start: j, size: 1))
                sum = sum.map { b.binary(.add, $0, term) } ?? term
            }
            y = sum!
            if a[2] != .none { y = b.binary(.add, y, b.reshape(b.castUnlessSame(try x(2), to: .f32), [1, xs[1], 1])) }
        case "linalg_solve_triangular.default":
            // A unit lower triangular system on the left: its inverse (`unitLowerInverse`) times the right side, the
            // leading axes one batch.
            func flag(_ k: String) -> NeutralGraph.Argument? { n.kwargs[k] }
            for k in n.kwargs.keys where !["upper", "left", "unitriangular"].contains(k) { throw refuse(k) }
            guard flag("upper") == .bool(false), flag("unitriangular") == .bool(true), [nil, .bool(true)].contains(flag("left")) else {
                throw refuse("a system other than unit lower triangular on the left")
            }
            let system = try at(0), rhs = try at(1), s = shape(system), r = shape(rhs)
            let side = s[s.count - 1], batch = s.dropLast(2).reduce(1, *)
            guard r.dropLast(2).reduce(1, *) == batch, r[r.count - 2] == side else { throw refuse("\(s) against \(r)") }
            guard let inverse = try unitLowerInverse(b.reshape(system, [batch, side, side])) else { y = rhs; break }
            y = b.reshape(b.matmul(inverse, b.reshape(rhs, [batch, side, r[r.count - 1]]), result: Aicode.tensor([batch, side, r[r.count - 1]], e)), out)
        case "eq.Scalar":
            // In the operand's element, the number a constant of it.
            let v = try x(0)
            y = b.broadcasting("equal", v, try splat(try number(a[1]), [], element(v)), result: .bool)
        case "where.self":
            // The condition a bool of the function's, the choices in the result's element.
            guard element(try x(0)) == .bool else { throw refuse("a condition not a bool") }
            y = b.choice(try x(0), try at(1), try at(2))
        case "add.Tensor": y = try binary(.add)
        case "sub.Tensor": y = try binary(.sub)
        case "mul.Tensor": y = try binary(.mul)
        case "div.Tensor": y = try binary(.divide)
        case "sigmoid.default": y = b.sigmoid(try at(0))
        case "silu.default": y = b.silu(try at(0))
        case "tanh.default": y = b.tanh(try at(0))
        case "gelu.default":
            let approximate = if case .string(let s)? = n.kwargs["approximate"] { s } else { "none" }
            y = b.gelu(try at(0), tanh: approximate == "tanh")
        case "pow.Tensor_Scalar":
            let v = try at(0)
            guard case .int(2) = a[1] else {
                guard case .float(let c) = a[1] else { throw refuse("an exponent \(a[1])") }
                y = b.scale("pow", v, c)
                break
            }
            y = b.binary(.mul, v, v)
        case "mean.dim", "sum.dim_IntList":
            guard case .list(let axes) = a[1] else { throw refuse() }
            let v = try x(0), r = shape(v).count, along = try axes.map { try axis($0, rank: r) }
            y = n.op == "mean.dim" ? b.mean(v, axes: along) : b.sum(v, axes: along)
            y = b.reshape(b.castUnlessSame(y, to: e), out)
        case "rsqrt.default": y = b.rsqrt(try at(0))
        case "neg.default": y = b.scale("mul", try at(0), -1)
        case "slice.Tensor":
            let v = try at(0), s = shape(v), d = try axis(a[1], rank: s.count)
            func bound(_ k: Int, _ otherwise: Int) throws -> Int {
                guard a.count > k, a[k] != .none else { return otherwise }
                let i = try int(a[k])
                return min(max(i < 0 ? i + s[d] : i, 0), s[d])
            }
            let start = try bound(2, 0), end = max(try bound(3, s[d]), start)
            if a.count > 4, try int(a[4]) != 1 { throw refuse("a step") }
            y = b.slice(v, axis: d, start: start, size: end - start)
        case "select.int":
            let v = try at(0), s = shape(v), d = try axis(a[1], rank: s.count), i = try int(a[2])
            y = b.reshape(b.slice(v, axis: d, start: i < 0 ? i + s[d] : i, size: 1), out)
        case "cat.default":
            guard case .list(let xs) = a[0] else { throw refuse() }
            let vs = try xs.map { b.castUnlessSame(try value($0), to: e) }
            y = vs.count == 1 ? vs[0] : b.concat(vs, axis: try axis(a.count > 1 ? a[1] : .int(0), rank: out.count))
        case "stack.default":
            guard case .list(let xs) = a[0] else { throw refuse() }
            let d = try axis(a.count > 1 ? a[1] : .int(0), rank: out.count)
            let vs = try xs.map { v -> Int in
                let x = b.castUnlessSame(try value(v), to: e)
                var s = shape(x)
                s.insert(1, at: d)
                return b.reshape(x, s)
            }
            y = b.concat(vs, axis: d)
        case "permute.default":
            guard case .list(let p) = a[1] else { throw refuse() }
            let v = try x(0), s = shape(v), order = try p.map { try axis($0, rank: s.count) }
            // Moving axes of one alone (a norm per frame on one frame: `b c t h w → b t c h w`): the same values in the
            // same order, a reshape — a transpose is a copy.
            let moved = order.filter { s[$0] != 1 }
            y = moved == moved.sorted() ? b.reshape(v, order.map { s[$0] }) : b.transpose(v, order)
        case "transpose.int":
            let v = try x(0), r = shape(v).count
            var p = Array(0..<r)
            p.swapAt(try axis(a[1], rank: r), try axis(a[2], rank: r))
            y = b.transpose(v, p)
        case "rms_norm.default":
            // x · rsqrt(mean(x²) + eps) over the last axes `normalized_shape` names, times the weight if any.
            guard case .list(let normalized) = a[1] else { throw refuse() }
            let v = try at(0), r = shape(v).count
            let eps = try number(3, or: e == .f32 ? Double(Float.ulpOfOne) : 0.0078125)
            y = b.rmsNorm(v, axes: Array((r - normalized.count)..<r), eps: eps)
            if a.count > 2, a[2] != .none { y = b.binary(.mul, y, try at(2)) }
        case "group_norm.default":
            // (x − mean) · rsqrt(var + eps) over each group of channels with all that follows them, the statistics in
            // f32; times the weight, plus the bias, by channel.
            let v = try at(0), s = shape(v), groups = try int(a[1])
            let eps = try number(4, or: 1e-5)
            let grouped = b.reshape(v, [s[0], groups, s.dropFirst().reduce(1, *) / groups])
            y = b.reshape(b.layerNorm(grouped, axes: [2], epsilon: b.scalar(eps, .f32)), s)
            let byChannel = [1, s[1]] + [Int](repeating: 1, count: s.count - 2)
            if a.count > 2, a[2] != .none { y = b.binary(.mul, y, b.reshape(try at(2), byChannel)) }
            if a.count > 3, a[3] != .none { y = b.binary(.add, y, b.reshape(try at(3), byChannel)) }
        case "reflection_pad1d.default", "reflection_pad2d.default", "reflection_pad3d.default":
            // Pairs (before, after) from the last axis back, each side the values next to the edge in mirror, the edge
            // itself not repeated.
            let p = try ints(a[1])
            y = try at(0)
            for k in 0..<(p.count / 2) {
                let d = out.count - 1 - k, length = shape(y)[d]
                guard p[2 * k] < length, p[2 * k + 1] < length, p[2 * k] >= 0, p[2 * k + 1] >= 0 else { throw refuse("a padding past the edge") }
                y = b.reflected(y, axis: d, before: p[2 * k], after: p[2 * k + 1])
            }
        case "replication_pad1d.default", "replication_pad2d.default", "replication_pad3d.default":
            // Pairs (before, after) from the last axis back, each side the edge value repeated.
            let p = try ints(a[1])
            y = try at(0)
            for k in 0..<(p.count / 2) {
                let d = out.count - 1 - k, length = shape(y)[d]
                guard p[2 * k] >= 0, p[2 * k + 1] >= 0 else { throw refuse("a negative padding") }
                var parts = [y]
                for (side, size) in [(0, p[2 * k]), (1, p[2 * k + 1])] where size > 0 {
                    var s = shape(y)
                    s[d] = size
                    let edge = try broadcast(b.slice(y, axis: d, start: side == 0 ? 0 : length - 1, size: 1), to: s)
                    if side == 0 { parts.insert(edge, at: 0) } else { parts.append(edge) }
                }
                if parts.count > 1 { y = b.concat(parts, axis: d) }
            }
        case "layer_norm.default":
            // (x − mean) · rsqrt(var + eps) over the last axes `normalized_shape` names, the statistics in f32; times the
            // weight, plus the bias, if any. The trace leaves out PyTorch's default eps, 1e-5.
            guard case .list(let normalized) = a[1] else { throw refuse() }
            let v = try at(0), r = shape(v).count
            let eps = try number(4, or: 1e-5)
            y = b.layerNorm(v, axes: Array((r - normalized.count)..<r), epsilon: b.scalar(eps, .f32))
            if a.count > 2, a[2] != .none { y = b.binary(.mul, y, try at(2)) }
            if a.count > 3, a[3] != .none { y = b.binary(.add, y, try at(3)) }
        case "linear.default":
            // x · Wᵀ over x's last axis, the leading axes as rows; the bias added after, the low-rank path beside.
            let v = try at(0), s = shape(v), rows = s.dropLast().reduce(1, *)
            if let wn = a[1].named, let c = codes[wn], c.rotated {
                // On codes carrying ConvRot's rotation: x `[1, rows, in]` rotated, int8 × int8 (`w8a8`), in x's type;
                // of one row, as this Mac computes it faster (`OneRowProduct`).
                let w = try x(1), ws = shape(w), (o, i) = (ws[1], ws[0] * ws[2])
                let x3 = b.reshape(v, [1, rows, i])
                var p = rows == 1 ? oneRow.written(b, b.rotation(x3), codes: w, scale: c.scale, constants: &constants)
                    : b.w8a8(b.rotation(x3), codes: w, scale: c.scale, constants: &constants)
                if a.count > 2, a[2] != .none { p = b.binary(.add, p, try at(2)) }
                y = b.reshape(p, Array(s.dropLast()) + [o])
                break
            }
            let w: Int
            if let wn = a[1].named, let c = codes[wn] {
                // On codes without it (SDNQ's): the weight its codes times their row's scale in f32, rounded once to the
                // graph's type (sdnq's `weight.to(scale.dtype).mul_(scale)`: the same exact value, the same rounding), its
                // pieces `[p, out, in/p]` put back to `[out, in]`; the product as on any weight. Unrotated, the activations'
                // outliers break int8: a 4 B encoder's last state in W8A8, 5.2e-1 from the float32 run (relative L2) where
                // W8A16 is 1.2e-2 (on the CPU); its publisher computes W8A16 (`use_quantized_matmul` false).
                let codes = try x(1), cs = shape(codes), (o, i) = (cs[1], cs[0] * cs[2])
                let scaled = b.binary(.mul, b.cast(codes, to: .f32), b.reshape(b.cast(c.scale, to: .f32), [1, o, 1]))
                w = b.reshape(b.transpose(b.castUnlessSame(scaled, to: e), [1, 0, 2]), [o, i])
            } else { w = try at(1) }
            let (o, i) = (shape(w)[0], shape(w)[1])
            let flat = s.count == 2 ? v : b.reshape(v, [rows, i])
            var p = b.matmul(flat, b.transpose(w, [1, 0]), result: Aicode.tensor([rows, o], e))
            if let wn = a[1].named, let l = lowRank[wn] {
                p = b.lowRank(p, flat, down: l.down, up: l.up, bands: l.bands)
                adapted.insert(wn)
            }
            if a.count > 2, a[2] != .none { p = b.binary(.add, p, try at(2)) }
            y = s.count == 2 ? p : b.reshape(p, Array(s.dropLast()) + [o])
        case "scaled_dot_product_attention.default":
            // q, k, v `[batch, heads, rows, dim]`; `is_causal`, the keys past each row's own masked; keys and values of fewer
            // heads (`enable_gqa`), each repeated over the next query heads (`repeat_interleave`) — or, under a given mask, its
            // query heads made rows of its own, the same products with nothing copied: a stateful step reads thousands of
            // held keys for one row, and their copies took it more than its attention (36 layers of 2 560 keys, 32 query heads
            // on 8: 35.7 ms repeated, 11.9 so, on the M5 Pro).
            func arg(_ k: Int, _ name: String) -> NeutralGraph.Argument { n.kwargs[name] ?? (a.count > k ? a[k] : .none) }
            guard [.none, .float(0), .int(0)].contains(arg(4, "dropout_p")) else { throw refuse("a dropout") }
            for k in n.kwargs.keys where !["scale", "is_causal", "enable_gqa", "attn_mask", "dropout_p"].contains(k) { throw refuse(k) }
            let causal = arg(5, "is_causal") == .bool(true)
            let q = try at(0), (heads, rows, dim) = (shape(q)[1], shape(q)[2], shape(q)[3])
            func repeated(_ kv: Int) -> Int {
                let s = shape(kv), g = heads / s[1]
                guard g > 1 else { return kv }
                let one = b.reshape(kv, [s[0], s[1], 1, s[2], s[3]])
                return b.reshape(b.concat(Array(repeating: one, count: g), axis: 2), [s[0], heads, s[2], s[3]])
            }
            let masked = arg(3, "attn_mask") != .none, kept = shape(try at(1))[1], group = masked ? heads / kept : 1
            let k = masked ? try at(1) : repeated(try at(1)), v = masked ? try at(2) : repeated(try at(2))
            let given = n.kwargs["scale"] ?? .none
            let scale = given == .none ? 1 / Double(dim).squareRoot() : try number(given)
            var ins = [group > 1 ? b.reshape(q, [shape(q)[0], kept, group * rows, dim]) : q, k, v]
            if masked {
                // An additive mask given (a stateful step's: the held keys past the count masked), one over the heads
                // `[1, 1, rows, keys]`, as the composite adds it `[rows, keys]`; its masking value the graph's (the
                // minimum of bf16 for the published ones: below any score, its exponential 0).
                guard !causal else { throw refuse("a mask given to a causal attention") }
                let mask = try value(arg(3, "attn_mask")), ms = shape(mask), keys = shape(k)[2]
                guard ms.count >= 2, ms.suffix(2) == [rows, keys], ms.dropLast(2).allSatisfy({ $0 == 1 }) else {
                    throw refuse("a mask \(ms) for \(rows) rows of \(keys) keys, its heads not one")
                }
                guard Aicode.shape(b.types[mask]).element != .bool else { throw refuse("a boolean mask") }
                let one = b.castUnlessSame(b.reshape(mask, [rows, keys]), to: Aicode.shape(b.types[q]).element)
                ins.append(group > 1 && rows > 1 ? b.concat(Array(repeating: one, count: group), axis: 0) : one)
            }
            if causal {
                guard shape(k)[2] == rows else { throw refuse("a causal attention of \(shape(k)[2]) keys for \(rows) rows") }
                if self.causal[rows] == nil {
                    let past = BFloat16Bits.rounded(-1e4)
                    var bits = [UInt16](repeating: 0, count: rows * rows)
                    for r in 0..<rows { for c in (r + 1)..<max(rows, r + 1) { bits[r * rows + c] = past } }
                    let element = Aicode.shape(b.types[q]).element
                    guard element == .bf16 else { throw refuse("a causal mask in \(element)") }
                    self.causal[rows] = m.constant("causal\(rows)", bits.withUnsafeBytes { Array($0) }, Aicode.tensor([rows, rows], .bf16))
                }
                ins.append(self.causal[rows]!)
            }
            attentions += 1
            y = b.attention(ins, scale: scale, symbol: "sdpa_\(attentions)")
            if group > 1 { y = b.reshape(y, [shape(q)[0], heads, rows, shape(v)[3]]) }
        default: throw refuse()
        }
        y = b.castUnlessSame(y, to: e)
        guard shape(y) == out else { throw refuse("written \(shape(y)), traced \(out)") }
        env[n.name] = y
    }
}
