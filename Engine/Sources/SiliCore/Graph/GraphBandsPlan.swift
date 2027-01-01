import Foundation

/// **A program of planes as a stage of bands** (`GraphBands` → `Bands`): each layer a step written in the flow's words
/// (`Bands.Function.flow`), its planes laid as the cut gives them, its weights residents of the arena by a recipe the
/// stage's arithmetic decides. Two layers of the same operations on weights of the same shapes are one function, their
/// weights by each layer's map.
///
///     the cut's operation          in a layer of bands                       in a layer whole
///     a window read                `window`, its rows each side kept          `window`, the plane's rows
///     a k×k at stride 1            its rows padded by the window, the mask    `convolution`, its own padding
///                                    on what it reads, its columns padded
///     a padding, a k×k at stride 2  the rows past the plane the mask's,        `padded`, `convolution`
///                                    the columns `padded`
///     ×k nearest                   on the window masked, its rows each side   `nearest`
///                                    ×k
///     GroupNorm                    on the statistics its plane carries         on the value whole
///     linear                       —                                          `products` of one input together,
///                                                                              their biases
///     attention                    —                                          `attention`
///     F.normalize, a gain, a bound  of each position: in either                  the same
///
/// A value of a layer of bands is carried with the rows each side of its band it still holds (`extent`): an operation
/// of a row on values of several extents reads them cut to the narrowest, a write cuts to the band.
///
/// **The weights' recipes**, by the stage's arithmetic (as `Block.recipe` decides a step's): a kernel as `Bands.kernel`
/// gives it, its target computed at load under the guard; a gain or a bias in f32; a product's weight `[in, out]` in f16
/// under the guard (its target, one for the products of one input), in bf16 its bias joined as its last rows
/// (`Recipe.bfloatBiased`), in f32 as it is.
extension GraphBands {
    /// The stage of bands at `positions` in `emission`: its plan, the plane the client writes, the plane it reads back,
    /// the residents its calls name.
    public struct Plan: @unchecked Sendable {
        public let bands: Bands
        public let input: Bands.Plane
        public let output: Bands.Plane
        public let residents: [Weights.Entry]
    }

    /// **The plan** (above).
    public func plan(positions: Int, emission: Aicode.Flow.Emission) -> Plan {
        var ends: (Bands.Plane, Bands.Plane)!
        var residents: [Weights.Entry] = []
        let bands = Bands.surveyed(positions: positions, emission: emission) { p in
            residents = []
            ends = lay(&p, emission: emission, residents: &residents)
        }
        return Plan(bands: bands, input: ends.0, output: ends.1, residents: residents)
    }

    /// Every layer laid on `p`, each plane released after its last reader.
    private func lay(_ p: inout Bands, emission: Aicode.Flow.Emission, residents: inout [Weights.Entry]) -> (Bands.Plane, Bands.Plane) {
        var planes: [String: Bands.Plane] = [:]
        func make(_ name: String, apart: Bool = false) -> Bands.Plane {
            let s = self.planes[name]!
            if apart || name == input { return p.plane(s[1], rows: s[2], width: s[3], element: .float32, factors: false, apart: apart) }
            return p.plane(s[1], rows: s[2], width: s[3], carry: statistics[name].map { [3, $0] } ?? [])
        }
        planes[input] = make(input)
        var last: [String: Int] = [:]
        for (i, l) in layers.enumerated() { for r in l.reads { last[r.plane] = i } }
        var known = Set<String>()
        for (i, l) in layers.enumerated() {
            for w in l.writes { planes[w] = make(w, apart: w == output) }
            let step = Step(l, emission: emission, weights: weights, lastStep: lastStep)
            let reads = l.reads.enumerated().map { k, r in
                Bands.Read("x\(k)", planes[r.plane]!, per: r.per, over: r.over, before: r.before, after: r.after, carry: r.statistics ? "x\(k)_stats" : nil)
            }
            let writes = l.writes.enumerated().map { k, w in Bands.Write("y\(k)", planes[w]!) }
            var map: [String: String] = [:]
            // A target after the weights it reads (`Recipe.target`).
            for (local, use) in step.weights.sorted(by: { ($0.value.key.isEmpty ? 1 : 0, $0.key) < ($1.value.key.isEmpty ? 1 : 0, $1.key) }) {
                map[local] = use.resident
                if !known.contains(use.resident) { known.insert(use.resident); residents.append((use.resident, use.key, use.recipe)) }
            }
            p.layer(step.function, reads: reads, writes: writes, weights: map, whole: l.whole)
            for r in l.reads where last[r.plane] == i && r.plane != output { p.release(planes[r.plane]!) }
        }
        return (planes[input]!, planes[output]!)
    }
}

/// **A layer as a step** (`GraphBands.plan`): its function, keyed by its operations on local names and its weights'
/// shapes, and each local weight's resident.
private struct Step {
    struct Use { let resident, key: String; let recipe: Recipe }
    let function: Bands.Function
    var weights: [String: Use] = [:]

    init(_ layer: GraphBands.Layer, emission: Aicode.Flow.Emission, weights shapes: [String: [Int]], lastStep: [String: Int]) {
        let guarded = emission.isGuarded
        let element: Aicode.Element = switch emission { case .plain(let e): e; case .guarded: .f16 }
        var local: [String: String] = [:], declared: [String: Aicode.Flow.Argument] = [:], uses: [String: Use] = [:]
        func name(_ key: String) -> String {
            if let n = local[key] { return n }
            let n = "w\(local.count)"
            local[key] = n
            return n
        }
        func vector(_ key: String) {
            let n = name(key)
            declared[n] = .weight(shape: shapes[key]!, element: .f32)
            uses[n] = Use(resident: key, key: key, recipe: .float)
        }
        // Each weight by its use: a kernel, a product's (its bias joined or apart), a vector.
        var products: [String: String?] = [:]
        for op in layer.ops {
            switch op.kind {
            case .convolution:
                let n = name(op.weights[0]), full = shapes[op.weights[0]]!
                let flat = Bands.flat(full, guarded ? .f16 : element)
                let e: Aicode.Element = guarded ? .f16 : element
                declared[n] = .kernel(full: full, given: flat, element: e)
                let recipe: Recipe
                if let axis = lastStep[op.weights[0]] {
                    recipe = guarded ? .halfLast(axis: axis) : e == .bf16 ? .bfloatLast(axis: axis) : .floatLast(axis: axis)
                } else {
                    recipe = guarded ? .half : e == .bf16 ? .bfloat16 : .float
                }
                uses[n] = Use(resident: op.weights[0], key: op.weights[0], recipe: recipe)
                if guarded {
                    let t = Aicode.Flow.target([n])
                    uses[t] = Use(resident: op.weights[0] + ".target", key: "", recipe: .target([op.weights[0]]))
                }
                if op.weights.count > 1 { vector(op.weights[1]) }
            case .groupNorm, .gained:
                op.weights.forEach(vector)
            case .linear:
                products[op.weights[0]] = op.weights.count > 1 ? op.weights[1] : nil
            default: break
            }
        }
        for (key, bias) in products.sorted(by: { $0.key < $1.key }) {
            let n = name(key), s = shapes[key]!, (inn, out) = (s[1], s[0])
            if guarded {
                declared[n] = .weight(shape: [inn, out], element: .f16)
                uses[n] = Use(resident: key + ".half", key: key, recipe: .halfTransposed)
                if let bias {
                    let b = name(bias)
                    declared[b] = .weight(shape: [out], element: .f16)
                    uses[b] = Use(resident: bias + ".half", key: bias, recipe: .half)
                }
            } else if element == .bf16, let bias {
                declared[n] = .weight(shape: [inn + 2, out], element: .bf16)
                uses[n] = Use(resident: key + ".biased", key: key, recipe: .bfloatBiased(bias))
                // Joined in its product's last rows: a local name, no argument of its own.
                _ = name(bias)
            } else {
                declared[n] = .weight(shape: [inn, out], element: element)
                uses[n] = Use(resident: key, key: key, recipe: element == .f32 ? .floatTransposed : .bfloatTransposed)
                if let bias { vector(bias) }
            }
        }
        // The products of one input share their target (guarded): named by their local names together.
        let groups = Self.groups(layer.ops)
        if guarded {
            for g in groups {
                let names = g.map { name(layer.ops[$0].weights[0]) }
                let keys = g.map { layer.ops[$0].weights[0] }
                uses[Aicode.Flow.target(names)] = Use(resident: keys.joined(separator: "+") + ".target", key: "", recipe: .target(keys.map { $0 + ".half" }))
            }
        }
        weights = uses

        let signature = Self.signature(layer, local: local, shapes: shapes)
        let body = Body(layer: layer, local: local, groups: groups)
        function = .flow("planes-" + Block.digest(Data(signature.utf8)), weights: declared) { f in try body.write(f) }
    }

    /// The linears of one input, by their indices in the layer, in order of their first.
    static func groups(_ ops: [GraphBands.Op]) -> [[Int]] {
        var by: [String: [Int]] = [:], order: [String] = []
        for (i, op) in ops.enumerated() where op.kind == .linear {
            if by[op.args[0]] == nil { order.append(op.args[0]) }
            by[op.args[0], default: []].append(i)
        }
        return order.map { by[$0]! }
    }

    /// What tells a layer's function apart: its reads, its operations on local names, its weights' shapes, its writes.
    static func signature(_ layer: GraphBands.Layer, local: [String: String], shapes: [String: [Int]]) -> String {
        var names: [String: String] = [:]
        for (k, r) in layer.reads.enumerated() { names[r.plane] = "x\(k)" }
        var lines = [layer.whole ? "whole" : "bands"]
        lines += layer.reads.enumerated().map { k, r in "x\(k) per \(r.per) over \(r.over) \(r.before) \(r.after) \(r.statistics)" }
        for (i, op) in layer.ops.enumerated() {
            names[op.value] = "v\(i)"
            let args = op.args.map { names[$0]! } + op.weights.map { "\(local[$0] ?? "joined")\(shapes[$0]!)" }
            // A band's shapes without the plane's rows: the function is the same at every height (its band in its geometry).
            let shape = layer.whole ? op.shape.map(String.init) : op.shape.enumerated().map { $0.offset == 2 ? "rows" : "\($0.element)" }
            lines.append("v\(i) = \(op.kind)(\(args.joined(separator: ", "))) \(shape) \(op.rows)")
        }
        lines += layer.writes.enumerated().map { k, w in "y\(k) = \(names[w]!)" }
        return lines.joined(separator: "\n")
    }
}

/// **A layer's body in the flow's words** (`Step`): run once a geometry, twice a module (`Aicode.Flow.module`).
private struct Body: @unchecked Sendable {
    let layer: GraphBands.Layer
    let local: [String: String]
    let groups: [[Int]]

    func write(_ f: Aicode.Flow) throws {
        typealias Value = Aicode.Flow.Value
        // Each value, the rows each side of its band it holds, whether its rows past the plane are zeros, and the window
        // whose mask is its.
        var values: [String: Value] = [:], extent: [String: (Int, Int)] = [:], masked: [String: Bool] = [:], window: [String: String] = [:]
        for (k, r) in layer.reads.enumerated() {
            values[r.plane] = f.window("x\(k)")
            extent[r.plane] = layer.whole ? (0, 0) : (r.before ? 1 : 0, r.after ? 1 : 0)
            masked[r.plane] = false
            window[r.plane] = "x\(k)"
        }
        func refuse(_ op: GraphBands.Op, _ why: String) -> Failure { Failure("\(op.value) (\(op.kind)): \(why)") }
        /// `v` cut to `e` rows each side of its band.
        func cut(_ v: String, to e: (Int, Int)) -> Value {
            let have = extent[v]!
            guard have != e else { return values[v]! }
            let rows = f.shape(values[v]!)[2]
            return f.slice(values[v]!, axis: 2, start: have.0 - e.0, size: rows - (have.0 - e.0) - (have.1 - e.1))
        }
        // Each window's mask (`[1, 1, rows + halo, 1]`) and the rows each side of the band it covers, by its key: a read's,
        // or an ×k's, the mask it read repeated k times along the rows.
        var masks: [String: (Value, (Int, Int))] = [:]
        func mask(_ key: String) -> (Value, (Int, Int)) {
            if let m = masks[key] { return m }
            let r = layer.reads[Int(key.dropFirst())!]
            let m = (f.mask(key), (r.before ? 1 : 0, r.after ? 1 : 0))
            masks[key] = m
            return m
        }
        /// `v`'s window's mask cut to the rows each side of its band it holds.
        func maskOf(_ v: String) -> Value {
            let (m, have) = mask(window[v]!), e = extent[v]!
            guard have != e else { return m }
            let rows = f.shape(m)[2]
            return f.slice(m, axis: 2, start: have.0 - e.0, size: rows - (have.0 - e.0) - (have.1 - e.1))
        }
        /// `v` with its rows past the plane zeroed, where it holds rows past its band and they are not zeros yet.
        func zeroed(_ v: String) -> Value {
            guard !layer.whole, extent[v]! != (0, 0), masked[v] != true, window[v] != nil else { return values[v]! }
            // The mask's 0 and 1 keep the value's bound.
            return f.mul(values[v]!, maskOf(v)).bounded(by: values[v]!.top)
        }
        var products: [Int: Value] = [:]
        for (i, op) in layer.ops.enumerated() {
            let a = op.args
            var e = a.isEmpty ? (0, 0) : a.map { extent[$0]! }.reduce((Int.max, Int.max)) { (min($0.0, $1.0), min($0.1, $1.1)) }
            func operand(_ k: Int) -> Value { cut(a[k], to: e) }
            var isMasked = false
            let y: Value
            switch op.kind {
            case .convolution(_, let stride, let padding):
                let kernel = local[op.weights[0]]!, bias = op.weights.count > 1 ? local[op.weights[1]] : nil
                if layer.whole {
                    y = f.convolution(values[a[0]]!, kernel, bias: bias, padding: padding, stride: stride)
                } else {
                    let x = zeroed(a[0])
                    y = f.convolution(x, kernel, bias: bias, padding: [0, padding[1]], stride: stride)
                    let t = extent[a[0]]!
                    e = stride == 1 ? (t.0 - padding[0], t.1 - padding[0]) : (0, 0)
                }
            case .padded(let rows, let columns):
                if layer.whole {
                    y = f.padded(values[a[0]]!, rows: rows, columns: columns)
                } else {
                    y = f.padded(zeroed(a[0]), rows: [0, 0], columns: columns)
                    isMasked = true
                }
            case .nearest(let k):
                y = f.nearest(zeroed(a[0]), k)
                e = (e.0 * k, e.1 * k)
                isMasked = true
            case .moved(let m):
                let (up, down) = (m.to[0] / m.from[0], m.from[0] / m.to[0])
                if layer.whole {
                    y = try f.moved(values[a[0]]!, m)
                } else if down > 1 {
                    // Fewer rows: a band's own, the rows each side no further operation of the layer reads (`BandCutter`).
                    guard down * m.to[0] == m.from[0] else { throw refuse(op, "rows \(m.from[0]) to \(m.to[0])") }
                    y = try f.moved(cut(a[0], to: (0, 0)), m)
                    e = (0, 0)
                } else {
                    guard up * m.from[0] == m.to[0] else { throw refuse(op, "rows \(m.from[0]) to \(m.to[0])") }
                    let t = extent[a[0]]!
                    y = try f.moved(zeroed(a[0]), m)
                    e = (t.0 * up, t.1 * up)
                    isMasked = true
                }
            case .groupNorm(let groups, let eps):
                let gain = op.weights.count > 0 ? local[op.weights[0]] : nil, bias = op.weights.count > 1 ? local[op.weights[1]] : nil
                if let r = layer.reads.firstIndex(where: { $0.plane == a[0] && $0.statistics }), !layer.whole {
                    y = f.groupNorm(values[a[0]]!, statistics: "x\(r)", groups: groups, eps: eps, gain: gain, bias: bias)
                } else {
                    guard layer.whole else { throw refuse(op, "a GroupNorm of a band on no plane that carries its statistics") }
                    y = f.groupNorm(values[a[0]]!, groups: groups, eps: eps, gain: gain, bias: bias)
                }
            case .linear:
                if products[i] == nil {
                    guard let g = groups.first(where: { $0.contains(i) }) else { throw refuse(op, "no group") }
                    let names = g.map { local[layer.ops[$0].weights[0]]! }
                    let biases = g.map { layer.ops[$0].weights.count > 1 ? local[layer.ops[$0].weights[1]] : nil }
                    for (j, v) in zip(g, f.products(values[a[0]]!, names, biases: biases)) { products[j] = v }
                }
                y = products[i]!
            case .attention(let scale):
                let q = values[a[0]]!
                y = f.attention(q, values[a[1]]!, values[a[2]]!, scale: scale ?? 1 / Double(f.shape(q).last!).squareRoot(), symbol: "sdpa_planes")
            case .gained:
                let c = op.shape[1], x = operand(0), gain = f.reshape(f.weight(local[op.weights[0]]!), [1, c, 1, 1])
                y = f.mul(x, gain).bounded(by: x.top.map { f.block.binary(.mul, $0, f.largest(gain)) })
            case .normalized(let eps): y = f.normalized(operand(0), eps: eps)
            case .clamped(let lo, let hi): y = f.clamped(operand(0), lo, hi)
            case .silu: y = f.silu(operand(0))
            case .add: y = f.add(operand(0), operand(1))
            case .mul: y = f.mul(operand(0), operand(1))
            case .scaled(let c): y = f.scaled(operand(0), by: c)
            case .reshape(let s): y = f.reshape(values[a[0]]!, s)
            case .transpose(let d0, let d1):
                var order = Array(0..<op.shape.count)
                order.swapAt(d0, d1)
                y = f.transpose(values[a[0]]!, order)
            case .slice(let axis, let start, let size):
                guard layer.whole || axis != 2 else { throw refuse(op, "a slice of a band's rows") }
                y = f.slice(operand(0), axis: axis, start: start, size: size)
            case .cast:
                throw refuse(op, "a cast, the emission's to say")
            }
            values[op.value] = y
            extent[op.value] = layer.whole ? (0, 0) : e
            masked[op.value] = isMasked
            window[op.value] = (a.first { extent[$0]! != (0, 0) } ?? a.first).flatMap { window[$0] }
            // An ×k's rows past the plane: its operand's, each k times — what reads it further in the layer zeroes by.
            let k: Int? = switch op.kind {
            case .nearest(let k): k
            case .moved(let m) where m.to[0] > m.from[0]: m.to[0] / m.from[0]
            default: nil
            }
            if let k, !layer.whole, extent[a[0]]! != (0, 0), window[a[0]] != nil {
                let m = f.slice(f.nearest(maskOf(a[0]), k), axis: 3, start: 0, size: 1), e = extent[a[0]]!
                masks[op.value] = (m, (e.0 * k, e.1 * k))
                window[op.value] = op.value
            }
        }
        for (k, w) in layer.writes.enumerated() { f.write("y\(k)", cut(w, to: (0, 0))) }
    }
}
