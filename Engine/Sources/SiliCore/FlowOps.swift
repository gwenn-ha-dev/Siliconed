import Foundation

/// **The operations of sense** a step is written in (`Aicode.Flow`), each emitted by its arithmetic. Where the guard
/// multiplies a value's factors out, how a product's input is brought under its target, which update the stream takes:
/// the emitter's rules, by kind of op (`Guard.swift`, `Neural.swift`, `NeuralForms.swift`, `NeuralResidual.swift`), never
/// the client's. An op that reads a true value (an attention, an activation not homogeneous, a reshape across the rows'
/// factor) multiplies the factors out itself.
extension Aicode.Flow {
    // MARK: - Elements

    /// **Back to the GPU's element** (the client's rounding, where its model's own arithmetic rounds): plain, `v` cast to
    /// `element`; guarded, a value wider than f16 cast to it, an f16 one as it is.
    public func rounded(_ v: Value) -> Value {
        Value(castUnlessSame(v.unit, to: element), factors: v.factors, bounded: v.bounded, under: v.under)
    }

    /// **Widened to f32** where the model computes in f32: plain, `v` cast; guarded, as it is (f16 under the guard).
    public func wide(_ v: Value) -> Value {
        emission.isGuarded ? v : Value(castUnlessSame(v.unit, to: .f32), bounded: v.bounded)
    }

    // MARK: - Arithmetic

    /// `a · b`: guarded, a kept value times a true one keeps its factors (b's elements in a's).
    public func mul(_ a: Value, _ b: Value) -> Value {
        if !a.isTrue && b.isTrue { return Value(block.binary(.mul, a.unit, castUnlessSame(b.unit, to: elementOf(a))), factors: a.factors) }
        if a.isTrue && !b.isTrue { return mul(b, a) }
        let (x, y) = (real(a), real(b))
        return Value(block.binary(.mul, x.unit, castUnlessSame(y.unit, to: elementOf(x))), bounded: x.bounded && y.bounded)
    }

    /// `a + b`, `a − b`, on true values.
    public func add(_ a: Value, _ b: Value) -> Value { binary(.add, a, b) }
    public func sub(_ a: Value, _ b: Value) -> Value { binary(.sub, a, b) }

    private func binary(_ kind: Aicode.Binary, _ a: Value, _ b: Value) -> Value {
        let (x, y) = (real(a), real(b))
        return Value(block.binary(kind, x.unit, castUnlessSame(y.unit, to: elementOf(x))), bounded: x.bounded && y.bounded)
    }

    /// `v · c`, a constant: its factors kept.
    public func scaled(_ v: Value, by c: Double) -> Value { Value(block.scale("mul", v.unit, c), factors: v.factors, bounded: v.bounded) }

    /// `v + c`, a constant, on its true value.
    public func shifted(_ v: Value, by c: Double) -> Value { let x = real(v); return Value(block.scale("add", x.unit, c), bounded: x.bounded) }

    /// **Zeros of `shape`** in the GPU's element, a true value: a padding a model appends (a channel, rows past its own).
    public func zeros(_ shape: [Int]) -> Value {
        Value(block.constant(Aicode.dense(Aicode.scalar(0, element), splat: true), Aicode.tensor(shape, element)), bounded: true)
    }

    // MARK: - Shapes (true values)

    public func reshape(_ v: Value, _ shape: [Int]) -> Value { let x = real(v); return Value(block.reshape(x.unit, shape), bounded: x.bounded) }
    public func transpose(_ v: Value, _ permutation: [Int]) -> Value { let x = real(v); return Value(block.transpose(x.unit, permutation), bounded: x.bounded) }
    /// **A slice of `v`**. Columns (the last axis) of a kept value keep its factors, each `[1, rows, 1]` every column's:
    /// the parts of a fused product (q, k, v of one qkv; the halves of one up_gate) read as the product is (a head's norm
    /// on the unit, eps over its factors); any other slice on the true value.
    public func slice(_ v: Value, axis: Int, start: Int, size: Int) -> Value {
        if !v.isTrue && axis == shape(v).count - 1 {
            return Value(block.slice(v.unit, axis: axis, start: start, size: size), factors: v.factors, bounded: v.bounded, under: v.under)
        }
        let x = real(v)
        return Value(block.slice(x.unit, axis: axis, start: start, size: size), bounded: x.bounded)
    }
    /// Row `[1, n]` of `v` repeated `count` times, `[count, n]` (a learned row on every padding row).
    public func repeated(_ v: Value, _ count: Int) -> Value { let x = real(v); return Value(block.repeated(x.unit, count), bounded: x.bounded) }
    public func concat(_ vs: [Value], axis: Int) -> Value {
        let xs = vs.map(real), e = elementOf(xs[0])
        return Value(block.concat(xs.map { castUnlessSame($0.unit, to: e) }, axis: axis), bounded: xs.allSatisfy(\.bounded))
    }

    // MARK: - Activations

    /// The exact GELU (erf): plain the primitive; guarded on the true value, exact past ±16 (`gelu16`).
    public func gelu(_ v: Value) -> Value {
        let x = real(v)
        return Value(emission.isGuarded ? block.gelu16(x.unit) : block.gelu(x.unit, tanh: false))
    }

    /// GELU's tanh form, on the true value (`identityPast16`).
    public func geluTanh(_ v: Value) -> Value { identityPast16(v) { block.gelu($0, tanh: true) } }

    public func sigmoid(_ v: Value) -> Value { Value(block.sigmoid(clipped(v, at: 16).unit), bounded: true) }
    public func tanh(_ v: Value) -> Value { Value(block.tanh(real(v).unit), bounded: true) }
    /// SiLU, on the true value (`identityPast16`).
    public func silu(_ v: Value) -> Value { identityPast16(v) { block.silu($0) } }

    /// **`activation` of v's true value, one that f16 reads as the identity past 16 and 0 below −16**: guarded, on the
    /// value clipped to ±16, the part above 16 added back; plain, as it is.
    private func identityPast16(_ v: Value, _ activation: (Int) -> Int) -> Value {
        let x = real(v)
        guard emission.isGuarded else { return Value(activation(x.unit)) }
        return Value(block.binary(.add, activation(clipped(x, at: 16).unit), block.scale("maximum", block.scale("sub", x.unit, 16), 0)))
    }

    /// **Guarded, v's true value clipped to ±`limit`**, where what reads it is flat in f16 past it (a logistic: sigmoid(16)
    /// is 1; a client's activation at its own bound), so that no exponential leaves its range and no inf reaches it; plain,
    /// as it is: the model's own arithmetic clips nothing.
    public func clipped(_ v: Value, at limit: Double) -> Value {
        guard emission.isGuarded else { return v }
        return Value(block.scale("minimum", block.scale("maximum", real(v).unit, -limit), limit))
    }

    /// **SwiGLU**: silu(gate) · up. Guarded, the two products of one input under the same factors F (`gatedSiLU16`):
    /// the product of their units, each brought under 2⁵, the sigmoid reading the true gate — under F, F, g₁, g₃, its
    /// unit under 2¹⁰ (`under`): the product after it rotates it as it is. A kept gate's factors folded by their
    /// exponents (`folded`), so that no partial product leaves f16 where the whole does not.
    public func swiGLU(gate: Value, up: Value) -> Value {
        guard emission.isGuarded else { return Value(block.binary(.mul, block.silu(gate.unit), up.unit)) }
        if gate.isTrue && up.isTrue {
            let (g, u) = (block.ranged16(gate.unit, under: 5), block.ranged16(up.unit, under: 5))
            return swiGLU(gate: Value(g.unit, factors: [g.factor]), up: Value(u.unit, factors: [u.factor]))
        }
        precondition(!gate.isTrue && !up.isTrue, "swiGLU: a kept value beside a true one")
        let (h, g1, g3) = block.gatedSiLU16(gate.unit, up.unit, factor: folded(gate.factors))
        return Value(h, factors: gate.factors + up.factors + [g1, g3], under: 10)
    }

    // MARK: - Norms

    /// A norm's gain: none, γ, or 1 + γ (each a weight `[n]`).
    public enum Gain: Sendable { case none, weight(String), onePlus(String) }

    /// `surface`: the gain read `[1, 1, n]`, as the ANE's functions read every row they broadcast.
    private func gained(_ n: Int, _ gain: Gain, surface: Bool = false) -> Int {
        let e = Aicode.shape(block.types[n]).element
        func read(_ g: String) -> Int {
            guard surface else { return weight(g).unit }
            let (shape, element, _) = weightArgument(g, .weight)
            return argument(g, Aicode.tensor([1, 1, shape.reduce(1, *)], element))
        }
        switch gain {
        case .none: return n
        case .weight(let g): return block.binary(.mul, n, castUnlessSame(read(g), to: e))
        case .onePlus(let g): return block.timesOnePlus(n, read(g))
        }
    }

    /// **LayerNorm without affine** over the last axis (statistics in f32), then `gain`. Plain: one rounding to x's
    /// element, then the gain in it. Guarded: the stream's (x̂, X) or a true value in f16, normalized by its peak
    /// (`layerNorm16`, which reads x̂ under 2¹⁴: a true value the activations size brought under it first, `ranged16`): a
    /// bounded true value, the gain read `[1, 1, n]`.
    public func layerNorm(_ x: Value, eps: Double, gain: Gain = .none) -> Value {
        guard emission.isGuarded else {
            let axis = shape(x).count - 1
            return Value(gained(block.layerNorm(x.unit, axes: [axis], epsilon: block.scalar(eps, .f32)), gain), bounded: true)
        }
        precondition(x.factors.count <= 1, "layerNorm: a value under \(x.factors.count) factors")
        let u = castUnlessSame(x.unit, to: .f16)
        let (unit, f) = !x.isTrue ? (u, x.factors[0]) : x.bounded ? (u, block.scalar(1, .f16)) : block.ranged16(u, under: 14)
        return Value(gained(block.layerNorm16(unit, f, eps: eps), gain, surface: true), bounded: true)
    }

    /// **RMS norm** over the last axis, then `gain`. Plain: statistics in f32, one rounding to x's element, then the
    /// gain in it. Guarded: x̂ by its peak, eps over every factor in turn (`norm`): a bounded true value in f16, the gain
    /// read `[1, 1, n]`.
    public func rmsNorm(_ x: Value, eps: Double, gain: Gain = .none) -> Value {
        guard emission.isGuarded else {
            return Value(gained(block.rmsNorm(x.unit, axes: [shape(x).count - 1], eps: eps), gain), bounded: true)
        }
        return Value(gained(block.norm(castUnlessSame(x.unit, to: .f16), eps: eps, factors: x.factors), gain, surface: true), bounded: true)
    }

    /// **A head's RMS norm** of `v` read as `[rows, heads, hd]`, then `gain`. Plain: in v's element (its statistics in
    /// f32, one rounding), the gain in it. Guarded: in f32, eps over the factors' square (`epsilon`), `[rows, heads, hd]`
    /// in f32 — what a rotation reads before its one rounding; `wide: false`, on the f16 unit as it is (its statistics in
    /// f32, eps over the factors' square in f32), the gain in f16.
    public func headNorm(_ v: Value, heads: Int, eps: Double, gain: Gain, wide: Bool = true) -> Value {
        // Rows of `heads · hd` (a product's, `[1, rows, heads · hd]`), or already split (`[1, rows, heads, hd]`): told by
        // the rank, never by a size (rows as many as the heads would read as split).
        let s = shape(v), split = s.count == 4
        precondition(split ? s[2] == heads : s.last! % heads == 0, "headNorm: \(s) is no rows of \(heads) heads")
        let hd = split ? s.last! : s.last! / heads, rows = s.reduce(1, *) / heads / hd
        guard emission.isGuarded, !v.isTrue else {
            let t = block.reshape(v.unit, [rows, heads, hd])
            return Value(gained(block.rmsNorm(t, axes: [2], eps: eps), gain), bounded: true)
        }
        let f = castUnlessSame(block.reshape(folded(v.factors), [rows, 1]), to: .f32)
        let e = block.reshape(block.epsilon(f, eps), [rows, 1, 1])
        let t = block.reshape(v.unit, [rows, heads, hd])
        let n = block.rmsNorm(wide ? castUnlessSame(t, to: .f32) : castUnlessSame(t, to: .f16), axes: [2], epsilon: e)
        return Value(gained(n, gain), bounded: true)
    }

    /// **A norm's modulation** `n · scale + shift` (either may be absent), on true values in n's element: bounded as n is,
    /// its scale and shift the conditioning's, not sized by the rows' activations.
    public func modulate(_ n: Value, scale: Value?, shift: Value?) -> Value {
        var y = real(n)
        if let scale { y = mul(y, scale) }
        if let shift { y = add(y, shift) }
        return Value(y.unit, bounded: n.bounded)
    }

    // MARK: - Products

    /// **The product of weight `name`** (`columns`: of those of its columns alone), its low-rank path beside it where the
    /// declaration holds one (`<name>_down`, `<name>_up`); `bias`: the weight added to it, as a linear layer adds its bias
    /// (`products`).
    public func product(_ x: Value, _ name: String, columns: Range<Int>? = nil, bias: String? = nil) -> Value {
        products(x, [name], columns: [columns], biases: [bias])[0]
    }

    /// **The products of `names` reading one input** (`columns`: each one's, or all of its columns; a name given once
    /// a part, for the parts of a fused weight). Plain: `x · W` in x's element, on W `[in, out]`, or `x · Wᵀ` on W laid
    /// `[out, in]`. Guarded: x's unit brought under the products' target (one for all: the smallest, `Recipe.target`, an
    /// argument `<names>_target`, each name once, the engine reads with the weights), rotated first on codes
    /// (`rotated16`), each product on its codes (q64 on the ANE's copy, int8 × int8 on the GPU's) or its f16 weight: its
    /// result under x's factors and the target's.
    ///
    /// **On codes, x's unit is brought under 2¹⁰ before its rotation unless the emitter knows it bounded** (`bounded`: a
    /// norm's output, modulated or not; `under` 10 at most: a SwiGLU's unit), so that the rotation, 16 times its input's largest at most, stays under 2¹⁴. A
    /// value the activations size (an activation's, an attention's, a value read from another step) may pass 2¹⁰: it is
    /// ranged first, a peak and a division more.
    ///
    /// **A bias** (`biases`: each product's, a weight `[out]`) is added as a linear layer adds it. Plain in bf16: inside
    /// the product's sum, the weight's last two rows of inputs (`Recipe.bfloatBiased`) against two columns of ones in x,
    /// one rounding — `nn.Linear` in bf16 adds its bias in the product's accumulator; the product rounded first and its
    /// bias added after, a client's one-row edge of two linear layers and a SiLU between them stood at 1.16 of its fp32
    /// reference on its worst channel against 0.66 so (03/12/2026 on the M5 Pro), a CPU's emulation of either giving the
    /// same figures. Core AI's product keeps its operands' element (a bf16 product with an f32 result is refused), and an
    /// f32 product would read a copy of the weight in f32 at every call. On codes and in f32, to the product's result in
    /// f32. Guarded: to the product's true value, in f16.
    public func products(_ x: Value, _ names: [String], columns: [Range<Int>?]? = nil, biases: [String?]? = nil) -> [Value] {
        let parts = columns ?? names.map { _ in nil }, biases = biases ?? names.map { _ in nil }
        precondition(zip(parts, biases).allSatisfy { $0 == nil || $1 == nil }, "\(names): a bias on a product's columns")
        guard emission.isGuarded else {
            return names.indices.map { Value(plainProduct(real(x).unit, names[$0], columns: parts[$0], bias: biases[$0])) }
        }
        let codes = names.map { weightArgument($0).element == .si8 }
        precondition(Set(codes).count == 1, "\(names): products of one input on codes and on floats")
        let weights: SharedWeights = codes[0] ? .codes : .half
        // One target for the products of one input: parts of one weight (`columns`) name it once.
        let distinct = names.reduce(into: [String]()) { if !$0.contains($1) { $0.append($1) } }
        let target = argument(Self.target(distinct), Aicode.tensor([1, 1, 1], .f16))
        let r = block.rotated16(castUnlessSame(x.unit, to: .f16), under: x.bounded || (x.under ?? .max) <= 10 ? nil : 10, target: target, of: weights)
        return names.indices.map { i in
            let y = Value(guardedProduct(r.unit, names[i], input: r.input, columns: parts[i]), factors: x.factors + [r.factor])
            return biases[i].map { add(y, weight($0)) } ?? y
        }
    }

    /// **The parts of one fused product** (`name`'s `columns`, a part each): plain, the product once and its result cut,
    /// as the model's own arithmetic slices it; guarded, a product a part on its columns (its weight, scales and low-rank
    /// `up` sliced in the function), under one target. The ANE's compiler refuses a product of 24 576 columns followed by
    /// its two halves (a fused SwiGLU input, 4 096 → 2 × 12 288): `ANECCompile() FAILED` at every load, the function
    /// falling back to the GPU without a word and the ANE's share computed at the GPU's pace; each half a product of its
    /// own compiles (20/11, the M1 Pro).
    public func parts(_ x: Value, _ name: String, _ columns: [Range<Int>]) -> [Value] {
        guard emission.isGuarded else {
            let y = product(x, name), axis = shape(y).count - 1
            return columns.map { slice(y, axis: axis, start: $0.lowerBound, size: $0.count) }
        }
        return products(x, columns.map { _ in name }, columns: columns)
    }

    /// The argument naming the target of the products `names` read their input under (`Recipe.target`).
    public static func target(_ names: [String]) -> String { names.joined(separator: "+") + "_target" }
    /// The products a target's argument names, or nil for another argument.
    public static func targeted(_ argument: String) -> [String]? {
        guard argument.hasSuffix("_target") else { return nil }
        return argument.dropLast("_target".count).split(separator: "+").map(String.init)
    }

    /// The columns of `t` along `axis` (its last, unless told).
    private func part(_ t: Int, _ columns: Range<Int>?, axis: Int? = nil) -> Int {
        guard let columns else { return t }
        return block.slice(t, axis: axis ?? Aicode.shape(block.types[t]).shape.count - 1, start: columns.lowerBound, size: columns.count)
    }

    /// The low-rank path's factors of product `name` (`[in, r]`, `[r, out / bands]`, `LowRank.Layout`), where the
    /// declaration holds them, written in the flow's element (`LowRank.write`): under the guard in f16, balanced so that
    /// `x · down` holds in f16, the path computed in f16; plain in bf16, the path computed in f32 (`Aicode.Block.lowRank`).
    /// Its bands told by the bytes the declaration gives each factor.
    private func lowRank(_ name: String, inn: Int, out: Int) -> (down: Int, up: Int, bands: Int)? {
        guard case .tensor(let bytes, let lies)? = context.argument(name + "_down", .read) else { return nil }
        precondition(lies == nil, "\(name): a low-rank path written in another format than the function's")
        let r = bytes / (inn * element.size)
        precondition(r > 0 && r * inn * element.size == bytes, "\(name)_down: \(bytes) bytes for \(inn) inputs")
        guard case .tensor(let upBytes, _)? = context.argument(name + "_up", .read) else { preconditionFailure("\(name)_up: not declared") }
        let n = upBytes / (r * element.size), bands = out / max(n, 1)
        precondition(n > 0 && n * r * element.size == upBytes && bands * n == out && r % bands == 0,
                     "\(name)_up: \(upBytes) bytes for a rank of \(r) over \(out) outputs")
        return (argument(name + "_down", Aicode.tensor([inn, r], element)), argument(name + "_up", Aicode.tensor([r, n], element)), bands)
    }

    /// **The change of `path` on the product's `columns`** (all when nil), x `[rows, in]`: dense, up's columns; in bands,
    /// the bands those columns cover — a part of a fused product is cut on its bands, never through one.
    private func lowRankChange(_ x: Int, _ path: (down: Int, up: Int, bands: Int), columns: Range<Int>?) -> Int {
        guard path.bands > 1 else { return block.lowRankChange(x, down: path.down, up: part(path.up, columns)) }
        guard let columns else { return block.lowRankChange(x, down: path.down, up: path.up, bands: path.bands) }
        let n = Aicode.shape(block.types[path.up]).shape[1], rb = Aicode.shape(block.types[path.down]).shape[1] / path.bands
        precondition(columns.lowerBound % n == 0 && columns.count % n == 0, "columns \(columns) through a low-rank band of \(n)")
        let (first, count) = (columns.lowerBound / n, columns.count / n)
        return block.lowRankChange(x, down: block.slice(path.down, axis: 1, start: first * rb, size: count * rb),
                                   up: block.slice(path.up, axis: 0, start: first * rb, size: count * rb), bands: count)
    }

    /// `bias` (`products`): in bf16 the weight's last two rows against two columns of ones, else added to the result in f32.
    /// **An f32 input** (`wide`: the model computes the product in f32): its float weight as the file keeps it, widened in
    /// the function, its bias added in f32.
    private func plainProduct(_ x: Int, _ name: String, columns: Range<Int>?, bias: String?) -> Int {
        let xe = Aicode.shape(block.types[x]).element, wide = xe == .f32
        let (shape, e, transposed) = weightArgument(name, wide ? .wide : bias.map { .biased($0) } ?? .product)
        let joined = !wide && bias != nil && e == .bf16 && !transposed
        func biased(_ y: Int) -> Int {
            guard let bias, !joined else { return y }
            return castUnlessSame(block.binary(.add, castUnlessSame(y, to: .f32), castUnlessSame(weight(bias).unit, to: .f32)), to: xe)
        }
        if e == .si8 { return biased(plainCodes(x, name, shape: shape, columns: columns)) }
        // The bias told laid in its product (`Block.told`), no argument of its own.
        if joined { _ = context.argument(bias!, .joined) }
        let (inn, out) = transposed ? (shape[1], shape[0]) : (joined ? shape[0] - 2 : shape[0], shape[1])
        // The weight read as it lies, `[in, out]` (or `[out, in]`): read `[1, in, out]` and reshaped inside the function,
        // every product of a transformer's block at 4096 rows of 2048 lost 3.0 % (643 ms a step of 28 blocks against 624,
        // `benchASecondFunctionByItsWeightsRead`, 01/12/2026 on the M5 Pro).
        let w = argument(name, Aicode.tensor(shape, e))
        let xs = Aicode.shape(block.types[x]).shape
        // The product of the rows read as a matrix `[rows, in]`, its low-rank path on the same, the product straight into
        // the path's sum: one product, with a path or without, and Core AI adds the change to the product's f32 result,
        // one rounding. On `[1, rows, in]` the path's reshapes around it changed the product's bits (a block's two
        // products followed by a norm and a SwiGLU, every factor zero against no factor: 31 808 and 342 250 values of
        // bf16 in 4 million, 28/11 on the M5 Pro); a reshape between the product and the sum rounds the product first (a
        // client's check under a low-rank path at 512², 28/11: its output 2.03e-2 of the fp32 reference against 1.72e-2).
        let rows = xs.dropLast().reduce(1, *), x2 = block.reshape(x, [rows, inn]), wx = castUnlessSame(w, to: xe)
        let n = columns?.count ?? out
        // A biased product's x and its two columns of ones, against the weight's last two rows.
        let ones = joined ? block.constant(Aicode.dense(Aicode.roundedScalar(1, xe), splat: true), Aicode.tensor([rows, 2], xe)) : 0
        var y = transposed ? block.linear(x2, part(wx, columns, axis: 0))
            : block.matmul(joined ? block.concat([x2, ones], axis: 1) : x2, part(wx, columns), result: Aicode.tensor([rows, n], xe))
        if let path = lowRank(name, inn: inn, out: out) { y = block.binary(.add, y, castUnlessSame(lowRankChange(x2, path, columns: columns), to: xe)) }
        return block.reshape(biased(y), Array(xs.dropLast()) + [n])
    }

    /// **A product on codes in the plain emission**: x in its element, rotated (ConvRot's Hadamard, `rotation`), times the
    /// codes by pieces `[p, out, in / p]` int8 × int8 (`w8a8`: x's peak and quantization in its element, the sums in f16,
    /// bounded by the codes alone — no guard), the result in x's element; its low-rank path on x as it came.
    private func plainCodes(_ x: Int, _ name: String, shape: [Int], columns: Range<Int>?) -> Int {
        let (inn, out) = (shape[0] * shape[2], shape[1])
        let w = argument(name, Aicode.tensor(shape, .si8)), s = argument(name + "_scale", Aicode.tensor([1, 1, out], .f16))
        let xs = Aicode.shape(block.types[x]).shape, rows = xs.dropLast().reduce(1, *)
        let x3 = block.reshape(x, [1, rows, inn])
        var y = block.w8a8(block.rotation(x3), codes: part(w, columns, axis: 1), scale: part(s, columns), constants: &constants)
        let n = columns?.count ?? out
        if let path = lowRank(name, inn: inn, out: out) {
            // The change added to the product as it comes (`guardedProduct`): every factor zero, the bits of no factor.
            let change = lowRankChange(block.reshape(x, [rows, inn]), path, columns: columns)
            y = block.binary(.add, y, castUnlessSame(block.reshape(change, [1, rows, n]), to: Aicode.shape(block.types[y]).element))
        }
        return block.reshape(y, Array(xs.dropLast()) + [n])
    }

    /// The guarded product of `name` on the unit x `[1, rows, in]`: its codes and scales
    /// (`[p, out, in / p]` on the GPU, the ANE's copy `[1, in, out]`) or its f16 weight `[1, in, out]`.
    private func guardedProduct(_ x: Int, _ name: String, input: Int, columns: Range<Int>?) -> Int {
        let (shape, e, transposed) = weightArgument(name)
        precondition(!transposed, "\(name): a weight laid [out, in] under the guard")
        let codes = e == .si8
        let (inn, out) = codes ? (shape[0] * shape[2], shape[1]) : (shape[0], shape[1])
        let y: Int
        if codes {
            let w = argument(name, Aicode.tensor(emission.neural ? [1, inn, out] : shape, .si8))
            let s = argument(name + "_scale", Aicode.tensor([1, 1, out], .f16))
            y = block.codes(x, part(w, columns, axis: emission.neural ? nil : 1), scale: part(s, columns), neural: emission.neural, constants: &constants)
        } else {
            precondition(e == .f16, "\(name): \(e) under the guard")
            y = block.product16(x, weight: part(argument(name, Aicode.tensor([1, inn, out], .f16)), columns))
        }
        guard let path = lowRank(name, inn: inn, out: out) else { return y }
        // The change reshaped to the product's shape and added to it as it comes: a reshape of the product between it and
        // the sum broke what Core AI fuses after it (a row's factor and a bias, one rounding without a path), every factor
        // zero against no factor 2 567 values of a modulation's 15 360 (a one-row edge in f16, 02/12/2026 on the M5 Pro).
        let ys = Aicode.shape(block.types[y]).shape, n = ys.last!, rows = ys.reduce(1, *) / n
        let change = lowRankChange(block.reshape(input, [rows, inn]), path, columns: columns)
        return block.binary(.add, y, castUnlessSame(block.reshape(change, ys), to: Aicode.shape(block.types[y]).element))
    }

    // MARK: - The stream

    /// **The residual stream's update** `x + gate · Δ` (no gate: `x + Δ`). Plain: as written, in x's element. Guarded,
    /// x the stream (x̂, X): a gate bounded by construction (`tanh`) multiplies Δ as it is; any other is held as (ĝ, G),
    /// G its largest's power of two computed in the graph (`ranged16` under 2⁰, no `round`); Δ kept under its factors
    /// enters as (Δ̂, ∏ G) (`residual16(_:_:plus:factors:)`), a true value bounded by a norm as it is (`residual16`), any
    /// other true value brought under 2¹⁴ first. The result: the stream (x̂', X').
    public func update(_ x: Value, plus delta: Value, gate: Value? = nil) -> Value {
        guard emission.isGuarded else {
            let d = gate.map { block.binary(.mul, $0.unit, castUnlessSame(delta.unit, to: elementOf($0))) } ?? delta.unit
            return Value(block.binary(.add, x.unit, castUnlessSame(d, to: elementOf(x))))
        }
        precondition(x.factors.count == 1, "update: the stream under \(x.factors.count) factors")
        var (d, factors) = (castUnlessSame(delta.unit, to: .f16), delta.factors)
        if factors.isEmpty && !delta.bounded {
            let (u, f) = block.ranged16(d, under: 14)
            (d, factors) = (u, [f])
        }
        if let gate {
            let g = castUnlessSame(real(gate).unit, to: .f16)
            if gate.bounded {
                d = block.binary(.mul, d, g)
            } else {
                let (u, f) = block.ranged16(g, under: 0)
                (d, factors) = (block.binary(.mul, d, u), factors + [f])
            }
        }
        let (u, f) = factors.isEmpty ? block.residual16(x.unit, x.factors[0], plus: d)
            : block.residual16(x.unit, x.factors[0], plus: d, factors: factors)
        return Value(u, factors: [f])
    }

    // MARK: - Positions

    /// How a rotary embedding pairs a head's channels: `halves` (x[p] with x[hd/2 + p], tables `[rows, 1, hd/2]`),
    /// `pairs` (x[2p] with x[2p + 1], the same tables), `rotateHalf` (the first `dims` channels as
    /// x · cos + rotate_half(x) · sin, tables `[rows, 1, dims]`; the others as they are).
    public enum Rotary: Sendable { case halves, pairs, rotateHalf(dims: Int) }

    /// **A rotary embedding** of `v` `[rows, heads, hd]` (true): in f32 (`wide`: false, in v's element), one rounding
    /// at the end — plain to v's element, guarded to f16.
    public func rope(_ v: Value, cos: Value, sin: Value, _ layout: Rotary, wide: Bool = true) -> Value {
        let x = real(v), (s, e0) = (shape(x), elementOf(x))
        let e: Aicode.Element = wide ? .f32 : e0
        let t = castUnlessSame(x.unit, to: e), (c, sn) = (castUnlessSame(cos.unit, to: e), castUnlessSame(sin.unit, to: e))
        let b = block, hd = s.last!, axis = s.count - 1
        func rotate(_ x0: Int, _ x1: Int, _ c: Int, _ sn: Int) -> (Int, Int) {
            (b.binary(.sub, b.binary(.mul, x0, c), b.binary(.mul, x1, sn)), b.binary(.add, b.binary(.mul, x1, c), b.binary(.mul, x0, sn)))
        }
        let r: Int
        switch layout {
        case .halves:
            let (first, second) = rotate(b.slice(t, axis: axis, start: 0, size: hd / 2), b.slice(t, axis: axis, start: hd / 2, size: hd / 2), c, sn)
            r = b.concat([first, second], axis: axis)
        case .pairs:
            let paired = b.reshape(t, Array(s.dropLast()) + [hd / 2, 2])
            let cs = Aicode.shape(b.types[c]).shape, c2 = b.reshape(c, cs + [1]), s2 = b.reshape(sn, cs + [1])
            let (first, second) = rotate(b.slice(paired, axis: axis + 1, start: 0, size: 1), b.slice(paired, axis: axis + 1, start: 1, size: 1), c2, s2)
            r = b.reshape(b.concat([first, second], axis: axis + 1), s)
        case .rotateHalf(let dims):
            r = b.rotateHalf(t, cos: c, sin: sn, dims: dims)
        }
        return Value(castUnlessSame(r, to: emission.isGuarded ? .f16 : e0))
    }

    // MARK: - Attention

    /// **softmax(q · kᵀ · scale [+ mask]) · v** over `[batch, heads, rows, dim]` true values (the GPU's: the composite
    /// `scaled_dot_product_attention`), in q's element.
    public func attention(_ q: Value, _ k: Value, _ v: Value, mask: Value? = nil, scale: Double, symbol: String) -> Value {
        let xs = ([q, k, v] + (mask.map { [$0] } ?? [])).map(real), e = elementOf(xs[0])
        return Value(block.attention(xs.map { castUnlessSame($0.unit, to: e) }, scale: scale, symbol: symbol))
    }
}
