import CoreAI

/// **A band's function in the flow's words** (`Bands`): a window read joined, a convolution, an output written as the
/// bands of its plane. A plane's row is its channels and its columns: under the guard, a value read from a plane is kept
/// under its rows' factors, `[1, 1, rows, 1]` f32 (f32: a plane's true values may pass f16's range, `real`); a slice along
/// its channels or columns keeps them (`slice`).
extension Aicode.Flow {
    /// **Window `name` joined**: its bands, the band before's last row and the band after's first,
    /// `[1, C, rows + halo, W]` in its plane's element, under its rows' factors where the plane has them. A whole read is
    /// cut back to the plane's rows. The mask is the step's to apply (`mask`): what it zeroes depends on what it reads.
    public func window(_ name: String) -> Value {
        guard case .window(let w) = declared(name, .read) else { preconditionFailure("\(name): no window") }
        let rho = w.held / w.bands
        func rows(_ suffix: String, _ type: Aicode.Entry, _ axis: Int) -> Int {
            var parts: [Int] = []
            if w.before { parts.append(block.slice(argument("\(name)_before\(suffix)", type), axis: axis, start: rho - 1, size: 1)) }
            parts += (0..<w.bands).map { argument("\(name)\($0)\(suffix)", type) }
            if w.after { parts.append(block.slice(argument("\(name)_after\(suffix)", type), axis: axis, start: 0, size: 1)) }
            let joined = parts.count == 1 ? parts[0] : block.concat(parts, axis: axis)
            return w.held > w.rows && !w.before && !w.after ? block.slice(joined, axis: axis, start: 0, size: w.rows) : joined
        }
        let u = rows("", Aicode.tensor([1, w.channels, rho, w.width], Self.scalarElement(w.element)), 2)
        guard w.factors else { return Value(u) }
        precondition(emission.isGuarded, "\(name): a plane's factors in the plain emission")
        let f = rows("_factor", Aicode.tensor([rho], .f32), 0)
        return Value(u, factors: [block.reshape(f, [1, 1, Aicode.shape(block.types[f]).shape[0], 1])])
    }

    /// **Window `name`'s mask**: 1 for a row inside the plane, 0 past either end, `[1, 1, rows + halo, 1]` f32, a true value.
    public func mask(_ name: String) -> Value {
        guard case .window(let w) = declared(name, .read) else { preconditionFailure("\(name): no window") }
        precondition(w.before || w.after, "\(name): no halo, no mask")
        let n = w.rows + (w.before ? 1 : 0) + (w.after ? 1 : 0)
        return Value(block.reshape(argument("\(name)_mask", Aicode.tensor([n], .f32)), [1, 1, n, 1]), bounded: true)
    }

    /// **The convolution of `x` `[1, C, rows, W]` by kernel `name`** (`[O, C, kh, kw]`), padded by `padding` (rows,
    /// columns), at `stride`, its bias `bias` (`[O]`) added. Plain: in the kernel's element, the file's format; its bias
    /// added in f32 and rounded back. Guarded: the whole window brought under the kernel's target by one factor — its 3×3
    /// mixes the rows, one factor a row cannot pass —, the target an argument the engine computes from the kernel once read
    /// (`Recipe.target`: 2^e₀ times an output's magnitudes summed over C · kh · kw ≤ 32 752, its result bounded whatever the window holds); its result
    /// multiplied out in f32 with its bias, a true value.
    public func convolution(_ x: Value, _ name: String, bias: String? = nil, padding: [Int], stride: Int = 1) -> Value {
        guard case .kernel(let full, let given, let e) = declared(name, .product) else { preconditionFailure("\(name): no kernel") }
        let s = shape(x)
        precondition(s.count == 4 && s[1] == full[1], "\(name): \(full) on \(s)")
        let out = [1, full[0], (s[2] + 2 * padding[0] - full[2]) / stride + 1, (s[3] + 2 * padding[1] - full[3]) / stride + 1]
        let w = block.reshape(argument(name, Aicode.tensor(given, e)), full)
        func convolved(_ u: Int, _ element: Aicode.Element) -> Int {
            block.convolution(u, w, stride: [stride, stride], padding: padding, dilation: [1, 1], groups: 1, result: Aicode.tensor(out, element))
        }
        func biased(_ y: Int) -> Int {
            guard let bias else { return y }
            return block.binary(.add, y, block.reshape(castUnlessSame(weight(bias).unit, to: .f32), [1, full[0], 1, 1]))
        }
        guard emission.isGuarded else {
            let y = convolved(castUnlessSame(real(x).unit, to: e), e)
            return Value(bias == nil ? y : castUnlessSame(biased(castUnlessSame(y, to: .f32)), to: e))
        }
        precondition(e == .f16, "\(name): a kernel in \(e) under the guard")
        let target = block.reshape(castUnlessSame(argument(Self.target([name]), Aicode.tensor([1, 1, 1], .f16)), to: .f32), [1, 1, 1, 1])
        let (u, f): (unit: Int, factor: Int)
        if x.factors.count == 1, elementOf(x) == .f16, Aicode.shape(block.types[x.factors[0]]).shape == [1, 1, s[2], 1] {
            // A window kept as its plane keeps it, each row's largest under 2¹⁴ times its factor: bounded by 2¹⁴ times its
            // largest factor, known without a pass over its values.
            let top = block.scale("mul", block.reduceMax(x.factors[0], axes: [0, 1, 2, 3]), 0x1p14)
            (u, f) = block.ranged(real(x).unit, top: top, under: target)
        } else if x.isTrue, let top = x.top {
            // A true value whose bound is known (a norm's, through its gain and SiLU): the run before the convolution one
            // kernel with it.
            (u, f) = block.ranged(x.unit, top: top, under: target)
        } else {
            (u, f) = block.ranged(real(x).unit, over: [0, 1, 2, 3], under: target)
        }
        return Value(biased(block.binary(.mul, block.cast(convolved(u, .f16), to: .f32), f)))
    }

    /// **`v` as output `name`'s bands** (`Bands.split`): its rows past the plane zeros (`<name>_valid`); under the guard,
    /// f16 under its rows' factors, each row's largest in [2¹³, 2¹⁴] (a row: its channels and columns); else in the
    /// plane's element. Where the plane carries a GroupNorm's statistics (`Bands.Plane.carry`, `[3, G]`), those of the
    /// band merged with those it is given (`statistics`), written `<name>_carry`.
    func plane(_ name: String, _ v: Value, _ o: Bands.Geometry.Output) -> [(String, Int)] {
        var x = real(v).unit
        let valid = o.masked ? block.reshape(argument("\(name)_valid", Aicode.tensor([o.rows], .f32)), [1, 1, o.rows, 1]) : nil
        if let valid { x = block.binary(.mul, x, castUnlessSame(valid, to: Aicode.shape(block.types[x]).element)) }
        let e = Self.scalarElement(o.element)
        var out: [(String, Int)]
        if o.factors {
            precondition(emission.isGuarded, "\(name): a plane's factors in the plain emission")
            let (u, f) = block.ranged(x, over: [1, 3], under: block.stream)
            out = Bands.split(block, name, value: castUnlessSame(u, to: e), factor: block.reshape(f, [o.rows]), o)
        } else {
            out = Bands.split(block, name, value: castUnlessSame(x, to: e), factor: nil, o)
        }
        guard !o.carry.isEmpty else { return out }
        // The statistics of the values as the plane keeps them in its element (bf16: what a GroupNorm of the reference
        // reads); under the guard, of the true value, f16 under a row's factor within its rounding.
        let kept = o.factors ? castUnlessSame(x, to: .f32) : castUnlessSame(castUnlessSame(x, to: e), to: .f32)
        out.append(("\(name)_carry", statistics(kept, valid: valid, carried: argument("\(name)_carried", Aicode.tensor(o.carry, .f32)), groups: o.carry[1])))
        return out
    }

    /// **The statistics `y` carries on** (f32 `[1, C, rows, W]`, its rows inside the plane `valid`, `[1, 1, rows, 1]`):
    /// the band's own count, mean and sum of squared deviations by group, merged with those `carried` (`[3, G]`) by Chan's
    /// rule — the means' spread added to the sums, never E[x²] − E[x]².
    func statistics(_ y: Int, valid: Int?, carried: Int, groups: Int) -> Int {
        let b = block, s = Aicode.shape(b.types[y]).shape
        let grouped = b.reshape(y, [groups, s[1] / groups, s[2], s[3]]), per = Double(s[1] / groups * s[3])
        let count = valid.map { b.scale("mul", b.reshape(b.sum($0, axes: [0, 1, 2, 3]), [1, 1]), per) }
            ?? b.constant(Aicode.dense(Aicode.scalar(per * Double(s[2]), .f32), splat: true), Aicode.tensor([1, 1], .f32))
        let inside = valid.map { b.binary(.mul, grouped, $0) } ?? grouped
        let mean = b.binary(.divide, b.sum(inside, axes: [1, 2, 3]), b.reshape(count, [1, 1, 1, 1]))
        let d = valid.map { b.binary(.mul, b.binary(.sub, grouped, mean), $0) } ?? b.binary(.sub, grouped, mean)
        let (m, m2) = (b.reshape(mean, [1, groups]), b.reshape(b.sum(b.binary(.mul, d, d), axes: [1, 2, 3]), [1, groups]))
        func row(_ i: Int) -> Int { b.slice(carried, axis: 0, start: i, size: 1) }
        let (n0, m0, s0) = (row(0), row(1), row(2))
        let n = b.binary(.add, n0, count), delta = b.binary(.sub, m, m0), weight = b.binary(.divide, count, n)
        let merged = b.binary(.add, m0, b.binary(.mul, delta, weight))
        let spread = b.binary(.add, b.binary(.add, s0, m2), b.binary(.mul, b.binary(.mul, delta, delta), b.binary(.mul, n0, weight)))
        return b.concat([n, merged, spread], axis: 0)
    }

    /// **GroupNorm of window `name`'s value `x`** (`[1, C, rows, W]`) by the statistics its plane carries (`[3, G]`:
    /// count, mean, sum of squared deviations), then `gain` and `bias` (`[C]`). Plain: in f32 from x's element, one rounding
    /// back to it (PyTorch's `group_norm` on bf16). Guarded: the affine folded with the rows' factors in f32 (a = F · rstd ·
    /// γ by row and channel, b = β − mean · rstd · γ by channel), then f16, x̂ normalized as it is read: x̂ · a + b, its
    /// error that of f16 on |x − mean| and |mean| over the deviation. A bounded true value.
    public func groupNorm(_ x: Value, statistics name: String, groups: Int, eps: Double, gain: String?, bias: String?) -> Value {
        guard case .window(let w) = declared(name, .read), let carry = w.carry else { preconditionFailure("\(name): no window that carries statistics") }
        let b = block, c = shape(x)[1]
        let stats = argument(carry, Aicode.tensor(w.carried, .f32))
        precondition(w.carried == [3, groups], "\(name): statistics \(w.carried) for \(groups) groups")
        func row(_ i: Int) -> Int { b.slice(stats, axis: 0, start: i, size: 1) }
        let rstd = b.reshape(b.primitive("rsqrt", b.scale("add", b.binary(.divide, row(2), row(0)), eps)), [groups, 1])
        let (a, offset) = affine(mean: b.reshape(row(1), [groups, 1]), rstd: rstd, c: c, groups: groups, gain: gain, bias: bias)
        let along = [1, c, 1, 1]
        guard emission.isGuarded, !x.isTrue else {
            let t = castUnlessSame(real(x).unit, to: .f32)
            let n = b.binary(.add, b.binary(.mul, t, b.reshape(a, along)), b.reshape(offset, along))
            return Value(castUnlessSame(n, to: emission.isGuarded ? .f16 : elementOf(x)), bounded: true)
        }
        let scale = castUnlessSame(b.binary(.mul, b.reshape(a, along), castUnlessSame(folded(x.factors), to: .f32)), to: .f16)
        let n = b.binary(.add, b.binary(.mul, castUnlessSame(x.unit, to: .f16), scale), castUnlessSame(b.reshape(offset, along), to: .f16))
        return Value(n, bounded: true)
    }

    /// **GroupNorm of `x`** (`[1, C, …]`) over each group of channels and the rest of its axes, its statistics its own,
    /// then `gain` and `bias` (`[C]`): in f32, one rounding back to x's element (plain) or to f16 (guarded). A bounded
    /// true value.
    public func groupNorm(_ x: Value, groups: Int, eps: Double, gain: String?, bias: String?) -> Value {
        let b = block, s = shape(x), c = s[1], rest = s.dropFirst(2).reduce(1, *)
        let t = b.reshape(castUnlessSame(real(x).unit, to: .f32), [groups, c / groups * rest])
        let n = b.reshape(b.layerNorm(t, axes: [1], epsilon: b.scalar(eps, .f32)), [1, c, rest])
        let ones = b.constant(Aicode.dense(Aicode.scalar(1, .f32), splat: true), Aicode.tensor([groups, 1], .f32))
        let zeros = b.constant(Aicode.dense(Aicode.scalar(0, .f32), splat: true), Aicode.tensor([groups, 1], .f32))
        let (a, offset) = affine(mean: zeros, rstd: ones, c: c, groups: groups, gain: gain, bias: bias)
        let y = b.reshape(b.binary(.add, b.binary(.mul, n, b.reshape(a, [1, c, 1])), b.reshape(offset, [1, c, 1])), s)
        return Value(castUnlessSame(y, to: emission.isGuarded ? .f16 : elementOf(x)), bounded: true)
    }

    /// A GroupNorm's affine by channel, f32 `[C]`: a = rstd · γ, b = β − mean · a (mean and rstd `[G, 1]`).
    private func affine(mean: Int, rstd: Int, c: Int, groups: Int, gain: String?, bias: String?) -> (Int, Int) {
        let b = block
        func channels(_ w: String?, _ fill: Double) -> Int {
            guard let w else { return b.constant(Aicode.dense(Aicode.scalar(fill, .f32), splat: true), Aicode.tensor([groups, c / groups], .f32)) }
            return b.reshape(castUnlessSame(weight(w).unit, to: .f32), [groups, c / groups])
        }
        let a = b.binary(.mul, channels(gain, 1), rstd)
        let offset = b.binary(.sub, channels(bias, 0), b.binary(.mul, mean, a))
        return (b.reshape(a, [c]), b.reshape(offset, [c]))
    }

    /// **`F.normalize` of x (`[1, C, rows, W]`) over its channels**: x / max(‖x‖₂, eps) at each position apart, in f32 on
    /// x's true value (under the guard a plane's may pass f16's range), one rounding to x's element (plain) or to f16
    /// (guarded). A bounded true value, |y| ≤ 1.
    public func normalized(_ x: Value, eps: Double) -> Value {
        let b = block, t = castUnlessSame(real(x).unit, to: .f32)
        let norm = b.primitive("sqrt", b.sum(b.binary(.mul, t, t), axes: [1]))
        let y = b.binary(.divide, t, b.scale("maximum", norm, eps))
        return Value(castUnlessSame(y, to: emission.isGuarded ? .f16 : elementOf(x)), bounded: true, top: bound(1))
    }

    /// **x bounded to [lo, hi]**, on its true value.
    public func clamped(_ x: Value, _ lo: Double, _ hi: Double) -> Value {
        Value(block.scale("minimum", block.scale("maximum", real(x).unit, lo), hi), bounded: true, top: bound(max(abs(lo), abs(hi))))
    }

    /// **x (`[1, C, rows, W]`) with each row and column repeated `k` times**, the nearest: exact in either emission, a
    /// row's factor repeated with it.
    public func nearest(_ x: Value, _ k: Int) -> Value {
        let b = block, s = shape(x), (c, r, w) = (s[1], s[2], s[3])
        func zeros(_ shape: [Int], _ e: Aicode.Element) -> Int { b.constant(Aicode.dense(Aicode.scalar(0, e), splat: true), Aicode.tensor(shape, e)) }
        let u = b.reshape(b.binary(.add, b.reshape(x.unit, [c, r, 1, w, 1]), zeros([1, 1, k, 1, k], elementOf(x))), [1, c, k * r, k * w])
        let factors = x.factors.map { f -> Int in
            guard Aicode.shape(b.types[f]).shape.reduce(1, *) == r else { return f }
            let e = Aicode.shape(b.types[f]).element
            return b.reshape(b.binary(.add, b.reshape(f, [r, 1]), zeros([1, k], e)), [1, 1, k * r, 1])
        }
        return Value(u, factors: factors, bounded: x.bounded)
    }

    /// **x (`[1, C, rows, W]`) padded with zeros**: `rows` before and after, `columns` before and after; a row's factor 1
    /// on its rows of zeros.
    public func padded(_ x: Value, rows: [Int], columns: [Int]) -> Value {
        let b = block
        func pad(_ v: Int, axis: Int, _ p: [Int], fill: Double) -> Int {
            guard p.contains(where: { $0 > 0 }) else { return v }
            let t = Aicode.shape(b.types[v])
            var parts = [v]
            for (side, n) in [(0, p[0]), (1, p[1])] where n > 0 {
                var shape = t.shape
                shape[axis] = n
                let z = b.constant(Aicode.dense(Aicode.scalar(fill, t.element), splat: true), Aicode.tensor(shape, t.element))
                if side == 0 { parts.insert(z, at: 0) } else { parts.append(z) }
            }
            return b.concat(parts, axis: axis)
        }
        let u = pad(pad(x.unit, axis: 3, columns, fill: 0), axis: 2, rows, fill: 0)
        let factors = x.factors.map { f in Aicode.shape(b.types[f]).shape[2] == 1 ? f : pad(f, axis: 2, rows, fill: 1) }
        return Value(u, factors: factors, bounded: x.bounded)
    }
}

extension Bands.Function {
    /// **A band's function written as a flow step**: its module at each geometry in the stage's emission, its windows and
    /// outputs as the geometry gives them, its weights as `weights` declares them (a kernel `.kernel`, a bias or a gain
    /// `.weight`).
    public static func flow(_ key: String, weights: [String: Aicode.Flow.Argument], _ body: @escaping @Sendable (Aicode.Flow) throws -> Void) -> Bands.Function {
        Bands.Function(key) { g in
            let context = Aicode.Flow.Context { name, _ in
                if let w = g.windows[name] { return .window(w) }
                if let o = g.outputs[name] { return .output(o) }
                return weights[name]
            }
            return try Aicode.Flow.module(rows: g.rows, emission: g.emission, context: context, body)
        }
    }
}
