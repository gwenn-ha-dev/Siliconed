import Foundation

/// **A movement of channels and cells**: what a graph writes with views, permutations, expansions, slices, paddings of
/// zeros and means over axes of more than a plane's — channels laid as cells, a channel repeated, a 2 × 2 averaged into
/// channels —, from one plane to another, with no arithmetic but a mean.
///
/// The operand's rows and columns are cut in cells of `from` (rows, columns) and the result's in cells of `to`, at the
/// same coarse positions: the result's row `p · to[0] + i` reads the operand's rows `p · from[0] + s`. Result channel `o`
/// at cell `(i, j)` is the mean, over `divisor`, of the `width` terms `terms[((o · to[0] + i) · to[1] + j) · width + k]`,
/// each an operand channel and cell `(c · from[0] + s) · from[1] + t`, −1 a zero.
public struct Movement: Sendable, Hashable, CustomStringConvertible {
    public let from: [Int], to: [Int]
    public let channels: Int
    public let width: Int, divisor: Int
    public let terms: [Int32]

    public var description: String {
        // The terms by a digest: two movements of one description are one function (`Step.signature`).
        var h: UInt64 = 0xcbf29ce484222325
        for t in terms { h = (h ^ UInt64(UInt32(bitPattern: t))) &* 0x100000001b3 }
        return "moved[cells \(from) → \(to), \(channels) channels, \(width)/\(divisor), \(String(h, radix: 16))]"
    }

    /// Whether the result is the operand as it lies.
    var isIdentity: Bool {
        from == to && width == 1 && divisor == 1 && terms.enumerated().allSatisfy { Int($0.element) == $0.offset }
    }

    /// **Its cells halved along `axis`** (0 rows, 1 columns) where both sides cut it in an even number and the result's
    /// second half reads the operand's second half as the first reads the first; nil otherwise.
    func halved(_ axis: Int) -> Movement? {
        guard from[axis] % 2 == 0, to[axis] % 2 == 0 else { return nil }
        let (f, t) = (from, to)
        var nf = f, nt = t
        nf[axis] /= 2
        nt[axis] /= 2
        func split(_ id: Int32) -> (c: Int, s: Int, t: Int) {
            let i = Int(id)
            return (i / (f[0] * f[1]), i / f[1] % f[0], i % f[1])
        }
        var out = [Int32](repeating: 0, count: channels * nt[0] * nt[1] * width)
        for o in 0..<channels {
            for i in 0..<nt[0] {
                for j in 0..<nt[1] {
                    for u in 0..<2 {
                        let (ii, jj) = axis == 0 ? (u * nt[0] + i, j) : (i, u * nt[1] + j)
                        for k in 0..<width {
                            let id = terms[((o * t[0] + ii) * t[1] + jj) * width + k]
                            let at = ((o * nt[0] + i) * nt[1] + j) * width + k
                            if id < 0 {
                                if u == 0 { out[at] = -1 } else if out[at] != -1 { return nil }
                                continue
                            }
                            var (c, s, tt) = split(id)
                            if axis == 0 { guard s / nf[0] == u else { return nil }; s %= nf[0] } else { guard tt / nf[1] == u else { return nil }; tt %= nf[1] }
                            let n = Int32((c * nf[0] + s) * nf[1] + tt)
                            if u == 0 { out[at] = n } else if out[at] != n { return nil }
                        }
                    }
                }
            }
        }
        return Movement(from: nf, to: nt, channels: channels, width: width, divisor: divisor, terms: out)
    }

    /// Its cells as few as they can be.
    func reduced() -> Movement {
        var m = self
        while let h = m.halved(0) { m = h }
        while let h = m.halved(1) { m = h }
        return m
    }
}

/// **A movement being read** (`Movement`), operation after operation: the values of its operand's channels and cells
/// laid on the movement's own axes, the rows and columns of every axis cut by the plane's coarse positions.
struct MovementTrace {
    /// The plane it moves, its cells (rows, columns) and their coarse positions.
    let source: String
    let cells: [Int]
    let base: [Int]
    /// The axes as they stand, each its cells (an axis of rows or columns) or its length; each axis's kind: 0 none,
    /// 1 rows, 2 columns.
    var shape: [Int]
    var kinds: [Int]
    var width = 1, divisor = 1
    var terms: [Int32]
    /// The value's shape as the graph gives it.
    var full: [Int] = []

    struct Refusal: Error { let why: String }

    /// **The plane `[1, C, R, W]` laid on `shape`** (its own axes, `[1, C, 1, R, W]`…, rows and columns its last two),
    /// its rows and columns each cut in at most 4 cells.
    init(source: String, plane: [Int], shape: [Int]) throws {
        guard plane.count == 4, shape.count >= 4, Array(shape.suffix(2)) == [plane[2], plane[3]],
              shape.dropLast(2).reduce(1, *) == plane[1] else { throw Refusal(why: "\(shape) does not lay the plane \(plane)") }
        self.source = source
        cells = [Self.gcd(plane[2], 4), Self.gcd(plane[3], 4)]
        base = [plane[2] / cells[0], plane[3] / cells[1]]
        self.shape = shape.dropLast(2) + cells
        kinds = Array(repeating: 0, count: shape.count - 2) + [1, 2]
        terms = (0..<Int32(plane[1] * cells[0] * cells[1])).map { $0 }
    }

    static func gcd(_ a: Int, _ b: Int) -> Int { b == 0 ? a : gcd(b, a % b) }

    /// A length of `kind` on the movement's axes: its cells where it holds rows or columns.
    func length(_ n: Int, _ kind: Int) throws -> Int {
        guard kind > 0 else { return n }
        guard n % base[kind - 1] == 0 else { throw Refusal(why: "\(n) \(kind == 1 ? "rows" : "columns") not cut by \(base[kind - 1])") }
        return n / base[kind - 1]
    }

    static func strides(_ s: [Int]) -> [Int] {
        var r = Array(repeating: 1, count: s.count)
        for i in stride(from: s.count - 2, through: 0, by: -1) { r[i] = r[i + 1] * s[i + 1] }
        return r
    }

    /// The terms of a new shape, each position's read at `source(index)` (a position of the old, nil a zero).
    mutating func gather(_ new: [Int], kinds: [Int], _ source: ([Int]) -> Int?) {
        var out = [Int32](), index = Array(repeating: 0, count: new.count)
        let count = new.reduce(1, *)
        out.reserveCapacity(count * width)
        for _ in 0..<count {
            if let at = source(index) {
                out.append(contentsOf: terms[(at * width)..<((at + 1) * width)])
            } else {
                out.append(contentsOf: repeatElement(-1, count: width))
            }
            var a = new.count - 1
            while a >= 0 {
                index[a] += 1
                if index[a] < new[a] { break }
                index[a] = 0
                a -= 1
            }
        }
        (terms, shape, self.kinds) = (out, new, kinds)
    }

    mutating func reshape(_ new: [Int], kinds: [Int]) throws {
        let s = try zip(new, kinds).map { try length($0, $1) }
        guard s.reduce(1, *) == shape.reduce(1, *) else { throw Refusal(why: "a view \(new) of \(shape)") }
        (shape, self.kinds) = (s, kinds)
    }

    mutating func permute(_ order: [Int]) throws {
        guard order.sorted() == Array(shape.indices) else { throw Refusal(why: "an order \(order)") }
        let st = Self.strides(shape)
        gather(order.map { shape[$0] }, kinds: order.map { kinds[$0] }) { i in zip(order, i).reduce(0) { $0 + st[$1.0] * $1.1 } }
    }

    mutating func expand(_ new: [Int], kinds: [Int]) throws {
        let s = try zip(new, kinds).map { try length($0, $1) }
        guard s.count == shape.count, zip(s, shape).allSatisfy({ $0 == $1 || $1 == 1 }) else { throw Refusal(why: "an expansion \(new) of \(shape)") }
        let st = Self.strides(shape), old = shape
        gather(s, kinds: kinds) { i in i.indices.reduce(0) { $0 + (old[$1] == 1 ? 0 : st[$1] * i[$1]) } }
    }

    mutating func slice(_ axis: Int, start: Int, end: Int, step: Int) throws {
        guard kinds[axis] == 0 else {
            guard start == 0, end >= shape[axis] * base[kinds[axis] - 1], step == 1 else { throw Refusal(why: "a slice inside rows or columns") }
            return
        }
        let e = min(end, shape[axis])
        guard step > 0, start >= 0, start < e else { throw Refusal(why: "a slice \(start)..<\(end) by \(step)") }
        var s = shape
        s[axis] = (e - start + step - 1) / step
        let st = Self.strides(shape)
        gather(s, kinds: kinds) { i in i.indices.reduce(0) { $0 + st[$1] * ($1 == axis ? start + step * i[$1] : i[$1]) } }
    }

    mutating func select(_ axis: Int, _ at: Int) throws {
        guard kinds[axis] == 0 else { throw Refusal(why: "a selection inside rows or columns") }
        try slice(axis, start: at, end: at + 1, step: 1)
        shape.remove(at: axis)
        kinds.remove(at: axis)
    }

    mutating func insert(_ axis: Int) { shape.insert(1, at: axis); kinds.insert(0, at: axis) }

    mutating func remove(_ axis: Int) throws {
        guard shape[axis] == 1, kinds[axis] == 0 else { throw Refusal(why: "a squeeze of an axis of \(shape[axis])") }
        shape.remove(at: axis)
        kinds.remove(at: axis)
    }

    /// Zeros before and after along axes that hold neither rows nor columns: `pads` PyTorch's, the last axis first.
    mutating func pad(_ pads: [Int]) throws {
        var s = shape, before = Array(repeating: 0, count: shape.count)
        for k in 0..<(pads.count / 2) {
            let axis = shape.count - 1 - k, (b, a) = (pads[2 * k], pads[2 * k + 1])
            guard b != 0 || a != 0 else { continue }
            guard kinds[axis] == 0 else { throw Refusal(why: "zeros put on rows or columns") }
            (s[axis], before[axis]) = (shape[axis] + b + a, b)
        }
        let st = Self.strides(shape), old = shape
        gather(s, kinds: kinds) { i in
            var at = 0
            for a in i.indices {
                let j = i[a] - before[a]
                guard j >= 0, j < old[a] else { return nil }
                at += st[a] * j
            }
            return at
        }
    }

    /// The mean over `axes` (neither rows nor columns), kept or dropped.
    mutating func mean(_ axes: [Int], keep: Bool) throws {
        guard axes.allSatisfy({ kinds[$0] == 0 }) else { throw Refusal(why: "a mean over rows or columns") }
        let st = Self.strides(shape), old = shape
        let reduced = axes.map { old[$0] }.reduce(1, *)
        var s = old
        for a in axes { s[a] = 1 }
        var out = [Int32](), index = Array(repeating: 0, count: s.count)
        let count = s.reduce(1, *)
        for _ in 0..<count {
            var inner = Array(repeating: 0, count: axes.count)
            for _ in 0..<reduced {
                var i = index
                for (k, a) in axes.enumerated() { i[a] = inner[k] }
                let at = i.indices.reduce(0) { $0 + st[$1] * i[$1] }
                out.append(contentsOf: terms[(at * width)..<((at + 1) * width)])
                var k = axes.count - 1
                while k >= 0 { inner[k] += 1; if inner[k] < old[axes[k]] { break }; inner[k] = 0; k -= 1 }
            }
            var a = s.count - 1
            while a >= 0 { index[a] += 1; if index[a] < s[a] { break }; index[a] = 0; a -= 1 }
        }
        (terms, width, divisor) = (out, width * reduced, divisor * reduced)
        shape = s
        if !keep {
            for a in axes.sorted(by: >) { shape.remove(at: a); kinds.remove(at: a) }
        }
    }

    /// **The movement it is**, its result a plane (`[1, C, 1, R, W]`, `[1, 1, C, R, W]` or `[1, C, R, W]`, rows and
    /// columns its last two), its cells as few as they can be; nil where its result is no plane.
    func movement() -> Movement? {
        guard shape.count >= 4, kinds.suffix(2) == [1, 2], kinds.dropLast(2).allSatisfy({ $0 == 0 }), shape[0] == 1,
              shape.dropLast(2).filter({ $0 != 1 }).count <= 1 else { return nil }
        let channels = shape.dropLast(2).reduce(1, *)
        return Movement(from: cells, to: Array(shape.suffix(2)), channels: channels, width: width, divisor: divisor, terms: terms).reduced()
    }
}

extension Aicode.Flow {
    /// **x (`[1, C, R, W]`) moved** (`Movement`): the operand cut in its cells, laid as channels; each result cell's
    /// channels taken from them by strided slices, interleaved where they alternate, their mean in f32; the cells laid back
    /// as rows and columns. A cell's channels all the operand's own, at every cell alike, is the nearest. A true value.
    public func moved(_ x: Value, _ m: Movement) throws -> Value {
        let s = shape(x), (f0, f1) = (m.from[0], m.from[1]), (p, q) = (s[2] / f0, s[3] / f1)
        guard p * f0 == s[2], q * f1 == s[3] else { throw Failure("a movement in cells \(m.from) of \(s)") }
        // The operand's cells as channels: [1, C · f0 · f1, P, Q].
        let cells = f0 * f1 == 1 ? x : reshape(transpose(reshape(x, [1, s[1], p, f0, q, f1]), [0, 1, 3, 5, 2, 4]), [1, s[1] * f0 * f1, p, q])
        let count = s[1] * f0 * f1, n = m.channels
        let element: Aicode.Element = emission.isGuarded ? .f16 : elementOf(real(x))
        var taken: [[Int32]: Value] = [:]
        /// Channels `ids` (−1 a zero) of `cells`, `[1, ids.count, P, Q]`.
        func take(_ ids: [Int32]) throws -> Value {
            if let v = taken[ids] { return v }
            // The smallest period along which each residue is zeros or an arithmetic run.
            let total = ids.count
            guard let period = (1...min(total, 64)).first(where: { t in
                total % t == 0 && (0..<t).allSatisfy { r in
                    let run = stride(from: r, to: total, by: t).map { Int(ids[$0]) }
                    if run.allSatisfy({ $0 < 0 }) { return true }
                    guard run.allSatisfy({ $0 >= 0 }) else { return false }
                    let d = run.count > 1 ? run[1] - run[0] : 1
                    return d >= 1 && zip(run, run.dropFirst()).allSatisfy { $1 - $0 == d }
                }
            }) else { throw Failure("a movement's channels in no strided runs") }
            let runs = try (0..<period).map { r -> Value in
                let run = stride(from: r, to: total, by: period).map { Int(ids[$0]) }
                if run[0] < 0 { return zeros([1, run.count, p, q]) }
                let (a, d) = (run[0], run.count > 1 ? run[1] - run[0] : 1)
                if d == 1 { return slice(cells, axis: 1, start: a, size: run.count) }
                guard count % d == 0, a / d + run.count <= count / d else { throw Failure("channels \(a) by \(d), \(run.count) of \(count)") }
                let laid = slice(reshape(cells, [1, count / d, d, p, q]), axis: 2, start: a % d, size: 1)
                return reshape(slice(laid, axis: 1, start: a / d, size: run.count), [1, run.count, p, q])
            }
            let v = period == 1 ? runs[0]
                : reshape(concat(runs.map { reshape($0, [1, total / period, 1, p, q]) }, axis: 2), [1, total, p, q])
            taken[ids] = v
            return v
        }
        var planes: [Value] = []
        var lists: [[[Int32]]] = []
        for i in 0..<m.to[0] {
            for j in 0..<m.to[1] {
                let terms = (0..<m.width).map { k in (0..<n).map { o in m.terms[((o * m.to[0] + i) * m.to[1] + j) * m.width + k] } }
                lists.append(terms)
                if m.width == 1 && m.divisor == 1 {
                    planes.append(try take(terms[0]))
                } else {
                    let wide = try terms.map { Value(castUnlessSame(real(try take($0)).unit, to: .f32)) }
                    let sum = wide.dropFirst().reduce(wide[0]) { add($0, $1) }
                    planes.append(Value(castUnlessSame(scaled(sum, by: 1 / Double(m.divisor)).unit, to: element)))
                }
            }
        }
        let (t0, t1) = (m.to[0], m.to[1])
        if t0 * t1 == 1 { return planes[0] }
        if t0 == t1, f0 * f1 == 1, lists.allSatisfy({ $0 == lists[0] }) { return nearest(planes[0], t0) }
        let laid = concat(planes.map { reshape($0, [1, n, 1, p, q]) }, axis: 2)
        return reshape(transpose(reshape(laid, [1, n, t0, t1, p, q]), [0, 1, 4, 2, 5, 3]), [1, n, p * t0, q * t1])
    }
}
