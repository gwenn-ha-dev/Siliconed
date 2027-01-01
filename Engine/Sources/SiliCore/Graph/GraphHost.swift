import Foundation

/// **A value the CPU computes** (`NeutralGraph.Program.tables`): its element (PyTorch's name), its shape, its values in
/// row-major order, a complex element's real parts in `real` and its imaginary parts in `imaginary`. Every value is
/// held as a `Double` already rounded to the element.
public struct HostTensor: Sendable, Equatable {
    public let element: String
    public let shape: [Int]
    public let real: [Double]
    public let imaginary: [Double]?

    public init(element: String, shape: [Int], real: [Double], imaginary: [Double]? = nil) {
        (self.element, self.shape, self.real, self.imaginary) = (element, shape, real, imaginary)
    }

    /// A float32 tensor of `values`.
    public init(shape: [Int], floats values: [Float]) {
        self.init(element: "float32", shape: shape, real: values.map(Double.init))
    }

    public var count: Int { shape.reduce(1, *) }
    public var floats: [Float] { real.map(Float.init) }
    public var imaginaryFloats: [Float] { (imaginary ?? []).map(Float.init) }
    public var ints: [Int] { real.map { Int($0) } }
    public var bools: [Bool] { real.map { $0 != 0 } }
}

extension HostTensor {
    /// **A constant of the graph** as the CPU computes with it: its bytes read in their element.
    public init(_ c: NeutralGraph.Constant) throws {
        let n = c.shape.reduce(1, *)
        func read<T>(_: T.Type, _ value: (T) -> Double) -> [Double] {
            c.bytes.withUnsafeBytes { b in (0..<n).map { value(b.loadUnaligned(fromByteOffset: $0 * MemoryLayout<T>.size, as: T.self)) } }
        }
        if c.element == "complex64" {
            // Each element a pair of f32, its real part first (`torch.view_as_real`).
            let pairs = c.bytes.withUnsafeBytes { b in (0..<(2 * n)).map { Double(b.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self)) } }
            self.init(element: c.element, shape: c.shape, real: stride(from: 0, to: 2 * n, by: 2).map { pairs[$0] },
                      imaginary: stride(from: 1, to: 2 * n, by: 2).map { pairs[$0] })
            return
        }
        let real: [Double] = switch c.element {
        case "float32": read(Float.self) { Double($0) }
        case "float64": read(Double.self) { $0 }
        case "float16": read(Float16.self) { Double($0) }
        case "bfloat16": read(UInt16.self) { Double(Float(bitPattern: UInt32($0) << 16)) }
        case "int64": read(Int64.self) { Double($0) }
        case "int32": read(Int32.self) { Double($0) }
        case "bool": read(UInt8.self) { $0 != 0 ? 1 : 0 }
        default: throw Failure("a constant \(c.name) in \(c.element)")
        }
        self.init(element: c.element, shape: c.shape, real: real)
    }
}

extension NeutralGraph.Program {
    /// **The CPU's values that cross into a function** (`crossing`), computed from `inputs` (the program's inputs the
    /// CPU reads, by name): each operation in f64 on its operands, its result rounded once to the element the graph
    /// gives it, as an f32 operation rounds its exact result (an f64 sum, product or quotient of two f32 rounded to f32
    /// is the f32 one; an exponential or a cosine is the correctly rounded one, where an f32 library may be an ulp
    /// off). A number among the operands is first rounded to the result's element, as PyTorch computes a tensor with
    /// a scalar in the tensor's type. Only what the values asked read is computed: `names`, or every crossing value.
    /// `rows`: rows of a weight by its graph's name, `[indices, …]` in f32, for a gather of a weight's rows the CPU makes.
    public func tables(_ names: [String]? = nil, given inputs: [String: HostTensor] = [:], rows: WeightRows? = nil) throws -> [String: HostTensor] {
        var host = HostInterpreter(cpu, sizes: sizes, alias: alias, values: inputs, constants: constants)
        host.rows = rows
        var out: [String: HostTensor] = [:]
        for v in names ?? crossing { out[v] = try host.value(v) }
        return out
    }
}

extension NeutralGraph.Node {
    /// **This operation on the CPU**, its operands `given` by name, at `sizes`; nil where the CPU computes no such
    /// operation (`HostInterpreter.operations`).
    func evaluated(_ given: [String: HostTensor], sizes: [String: Int]) throws -> HostTensor? {
        guard HostInterpreter.operations.contains(op) else { return nil }
        var host = HostInterpreter([self], sizes: sizes, alias: [:], values: given)
        return try host.value(name)
    }
}

/// **Rows of a weight** by its graph's name, `[indices, …]` in f32 (`NeutralGraph.Program.tables`).
public typealias WeightRows = @Sendable (_ weight: String, _ indices: [Int]) throws -> HostTensor

/// The CPU's interpreter of operations (`NeutralGraph.Program.tables`, `mask`, `Node.evaluated`).
struct HostInterpreter {
    typealias G = NeutralGraph
    let sizes: [String: Int]
    let alias: [String: String]
    let nodes: [String: G.Node]
    var values: [String: HostTensor]
    /// The graph's constants, read in their element when an operation first reads one.
    let constants: [String: G.Constant]
    /// The rows of a weight a gather reads (`WeightRows`).
    var rows: WeightRows?

    init(_ nodes: [G.Node], sizes: [String: Int], alias: [String: String], values: [String: HostTensor], constants: [G.Constant] = []) {
        (self.sizes, self.alias, self.values) = (sizes, alias, values)
        self.nodes = Dictionary(uniqueKeysWithValues: nodes.map { ($0.name, $0) })
        self.constants = Dictionary(constants.map { ($0.name, $0) }) { a, _ in a }
    }

    /// The operations `evaluate` computes.
    static let operations: Set<String> = Set<String>([
        "arange.default", "arange.start", "arange.start_step", "zeros.default", "ones.default", "full.default", "mul.Tensor",
        "div.Tensor", "add.Tensor", "sub.Tensor", "rsub.Scalar", "pow.Scalar", "exp.default", "cos.default", "sin.default", "neg.default", "abs.default",
        "reciprocal.default", "_to_copy.default", "polar.default", "view.default", "_unsafe_view.default", "clone.default", "alias.default", "unsqueeze.default", "expand.default",
        "repeat.default", "transpose.int", "permute.default", "cat.default", "stack.default", "slice.Tensor", "select.int", "copy.default", "select_scatter.default",
        "slice_scatter.default", "index_select.default", "index.Tensor", "triu.default", "tril.default", "new_zeros.default", "new_ones.default", "new_full.default",
        "clamp.default", "floor.default", "scalar_tensor.default", "where.self", "lerp.Tensor", "maximum.default", "minimum.default"]).union(comparisons.keys)

    /// **The comparisons and the boolean operations**, by their operands as they are (a mask of positions: a block-causal
    /// attention's, `j ≤ i` or the same picture), true 1 and false 0.
    static let comparisons: [String: @Sendable (Double, Double) -> Bool] = [
        "ge.Scalar": { $0 >= $1 }, "ge.Tensor": { $0 >= $1 }, "gt.Scalar": { $0 > $1 }, "gt.Tensor": { $0 > $1 },
        "le.Scalar": { $0 <= $1 }, "le.Tensor": { $0 <= $1 }, "lt.Scalar": { $0 < $1 }, "lt.Tensor": { $0 < $1 },
        "eq.Scalar": { $0 == $1 }, "eq.Tensor": { $0 == $1 }, "ne.Scalar": { $0 != $1 }, "ne.Tensor": { $0 != $1 },
        "bitwise_and.Tensor": { $0 != 0 && $1 != 0 }, "bitwise_or.Tensor": { $0 != 0 || $1 != 0 },
        "logical_and.default": { $0 != 0 && $1 != 0 }, "logical_or.default": { $0 != 0 || $1 != 0 }]

    func resolved(_ v: String) -> String { alias[v].map(resolved) ?? v }

    /// The shape the graph gives value `name`, or that of the value given under it; nil for anything but one tensor.
    func shape(_ name: String) throws -> [Int]? {
        let v = resolved(name)
        if let x = values[v] { return x.shape }
        if let c = constants[v] { return c.shape }
        guard let n = nodes[v], n.results.count == 1, case .tensor(let t)? = n.results[0] else { return nil }
        return try t.shape(sizes)
    }

    /// **The value `name`**, its operands computed first off an explicit stack, in the order `evaluate` reads them: a
    /// recursion through the operands passed a cooperative thread's stack in a debug build (a table drawn there, SIGBUS).
    /// `evaluate` then finds each operand computed (`operands` names all it reads).
    mutating func value(_ name: String) throws -> HostTensor {
        let root = resolved(name)
        if let x = values[root] { return x }
        var stack = [root]
        while let v = stack.last {
            if values[v] != nil {
                stack.removeLast()
                continue
            }
            if let c = constants[v] {
                values[v] = try HostTensor(c)
                continue
            }
            guard let n = nodes[v] else { throw Failure("\(v): neither an input given nor an operation of the CPU") }
            guard n.results.count == 1, case .tensor(let t)? = n.results[0] else { throw Failure("\(v) (\(n.op)): not one tensor") }
            let shape = try t.shape(sizes)
            let missing = try operands(n).map(resolved).filter { values[$0] == nil }
            guard missing.isEmpty else {
                stack += missing.reversed()
                continue
            }
            let x = try evaluate(n, element: t.element, shape: shape)
            guard x.shape == shape, x.element == t.element else {
                throw Failure("\(v) (\(n.op)): computed \(x.element)\(x.shape), the graph says \(t.element)\(shape)")
            }
            values[v] = x
        }
        return values[root]!
    }

    /// **The values `evaluate` reads for `n`**, in its order: its named arguments, those of its lists among them; none of
    /// `new_*`'s (its operand's type alone), not a weight whose rows are read (`gathered`), and for a part (`getitem`) the
    /// parted operation's operand. None for an operation the CPU does not compute: `evaluate` says so.
    func operands(_ n: G.Node) throws -> [String] {
        switch n.op {
        case "new_zeros.default", "new_ones.default", "new_full.default": return []
        case "getitem":
            guard n.args.count == 2, let p = n.args[0].named.map(resolved).flatMap({ nodes[$0] }), ["unbind.int", "split.Tensor"].contains(p.op) else { return [] }
            return p.args[0].operands
        case "index_select.default", "index.Tensor":
            return try n.args.dropFirst(weight(n.args[0]) == nil ? 0 : 1).flatMap(\.operands)
        default: return Self.operations.contains(n.op) || n.op == "bmm.default" ? n.args.flatMap(\.operands) : []
        }
    }

    // MARK: - Arguments

    mutating func tensor(_ a: G.Argument?, _ n: G.Node) throws -> HostTensor {
        guard let v = a?.named else { throw Failure("\(n.name) (\(n.op)): \(String(describing: a)) is not a value") }
        return try value(v)
    }

    func int(_ a: G.Argument?, _ n: G.Node) throws -> Int {
        guard let i = try a?.int(sizes) else { throw Failure("\(n.name) (\(n.op)): \(String(describing: a)) is not an integer") }
        return i
    }

    func number(_ a: G.Argument?, _ n: G.Node) throws -> Double {
        guard let x = try a?.number(sizes) else { throw Failure("\(n.name) (\(n.op)): \(String(describing: a)) is not a number") }
        return x
    }

    func ints(_ a: G.Argument?, _ n: G.Node) throws -> [Int] {
        guard let xs = try a?.ints(sizes) else { throw Failure("\(n.name) (\(n.op)): \(String(describing: a)) is not a list of integers") }
        return xs
    }

    mutating func tensors(_ a: G.Argument?, _ n: G.Node) throws -> [HostTensor] {
        guard case .list(let xs)? = a else { throw Failure("\(n.name) (\(n.op)): \(String(describing: a)) is not a list") }
        return try xs.map { try tensor($0, n) }
    }

    /// An axis of rank `rank`, a negative one counted from the end.
    func axis(_ a: G.Argument?, rank: Int, _ n: G.Node, default d: Int? = nil) throws -> Int {
        let i: Int
        if let d, a == nil || a == G.Argument.none { i = d } else { i = try int(a, n) }
        return i < 0 ? i + rank : i
    }

    /// The weight an operand names, if it names one: neither a value given, nor a constant, nor an operation.
    func weight(_ a: G.Argument?) throws -> String? {
        guard let v = a?.named.map(resolved), values[v] == nil, constants[v] == nil, nodes[v] == nil else { return nil }
        guard rows != nil else { throw Failure("\(v): a weight's rows the CPU reads, no reader given") }
        return v
    }

    /// **Rows `index` of weight `w`**, read from the file (`rows`): `[index…, …]`.
    func gathered(_ w: String, _ index: HostTensor, _ n: G.Node, element: String) throws -> HostTensor {
        let x = try rows!(w, index.ints), width = x.shape.dropFirst().reduce(1, *)
        guard x.count == index.count * width else { throw Failure("\(n.name) (\(n.op)): \(x.shape) read for \(index.count) indices") }
        return HostTensor(element: element, shape: index.shape + x.shape.dropFirst(), real: try Self.rounded(x.real, to: element))
    }

    /// **Axes moved** (`transpose`, `permute`): output index `at` reads the operand at the axes put back.
    mutating func moved(_ n: G.Node, shape: [Int]) throws -> HostTensor {
        let a = n.args, x = try tensor(a[0], n), rank = x.shape.count
        var order = Array(0..<rank)
        if n.op == "transpose.int" {
            order.swapAt(try axis(a[1], rank: rank, n), try axis(a[2], rank: rank, n))
        } else {
            order = try ints(a[1], n).map { $0 < 0 ? $0 + rank : $0 }
        }
        return Self.taken(x, Self.gathered(shape, from: x.shape) { at in
            var i = [Int](repeating: 0, count: rank)
            for (k, d) in order.enumerated() { i[d] = at[k] }
            return i
        }, shape: shape)
    }

    /// **`other − alpha · x`** (`rsub`), the number rounded to the result's element first.
    mutating func subtracted(_ n: G.Node, element: String, shape: [Int]) throws -> HostTensor {
        let a = n.args, x = try tensor(a[0], n)
        guard x.imaginary == nil else { throw Failure("\(n.name) (\(n.op)): a complex operand") }
        let other = try Self.rounded(number(a[1], n), to: element), alpha = try a.count > 2 ? number(a[2], n) : n.kwargs["alpha"].map { try number($0, n) } ?? 1
        return HostTensor(element: element, shape: shape, real: try Self.rounded(x.real.map { other - alpha * $0 }, to: element))
    }

    // MARK: - Rounding

    static func complex(_ element: String) -> Bool { element.hasPrefix("complex") }

    /// `x` rounded to `element`: f32 (a complex64's part) once, bf16 and f16 from it (a table cast before a class reads
    /// it, as PyTorch casts from the f32 it computed), an integer toward zero as PyTorch casts, a bool true where not
    /// zero; f64 as is. No other element is the CPU's.
    static func rounded(_ x: Double, to element: String) throws -> Double {
        switch element {
        case "float64", "complex128": x
        case "float32", "complex64": Double(Float(x))
        case "bfloat16": Double(Float(bitPattern: UInt32(BFloat16Bits.rounded(Float(x))) << 16))
        case "float16": Double(Float(Float16(Float(x))))
        case "int64", "int32", "int16", "int8", "uint8": x.rounded(.towardZero)
        case "bool": x != 0 ? 1 : 0
        default: throw Failure("the CPU computes no \(element)")
        }
    }

    /// `xs` rounded to `element`, the element read once (a mask of 8213² values is 67 million roundings).
    static func rounded(_ xs: [Double], to element: String) throws -> [Double] {
        switch element {
        case "float64", "complex128": return xs
        case "float32", "complex64": return xs.map { Double(Float($0)) }
        case "int64", "int32", "int16", "int8", "uint8": return xs.map { $0.rounded(.towardZero) }
        case "bool": return xs.map { $0 != 0 ? 1 : 0 }
        default: return try xs.map { try rounded($0, to: element) }
        }
    }

    // MARK: - Indexing

    static func strides(_ shape: [Int]) -> [Int] {
        var s = [Int](repeating: 1, count: shape.count)
        for i in shape.indices.reversed().dropFirst() { s[i] = s[i + 1] * shape[i + 1] }
        return s
    }

    /// For each element of `shape` in order, the index `source` gives it in an operand of shape `from`, by its own
    /// multi-index.
    static func gathered(_ shape: [Int], from: [Int], _ source: ([Int]) throws -> [Int]) rethrows -> [Int] {
        let count = shape.reduce(1, *), strides = strides(from)
        var at = [Int](repeating: 0, count: shape.count), out: [Int] = []
        out.reserveCapacity(count)
        for _ in 0..<count {
            let i = try source(at)
            out.append(zip(i, strides).reduce(0) { $0 + $1.0 * $1.1 })
            var d = shape.count - 1
            while d >= 0 { at[d] += 1; if at[d] < shape[d] { break }; at[d] = 0; d -= 1 }
        }
        return out
    }

    static func taken(_ x: HostTensor, _ indices: [Int], shape: [Int]) -> HostTensor {
        HostTensor(element: x.element, shape: shape, real: indices.map { x.real[$0] }, imaginary: x.imaginary.map { im in indices.map { im[$0] } })
    }

    /// Slice `k` of `x` along axis `d`, that axis dropped (`select`, a part of `unbind`).
    static func selected(_ x: HostTensor, _ k: Int, along d: Int, shape: [Int]) -> HostTensor {
        taken(x, gathered(shape, from: x.shape) { at in
            var i = at
            i.insert(k, at: d)
            return i
        }, shape: shape)
    }

    /// The indices of `x` broadcast to `shape` (aligned to the right, an axis of 1 repeated).
    static func broadcast(_ x: [Int], to shape: [Int]) throws -> [Int] {
        let off = shape.count - x.count
        guard off >= 0, x.indices.allSatisfy({ x[$0] == 1 || x[$0] == shape[$0 + off] }) else { throw Failure("\(x) does not broadcast to \(shape)") }
        // By strides, an axis of 1 a stride of 0: no index built an element (a mask's operands, tens of millions).
        let own = strides(x), count = shape.reduce(1, *)
        var step = [Int](repeating: 0, count: shape.count)
        for d in x.indices where x[d] != 1 { step[d + off] = own[d] }
        var out = [Int](repeating: 0, count: count), at = [Int](repeating: 0, count: shape.count), i = 0
        out.withUnsafeMutableBufferPointer { o in
            for k in 0..<count {
                o[k] = i
                var d = shape.count - 1
                while d >= 0 {
                    at[d] += 1
                    i += step[d]
                    if at[d] < shape[d] { break }
                    i -= step[d] * shape[d]
                    at[d] = 0
                    d -= 1
                }
            }
        }
        return out
    }

    static func broadcastShape(_ a: [Int], _ b: [Int]) throws -> [Int] {
        let r = max(a.count, b.count)
        let a = [Int](repeating: 1, count: r - a.count) + a, b = [Int](repeating: 1, count: r - b.count) + b
        return try zip(a, b).map { x, y in
            guard x == y || x == 1 || y == 1 else { throw Failure("\(a) and \(b) do not broadcast") }
            return max(x, y)
        }
    }

    /// `parts` put together along `axis`.
    static func concatenated(_ parts: [HostTensor], axis d: Int, element: String) throws -> HostTensor {
        guard let first = parts.first else { throw Failure("a concatenation of nothing") }
        for p in parts where p.shape.count != first.shape.count || p.shape.enumerated().contains(where: { $0.offset != d && $0.element != first.shape[$0.offset] }) {
            throw Failure("\(p.shape) does not join \(first.shape) along \(d)")
        }
        let outer = first.shape[..<d].reduce(1, *), inner = first.shape[(d + 1)...].reduce(1, *)
        var real: [Double] = [], imaginary: [Double] = []
        for o in 0..<outer {
            for p in parts {
                let chunk = p.shape[d] * inner, at = o * chunk
                real += p.real[at..<at + chunk]
                if complex(element) { imaginary += (p.imaginary ?? [Double](repeating: 0, count: p.count))[at..<at + chunk] }
            }
        }
        var shape = first.shape
        shape[d] = parts.reduce(0) { $0 + $1.shape[d] }
        return HostTensor(element: element, shape: shape, real: real, imaginary: complex(element) ? imaginary : nil)
    }

    // MARK: - Operations

    mutating func evaluate(_ n: G.Node, element: String, shape: [Int]) throws -> HostTensor {
        let a = n.args
        func made(_ real: [Double]) throws -> HostTensor {
            HostTensor(element: element, shape: shape, real: try Self.rounded(real, to: element))
        }
        func unary(of operand: Int = 0, _ f: (Double) -> Double) throws -> HostTensor {
            let x = try tensor(a[operand], n)
            guard x.imaginary == nil else { throw Failure("\(n.name) (\(n.op)): a complex operand") }
            return try made(x.real.map(f))
        }
        /// A real operand: a tensor, or a number as a scalar; rounded to the result's element where `rounded`.
        func operand(_ x: G.Argument, rounded: Bool = true) throws -> (shape: [Int], real: [Double]) {
            if x.named == nil { let v = try number(x, n); return ([], [rounded ? try Self.rounded(v, to: element) : v]) }
            let t = try tensor(x, n)
            guard t.imaginary == nil else { throw Failure("\(n.name) (\(n.op)): a complex operand") }
            return (t.shape, rounded ? try Self.rounded(t.real, to: element) : t.real)
        }
        switch n.op {
        case "arange.default", "arange.start", "arange.start_step":
            let start = n.op == "arange.default" ? 0 : try number(a[0], n)
            let step = n.op == "arange.start_step" && a.count > 2 ? try number(a[2], n) : 1
            return try made((0..<(shape.first ?? 0)).map { start + Double($0) * step })
        case "zeros.default", "ones.default", "full.default", "new_zeros.default", "new_ones.default", "new_full.default":
            // `new_*` read of their operand its type alone, the shape their own.
            let fill = n.op.contains("zeros") ? 0 : n.op.contains("ones") ? 1 : try number(a[n.op.hasPrefix("new_") ? 2 : 1], n)
            return try made([Double](repeating: Self.rounded(fill, to: element), count: shape.reduce(1, *)))
        case "maximum.default", "minimum.default":
            // Elementwise, broadcast; a NaN on either side is the result's, as PyTorch propagates it.
            let x = try operand(a[0]), y = try operand(a[1]), out = try Self.broadcastShape(x.shape, y.shape)
            let i = try Self.broadcast(x.shape, to: out), j = try Self.broadcast(y.shape, to: out), most = n.op == "maximum.default"
            return try made(zip(i, j).map { (p, q) -> Double in
                let (u, v) = (x.real[p], y.real[q])
                return u.isNaN || v.isNaN ? .nan : most ? Swift.max(u, v) : Swift.min(u, v)
            })
        case "mul.Tensor", "div.Tensor", "add.Tensor", "sub.Tensor":
            let x = try operand(a[0]), y = try operand(a[1]), out = try Self.broadcastShape(x.shape, y.shape)
            let i = try Self.broadcast(x.shape, to: out), j = try Self.broadcast(y.shape, to: out)
            // `alpha` scales the second operand of a sum or a difference.
            guard Set(n.kwargs.keys).isSubset(of: ["alpha"]) else { throw Failure("\(n.name) (\(n.op)): \(n.kwargs.keys.sorted())") }
            let alpha = try n.kwargs["alpha"].map { try number($0, n) } ?? 1
            let f: (Double, Double) -> Double = switch n.op {
            case "mul.Tensor": { $0 * $1 }
            case "div.Tensor": { $0 / $1 }
            case "add.Tensor": { $0 + alpha * $1 }
            default: { $0 - alpha * $1 }
            }
            return try made(zip(i, j).map { f(x.real[$0], y.real[$1]) })
        case _ where Self.comparisons[n.op] != nil:
            let x = try operand(a[0], rounded: false), y = try operand(a[1], rounded: false), out = try Self.broadcastShape(x.shape, y.shape), f = Self.comparisons[n.op]!
            let i = try Self.broadcast(x.shape, to: out), j = try Self.broadcast(y.shape, to: out)
            return try made(zip(i, j).map { f(x.real[$0], y.real[$1]) ? 1 : 0 })
        case "pow.Scalar":
            let base = try Self.rounded(number(a[0], n), to: element)
            return try unary(of: 1) { Foundation.pow(base, $0) }
        case "exp.default": return try unary(Foundation.exp)
        case "cos.default": return try unary(Foundation.cos)
        case "sin.default": return try unary(Foundation.sin)
        case "neg.default": return try unary { -$0 }
        case "abs.default": return try unary { Swift.abs($0) }
        case "rsub.Scalar": return try subtracted(n, element: element, shape: shape)
        case "floor.default": return try unary { $0.rounded(.down) }
        case "lerp.Tensor":
            // torch's two forms by the weight's side of ½, each operation in f32 for an f32 result (its `opmath`).
            let s = try tensor(a[0], n), e = try tensor(a[1], n), w = try tensor(a[2], n)
            let i = try Self.broadcast(s.shape, to: shape), j = try Self.broadcast(e.shape, to: shape), k = try Self.broadcast(w.shape, to: shape)
            return try made(i.indices.map { at in
                if element == "float32" {
                    let (x, y, t) = (Float(s.real[i[at]]), Float(e.real[j[at]]), Float(w.real[k[at]])), d = y - x
                    return Double(t < 0.5 ? x + t * d : y - d * (1 - t))
                }
                let (x, y, t) = (s.real[i[at]], e.real[j[at]], w.real[k[at]]), d = y - x
                return t < 0.5 ? x + t * d : y - d * (1 - t)
            })
        case "clamp.default":
            // Either bound may be absent (`None`); each rounded to the element first, as PyTorch reads a scalar.
            let low = a.count > 1 && a[1] != .none ? try Self.rounded(number(a[1], n), to: element) : -Double.infinity
            let high = a.count > 2 && a[2] != .none ? try Self.rounded(number(a[2], n), to: element) : Double.infinity
            return try unary { Swift.min(Swift.max($0, low), high) }
        case "scalar_tensor.default":
            return try made([number(a[0], n)])
        case "where.self":
            // b where the condition is false, a where it is true; a number among them a scalar of the result's element.
            let c = try tensor(a[0], n), x = try operand(a[1]), y = try operand(a[2])
            let i = try Self.broadcast(c.shape, to: shape), j = try Self.broadcast(x.shape, to: shape), k = try Self.broadcast(y.shape, to: shape)
            return try made(i.indices.map { c.real[i[$0]] != 0 ? x.real[j[$0]] : y.real[k[$0]] })
        case "reciprocal.default": return try unary { 1 / $0 }
        case "_to_copy.default": return try unary { $0 }
        case "polar.default":
            let r = try tensor(a[0], n), angle = try tensor(a[1], n)
            guard r.shape == angle.shape, r.imaginary == nil, angle.imaginary == nil else { throw Failure("\(n.name) (\(n.op)): \(r.shape) and \(angle.shape)") }
            return HostTensor(element: element, shape: shape, real: try Self.rounded(zip(r.real, angle.real).map { $0 * Foundation.cos($1) }, to: element),
                              imaginary: try Self.rounded(zip(r.real, angle.real).map { $0 * Foundation.sin($1) }, to: element))
        case "view.default", "_unsafe_view.default", "clone.default", "alias.default", "unsqueeze.default":
            let x = try tensor(a[0], n)
            guard x.count == shape.reduce(1, *) else { throw Failure("\(n.name) (\(n.op)): \(x.shape) is not \(shape)") }
            return HostTensor(element: element, shape: shape, real: x.real, imaginary: x.imaginary)
        case "bmm.default":
            // Batched products in f64, each result rounded once to the element (a rotary table's angles: inner size 1).
            let x = try tensor(a[0], n), y = try tensor(a[1], n)
            guard x.shape.count == 3, y.shape.count == 3, x.shape[0] == y.shape[0], x.shape[2] == y.shape[1],
                  x.imaginary == nil, y.imaginary == nil else { throw Failure("\(n.name) (\(n.op)): \(x.shape) and \(y.shape)") }
            let (b, r, k, c) = (x.shape[0], x.shape[1], x.shape[2], y.shape[2])
            var out = [Double](repeating: 0, count: b * r * c)
            for i in 0..<b {
                for j in 0..<r {
                    for l in 0..<c {
                        var acc = 0.0
                        for m in 0..<k { acc += x.real[(i * r + j) * k + m] * y.real[(i * k + m) * c + l] }
                        out[(i * r + j) * c + l] = acc
                    }
                }
            }
            return HostTensor(element: element, shape: shape, real: try Self.rounded(out, to: element))
        case "expand.default":
            let x = try tensor(a[0], n)
            return Self.taken(x, try Self.broadcast(x.shape, to: shape), shape: shape)
        case "transpose.int", "permute.default": return try moved(n, shape: shape)
        case "repeat.default":
            let x = try tensor(a[0], n), off = shape.count - x.shape.count
            return Self.taken(x, Self.gathered(shape, from: x.shape) { at in x.shape.indices.map { at[$0 + off] % x.shape[$0] } }, shape: shape)
        case "cat.default":
            let parts = try tensors(a[0], n)
            return try Self.concatenated(parts, axis: axis(a.count > 1 ? a[1] : nil, rank: shape.count, n, default: 0), element: element)
        case "stack.default":
            let parts = try tensors(a[0], n), d = try axis(a.count > 1 ? a[1] : nil, rank: shape.count, n, default: 0)
            let lifted = parts.map { p in
                var s = p.shape
                s.insert(1, at: d)
                return HostTensor(element: p.element, shape: s, real: p.real, imaginary: p.imaginary)
            }
            return try Self.concatenated(lifted, axis: d, element: element)
        case "slice.Tensor":
            let x = try tensor(a[0], n), d = try axis(a.count > 1 ? a[1] : nil, rank: x.shape.count, n, default: 0)
            var start = a.count > 2 && a[2] != .none ? try int(a[2], n) : 0
            if start < 0 { start = max(0, start + x.shape[d]) }
            let step = a.count > 4 ? try int(a[4], n) : 1
            return Self.taken(x, Self.gathered(shape, from: x.shape) { at in
                var i = at
                i[d] = min(start, x.shape[d]) + at[d] * step
                return i
            }, shape: shape)
        case "select.int":
            let x = try tensor(a[0], n), d = try axis(a[1], rank: x.shape.count, n)
            var k = try int(a[2], n)
            if k < 0 { k += x.shape[d] }
            return Self.selected(x, k, along: d, shape: shape)
        case "copy.default":
            // `copy_(x, src)` made functional: src broadcast to x's shape, in x's element.
            let x = try tensor(a[0], n), src = try tensor(a[1], n)
            guard x.imaginary == nil, src.imaginary == nil else { throw Failure("\(n.name) (\(n.op)): a complex operand") }
            return try made(Self.broadcast(src.shape, to: shape).map { src.real[$0] })
        case "select_scatter.default":
            // x, its index `k` along `d` replaced by src (x's shape less that axis).
            let x = try tensor(a[0], n), src = try tensor(a[1], n), d = try axis(a[2], rank: x.shape.count, n)
            guard x.imaginary == nil, src.imaginary == nil, x.shape == shape else { throw Failure("\(n.name) (\(n.op)): \(x.shape) into \(shape)") }
            var k = try int(a[3], n)
            if k < 0 { k += x.shape[d] }
            var real = x.real
            let at = Self.gathered(src.shape, from: shape) { i in
                var j = i
                j.insert(k, at: d)
                return j
            }
            for (i, j) in at.enumerated() { real[j] = src.real[i] }
            return try made(real)
        case "slice_scatter.default":
            // x, its slice `start..<end` by `step` along `d` replaced by src (x's shape, that axis the slice's).
            let x = try tensor(a[0], n), src = try tensor(a[1], n), d = try axis(a.count > 2 ? a[2] : nil, rank: x.shape.count, n, default: 0)
            guard x.imaginary == nil, src.imaginary == nil, x.shape == shape else { throw Failure("\(n.name) (\(n.op)): \(x.shape) into \(shape)") }
            var start = a.count > 3 && a[3] != .none ? try int(a[3], n) : 0
            if start < 0 { start = max(0, start + x.shape[d]) }
            let step = a.count > 5 ? try int(a[5], n) : 1
            var real = x.real
            let at = Self.gathered(src.shape, from: shape) { i in
                var j = i
                j[d] = min(start, x.shape[d]) + i[d] * step
                return j
            }
            for (i, j) in at.enumerated() { real[j] = src.real[i] }
            return try made(real)
        case "getitem":
            // One part of an operation of several results, never computed whole: an unbind's part `k` (the select of `k`
            // along its axis), a split's (the slice of `k` parts of its size along its axis).
            guard a.count == 2, let parted = a[0].named.map(resolved), let p = nodes[parted], case .int(var k) = a[1] else {
                throw Failure("\(n.name) (\(n.op)): no part of an operation")
            }
            let x = try tensor(p.args[0], p)
            switch p.op {
            case "unbind.int":
                let d = try axis(p.args.count > 1 ? p.args[1] : nil, rank: x.shape.count, p, default: 0)
                if k < 0 { k += x.shape[d] }
                return Self.selected(x, k, along: d, shape: shape)
            case "split.Tensor":
                let size = try int(p.args[1], p), d = try axis(p.args.count > 2 ? p.args[2] : nil, rank: x.shape.count, p, default: 0)
                return Self.taken(x, Self.gathered(shape, from: x.shape) { at in
                    var i = at
                    i[d] += k * size
                    return i
                }, shape: shape)
            default:
                throw Failure("\(n.name): the CPU computes no part of \(p.op)")
            }
        case "index_select.default" where try weight(a[0]) != nil:
            return try gathered(weight(a[0])!, try tensor(a[2], n), n, element: element)
        case "index_select.default":
            let x = try tensor(a[0], n), d = try axis(a[1], rank: x.shape.count, n), index = try tensor(a[2], n).ints
            return Self.taken(x, Self.gathered(shape, from: x.shape) { at in
                var i = at
                i[d] = index[at[d]]
                return i
            }, shape: shape)
        case "triu.default", "tril.default":
            // The last two axes' upper (`triu`) or lower part from diagonal `k`, zeros elsewhere.
            let x = try tensor(a[0], n), k = a.count > 1 ? try int(a[1], n) : 0
            guard x.imaginary == nil, x.shape.count >= 2 else { throw Failure("\(n.name) (\(n.op)): \(x.shape)") }
            let (rows, columns) = (x.shape[x.shape.count - 2], x.shape[x.shape.count - 1])
            return try made(x.real.indices.map { i in
                let (r, c) = ((i / columns) % rows, i % columns)
                return (n.op == "triu.default" ? c - r >= k : c - r <= k) ? x.real[i] : 0
            })
        case "index.Tensor" where try weight(a[0]) != nil:
            guard case .list(let xs) = a[1], xs.count == 1 else { throw Failure("\(n.name) (\(n.op)): a weight's rows by other than one index") }
            return try gathered(weight(a[0])!, try tensor(xs[0], n), n, element: element)
        case "index.Tensor":
            // One tensor of indices after axes taken whole: the axis it indexes replaced by the index's shape.
            guard case .list(let xs) = a[1], let d = xs.firstIndex(where: { $0 != .none }),
                  xs[(d + 1)...].allSatisfy({ $0 == .none }) else { throw Failure("\(n.name) (\(n.op)): indices other than one tensor") }
            let x = try tensor(a[0], n), index = try tensor(xs[d], n)
            let flat = index.ints, inner = Self.strides(index.shape), k = index.shape.count
            return Self.taken(x, Self.gathered(shape, from: x.shape) { at in
                let j = (0..<k).reduce(0) { $0 + at[d + $1] * inner[$1] }
                let i = flat[j] < 0 ? flat[j] + x.shape[d] : flat[j]
                return Array(at[..<d]) + [i] + Array(at[(d + k)...])
            }, shape: shape)
        default:
            throw Failure("\(n.name): the CPU computes no \(n.op)")
        }
    }
}
