import Foundation

/// **A program of planes cut into layers of bands** (`Bands`): a network whose values are planes `[1, C, rows, columns]`
/// — its rows on the axis the graph says holds them — read as operations in order, flat, and cut by what each operation
/// does along the rows, never by a module's name:
///
///     along the rows                                  in a layer of bands
///     a row alone (SiLU, +, ·, · c, a cast, a 1×1,    stays in its layer
///       a slice of the channels)
///     a window (a k×k at stride 1, a padding then a   reads a value no window was read for yet in its layer: a plane
///       k×k at stride 2, an ×k nearest)                 the layer before writes, its rows each side read with it
///                                                     (`Read.before`, `after`), or what the layer computes from one
///                                                     row by row
///     a GroupNorm                                     reads a plane, whose writer carries its statistics from band
///                                                     to band (`statistics`): a value the layer computes closes it
///     every row (a reshape that loses the rows, a     ends the layer of bands: a layer whole (`Layer.whole`), one call,
///       product, an attention)                          open until every value it gives is a plane again, closed at the
///                                                     first operation that cuts bands
///
/// **A run of a row alone before a window** (a norm of each position, · γ, · c, SiLU, a bound: one plane in, one out) that
/// leads from a value the layer computed to the window that closes it moves past the cut, into the layer the window opens:
/// the layer that closes writes the run's input, the next computes the run again over its window, its rows each side
/// included, the window's mask after it. Left at the end of the layer that writes it, the run fed the plane's row factors
/// and its writing, and the compiler cut it into five kernels where it fuses it into one before a convolution; a residual
/// layer wrote a second plane, the run's output beside its input (traced on the M5 Pro, a 3×3 at 144 channels
/// over 1024 columns: 330 µs a call outside its convolution against 230 for the same run at the window's layer).
///
/// At a layer's end every value it computes that an operation further reads, or the program's output, becomes a plane.
/// In a layer whole, a GroupNorm computes its statistics over the value, a convolution pads its own rows.
///
/// **Flat** (`flattened`): each class's call replaced by its operations (`<list>.{i}.<rest>` its weights at the call's
/// index, `in0`… its arguments, `getitem` of the call its outputs), every shape fixed at the sizes. What gives its operand
/// unchanged is that operand (a clone, a conversion from a float to a float — the arithmetic is the emission's —, · 1 and
/// ÷ 1); the CPU's tables (`arange`, `+ c`, `· c`, a conversion to integers, `unsqueeze`) computed at the sizes; an
/// `_unsafe_index` whose tables of rows and columns read row i / k and column j / k, the ×k nearest.
///
/// **One step of a causal axis** (a program run at one step of an axis it is causal along): a value `[1, C, 1, rows, columns]` or `[1, 1, C, rows,
/// columns]` is the plane `[1, C, rows, columns]`, a permutation, a view or a selection that only moves or drops that axis
/// of one gives it unchanged; a padding of zeros of `k − 1` steps before it, then a convolution whose kernel spans `k`
/// steps (`[O, I, k, kh, kw]`), is a 2-D convolution on the kernel's last step (`lastStep`), the padding of the rows and
/// the columns its own; a kernel of one step on the plane as it is, the same. `F.normalize` over the channels (a norm of
/// vectors along axis 1, floored, the value divided by it) is one operation, of each position apart.
///
/// **A movement** (`Movement`): views, permutations, expansions, slices, zeros along an axis of neither rows nor columns
/// and means over such axes, from a plane through values of more axes than a plane's (or of a padding of steps no
/// convolution reads) back to a plane, are one operation, read by tracing the channels and cells they move: an axis holds
/// rows or columns where its length doubles with the sizes of rows or of columns.
public struct GraphBands: Sendable {
    /// An operation, every shape fixed: `value = kind(args)`, its weights by the file's names, in the graph's order.
    public struct Op: Sendable, Equatable, CustomStringConvertible {
        public let value: String
        public let kind: Kind
        public let args: [String]
        public let weights: [String]
        public let shape: [Int]
        public let element: String
        /// The axes of its result that hold rows, as the graph gives them.
        public let rows: [Int]

        public var description: String {
            "\(value) = \(kind)(\((args + weights).joined(separator: ", "))) \(shape)"
        }
    }

    public enum Kind: Sendable, Equatable, CustomStringConvertible {
        /// A k×k convolution at `stride`, its rows and columns padded by `padding` (args: x; weights: the kernel, its bias).
        case convolution(kernel: Int, stride: Int, padding: [Int])
        /// `groups` groups of channels normalized over the rest, its affine (args: x; weights: γ, β).
        case groupNorm(groups: Int, eps: Double)
        /// Zeros put on the last two axes: rows before, after, columns before, after (args: x).
        case padded(rows: [Int], columns: [Int])
        /// Each row and column repeated `k` times, the nearest (args: x).
        case nearest(Int)
        /// `x · Wᵀ + b` along the last axis (args: x; weights: W, b).
        case linear
        /// softmax(q · kᵀ · scale) · v, `scale` nil for 1 / √dim (args: q, k, v).
        case attention(scale: Double?)
        case silu, add, mul
        /// x · γ, a gain by channel (args: x; weights: γ, `[C]` with axes of 1 after it).
        case gained
        /// x / max(‖x‖₂ over the channels, eps), each position apart: PyTorch's `F.normalize` (args: x).
        case normalized(eps: Double)
        /// x bounded to [lo, hi] (args: x).
        case clamped(Double, Double)
        /// x · c.
        case scaled(Double)
        case cast(String)
        case reshape([Int])
        case transpose(Int, Int)
        case slice(axis: Int, start: Int, size: Int)
        /// Channels and cells moved (`Movement`): channels laid as cells, a channel repeated, a cell's mean… (args: x).
        case moved(Movement)

        public var description: String {
            switch self {
            case .convolution(let k, let s, let p): "conv\(k)x\(k)[stride \(s), pad \(p)]"
            case .groupNorm(let g, let eps): "groupNorm[\(g), eps \(eps)]"
            case .padded(let r, let c): "padded[rows \(r), columns \(c)]"
            case .nearest(let k): "nearest[×\(k)]"
            case .linear: "linear"
            case .attention(let s): s.map { "attention[scale \($0)]" } ?? "attention"
            case .silu: "silu"
            case .add: "add"
            case .mul: "mul"
            case .gained: "gained"
            case .normalized(let eps): "normalized[eps \(eps)]"
            case .clamped(let lo, let hi): "clamped[\(lo), \(hi)]"
            case .scaled(let c): "scaled[\(c)]"
            case .cast(let e): "cast[\(e)]"
            case .reshape(let s): "reshape\(s)"
            case .transpose(let a, let b): "transpose[\(a), \(b)]"
            case .slice(let a, let s, let n): "slice[axis \(a), \(s)..<\(s + n)]"
            case .moved(let m): "\(m)"
            }
        }

        /// Whether it reads a window of rows: a k×k past 1, a padding, an ×k.
        var local: Bool {
            switch self {
            case .convolution(let k, _, _): k > 1
            case .padded, .nearest: true
            case .moved(let m): m.from[0] != m.to[0]
            default: false
            }
        }
    }

    /// A plane a layer reads: whole in a layer whole; in a layer of bands, `per` of its rows per row of the layer's
    /// output (½: `over` 2, an ×2's), the row before and the row after each band, its statistics where a GroupNorm reads it.
    public struct Read: Sendable, Equatable, CustomStringConvertible {
        public let plane: String
        public let before, after: Bool
        public let per, over: Int
        public let statistics: Bool

        public init(plane: String, before: Bool, after: Bool, per: Int, over: Int, statistics: Bool) {
            (self.plane, self.before, self.after, self.per, self.over, self.statistics) = (plane, before, after, per, over, statistics)
        }

        public var description: String {
            var s = plane
            if per > 1 { s += " /\(per)" }
            if over > 1 { s += " ×\(over)" }
            if before || after { s += " [\(before ? "−1" : "")\(before && after ? ", " : "")\(after ? "+1" : "")]" }
            if statistics { s += " (statistics)" }
            return s
        }
    }

    /// A layer: its operations in order, the planes it reads and those it writes (its first sets its bands), whole or
    /// by bands.
    public struct Layer: Sendable, CustomStringConvertible {
        public let ops: [Op]
        public let reads: [Read]
        public let writes: [String]
        public let whole: Bool

        public var description: String {
            "\(whole ? "whole" : "bands") \(ops.map { "\($0.kind)" }.joined(separator: " · ")): \(reads) → \(writes)"
        }
    }

    public let layers: [Layer]
    /// Every plane's shape `[1, C, rows, columns]`: the program's input, each layer's writes.
    public let planes: [String: [Int]]
    /// The planes whose writer carries a GroupNorm's statistics, and its groups.
    public let statistics: [String: Int]
    /// The program's input plane and its output plane.
    public let input: String, output: String
    /// Each weight the layers read, its shape as they read it (a kernel read at its last step, without that axis).
    public let weights: [String: [Int]]
    /// The kernels read at their last step along an axis (`[O, I, T, kh, kw]` at T − 1, axis 2): their recipe drops it.
    public let lastStep: [String: Int]

    /// **`graph` at `sizes`, flat and cut** (above): one input of rows, one output, every value between them a plane or a
    /// layer whole's.
    public init(_ graph: NeutralGraph, sizes: [String: Int]) throws {
        let flat = try Self.flattened(graph, sizes: sizes)
        (input, output, weights, lastStep) = (flat.input, flat.output, flat.weights, flat.lastStep)
        var cutter = BandCutter(flat.ops, input: flat.input, inputShape: flat.inputShape, output: flat.output, what: graph.name)
        try cutter.cut()
        (layers, planes, statistics) = (cutter.layers, cutter.planes, cutter.statistics)
    }

    // MARK: - Flat

    /// The operations of `graph` at `sizes`, flat (above), its one input and its output.
    static func flattened(_ graph: NeutralGraph, sizes: [String: Int]) throws
        -> (ops: [Op], input: String, inputShape: [Int], output: String, weights: [String: [Int]], lastStep: [String: Int]) {
        let v = try graph.variant(sizes)
        guard v.inputs.count == 1, let x = v.inputs.first else { throw Failure("\(graph.name): \(v.inputs.count) inputs, a program of planes reads one") }
        guard v.outputs.count == 1, let y = v.outputs[0].value.named else { throw Failure("\(graph.name): \(v.outputs.count) outputs, a program of planes gives one") }
        var f = Flattener(variant: v, sizes: sizes, rowSizes: Set(graph.sizes.filter(\.value.rows).keys), what: graph.name)
        try f.walk(v.nodes, prefix: "", index: nil, inputs: [:])
        try f.materialize(f.resolved(y))
        f.padded(f.resolved(y))
        for op in f.ops {
            try NeutralGraph.refuseEmpty("\(op.value) (\(op.kind))", op.args.compactMap { a in f.shapes[a].map { (a, $0) } } + [(op.value, op.shape)], what: graph.name)
        }
        var used: [String: [Int]] = [:]
        for op in f.ops { for w in op.weights { used[w] = f.sliced[w] ?? f.weights[w] } }
        return (f.ops, x.name, Flattener.planar(try x.shape(sizes), rows: x.rows).shape, f.resolved(y), used,
                f.lastStep.filter { used[$0.key] != nil })
    }
}
