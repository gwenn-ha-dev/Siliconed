import Foundation

/// **What a function computes that weighs**: its products, attentions and convolutions, read off its ops as it was
/// written — what kind each is, the elements it computes on, its shape, its FLOP. An operation's rate on a Mac is its
/// shape's as much as its kind's (on the M5 Pro's GPU, int8 × int8: 10.9 TFLOP/s at 1024 × 1024 → 1024, 39.8 at
/// 4096 × 3072 → 3072, 44 at 4128 × 3840 → 10 240, and no law of three terms fitted on some gives the others), so what
/// is timed alone to say what a stage could take at least is each of these as it is, never a rate for all.
extension Aicode {
    public struct Work: Hashable, Sendable {
        public enum Kind: String, Codable, Sendable { case product, attention, convolution }

        /// `product`: `[batch, rows, k, n]`. `attention`: q's shape, then k's, then v's last axis. `convolution`: x's
        /// shape, the kernel's, the result's.
        public let kind: Kind
        public let shape: [Int]
        /// The elements its operands are read in: `si8` a side that is codes, whatever they are widened to on the way.
        public let elements: [Element]
        /// An attention under a mask.
        public let masked: Bool
        /// What asked for it, where the model did not (`Added`).
        public let added: Added?
        /// The floating-point operations one runs.
        public let flops: Int
    }

    /// **Work the arithmetic adds to the model's own**: the codes' rotation, a low-rank path beside a product.
    public enum Added: String, Codable, Sendable { case rotation, lowRank }
}

extension Aicode.Module {
    /// The function's products, attentions and convolutions, in the order it runs them. Elementwise ops are left out: a
    /// few FLOP an element against K a product's.
    public var work: [Aicode.Work] { Self.work(body) }

    /// **The floating-point operations one call executes**, `work`'s: 2·M·N·K a product (its batch included), 2 per
    /// weight a result element a convolution, an attention's two products. Every product the function runs, a rotation's
    /// and a low-rank path's too, and the rows its call computes past what is read: what the unit did, not what the
    /// model needs.
    public var flops: Int { work.reduce(0) { $0 + $1.flops } }

    private static func work(_ block: Aicode.Block) -> [Aicode.Work] {
        // The op each value comes from, the arguments' none.
        var source = [Aicode.Op?](repeating: nil, count: block.arguments.count)
        for op in block.ops { source += [Aicode.Op?](repeating: op, count: op.results.count) }
        func shape(_ v: Int) -> [Int] { Aicode.shape(block.types[v]).shape }
        // An operand's element: the codes' under what only lays them out or widens them.
        func element(_ v: Int) -> Aicode.Element {
            var u = v
            while let op = source[u] {
                switch op.name {
                case "primitive.transpose_v1", "primitive.reshape_v2", "primitive.slice_v1", "primitive.slice_v2": u = op.operands[0]
                case "dequantize_v2": return Aicode.shape(block.types[op.operands[0]]).element
                default: return Aicode.shape(block.types[v]).element
                }
            }
            return Aicode.shape(block.types[v]).element
        }
        return block.ops.flatMap { op -> [Aicode.Work] in
            switch op.name {
            case "broadcasting_batch_matmul_v1":
                let (a, b) = (op.operands[0], op.operands[1]), y = Aicode.shape(op.results[0]).shape
                let k = shape(a).last ?? 1, n = y.last ?? 1, rows = y.count > 1 ? y[y.count - 2] : 1
                return [Aicode.Work(kind: .product, shape: [y.dropLast(2).reduce(1, *), rows, k, n], elements: [element(a), element(b)],
                                    masked: false, added: op.added, flops: 2 * y.reduce(1, *) * k)]
            case "primitive.conv2d_v1", "primitive.conv3d_v1":
                // The kernel [out, in / groups, spatial…]: each result element sums one weight of its row each.
                let (x, w) = (op.operands[0], op.operands[1]), y = Aicode.shape(op.results[0]).shape
                return [Aicode.Work(kind: .convolution, shape: shape(x) + shape(w) + y, elements: [element(x), element(w)],
                                    masked: false, added: op.added, flops: 2 * y.reduce(1, *) * shape(w).dropFirst().reduce(1, *))]
            case "dataflow.invoke_v1":
                // The attention, its graph carried in the call (`Aicode.Block.attention`): one operation of Core AI's.
                guard let inner = op.body else { return [] }
                let (q, k, v) = (shape(op.operands[0]), shape(op.operands[1]), shape(op.operands[2]))
                return [Aicode.Work(kind: .attention, shape: q + k + [v.last ?? 1], elements: op.operands.prefix(3).map(element),
                                    masked: op.operands.count > 3, added: op.added, flops: work(inner).reduce(0) { $0 + $1.flops })]
            default:
                return op.body.map(work) ?? []
            }
        }
    }
}
