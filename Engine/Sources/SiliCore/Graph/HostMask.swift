import Foundation

/// **A boolean table `[rows, keys]` of the CPU's, read a row at a time** (`NeutralGraph.Program.mask`): the comparisons
/// that make it, down to operands that hold no more than a row, a column or a table the CPU computed. Computed whole like
/// another value (`tables`), the mask of a prefix of 4116 rows took each of its four comparisons 17 million values in f64
/// and two indices for each: 80 % of the gap before a block's first call (the M5 Pro, under `sample`), and
/// memory no plan counts, four times as much at twice the rows.
struct HostMask: Sendable {
    let rows: Int, keys: Int
    fileprivate let term: Term

    fileprivate indirect enum Term: Sendable {
        /// Values computed, `row` and `key` what one more row or key moves by (0 where they repeat).
        case values([Double], row: Int, key: Int)
        case compared(@Sendable (Double, Double) -> Bool, Term, Term)
    }

    /// Row `i`: 1 a key the row sees, 0 one it does not.
    func row(_ i: Int) -> [Double] { Self.row(term, i, keys) }

    private static func row(_ t: Term, _ i: Int, _ keys: Int) -> [Double] {
        switch t {
        case .values(let v, let row, let key):
            if key == 1 { return Array(v[(i * row)..<(i * row + keys)]) }
            return [Double](repeating: v[i * row], count: keys)
        case .compared(let f, let a, let b):
            var x = Self.row(a, i, keys)
            let y = Self.row(b, i, keys)
            for k in 0..<keys { x[k] = f(x[k], y[k]) ? 1 : 0 }
            return x
        }
    }
}

extension NeutralGraph.Program {
    /// **The boolean table `v` a row at a time**, from the same `inputs` as `tables` and by the same operations
    /// (`HostInterpreter.comparisons`): a comparison is read through, and a view that only adds axes of 1 before the last
    /// two; anything else is computed whole, as `tables` does.
    func mask(_ v: String, given inputs: [String: HostTensor] = [:]) throws -> HostMask {
        var host = HostInterpreter(cpu, sizes: sizes, alias: alias, values: inputs, constants: constants)
        guard let shape = try host.shape(v), shape.count >= 2, shape.dropLast(2).allSatisfy({ $0 == 1 }) else { throw Failure("\(v): not a mask [rows, keys]") }
        let (rows, keys) = (shape[shape.count - 2], shape[shape.count - 1])

        func term(_ v: String) throws -> HostMask.Term {
            if let n = host.nodes[host.resolved(v)], host.values[n.name] == nil {
                if let f = HostInterpreter.comparisons[n.op] { return .compared(f, try operand(n.args[0], n), try operand(n.args[1], n)) }
                if ["unsqueeze.default", "view.default"].contains(n.op), let x = n.args.first?.named, let from = try host.shape(x), let to = try host.shape(v),
                   from.count >= 2, from.suffix(2) == to.suffix(2), to.dropLast(2).allSatisfy({ $0 == 1 }) { return try term(x) }
            }
            let x = try host.value(v), key = x.shape.last ?? 1, row = x.shape.count < 2 ? 1 : x.shape[x.shape.count - 2]
            guard x.imaginary == nil, x.shape.dropLast(2).allSatisfy({ $0 == 1 }), [1, keys].contains(key), [1, rows].contains(row) else {
                throw Failure("\(v): \(x.shape) in a mask [\(rows), \(keys)]")
            }
            return .values(x.real, row: row == 1 ? 0 : key, key: key == 1 ? 0 : 1)
        }
        func operand(_ a: NeutralGraph.Argument, _ n: NeutralGraph.Node) throws -> HostMask.Term {
            if let v = a.named { return try term(v) }
            return .values([try host.number(a, n)], row: 0, key: 0)
        }
        return HostMask(rows: rows, keys: keys, term: try term(v))
    }
}
