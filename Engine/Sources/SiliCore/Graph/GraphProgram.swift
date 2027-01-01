import Foundation

/// **A program's operations outside its classes, sorted by what each reads** (`NeutralGraph.program`), by rules of the
/// engine that name nothing of the module:
///
///     what an operation reads                                   where it runs
///     neither a weight nor rows of data, outside the published   the CPU (`cpu`): the tables of positions, the masks of
///       element                                                    padding, a function of an input without rows
///     a weight or a value of the published element, no rows      an edge of one row (`Part.rows` false), before the
///       of data                                                    blocks
///     rows of data (an input of rows, a class's output)          an edge of rows (`Part.rows` true), one a run of
///                                                                  operations joined by their values
///     a class's outputs alone, no weight, no input               the layout of the rows (`layout`): the classes' calls,
///                                                                  the rows of groups put together
///
/// A conversion to the published element is the engine's arithmetic: never the CPU's, whose values cross into a function
/// in the widest element they were computed in — but the arithmetic of an input without rows, and a table of rows (a rotation's, cast before the classes read it),
/// which the CPU rounds as a function would and the passes read in their rows of it. The operations that give their operand unchanged (a clone, an alias, a
/// concatenation of one part, or of one beside parts of no element, a split of one part, a padding by nothing, a selection of every index along an axis) are their
/// operand, everywhere (`alias`); a class's call's results are the call's.
extension NeutralGraph {
    /// **The operations outside the classes of `variant`, sorted** (above), at `sizes` (the variant's).
    public func program(in variant: Variant, at sizes: [String: Int]) throws -> Program {
        var sorter = ProgramSorter(variant, published: published, sizes: sizes)
        return try sorter.sort()
    }

    /// A program sorted: the CPU's operations in order and the values of them a function reads; the edges, the one of one
    /// row first, then those of rows in the order they run; the layout's operations; every identity's operand; the
    /// sizes it was sorted at, and every value's type.
    public struct Program: Sendable, CustomStringConvertible {
        public let sizes: [String: Int]
        /// The program's inputs by their names; its outputs, each value's name as an output.
        public let inputs: [String]
        public let outputs: [String: String]
        public let types: [String: Tensor]
        public let cpu: [Node]
        public let crossing: [String]
        public let parts: [Part]
        public let layout: [Node]
        public let alias: [String: String]
        /// The graph's constants (a table of frequencies), which the CPU's operations may read.
        public let constants: [Constant]
        /// Every node the program runs outside its classes, by its name. Held, not made at each asking: a block's drawing asks
        /// it for every value of every call (`result`), some 3 s of a drawing of 3.9 (the M5 Pro, under `sample`).
        let made: [String: Node]

        init(sizes: [String: Int], inputs: [String], outputs: [String: String], types: [String: Tensor], cpu: [Node], crossing: [String],
             parts: [Part], layout: [Node], alias: [String: String], constants: [Constant]) {
            (self.sizes, self.inputs, self.outputs, self.types, self.cpu) = (sizes, inputs, outputs, types, cpu)
            (self.crossing, self.parts, self.layout, self.alias, self.constants) = (crossing, parts, layout, alias, constants)
            made = Dictionary((cpu + parts.flatMap(\.nodes) + layout).map { ($0.name, $0) }) { a, _ in a }
        }

        /// An edge: whether it computes rows, its operations in order, the values it reads from outside it (inputs, the
        /// CPU's, another edge's, a class's) and those it writes (read outside it, or the program's outputs).
        public struct Part: Sendable {
            public let rows: Bool
            public let nodes: [Node]
            public let reads: [String]
            public let writes: [String]
        }

        /// **A value by its place**, stable at every size where the graph's own names are not (the tracer numbers each
        /// variant's nodes apart): an input or an output of the program by its name; what a class reads, `<class>.in<k>`
        /// of the first call that reads it; what a class gives, `<class>.out`; anything else, the graph's name.
        public func place(_ v: String) -> String {
            if let o = outputs[v] { return o }
            if inputs.contains(v) { return v }
            for n in layout where n.op == "call" {
                if n.name == v, let c = n.graph { return "\(c).out" }
                if let k = n.args.firstIndex(where: { $0.named.map(resolved) == v }), let c = n.graph { return "\(c).in\(k)" }
            }
            return v
        }

        func resolved(_ v: String) -> String { alias[v].map(resolved) ?? v }

        /// `v`'s rows: the first axis of a matrix, the second of `[1, rows, width]` — or of `[1, rows, heads, dim]`, where
        /// the graph says that axis alone holds rows (a layer's keys); nil, a value of no rows.
        func rows(_ v: String) throws -> Int? {
            guard let t = types[v] else { return nil }
            let s = try t.shape(sizes)
            if s.count == 4, s[0] == 1, t.rows == [1] { return s[1] }
            return s.count == 2 ? s[0] : s.count == 3 && s[0] == 1 ? s[1] : nil
        }

        /// **The groups of rows of a class's result**: the parts of the concatenation the layout made its stream of, back
        /// through the calls before it (each call's stream: its argument of as many rows, the first); none where the
        /// stream is no concatenation of the layout's.
        public func groups(of v: String) throws -> [Range<Int>] { try layoutParts(of: v).map(\.rows) }

        /// **The sizes a value of the CPU depends on**: those its operations' arguments and results name, back to the
        /// program's inputs.
        public func sizes(of v: String) -> Set<String> {
            let made = Dictionary(cpu.map { ($0.name, $0) }) { a, _ in a }
            var seen = Set<String>(), all = Set<String>(), stack = [resolved(v)]
            func walk(_ a: Argument) {
                switch a {
                case .value(let x): stack.append(resolved(x))
                case .size(let e): all.formUnion(e.names)
                case .list(let xs): xs.forEach(walk)
                default: break
                }
            }
            while let x = stack.popLast() {
                guard seen.insert(x).inserted, let n = made[x] else { continue }
                n.args.forEach(walk)
                n.kwargs.values.forEach(walk)
                for case .tensor(let t)? in n.results { for case .size(let e) in t.shape { all.formUnion(e.names) } }
            }
            return all
        }

        public var description: String {
            var s = ["cpu: \(cpu.count) operations, crossing \(crossing)"]
            for (i, p) in parts.enumerated() {
                s.append("edge \(i) (\(p.rows ? "rows" : "one row")): \(p.nodes.map(\.op).joined(separator: " "))")
                s.append("   reads \(p.reads), writes \(p.writes)")
            }
            s.append("layout: \(layout.map(\.op).joined(separator: " "))")
            return s.joined(separator: "\n")
        }
    }
}

/// The sorter of one variant's program (`NeutralGraph.program`).
private struct ProgramSorter {
    typealias G = NeutralGraph
    let variant: G.Variant
    let published: String
    let sizes: [String: Int]
    var producer: [String: Int] = [:]
    var types: [String: G.Tensor] = [:]
    var alias: [String: String] = [:]

    init(_ variant: G.Variant, published: String, sizes: [String: Int]) {
        (self.variant, self.published, self.sizes) = (variant, published, sizes)
        for t in variant.inputs { types[t.name] = t }
        for (i, n) in variant.nodes.enumerated() {
            producer[n.name] = i
            if n.results.count == 1, case .tensor(let t)? = n.results[0] { types[n.name] = t }
        }
    }

    func resolved(_ v: String) -> String { alias[v].map(resolved) ?? v }
    func node(_ v: String) -> G.Node? { producer[v].map { variant.nodes[$0] } }

    func reads(_ n: G.Node) -> [String] { n.operands.map(resolved) }

    /// The operand `n` gives unchanged, if it does.
    func identity(_ n: G.Node) throws -> String? {
        let a = n.args
        switch n.op {
        case "alias.default", "clone.default":
            return a.first?.named
        case "cat.default":
            // One part of any element, the others of none (a part of a size at 0): that part.
            guard case .list(let xs)? = a.first else { return nil }
            let full = try xs.filter { x in try x.named.flatMap { types[$0] }.map { try $0.shape(sizes).reduce(1, *) > 0 } ?? true }
            guard full.count == 1 else { return nil }
            return full[0].named
        case "getitem":
            // A call's result, or the one part of a split in one.
            guard let s = a.first?.named, let p = node(s), a.count == 2, case .int(0) = a[1] else { return nil }
            if p.op == "call" { return s }
            guard p.op == "split_with_sizes.default", p.args.count >= 2, case .list(let parts) = p.args[1], parts.count == 1 else { return nil }
            return p.args[0].named
        case "constant_pad_nd.default":
            guard a.count >= 2, case .list(let pads) = a[1], pads.allSatisfy({ $0 == .int(0) }) else { return nil }
            return a[0].named
        case "index_select.default":
            // Every index along the axis, in order: `arange(0, n)` of the axis's size.
            guard a.count == 3, let x = a[0].named, let i = a[2].named, let r = node(i), r.op == "arange.start_step",
                  r.args.first == .int(0), let t = types[x], let o = types[n.name], try t.shape(sizes) == o.shape(sizes) else { return nil }
            return x
        default:
            return nil
        }
    }

    /// **A gather of a weight's rows by an index** (`index.Tensor` of one index along the first axis, `index_select`
    /// along it): the CPU's where the CPU computes the index, reading those rows alone from the file (`Program.tables`'s
    /// `rows`), as an embedding table is read.
    func gathersRows(_ n: G.Node, weights: Set<String>) -> Bool {
        guard let w = n.args.first?.named.map(resolved), weights.contains(w) else { return false }
        switch n.op {
        case "index.Tensor": if n.args.count == 2, case .list(let xs) = n.args[1], xs.count == 1, xs[0].named != nil { return true }
        case "index_select.default": return n.args.count == 3 && n.args[1] == .int(0) && n.args[2].named != nil
        default: break
        }
        return false
    }

    /// **Whether a weight reads what is computed from `input`, or a class takes it as its stream**: forward through every
    /// operation but the calls.
    func feeds(_ input: String, weights: Set<String>) throws -> Bool {
        var readers: [String: [G.Node]] = [:]
        for n in variant.nodes where alias[n.name] == nil { for v in Set(reads(n)) { readers[v, default: []].append(n) } }
        var seen = Set<String>(), pending = [input]
        while let v = pending.popLast() {
            guard seen.insert(v).inserted else { continue }
            for n in readers[v] ?? [] {
                if n.op == "call" {
                    if try stream(of: n) == v { return true }
                    continue
                }
                if reads(n).contains(where: weights.contains) { return true }
                pending.append(n.name)
            }
        }
        return false
    }

    /// A call's stream: its first operand of rows as many as its first result's.
    func stream(of call: G.Node) throws -> String? {
        func rows(_ t: G.Tensor) throws -> Int? { try t.rows.first.map { try t.shape(sizes)[$0] } }
        guard case .tensor(let r)?? = call.results.first, let n = try rows(r) else { return nil }
        for v in reads(call) { if let t = types[v], try rows(t) == n { return v } }
        return nil
    }

    mutating func sort() throws -> G.Program {
        let nodes = variant.nodes
        for n in nodes { if let x = try identity(n) { alias[n.name] = x } }
        let inputs = Dictionary(uniqueKeysWithValues: variant.inputs.map { ($0.name, $0) })
        let weights = Set(variant.weights.map(\.name))
        // What each value depends on: a weight, rows of data (an input of rows, a class's result).
        var weighted = Set<String>(), data = Set<String>()
        // An input of rows is data where a weight reads what is computed from it, or a class takes it as its stream: in an
        // integer or boolean element it is an index the CPU reads (a row's position, its picture); in a float one that
        // only gives other values (a position, fractional), the CPU's tables of positions.
        for t in variant.inputs where !t.rows.isEmpty && (t.element.hasPrefix("float") || t.element.hasPrefix("bfloat") || t.element == published) {
            if try feeds(t.name, weights: weights) { data.insert(t.name) }
        }
        for n in nodes where alias[n.name] == nil {
            let r = reads(n)
            if n.op == "call" || r.contains(where: data.contains) { data.insert(n.name) }
            if n.op == "call" || r.contains(where: weighted.contains) || (!gathersRows(n, weights: weights) && r.contains(where: weights.contains)) {
                weighted.insert(n.name)
            }
        }
        enum Place: Equatable { case cpu, oneRow, rows, call }
        var place: [String: Place] = [:]
        for n in nodes where alias[n.name] == nil {
            if n.op == "call" { place[n.name] = .call; continue }
            // A constant in an operand's type (`new_zeros`): the CPU's, whatever its element; it reads no value.
            if G.Program.typeOnly.contains(n.op) { place[n.name] = .cpu; continue }
            let element = types[n.name]?.element
            // An input without rows re-laid (an axis of 1 added) is the CPU's as the input is: its conversion out of the
            // published element, exact, the CPU's too. So is its arithmetic in the published element (a time brought to its
            // scale before its table), each result rounded there as the module rounds it: a function in f16 would not.
            let relaid = ["unsqueeze.default", "view.default", "reshape.default", "mul.Tensor", "div.Tensor", "add.Tensor", "sub.Tensor"].contains(n.op)
                && reads(n).allSatisfy { inputs[$0].map { $0.rows.isEmpty } ?? (place[$0] == .cpu) }
            // A table of rows of the CPU's in the published element (a rotation's `.to(dtype)`), and the slices of its rows:
            // the CPU's too, rounded as a function rounds, so that it crosses whole (a pass reads its rows of it).
            let table = ["_to_copy.default", "slice.Tensor", "unsqueeze.default", "view.default", "reshape.default"].contains(n.op)
                && !(types[n.name]?.rows.isEmpty ?? true) && !reads(n).isEmpty && reads(n).allSatisfy { place[$0] == .cpu }
            if !weighted.contains(n.name), !data.contains(n.name), element != published || relaid || table,
               !reads(n).contains(where: { place[$0] == .oneRow }) {
                place[n.name] = .cpu
            } else if !data.contains(n.name), types[n.name]?.rows.isEmpty ?? true {
                place[n.name] = .oneRow
            } else {
                place[n.name] = .rows
            }
        }
        // A value of weights alone that edges of rows alone read (a norm's gain `1 + w`) goes with them: the function that
        // reads it computes it, as a class's does.
        var readers: [String: Set<String>] = [:]
        for n in nodes where alias[n.name] == nil { for v in reads(n) { readers[v, default: []].insert(n.name) } }
        // Back from the last: a value of such values (`w.float() + 1`) goes with its readers too.
        var ofWeights = Set<String>()
        for n in nodes where place[n.name] == .oneRow && reads(n).allSatisfy({ weights.contains($0) || ofWeights.contains($0) }) { ofWeights.insert(n.name) }
        for n in nodes.reversed() where ofWeights.contains(n.name) {
            if let r = readers[n.name], !r.isEmpty, r.allSatisfy({ place[$0] == .rows }) { place[n.name] = .rows }
        }
        // The edges of rows: runs joined by their values (a union of each operation and those of rows it reads).
        var root: [String: String] = [:]
        func find(_ v: String) -> String { var v = v; while let r = root[v], r != v { v = r }; return v }
        let rowNodes = nodes.filter { place[$0.name] == .rows }
        for n in rowNodes { root[n.name] = n.name }
        // A concatenation of rows that reads a class's result lays rows out, whatever its other parts are: an edge
        // computes those (an embedding beside a class's refined rows), and writes them where the concatenation puts them.
        func lays(_ n: G.Node) -> Bool {
            guard n.op == "cat.default", reads(n).contains(where: { place[$0] == .call }), let t = types[n.name] else { return false }
            var axis = 0
            if n.args.count > 1, case .int(let a) = n.args[1] { axis = a < 0 ? a + t.shape.count : a }
            return t.rows.contains(axis)
        }
        for n in rowNodes where !lays(n) {
            for v in reads(n) where place[v] == .rows { root[find(v)] = find(n.name) }
        }
        var groups: [String: [G.Node]] = [:], order: [String] = []
        for n in rowNodes {
            let r = find(n.name)
            if groups[r] == nil { order.append(r) }
            groups[r, default: []].append(n)
        }
        let outputs = Set(variant.outputs.compactMap { $0.value.named.map(resolved) })
        func part(_ ns: [G.Node], rows: Bool) -> G.Program.Part {
            let inside = Set(ns.map(\.name))
            var reads: [String] = []
            for n in ns { for v in self.reads(n) where !inside.contains(v) && !reads.contains(v) && (types[v] != nil || inputs[v] != nil) { reads.append(v) } }
            let writes = ns.map(\.name).filter { outputs.contains($0) || !(readers[$0] ?? []).isSubset(of: inside) }
            return G.Program.Part(rows: rows, nodes: ns, reads: reads, writes: writes)
        }
        var parts: [G.Program.Part] = []
        let one = nodes.filter { place[$0.name] == .oneRow }
        if !one.isEmpty { parts.append(part(one, rows: false)) }
        var layout = nodes.filter { place[$0.name] == .call }
        for r in order {
            let ns = groups[r]!
            // What reads nothing but the classes' results and itself lays rows out.
            if ns.allSatisfy({ reads($0).allSatisfy { place[$0] == .call || place[$0] == .rows } }) {
                layout += ns
            } else {
                parts.append(part(ns, rows: true))
            }
        }
        layout.sort { producer[$0.name]! < producer[$1.name]! }
        let cpu = nodes.filter { place[$0.name] == .cpu }
        let crossing = cpu.map(\.name).filter { !(readers[$0] ?? []).allSatisfy { place[$0] == .cpu } }
        var named: [String: String] = [:]
        for o in variant.outputs { if let v = o.value.named { named[resolved(v)] = o.name } }
        return G.Program(sizes: sizes, inputs: variant.inputs.map(\.name), outputs: named, types: types, cpu: cpu, crossing: crossing,
                         parts: parts, layout: layout, alias: alias, constants: variant.constants)
    }
}
