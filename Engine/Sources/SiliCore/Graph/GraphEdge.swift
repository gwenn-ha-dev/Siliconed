import Foundation

/// **An edge of the program written** (`NeutralGraph.edge`): its operations of sense planned over the rows it computes,
/// then written in the engine's vocabulary (`Aicode.Flow`). The plan changes no number; each of its rules is an exact
/// equivalence, and none names the module:
///
///     a value of rows                      carried `[1, rows, width]`, the flow's rows; a reshape that adds or drops
///                                            only leading axes of size 1 is no operation
///     an input of the program              a tensor the loop writes in f32, declared without its axes of size 1 (an
///                                            input of rows `[1, rows, width]`), rounded to the GPU's element past the
///                                            moves that follow its read (reshape, permutation, slice, concatenation),
///                                            before the first operation that computes; the program's outputs in f32
///     a slice of rows                      taken where its operand is read, through the operations that compute each
///                                            row from its own and the concatenations of rows; where it would cut into
///                                            a class's result, the edge reads the smallest group of rows of the layout
///                                            that holds it (`Program.groups`), the rest of the slice after them
///     `where` on a mask the CPU fixes      the rows of either side in runs, joined: the false rows the other side's,
///       at the function's sizes              the true ones the chosen value repeated; what fed only the true rows no
///                                            longer computed
///     `where` on a mask of a size the      a tensor given at the call, the mask's complement r in f32 `[1, rows, 1]`
///       declaration rounds to a palier       (`.keep`), the blend b · r + (1 − r) · a; the input of that size read at
///                                            the palier, the rows the graph's padding repeats over it taken from it
///
/// A palier: the program sorted where `NeutralGraph.paliered` reads the size (one less where the graph pads below it:
/// its padding reaches the palier, the function's shapes), `paliers` the palier of each such size. The function's names are the values' places (`Program.place`).
extension NeutralGraph {
    /// **Edge `part` of `program` planned and written** (above), `paliers` the sizes the declaration rounds.
    public func edge(_ part: Program.Part, in program: Program, paliers: [String: Int] = [:]) throws -> Edge {
        let s = try senses(of: part, in: program)
        var planner = EdgePlanner(s, program: program, published: published, paliers: paliers, what: "\(name) edge \(part.writes)")
        let edge = try planner.plan()
        for x in edge.senses {
            let values = try (x.args + x.values).compactMap { v in try edge.types[v].map { (name: v, shape: try $0.shape(program.sizes)) } }
            try Self.refuseEmpty("\(x)", values, what: "\(name) edge \(part.writes)")
        }
        return edge
    }

    /// **An edge planned**: its rows, the first row of the group it reads of a class's result (0 where none), its
    /// operations in order, what each value it reads is, what it writes, every value's type, the function's name of
    /// each value it reads or writes (`Program.place`), each weight's name in the file.
    public struct Edge: Sendable {
        public let rows: Int
        public let from: Int
        public let senses: [Sense]
        public let reads: [String: Source]
        public let writes: [String]
        public let types: [String: Tensor]
        public let names: [String: String]
        public let files: [String: String]
        /// The program's inputs and outputs: declared without their axes of size 1.
        let io: Set<String>
        let published: String

        /// What a value an edge reads is: an input of the program (`input`), the CPU's (`table`), the complement in f32
        /// of the CPU's mask of the size a declaration rounds to a palier, written at each call (`keep`, that size), a
        /// class's result at the edge's rows (`rows`), another edge's (`value`).
        public enum Source: Sendable, Hashable { case input, table, keep(String), rows, value }

        /// **The edge's function**, written into `f` (`Block.Edge`'s body).
        public func write(_ f: Aicode.Flow) throws {
            var w = EdgeWriter(self, f)
            try w.write()
        }
    }
}

/// The planner of one edge (`NeutralGraph.edge`).
private struct EdgePlanner {
    typealias G = NeutralGraph
    let s: G.Senses
    let program: G.Program
    let published: String
    let paliers: [String: Int]
    let what: String
    let made: [String: G.Sense]
    let readers: [String: [G.Sense]]
    let inputs: Set<String>
    var types: [String: G.Tensor]
    var out: [G.Sense] = []
    var memo: [String: String] = [:]
    var reads: [String: G.Edge.Source] = [:]
    var group: Range<Int>?

    init(_ s: G.Senses, program: G.Program, published: String, paliers: [String: Int], what: String) {
        (self.s, self.program, self.published, self.paliers, self.what) = (s, program, published, paliers, what)
        var made: [String: G.Sense] = [:], readers: [String: [G.Sense]] = [:]
        for x in s.senses {
            for v in x.values { made[v] = x }
            for a in Set(x.args) { readers[a, default: []].append(x) }
        }
        (self.made, self.readers, inputs) = (made, readers, Set(s.inputs.map(\.name)))
        var types = s.types
        for t in s.inputs { types[t.name] = t }
        self.types = types
    }

    func refuse(_ why: String) -> Failure { Failure("\(what): \(why)") }
    func isWeight(_ v: String) -> Bool { s.files[v] != nil }

    func type(_ v: String) throws -> G.Tensor {
        guard let t = types[v] else { throw refuse("\(v) has no type") }
        return t
    }

    static func dims(_ t: G.Tensor) -> [Int] { t.shape.map { if case .fixed(let n) = $0 { n } else { -1 } } }

    /// The rows' axis of a type: a matrix's first, `[1, rows, width]`'s second, where the graph says it is the rows'; nil,
    /// none. A table of no rows `[1, 2, width]` has none: its parts are slices of it, not rows taken where it is computed.
    static func rowsAxis(_ t: G.Tensor) -> Int? {
        let d = dims(t), axis = d.count == 2 ? 0 : d.count == 3 && d[0] == 1 ? 1 : nil
        return axis.flatMap { t.rows.contains($0) ? $0 : nil }
    }

    func rows(_ v: String) throws -> Int? { let t = try type(v); return Self.rowsAxis(t).map { Self.dims(t)[$0] } }

    static func resized(_ t: G.Tensor, rows n: Int, name: String) -> G.Tensor {
        var d = t.shape
        d[rowsAxis(t)!] = .fixed(n)
        return G.Tensor(name: name, element: t.element, shape: d, rows: t.rows)
    }

    /// Whether `kind` computes each row of its result from the same row of its operands.
    static func rowwise(_ kind: G.Kind) -> Bool {
        switch kind {
        case .products, .rmsNorm, .layerNorm, .modulate, .gelu, .cast, .tanh, .silu, .add, .mul, .shifted, .scaled, .swiGLU: true
        default: false
        }
    }

    /// The palier of a size a CPU value depends on, if any.
    func palier(of v: String) -> Int? { program.sizes(of: v).compactMap { paliers[$0] }.first }

    mutating func emit(_ kind: G.Kind, _ args: [String], as name: String, _ t: G.Tensor) {
        out.append(G.Sense(values: [name], kind: kind, args: args))
        types[name] = t
    }

    mutating func plan() throws -> G.Edge {
        let writes = try s.outputs.map { try whole($0) }
        var rows = group?.count ?? 1
        if group == nil {
            var counts = Set<Int>()
            for o in s.outputs where try type(o).shape.count == 3 { if let n = try self.rows(o) { counts.insert(n) } }
            guard counts.count <= 1 else { throw refuse("writes rows of \(counts.sorted()) rows") }
            rows = counts.first ?? 1
        }
        // What an attempt left that no write reads.
        var live = Set(writes)
        for x in out.reversed() where !live.isDisjoint(with: x.values) { live.formUnion(x.args) }
        out = out.filter { !live.isDisjoint(with: $0.values) }
        reads = reads.filter { live.contains($0.key) }
        var names: [String: String] = [:]
        for (v, source) in reads {
            if case .keep = source { names[v] = program.place(String(v.dropLast(".keep".count))) + ".keep" } else { names[v] = program.place(v) }
        }
        for (o, w) in zip(s.outputs, writes) { names[w] = program.place(o) }
        let io = Set(program.inputs).union(program.outputs.keys).union(writes.filter { program.outputs[$0] != nil })
        return G.Edge(rows: rows, from: group?.lowerBound ?? 0, senses: out, reads: reads, writes: writes, types: types,
                      names: names, files: s.files, io: io, published: published)
    }

    /// An input of the edge read: what it is (`Source`); an input of a palier's size at the palier.
    mutating func read(_ v: String) throws -> String {
        if program.inputs.contains(v) {
            reads[v] = .input
            let t = try type(v), symbolic = program.types[v]?.shape ?? []
            var shape = t.shape
            for (k, d) in symbolic.enumerated() {
                if case .size(let e) = d, let p = paliers[e.source] { shape[k] = .fixed(p) }
            }
            types[v] = G.Tensor(name: v, element: t.element, shape: shape, rows: t.rows)
        } else if program.crossing.contains(v) {
            reads[v] = .table
        } else if program.layout.contains(where: { $0.name == v && $0.op == "call" }) {
            guard group == nil else { throw refuse("\(v) read whole and by its group \(group!)") }
            group = 0..<(try rows(v) ?? 1)
            reads[v] = .rows
        } else {
            reads[v] = .value
        }
        return v
    }

    /// **`v` whole**: the name of the value computing it.
    mutating func whole(_ v: String) throws -> String {
        if let m = memo[v] { return m }
        if isWeight(v) { return v }
        if inputs.contains(v) {
            let r = try read(v)
            memo[v] = r
            return r
        }
        guard let x = made[v] else { throw refuse("\(v): computed by nothing") }
        let r: String
        switch x.kind {
        case .slice(let axis, let start, let size) where try Self.rowsAxis(type(x.args[0])) == axis:
            r = try sliced(x, start..<start + size)
        case .choice:
            r = try choice(x)
        case .concat(let axis) where try Self.rowsAxis(type(v)) == axis:
            r = try palierInput(x) ?? whole(of: x)
        default:
            r = try whole(of: x)
        }
        memo[v] = r
        return r
    }

    /// `x` as the graph writes it, its operands whole.
    mutating func whole(of x: G.Sense) throws -> String {
        let args = try x.args.map { try whole($0) }
        out.append(G.Sense(values: x.values, kind: x.kind, args: args))
        for v in x.values { memo[v] = v }
        return x.values[0]
    }

    /// **`v`'s rows `r` alone**, where they can be taken exactly from what computes them; nil where not.
    mutating func exact(_ v: String, _ r: Range<Int>) throws -> String? {
        guard !isWeight(v), let n = try rows(v) else { return nil }
        if r == 0..<n { return try whole(v) }
        let key = "\(v)@\(r.lowerBound)..<\(r.upperBound)"
        if let m = memo[key] { return m }
        let t = try type(v)
        var result: String?
        if inputs.contains(v) {
            // A class's result, read by its group of rows alone.
            guard program.layout.contains(where: { $0.name == v && $0.op == "call" }), try program.groups(of: v).contains(r) else { return nil }
            guard group == nil || group == r else { throw refuse("\(v) read by two groups, \(group!) and \(r)") }
            group = r
            reads[v] = .rows
            types[v] = Self.resized(t, rows: r.count, name: v)
            result = v
        } else if let x = made[v], x.values.count == 1 {
            switch x.kind {
            case let k where Self.rowwise(k):
                var args: [String] = []
                for a in x.args {
                    if try isWeight(a) || rows(a) != n { args.append(try whole(a)); continue }
                    guard let y = try exact(a, r) else { return nil }
                    args.append(y)
                }
                emit(k, args, as: key, Self.resized(t, rows: r.count, name: key))
                result = key
            case .reshape(let d):
                let from = Self.dims(try type(x.args[0])), to = Self.dims(t)
                guard from.drop(while: { $0 == 1 }) == to.drop(while: { $0 == 1 }), let y = try exact(x.args[0], r) else { return nil }
                var e = d
                e[Self.rowsAxis(t)!] = .fixed(r.count)
                emit(.reshape(e), [y], as: key, Self.resized(t, rows: r.count, name: key))
                result = key
            case .concat(let axis) where axis == Self.rowsAxis(t):
                var at = 0
                for a in x.args {
                    guard let m = try rows(a) else { return nil }
                    if r.lowerBound >= at && r.upperBound <= at + m { result = try exact(a, r.lowerBound - at..<r.upperBound - at); break }
                    at += m
                }
            case .slice(let axis, let start, _) where try Self.rowsAxis(type(x.args[0])) == axis:
                result = try exact(x.args[0], r.lowerBound + start..<r.upperBound + start)
            default:
                result = nil
            }
        }
        if let result { memo[key] = result }
        return result
    }

    /// **A slice of rows `r` whole**: taken where its operand is read (`exact`); else over the smallest group of rows
    /// of a class's result that holds it, the rest of the slice after; else the operand whole, sliced.
    mutating func sliced(_ x: G.Sense, _ r: Range<Int>) throws -> String {
        let (a, v) = (x.args[0], x.values[0])
        if let y = try exact(a, r) { return y }
        guard case .slice(let axis, _, _) = x.kind else { preconditionFailure() }
        let n = try rows(a)
        var groups: [Range<Int>] = []
        for i in s.inputs where program.layout.contains(where: { $0.name == i.name && $0.op == "call" }) {
            guard try rows(i.name) == n else { continue }
            groups += try program.groups(of: i.name).filter { $0.lowerBound <= r.lowerBound && r.upperBound <= $0.upperBound }
        }
        for g in groups.sorted(by: { $0.count < $1.count }) {
            guard let y = try exact(a, g) else { continue }
            emit(.slice(axis: axis, start: r.lowerBound - g.lowerBound, size: r.count), [y], as: v, try type(v))
            return v
        }
        return try whole(of: x)
    }

    /// **`where(mask, a, b)`** (b where the mask is false): on a mask of a palier's size, the blend; on one the CPU
    /// fixes, the runs of either side joined.
    mutating func choice(_ x: G.Sense) throws -> String {
        let (m, a, b, v) = (x.args[0], x.args[1], x.args[2], x.values[0])
        let t = try type(v)
        guard program.crossing.contains(m), let n = try rows(v), let axis = Self.rowsAxis(t) else { throw refuse("\(x): a mask the CPU does not compute") }
        let width = Self.dims(t).last!
        if let size = program.sizes(of: m).first(where: { paliers[$0] != nil }) {
            let keep = m + ".keep"
            reads[keep] = .keep(size)
            types[keep] = G.Tensor(name: keep, element: "float32", shape: [.fixed(n), .fixed(1)], rows: [0])
            let (bb, aa) = (try whole(b), try whole(a))
            emit(.mul, [bb, keep], as: v + ".kept", t)
            let f32 = types[keep]!
            emit(.scaled(-1), [keep], as: keep + ".negated", f32)
            emit(.shifted(1), [keep + ".negated"], as: m + ".chosen", f32)
            emit(.mul, [m + ".chosen", aa], as: v + ".chosen", t)
            emit(.add, [v + ".kept", v + ".chosen"], as: v, t)
            return v
        }
        guard let mask = try program.tables([m])[m]?.bools, mask.count == n else { throw refuse("\(x): a mask not one a row") }
        var runs: [(Range<Int>, Bool)] = []
        for (i, chosen) in mask.enumerated() {
            if let last = runs.last, last.1 == chosen { runs[runs.count - 1].0 = last.0.lowerBound..<i + 1 } else { runs.append((i..<i + 1, chosen)) }
        }
        var parts: [String] = []
        for (r, chosen) in runs {
            if chosen {
                let name = "\(v)@\(r.lowerBound)..<\(r.upperBound)"
                emit(.repeated([r.count, 1]), [try whole(a)], as: name, G.Tensor(name: name, element: t.element, shape: [.fixed(r.count), .fixed(width)], rows: [0]))
                parts.append(name)
            } else if let y = try exact(b, r) {
                parts.append(y)
            } else {
                let y = try whole(b), name = "\(v)@\(r.lowerBound)..<\(r.upperBound)"
                emit(.slice(axis: axis, start: r.lowerBound, size: r.count), [y], as: name, Self.resized(t, rows: r.count, name: name))
                parts.append(name)
            }
        }
        if parts.count == 1 { return parts[0] }
        emit(.concat(axis: axis), parts, as: v, t)
        return v
    }

    /// **An input of a palier's size, its padding repeated over it**: the concatenation of the input and of rows taken
    /// from it alone, as many as the palier, read only where a `where` on a mask of that palier replaces it — the input
    /// read at the palier; nil where `x` is not one.
    mutating func palierInput(_ x: G.Sense) throws -> String? {
        guard let first = x.args.first, inputs.contains(first), program.inputs.contains(first),
              let axis = Self.rowsAxis(try type(first)), case .size(let e)? = program.types[first]?.shape[axis],
              let p = paliers[e.source], try rows(x.values[0]) == p else { return nil }
        func from(_ v: String) -> Set<String> {
            if inputs.contains(v) { return [v] }
            guard let m = made[v] else { return [] }
            return m.args.filter { !isWeight($0) }.reduce(into: Set<String>()) { $0.formUnion(from($1)) }
        }
        guard x.args.dropFirst().allSatisfy({ from($0) == [first] }), try masked(x.values[0], palier: p) else { return nil }
        return try whole(first)
    }

    /// Whether every use of `v` reaches, row by row, the false side of a `where` on a mask of palier `p`.
    func masked(_ v: String, palier p: Int) throws -> Bool {
        guard !s.outputs.contains(v), let rs = readers[v], !rs.isEmpty else { return false }
        for r in rs {
            if case .choice = r.kind, r.args[2] == v, r.args[0] != v, r.args[1] != v, palier(of: r.args[0]) == p { continue }
            guard Self.rowwise(r.kind), r.args.first == v, r.args.dropFirst().allSatisfy({ $0 != v }), try masked(r.values[0], palier: p) else { return false }
        }
        return true
    }
}

/// **The writer of an edge's function** (`NeutralGraph.Edge.write`): each value at its carried shape (above), an input
/// of the program read in f32 and rounded at its first operation that computes.
private struct EdgeWriter {
    typealias G = NeutralGraph
    typealias Value = Aicode.Flow.Value
    let e: G.Edge
    let f: Aicode.Flow
    var env: [String: Value] = [:]
    /// Values of an input in f32 that only moves have touched: rounded where an operation computes on them.
    var raw: Set<String> = []

    init(_ e: G.Edge, _ f: Aicode.Flow) { (self.e, self.f) = (e, f) }

    func failure(_ why: String) -> Failure { Failure("edge \(e.writes): \(why)") }

    func type(_ v: String) throws -> G.Tensor {
        guard let t = e.types[v] else { throw failure("\(v) has no type") }
        return t
    }

    /// `v`'s shape in the function: the program's inputs and outputs without their axes of size 1; then a vector
    /// `[1, 1, n]`, a matrix `[1, rows, width]`, the leading axes of size 1 of the rest dropped.
    func shape(_ v: String) throws -> [Int] {
        var s = try type(v).shape.map { d -> Int in if case .fixed(let n) = d { n } else { -1 } }
        if e.io.contains(v) { s = s.filter { $0 != 1 } }
        while s.count > 3, s[0] == 1 { s.removeFirst() }
        if s.count == 3, s[0] == 1 { return s }
        let core = Array(s.drop(while: { $0 == 1 }))
        switch core.count {
        case 0: return [1, 1, 1]
        case 1: return [1, 1] + core
        case 2: return [1] + core
        default: return core
        }
    }

    /// The function's axis of `v`'s graph axis `axis`: the two shapes differ by leading axes of size 1 alone.
    func axis(_ axis: Int, of v: String) throws -> Int {
        let graph = try type(v).shape.map { d -> Int in if case .fixed(let n) = d { n } else { -1 } }, flow = try shape(v)
        guard graph.drop(while: { $0 == 1 }) == flow.drop(while: { $0 == 1 }) else { throw failure("\(v): \(graph) carried \(flow)") }
        return axis + flow.count - graph.count
    }

    func element(_ v: String) throws -> Aicode.Element? {
        switch try type(v).element {
        case e.published: nil
        case "float32": .f32
        case let x: throw failure("\(v): an element \(x) no function reads")
        }
    }

    /// `v` as an operation that moves its elements reads it: an input of the program still in f32.
    mutating func moved(_ v: String) throws -> Value {
        if let x = env[v] { return x }
        if let file = e.files[v] { return f.weight(file) }
        guard let source = e.reads[v] else { throw failure("\(v): read and never given") }
        let name = e.names[v] ?? v, x: Value
        switch source {
        case .input:
            x = f.tensor(name, try shape(v), .f32)
            raw.insert(v)
        case .table, .keep: x = f.tensor(name, try shape(v), try element(v) ?? f.element)
        case .rows: x = f.rows(name)
        case .value: x = f.tensor(name, try shape(v), try element(v))
        }
        env[v] = x
        return x
    }

    /// `v` as an operation that computes reads it: rounded to the GPU's element where it is an input in f32.
    mutating func value(_ v: String) throws -> Value {
        let x = try moved(v)
        guard raw.remove(v) != nil else { return x }
        let y = f.rounded(x)
        env[v] = y
        return y
    }

    mutating func write() throws {
        for s in e.senses { try write(s) }
        for v in e.writes {
            let name = e.names[v] ?? v
            if e.io.contains(v) { f.write(name, try moved(v), as: .f32) } else { f.write(name, try value(v), as: try element(v)) }
        }
    }

    mutating func write(_ s: G.Sense) throws {
        let (a, v) = (s.args, s.values[0])
        // Two operands of two elements computed in the result's, as PyTorch promotes them (bf16 · f32 in f32). A product
        // whose result is f32 (the model keeps the layer in f32: an input's embedding, a last layer) on its input in f32,
        // an f32 input of the program as it is, never rounded first (`plainProduct`, the file's f32 weight): a client's
        // embedding of 96 inputs in bf16 stood at 3.22e-3 of its fp32 reference, in f32 to one rounding of its output
        // 1.74e-3, its W8A8 reference's 1.76e-3 (a CPU's emulation, then the engine's own figures).
        let widen = try { switch s.kind { case .add, .mul, .modulate, .products: try type(v).element == "float32" && e.published != "float32"; default: false } }()
        let exact = if case .products = s.kind { widen } else { false }
        func operand(_ a: String) throws -> Value {
            guard widen else { return try value(a) }
            let x = try moved(a)
            if exact, raw.contains(a), try type(a).element == "float32" { return x }
            return f.wide(try value(a))
        }
        if let ys = try f.computed(s, value: operand, file: { e.files[$0] ?? $0 }) {
            for (name, y) in zip(s.values, ys) { env[name] = y }
            return
        }
        // A move: an input in f32 stays so through it.
        func moving(_ y: Value, of operands: [String]) {
            env[v] = y
            if !operands.isEmpty && operands.allSatisfy(raw.contains) { raw.insert(v) }
        }
        switch s.kind {
        case .cast(let element) where element == "float32":
            // Widened: exact, the value as it is, carried in f32 until a value reads it rounded (the identity on a value
            // of the published element: `x.float().to(bf16)`).
            env[v] = try moved(a[0])
            raw.insert(v)
        case .cast(let element):
            guard element == e.published else { throw failure("\(s): a cast to \(element)") }
            env[v] = f.rounded(try moved(a[0]))
            raw.remove(a[0])
        case .reshape:
            moving(f.reshape(try moved(a[0]), try shape(v)), of: [a[0]])
        case .permute(let p):
            guard try shape(a[0]).count == p.count else { throw failure("\(s): a permutation of \(try shape(a[0]))") }
            moving(f.transpose(try moved(a[0]), p), of: [a[0]])
        case .rearrange(let middle, let order):
            moving(f.reshape(f.transpose(f.reshape(try moved(a[0]), middle), order), try shape(v)), of: [a[0]])
        case .slice(let axis, let start, let size):
            // A weight lies as the file has it: laid on the axes a value of its shape is carried on.
            let x = try moved(a[0]), laid = e.files[a[0]] == nil ? x : f.reshape(x, try shape(a[0]))
            moving(f.slice(laid, axis: try self.axis(axis, of: a[0]), start: start, size: size), of: [a[0]])
        case .concat(let axis):
            // Each part read first: an input of the program is raw from its first read on.
            let parts = try a.map { try moved($0) }, all = a.allSatisfy(raw.contains)
            let along = try self.axis(axis, of: v), whole = try shape(v)
            // An input of the program is carried without its axes of 1 (`shape`): of extent 1 along the concatenation's (one
            // plane beside several), it is laid back on the result's axes.
            let xs = try zip(a, all ? parts : try a.map { try value($0) }).map { name, x -> Value in
                guard f.shape(x).count != whole.count, case .fixed(let n) = try type(name).shape[axis < 0 ? axis + type(name).shape.count : axis] else { return x }
                var laid = whole
                laid[along] = n
                return f.reshape(x, laid)
            }
            moving(f.concat(xs, axis: along), of: all ? a : [])
        case .sum(let axes):
            env[v] = f.sum(try value(a[0]), axes: try axes.map { try self.axis($0, of: a[0]) })
        case .full(let c):
            let zeros = f.zeros(try shape(v))
            env[v] = c == 0 ? zeros : f.shifted(zeros, by: c)
        case .repeated(let counts):
            guard counts.count == 2, counts[1] == 1 else { throw failure("\(s): a repetition but of rows") }
            moving(f.reshape(f.repeated(try moved(a[0]), counts[0]), try shape(v)), of: [a[0]])
        default:
            throw failure("\(s): no edge writes it")
        }
    }
}
