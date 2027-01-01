import Foundation

/// **A program's edges declared to a block** (`NeutralGraph.edge`, each edge of the program): their functions, the
/// tensors the engine holds for them, their weights, and what the CPU writes into them. The model binds the places
/// (`Program.place`) it gives a meaning to: the program's inputs and outputs, what a class reads and gives; the rest
/// is the engine's, under the graph's names:
///
///     what an edge reads or writes            whose                 written
///     an input, an output, a class's place    the model's binding   by its loop, by the classes
///     a table of the CPU                      the engine's, f32     at each step, from the inputs given (`step`)
///     the complement of a mask of a palier    the engine's, f32     whenever the real sizes change (`size`)
///     a value passed from edge to edge        the engine's          by the edge that writes it
///     a weight                                resident, its key     read from the file
///
/// The CPU's tables a class reads are written where the model binds their place (`<place>.real`, `<place>.imag` for
/// a complex table, a per-row tensor each), from row 0, the rows past them zero: finite values on rows no key reaches.
/// An edge is named by the place of its first write. The program is sorted at the sizes a declaration has: a size it
/// rounds to a palier where `NeutralGraph.paliered` reads it; the tables of the real sizes at those (`size`).
public struct GraphEdges: Sendable {
    public let edges: [Block.Edge]
    /// **The first row of the group each edge reads** of a class's result, by its name, where it is not row 0 (a group
    /// after another, read by its head after the cycle): its call's rows from there (`Edge.from`).
    public let starts: [String: Int]
    public let tensors: [Stage.Tensor]
    public let residents: [Weights.Entry]
    /// The products the edges read (`NeutralGraph.Product`), by the file's names.
    public let products: [NeutralGraph.Product]
    let graph: NeutralGraph
    let program: NeutralGraph.Program
    /// The CPU's tables the edges read: the tensor's name, the value.
    let tables: [(tensor: String, value: String)]
    /// The complements of masks: the tensor's name, the palier's size, its rows.
    let keeps: [(tensor: String, size: String, rows: Int)]
    /// The CPU's tables the classes read: their place, the per-row tensors of their real and imaginary parts; an index
    /// a gather reads, the tag of each line it reads but the first, by its line (`Kind.blend`).
    let rows: [(place: String, real: String, imaginary: String?, lines: [(line: Int, tensor: String)])]
    /// **The edges of `graph` at `sizes`** (each size the variant asks, those of `paliers` at their palier), `places`
    /// the model's bindings of the places it gives a meaning to.
    public init(_ graph: NeutralGraph, sizes: [String: Int], paliers: [String: Int] = [:], places: [String: Block.Bind]) throws {
        let at = try graph.paliered(sizes, paliers: paliers)
        let program = try graph.program(in: try graph.variant(at), at: at)
        func refuse(_ why: String) -> Failure { Failure("\(graph.name): \(why)") }
        var edges: [Block.Edge] = [], starts: [String: Int] = [:], tensors: [Stage.Tensor] = [], residents: [Weights.Entry] = []
        var tables: [(tensor: String, value: String)] = [], keeps: [(tensor: String, size: String, rows: Int)] = []
        var declared = Set<String>(), resident = Set<String>(), products: [NeutralGraph.Product] = []
        for part in program.parts {
            let e = try graph.edge(part, in: program, paliers: paliers)
            var bind: [String: Block.Bind] = [:]
            func count(_ v: String) throws -> Int { try e.types[v]!.shape(at).reduce(1, *) }
            // In the published element, or in f32 where the graph computes it so (a modulation `_modulate` reads in f32).
            func value(_ v: String, _ name: String) throws {
                let element = e.types[v]!.element
                guard element == graph.published || element == "float32" else { throw refuse("\(name), passed between edges in \(element)") }
                guard declared.insert(name).inserted else { return }
                tensors.append(element == "float32" ? Stage.Tensor(name, bytes: try count(v) * 4) : .values(name, count: try count(v)))
            }
            for (v, source) in e.reads.sorted(by: { $0.key < $1.key }) {
                let name = e.names[v]!
                if let b = places[name] { bind[name] = b; continue }
                switch source {
                case .input, .rows:
                    throw refuse("\(name), read by an edge, bound to nothing")
                case .table:
                    guard e.types[v]!.element == "float32" else { throw refuse("\(name): a table in \(e.types[v]!.element) read by an edge") }
                    guard program.sizes(of: v).isDisjoint(with: paliers.keys) else { throw refuse("\(name): a table of a palier's size") }
                    tables.append((name, v))
                    if declared.insert(name).inserted { tensors.append(Stage.Tensor(name, bytes: try count(v) * 4)) }
                case .keep(let size):
                    let n = try count(v)
                    keeps.append((name, size, n))
                    if declared.insert(name).inserted { tensors.append(Stage.Tensor(name, bytes: n * 4)) }
                case .value:
                    try value(v, name)
                }
            }
            for v in e.writes {
                let name = e.names[v]!
                if let b = places[name] { bind[name] = b; continue }
                guard program.outputs[v] == nil else { throw refuse("the program's output \(name) bound to nothing") }
                try value(v, name)
            }
            // The weights its operations read: not those of rows its plan no longer computes.
            for w in Set(e.senses.flatMap { $0.args + $0.named }.compactMap { e.files[$0] }).sorted() where resident.insert(w).inserted { residents.append((w, w, .used)) }
            for p in try NeutralGraph.products(e.senses, types: e.types, file: { e.files[$0] ?? $0 }) where !products.contains(p) { products.append(p) }
            let name = e.names[e.writes[0]]!
            guard !edges.contains(where: { $0.name == name }) else { throw refuse("two edges write \(name) first") }
            edges.append(Block.Edge(name, rows: e.rows, bind: bind) { f in try e.write(f) })
            if e.from > 0 { starts[name] = e.from }
        }
        var rows: [(place: String, real: String, imaginary: String?, lines: [(line: Int, tensor: String)])] = []
        for v in program.crossing {
            // Values of one place (a mask the layers read through views of it) are one table, computed and written
            // once: `write` reads the first crossing value of a place. Each written apart, a mask of 8213 rows read by
            // 32 layers was computed 31 times, minutes of CPU before the first call.
            let p = program.place(v)
            guard !rows.contains(where: { $0.place == p }) else { continue }
            let lines = places.compactMap { k, b -> (line: Int, tensor: String)? in
                guard k.hasPrefix(p + "."), let line = Int(k.dropFirst(p.count + 1)), case .rows(let t) = b else { return nil }
                return (line, t)
            }.sorted { $0.line < $1.line }
            if !lines.isEmpty { rows.append((p, "", nil, lines)); continue }
            let (real, imaginary) = (places[p + ".real"] ?? places[p], places[p + ".imag"])
            guard let real else { continue }
            if case .tensor(let t) = real {
                // Of no rows, a class's input (a point on a curve): an edge's table, in f32, written at each step.
                guard program.types[v]?.element == "float32" else { throw refuse("\(p), a table of the CPU of no rows a class reads in \(program.types[v]?.element ?? "?")") }
                if !tables.contains(where: { $0.tensor == t }) { tables.append((t, v)) }
                if declared.insert(t).inserted { tensors.append(Stage.Tensor(t, bytes: try program.types[v]!.shape(at).reduce(1, *) * 4)) }
                continue
            }
            guard case .rows(let r) = real else { throw refuse("\(p), a table of the CPU, bound but to a per-row tensor") }
            var i: String?
            if let imaginary {
                guard case .rows(let x) = imaginary else { throw refuse("\(p).imag bound but to a per-row tensor") }
                i = x
            }
            rows.append((p, r, i, []))
        }
        (self.edges, self.starts, self.tensors, self.residents, self.products, self.graph, self.program) = (edges, starts, tensors, residents, products, graph, program)
        (self.tables, self.keeps, self.rows) = (tables, keeps, rows)
    }

    /// **At each step**: the CPU's tables the edges read, from the program's `inputs` given (`Program.tables`).
    /// `rows`: the rows of a weight the CPU gathers (`Program.tables`).
    public func step(_ block: Block, given inputs: [String: HostTensor], rows: WeightRows? = nil) async throws {
        guard !tables.isEmpty else { return }
        let values = try program.tables(tables.map(\.value), given: inputs, rows: rows)
        for t in tables {
            let x = values[t.value]!, p = await block.pointer(t.tensor).assumingMemoryBound(to: Float.self)
            for i in 0..<x.count { p[i] = Float(x.real[i]) }
        }
    }

    /// **At real `sizes`**, whenever they change: the complements of the masks of a palier (`kept`), and the CPU's
    /// tables the classes read (`tables`).
    /// `named`: the tensor a name is written into (a side's own, `GraphBlock.sided`).
    /// `given`: the program's inputs given once that the classes' tables read.
    public func size(_ block: Block, at sizes: [String: Int], named: (String) -> String = { $0 }, given: [String: HostTensor] = [:]) async throws {
        let real = try graph.program(in: try graph.variant(sizes), at: sizes)
        for (tensor, kept) in try kept(real, given: given) {
            let p = await block.pointer(named(tensor)).assumingMemoryBound(to: Float.self)
            for i in kept.indices { p[i] = kept[i] }
        }
        try await write(real, into: block, named: named, given: given)
    }

    /// **The complements of the masks of a palier at real `sizes`**, by their tensor's name, as `size` writes them.
    public func kept(at sizes: [String: Int]) throws -> [String: [Float]] {
        try kept(try graph.program(in: try graph.variant(sizes), at: sizes))
    }

    func kept(_ real: NeutralGraph.Program, given: [String: HostTensor] = [:]) throws -> [String: [Float]] {
        var all: [String: [Float]] = [:]
        for k in keeps { all[k.tensor] = try Self.kept(real, size: k.size, rows: k.rows, given: given) }
        return all
    }

    /// **The CPU's tables the classes read**, at `sizes`, alone: a block that runs classes without the edges.
    public func tables(_ block: Block, at sizes: [String: Int], given: [String: HostTensor] = [:]) async throws {
        try await write(try graph.program(in: try graph.variant(sizes), at: sizes), into: block, given: given)
    }

    /// Each table from row 0, the rows past it zero; a boolean one (an attention's mask `[rows, keys]`) additive, 0 where
    /// a query sees a key and −10⁴ elsewhere, each row's keys past the table's and the rows past its own masked.
    private func write(_ real: NeutralGraph.Program, into block: Block, named: (String) -> String = { $0 }, given: [String: HostTensor] = [:]) async throws {
        for t in rows {
            guard let v = real.crossing.first(where: { real.place($0) == t.place }) else { throw Failure("\(graph.name): no table at \(t.place) at \(real.sizes)") }
            if t.lines.isEmpty, real.types[v]?.element == "bool" {
                try await write(try real.mask(v, given: given), t.place, into: block, named(t.real))
                continue
            }
            let x = try real.tables([v], given: given)[v]!
            if !t.lines.isEmpty {
                // A tag a row for each line: 1 where the row reads it; the rows past the index's read the first line.
                let index = x.ints
                for (line, tensor) in t.lines {
                    let all = block.perRow[named(tensor)]!.rows ?? block.declaration.rows
                    guard index.count <= all else { throw Failure("\(t.place): an index of \(index.count) rows in \(all)") }
                    await block.write(named(tensor), values: (0..<all).map { $0 < index.count && index[$0] == line ? 1 : 0 })
                }
                continue
            }
            let r = block.perRow[named(t.real)]!, all = r.rows ?? block.declaration.rows
            guard x.element != "bool" else { throw Failure("\(t.place): a mask \(v) the graph gives no type") }
            guard x.count % r.width == 0, x.count / r.width <= all else { throw Failure("\(t.place): \(x.shape) in rows of \(r.width), \(all) rows") }
            guard (x.imaginary != nil) == (t.imaginary != nil) else { throw Failure("\(t.place): its imaginary part bound to \(t.imaginary ?? "nothing")") }
            let past = [Float](repeating: 0, count: all * r.width - x.count)
            await block.write(named(t.real), values: x.floats + past)
            if let i = t.imaginary { await block.write(named(i), values: x.imaginaryFloats + past) }
        }
    }

    /// **A mask into its per-row tensor**, additive (`write`), a band of rows at a time, the rows of a band on every core:
    /// what it holds beside the tensor is a band.
    private func write(_ mask: HostMask, _ place: String, into block: Block, _ tensor: String) async throws {
        let r = block.perRow[tensor]!, all = r.rows ?? block.declaration.rows, width = r.width, band = 256
        guard mask.keys <= width, mask.rows <= all else { throw Failure("\(place): a mask [\(mask.rows), \(mask.keys)] in rows of \(width), \(all) rows") }
        for from in stride(from: 0, to: all, by: band) {
            let n = min(band, all - from)
            let m = UnsafeMutableBufferPointer<Float>.allocate(capacity: n * width)
            defer { m.deallocate() }
            m.initialize(repeating: -1e4)
            nonisolated(unsafe) let into = m
            await everyCore(max(0, min(n, mask.rows - from))) { i in
                for (j, seen) in mask.row(from + i).enumerated() where seen != 0 { into[i * width + j] = 0 }
            }
            await block.write(tensor, from: from, values: Array(m))
        }
    }

    /// **The complement of the mask of palier size `size` in `p`**, at `p`'s sizes, completed to `rows` by masked rows: 1
    /// a row kept, 0 a row the mask replaces. The mask is that of the `where`s of `p`'s edges the size tells; none, no
    /// padding at that size: every row of the input of that size kept.
    static func kept(_ p: NeutralGraph.Program, size: String, rows: Int, given: [String: HostTensor] = [:]) throws -> [Float] {
        var masks = Set<String>()
        for part in p.parts {
            for n in part.nodes where n.op == "where.self" {
                if let m = n.args.first?.named.map(p.resolved), p.crossing.contains(m), p.sizes(of: m).contains(size) { masks.insert(m) }
            }
        }
        guard masks.count <= 1 else { throw Failure("masks of \(size): \(masks.sorted())") }
        var kept: [Float]
        if let m = masks.first {
            kept = try p.tables([m], given: given)[m]!.bools.map { $0 ? 0 : 1 }
        } else {
            let dims = p.inputs.compactMap { p.types[$0]?.shape.first { if case .size(let e) = $0 { e.source == size } else { false } } }
            guard let n = try dims.first?.value(p.sizes) else { throw Failure("no input of size \(size)") }
            kept = [Float](repeating: 1, count: n)
        }
        guard kept.count <= rows else { throw Failure("\(kept.count) rows of \(size) past its palier of \(rows)") }
        kept += [Float](repeating: 0, count: rows - kept.count)
        return kept
    }
}
