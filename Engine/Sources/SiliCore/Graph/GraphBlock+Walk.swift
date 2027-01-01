import Foundation

extension GraphBlock {
    /// **At the block's real sizes**, before the first call (`GraphEdges.size`): the complements of the masks of a palier
    /// and the tables of the CPU the classes read — a part alone (`Part.alone`), the tables alone —, and each declared
    /// pass's mask over the block's rows, its keys past its rows −10⁴.
    /// `sides`: each side's real sizes, by its prefix (the first side's, `""`: the block's own where absent), each
    /// side's tables and masks at its own.
    /// `given`: the program's inputs given once that the CPU's tables of the classes read (the positions of a prefix's
    /// rows, its pictures' blocks), given before the first call that reads them.
    public func size(_ block: Block, part: Part = .whole, sides: [String: [String: Int]] = [:], given: [String: HostTensor] = [:]) async throws {
        guard sides.keys.contains(where: { !$0.isEmpty }) else {
            let at = sides[""] ?? self.sizes
            if part == .whole { try await drawn.edges.size(block, at: at, given: given) } else { try await drawn.edges.tables(block, at: at, given: given) }
            let real = try at == self.sizes ? passes.map(\.rows) : rows(at: at)
            for (i, p) in passes.enumerated() where block.declaration.tensors.contains(where: { $0.name == p.name + ".mask" }) {
                await block.write(tensor: p.name + ".mask", values: try mask(i, real))
            }
            return
        }
        precondition(part == .whole, "a part alone has no sides")
        let own = try sided()
        for (side, at) in sides {
            func named(_ x: String) -> String { side.isEmpty || !own.contains(x) ? x : side + "." + x }
            try await drawn.edges.size(block, at: at, named: named, given: given)
            let real = try rows(at: at)
            for (i, p) in passes.enumerated() { await block.write(tensor: named(p.name + ".mask"), values: try mask(i, real)) }
        }
    }

    /// **Pass `i`'s mask over its keys** (`maskKeys`), the passes' real rows `real`: 0 a key read, −10⁴ one past the
    /// rows of the pass that wrote it.
    func mask(_ i: Int, _ real: [Range<Int>]) throws -> [Float] {
        let parts = Set(passes[i].forms ?? []).compactMap { drawn.keyParts[$0] }.first ?? [nil]
        return parts.flatMap { p in (0..<(p.map { passes[$0].limit! } ?? reach(i))).map { real[p ?? i].contains($0) ? Float(0) : -1e4 } }
    }

    /// **The passes' rows at real `sizes`** (a side's, within the block's: its sizes no larger than the block's).
    func rows(at sizes: [String: Int]) throws -> [Range<Int>] {
        let g = try graph.ordered(paliers: Set(paliers.keys), at: [sizes])
        let real = try g.program(in: try g.variant(sizes), at: sizes)
        let r = try real.runs().map { try real.place(of: $0).rows }
        guard r.count == passes.count, zip(r, passes).allSatisfy({ $0.upperBound <= rows && $0.lowerBound == $1.rows.lowerBound }) else {
            throw Failure("\(graph.name): its passes at \(sizes) are not the block's \(passes.map(\.rows))")
        }
        return r
    }

    /// **At each run of the cycle**: the tables of the CPU the edges read, from the program's inputs `given`.
    public func step(_ block: Block, given: [String: HostTensor]) async throws { try await drawn.edges.step(block, given: given, rows: weightRows) }

    /// **The rows of a weight the CPU gathers** (`WeightRows`), from the block's file under the file's names; none
    /// without a file.
    public var weightRows: WeightRows? {
        guard let file else { return nil }
        let names = graph.names
        return { w, indices in
            let r = try file.rows(NeutralGraph.published(w, names), indices)
            return HostTensor(shape: r.shape, floats: r.values)
        }
    }

    /// **An edge of the program** (named by the place it writes first), from the first row of the pass whose stream it
    /// writes there.
    public func call(_ block: Block, _ edge: String, side: String = "") async throws {
        guard !side.isEmpty else { return try await block.call(edge, from: start(of: edge)) }
        try await block.call(edge, from: start(of: edge), sided(edge, of: block.declaration, side: side))
    }

    /// **What edge `edge` of `d` binds for side `side`**: each of its arguments a side holds its own of, the side's.
    func sided(_ edge: String, of d: Block.Declaration, side: String) throws -> [String: Block.Bind] {
        let own = try sided(), (s, next) = stream
        var given: [String: Block.Bind] = [:]
        if let e = d.flowEdges.first(where: { $0.name == edge }) {
            for (arg, b) in e.bind where Self.sided(b, side, own) != b { given[arg] = Self.sided(b, side, own) }
        }
        // What the engine holds for the edges by their own names (a mask's complement).
        for k in drawn.edges.keeps.map(\.tensor) where own.contains(k) && given[k] == nil { given[k] = .tensor(side + "." + k) }
        // The side's rows by their names too, as its passes bind them (`whole`): under the guard, an edge wrote the side's
        // rows and left their factors in the first side's.
        given[s] = .rows(side + "." + s)
        given[next] = .next(side + "." + s)
        return given
    }

    /// The first row an edge writes the stream at: its place's pass's; 0, an edge of no stream.
    public func start(of edge: String) -> Int { drawn.starts[edge] ?? 0 }

    /// **A group over its pass**, the edge of one row of its form before it (and that edge tapped, in a run `tapped`
    /// where a tap falls in it).
    /// `sides`: the sides of a guided step it runs over, each its pass (`""` the first's), its weights acquired once.
    /// `once`: the group's call of the pass run once (true) or of the cycle (false), where it has both; nil, its only one.
    public func run(_ block: Block, _ group: String, once: Bool? = nil, tapped: Bool = false, sides: [String] = [""]) async throws {
        let c = try call(of: group, once: once), pass = passes[c.pass].name, form = c.form
        let over = sides.map { $0.isEmpty ? pass : $0 + "." + pass }
        guard let edge = drawn.formEdges[form]?.edge.name else { return try await block.run(group, passes: over, tapped: tapped) }
        let edgeTapped = tapped && block.declaration.flowEdges.contains { $0.name == edge + " tapped" }
        try await block.run(group, passes: over, before: {
            if edgeTapped { try await block.call(edge + " tapped") }
            try await block.call(edge)
        }, tapped: tapped)
    }

    /// **The rows of the passes run once that a pass of the cycle reads, set aside** (`saved`): after the passes run once.
    public func setAside(_ block: Block, side: String = "") async {
        let p = side.isEmpty ? "" : side + "."
        for i in saved { await block.copy(p + stream.name, rows: palieredRows[i], to: p + passes[i].name + ".saved", at: 0) }
    }

    /// **Those rows put back** into the stream, before the pass of the cycle that reads them: the passes before it wrote
    /// the stream's other buffer.
    public func putBack(_ block: Block, side: String = "") async {
        let p = side.isEmpty ? "" : side + "."
        for i in saved { await block.copy(p + passes[i].name + ".saved", rows: 0..<palieredRows[i].count, to: p + stream.name, at: palieredRows[i].lowerBound) }
    }

    /// **What a run of the program does, in order**: its edges and its groups, each where the module's own operations put it
    /// (the graph's order of its nodes: an edge at its first operation, a group at its pass's first call), the rows run once
    /// set aside after them and put back before the first pass of the cycle that reads them (`saved`). `once`: the edges
    /// and groups that read nothing but the inputs given once (`once` of `drawn`), else those of the cycle; an edge that
    /// writes values of each is in both.
    public enum Item: Sendable, Equatable { case edge(String), group(String), setAside, putBack }

    public func order(once: Bool) throws -> [Item] {
        // Read in the program at the paliers, whose edges these are: a variant that pads nothing at the real sizes (rows
        // that fill their padding exactly) names its nodes apart, and an edge looked up there was another's, run once
        // where the cycle reads it. The calls alone are named alike in both (`init`).
        let program = drawn.edges.program
        let position = Dictionary(try graph.variant(program.sizes).nodes.enumerated().map { ($1.name, $0) }, uniquingKeysWith: { a, _ in a })
        var keyed: [(key: Int, item: Item)] = []
        let given: Set<String> = drawn.given
        for (part, edge) in zip(program.parts, drawn.edges.edges) {
            // An edge of the run once where a value it writes reads nothing but the inputs given once (a modulation of
            // `t.new_zeros`), of the cycle where one reads the step's: of both, written by one function.
            let alone = try part.writes.map { try program.inputs(of: $0).isSubset(of: given) }
            guard alone.contains(once), let first = part.nodes.first.flatMap({ position[$0.name] }) else { continue }
            // The edge of one row reads no rows: before the blocks, wherever its first operation is (a head's modulation
            // computed at the module's end).
            keyed.append((part.rows ? first : -1, .edge(edge.name)))
        }
        let rereads = saved.isEmpty ? [] : passes.indices.filter { j in
            ((try? real.place(of: runs[j]).groups) ?? []).contains { g in saved.contains { real.origin(g.value) == runs[$0].last!.name } }
        }
        var put = false
        for c in calls where c.once == once {
            guard let first = runs[c.pass].first.flatMap({ position[$0.name] }) else { continue }
            if !once, !put, rereads.contains(c.pass) { keyed.append((first, .putBack)); put = true }
            keyed.append((first, .group(c.name)))
        }
        var items = keyed.enumerated().sorted { ($0.element.key, $0.offset) < ($1.element.key, $1.offset) }.map(\.element.item)
        if once, !saved.isEmpty { items.append(.setAside) }
        return items
    }

    /// **A run of the program in its order** (`order`): each edge called, each group run, the rows run once set aside and
    /// put back; `after`, what the loop reads once an item is done (a check's boundaries); `tapped`, the groups run tapped.
    /// `sides`: the sides of a guided step (`""` the first's), an edge called for each where it binds what a side holds of
    /// its own (`sided`), once where it does not (the time's); `alone`, the groups run over the first side alone.
    public func walk(_ block: Block, once: Bool, sides: [String] = [""], alone: Set<String> = [], tapped: Set<String> = [],
                     after: (Item) async throws -> Void = { _ in }) async throws {
        let own = sides.count > 1 ? try sided() : []
        func ownsSide(_ edge: String) -> Bool {
            guard let e = block.declaration.flowEdges.first(where: { $0.name == edge }) else { return false }
            return e.bind.values.contains { Self.sided($0, "side", own) != $0 }
        }
        for item in try order(once: once) {
            switch item {
            case .edge(let e): for side in sides.count > 1 && ownsSide(e) ? sides : [""] { try await call(block, e, side: side) }
            case .group(let g): try await run(block, g, once: once, tapped: tapped.contains(g), sides: alone.contains(g) ? [sides[0]] : sides)
            case .setAside: for side in sides { await setAside(block, side: side) }
            case .putBack: for side in sides { await putBack(block, side: side) }
            }
            try await after(item)
        }
    }

    /// The tensors the edge of one row of a group's form writes, in its order (`<form>.<edge>.<rank>`).
    public func edgeTensors(of group: String) -> [String] {
        calls.first { $0.name == group }.flatMap { drawn.formEdges[$0.form]?.tensors.map(\.name) } ?? []
    }

    /// The edges of the forms in the order of their forms, each after the program's; those computed once after them.
    var flowEdges: [Block.Edge] {
        drawn.edges.edges + drawn.forms.compactMap { drawn.formEdges[$0.name]?.edge } + drawn.forms.compactMap { drawn.formOnce[$0.name]?.edge }
    }

    /// **What the groups compute once**, before the cycles: each group's edge computed once (its form's, `<form>.once`), on
    /// the weights it holds, into its own tensors.
    public func computeOnce(_ block: Block, groups: [String]? = nil) async throws {
        for c in calls where groups?.contains(c.name) ?? true {
            guard let e = drawn.formOnce[c.form]?.edge else { continue }
            try await block.call(e.name, group: c.name)
        }
    }
}
