import Foundation

extension GraphBlock {
    /// **What the declaration takes from the graph**, whatever its arithmetic and its low-rank paths: the stream, the
    /// tables of the CPU the classes read, the edges, the forms cut and bound, the values passed from step to step, the
    /// tensors, each group's weights and products.
    struct Drawn: Sendable {
        let stream: String
        let streamWidth: Int
        /// The CPU's tables the classes read: each place, its width, whether complex.
        /// A mask (`mask`): a boolean table `[rows, keys]` an attention reads, its width its keys at the paliers, written
        /// additive (`GraphEdges.write`).
        /// An index of rows a gather reads (`lines`, the lines of its table it reads): a tag a row for each line but the
        /// first, `<place>.<line>` in f16 (`Kind.blend`).
        let tables: [(place: String, width: Int, complex: Bool, mask: Bool, lines: [Int]?)]
        var tableRows: [Block.Rows] {
            tables.flatMap { t in
                if let lines = t.lines { return lines.dropFirst().map { Block.Rows("\(t.place).\($0)", width: 1, .float16) } }
                return t.complex ? ["real", "imag"].map { Block.Rows(t.place + "." + $0, width: t.width, .float32) }
                                 : [Block.Rows(t.place, width: t.width, .float32)]
            }
        }
        /// **The results a form's calls keep for a later call** (`kept`), by their rank among the call's results: each
        /// group's own per-row tensor `<group>.result.<rank>`, its width.
        let results: [String: [(rank: Int, width: Int)]]
        /// **The keys each form's attention reads, part by part** (`Sense.attended`): the call's own (nil), or a result
        /// a call of that pass kept (its index); none, an attention of one part.
        let keyParts: [String: [Int?]]
        let edges: GraphEdges
        let forms: [Block.Form]
        /// Each form's edge of one row (`<form>.<edge>`) and the tensors it writes.
        let formEdges: [String: (edge: Block.Edge, tensors: [Stage.Tensor])]
        /// Each form's edge computed once (`<form>.once`), the tensors it writes (a group's own each) and the weights it
        /// alone reads.
        let formOnce: [String: (edge: Block.Edge, tensors: [(name: String, width: Int)], weights: Set<String>)]
        /// What each form is cut from (`Senses.cut`): its first class, its inputs given once and those read raw.
        let cuts: [String: (graph: String, once: Set<String>, raw: Set<String>, lines: [String: [Int]], exact: Set<String>)]
        /// The program's inputs given once, before the cycles.
        let given: Set<String>

        /// A group's weights: those its steps and its edge of one row read, and those its edge computed once alone reads
        /// (held).
        /// A group's weights: those its forms' steps and edges of one row read, once each; and those its edges computed
        /// once alone read (held). `calls`: the group's, one a form.
        func group(_ calls: [Call]) -> Block.Group {
            let c = calls[0], forms = calls.map(\.form)
            let held = Set(forms.flatMap { formOnce[$0]?.weights ?? [] })
            var read: [String] = []
            for f in forms { for w in weights[f]! where !held.contains(w) && !read.contains(w) { read.append(w) } }
            return Block.Group(c.name, forms: forms, weights: read.map { ($0, key($0, of: c), Recipe.used) },
                               held: held.sorted().map { ($0, key($0, of: c), Recipe.used) })
        }
        /// A group's own tensors: those its edge computed once writes.
        func tensors(of c: Call) -> [Stage.Tensor] { (formOnce[c.form]?.tensors ?? []).map { .values("\(c.name).\($0.name)", count: $0.width) } }
        let values: [(name: String, width: Int)]
        /// The tensors of the classes' inputs of no rows, and the forms that read each.
        let classTensors: [(tensor: Stage.Tensor, forms: Set<String>)]
        let io: [Stage.Tensor]
        /// The first row of the stream each place the stream holds lands at: the first pass's that reads it.
        let starts: [String: Int]
        let weights: [String: [String]]
        let products: [String: [NeutralGraph.Product]]
        /// Each class's prefix in the file (`Senses.prefix`).
        let prefixes: [String: String]

        /// The file's name of weight `w` of call `c`'s group: its class's prefix at its rank.
        func key(_ w: String, of c: Call) -> String {
            prefixes[c.graph]!.replacingOccurrences(of: "{i}", with: String(c.name.dropFirst(NeutralGraph.list(of: c.graph).count + 1))) + w
        }

        init(_ graph: NeutralGraph, _ variant: NeutralGraph.Variant, sizes: [String: Int], paliers: [String: Int], _ real: NeutralGraph.Program,
             runs: [[NeutralGraph.Node]], calls groups: [Call], passes: [Block.Pass], given: Set<String>, values: [String: HostTensor]) throws {
            func refuse(_ why: String) -> Failure { Failure("\(graph.name): \(why)") }
            let calls = runs.flatMap { $0 }
            let s = real.place(try real.stream(of: calls[0])!)
            let width = { (v: String) throws -> Int in
                guard case .fixed(let n)? = real.types[v]?.shape.last else { throw refuse("\(v): no fixed width") }
                return n
            }
            let streamWidth = try width(try real.stream(of: calls[0])!)

            // The tables of the CPU the classes read, the ones of most rows first: a table the rows at its pass's of one
            // already placed is that one; any other, a place of its own. A table told by an input given once (a rotation by
            // the positions given, a mask of their blocks) is computed once those are (`size`), a place of its own; a
            // boolean one an attention's mask, its width its keys at the paliers.
            // An index of rows (an integer element) a gather reads: computed from the values given at the draw, the lines of
            // its table it reads its own, a tag a row for each but the first.
            var tables: [String: String] = [:], placed: [(place: String, width: Int, complex: Bool, mask: Bool, value: HostTensor?, lines: [Int]?)] = []
            do {
                var read: [(value: String, run: Int)] = []
                for (i, run) in runs.enumerated() {
                    for n in run {
                        for v in real.reads(n) where real.crossing.contains(v) && !read.contains(where: { $0.value == v }) {
                            let t = real.types[v]!
                            // In f32, or in the published element (rounded by the CPU), held in f32 all the same.
                            if t.element.hasPrefix("complex") || ((t.element == "float32" || t.element == graph.published || t.element == "bool") && !t.rows.isEmpty)
                                || (t.element.hasPrefix("int") && t.rows == [0] && t.shape.count == 1) { read.append((v, i)) }
                        }
                    }
                }
                let told = try read.filter { try !real.inputs(of: $0.value).isEmpty }.map(\.value)
                let all = try real.tables(read.map(\.value).filter { !told.contains($0) })
                let at = try graph.paliered(sizes, paliers: paliers)
                for (v, i) in try read.sorted(by: { try (real.rows($0.value) ?? 0) > (real.rows($1.value) ?? 0) }) {
                    let t = real.types[v]!, r = passes[i].rows
                    // A table of a place already placed (the same mask, made again for each call that reads it): that one,
                    // where the CPU computes it alike.
                    if let p = placed.first(where: { $0.place == real.place(v) }) {
                        guard let w = read.first(where: { tables[$0.value] == p.place })?.value, real.expression(of: w) == real.expression(of: v) else {
                            throw refuse("\(p.place), two tables of the CPU computed apart")
                        }
                        tables[v] = p.place
                        continue
                    }
                    if t.element.hasPrefix("int") {
                        guard try t.shape(sizes)[0] == r.count else { throw refuse("\(real.place(v)), an index of the CPU, not the rows of its pass") }
                        let x: HostTensor
                        do { x = try real.tables([v], given: values)[v]! } catch {
                            throw refuse("\(real.place(v)), an index a gather reads, its values not computed at the draw (\(error))")
                        }
                        tables[v] = real.place(v)
                        placed.append((real.place(v), 1, false, false, nil, Array(Set(x.ints)).sorted()))
                        continue
                    }
                    if t.element == "bool" {
                        guard t.rows.count == 2, let keys = try t.shape(at).last else { throw refuse("\(real.place(v)), a boolean table not a mask of rows and keys") }
                        tables[v] = real.place(v)
                        placed.append((real.place(v), keys, false, true, nil, nil))
                        continue
                    }
                    guard let n = try real.rows(v) else { throw refuse("\(real.place(v)), a table of the CPU of no rows") }
                    if told.contains(v) {
                        guard r.count == n else { throw refuse("\(real.place(v)), a table of the CPU, not the rows of its pass") }
                        tables[v] = real.place(v)
                        placed.append((real.place(v), try t.shape(sizes).reduce(1, *) / n, t.element.hasPrefix("complex"), false, nil, nil))
                        continue
                    }
                    let x = all[v]!, width = x.real.count / n
                    let cut = (r.lowerBound * width)..<(r.upperBound * width)
                    if let p = placed.first(where: { $0.width == width && $0.complex == (x.imaginary != nil) && $0.value.map { $0.real.count >= cut.upperBound
                                                       && x.real == Array($0.real[cut]) && x.imaginary == $0.imaginary.map({ Array($0[cut]) }) } ?? false }) {
                        tables[v] = p.place
                    } else {
                        guard r.count == n || placed.isEmpty else { throw refuse("\(real.place(v)), a table of the CPU, not the rows of its pass") }
                        tables[v] = real.place(v)
                        placed.append((real.place(v), width, x.imaginary != nil, false, x, nil))
                    }
                }
            }

            // The places the edges and the classes share; the program's inputs an edge or a class reads.
            let read = Set(real.parts.flatMap(\.reads) + calls.flatMap(real.reads))
            var places: [String: Block.Bind] = [:], starts: [String: Int] = [:]
            for i in real.inputs where read.contains(i) { places[i] = .tensor(i) }
            for o in real.outputs.values { places[o] = .tensor(o) }
            for n in calls {
                let stream = try real.stream(of: n)
                for v in real.reads(n) {
                    let p = real.place(v)
                    if v == stream {
                        places[p] = .rows(s)
                        if let i = runs.firstIndex(where: { $0.contains(n) }), starts[p] == nil { starts[p] = passes[i].rows.lowerBound }
                    }
                    else if let t = tables[v] {
                        guard p == t else { continue }
                        let table = placed.first(where: { $0.place == t })!
                        if let lines = table.lines { for k in lines.dropFirst() { places["\(p).\(k)"] = .rows("\(t).\(k)") } }
                        else if table.complex { places[p + ".real"] = .rows(t + ".real"); places[p + ".imag"] = .rows(t + ".imag") }
                        else { places[p] = .rows(t) }
                    }
                    else if real.types[v]?.rows.isEmpty ?? true { places[p] = .tensor(p) }
                }
                places[real.place(n.name)] = .rows(s)
            }
            // The parts of the layout's concatenations an edge computes: written into the stream where they land.
            for n in real.layout where n.op == "cat.default" {
                for p in try real.concatenation(n.name) ?? [] where real.origin(p.value) == nil {
                    places[real.place(p.value)] = .rows(s)
                    if starts[real.place(p.value)] == nil { starts[real.place(p.value)] = p.rows.lowerBound }
                }
            }
            let edges = try GraphEdges(graph, sizes: sizes, paliers: paliers, places: places)
            // An edge that reads a group of a class's result: its rows from that group's first.
            for (e, r) in edges.starts {
                guard starts[e].map({ $0 == r }) ?? true else { throw refuse("\(e) writes the stream from row \(starts[e]!) and reads it from \(r)") }
                starts[e] = r
            }

            // The forms, cut from their first class; each class of a form binds its inputs alike.
            var forms: [Block.Form] = [], formEdges: [String: (edge: Block.Edge, tensors: [Stage.Tensor])] = [:], perRow: [String: Int] = [:], order: [String] = []
            var classTensors: [(tensor: Stage.Tensor, forms: Set<String>)] = [], weights: [String: [String]] = [:]
            var products: [String: [NeutralGraph.Product]] = [:]
            var formOnce: [String: (edge: Block.Edge, tensors: [(name: String, width: Int)], weights: Set<String>)] = [:]
            var cuts: [String: (graph: String, once: Set<String>, raw: Set<String>, lines: [String: [Int]], exact: Set<String>)] = [:]
            var results: [String: [(rank: Int, width: Int)]] = [:], keyParts: [String: [Int?]] = [:]
            let passOf = Dictionary(uniqueKeysWithValues: runs.enumerated().flatMap { i, run in run.map { ($0.name, i) } })
            for form in Set(groups.map(\.form)).sorted(by: { a, b in groups.firstIndex { $0.form == a }! < groups.firstIndex { $0.form == b }! }) {
                // The class's inputs given once: those its calls are handed of the program's inputs given once alone.
                let first = calls.first { $0.graph == groups.first { $0.form == form }!.graph }!
                let once = Set(try first.args.compactMap(\.named).map(real.resolved).enumerated().filter { _, v in
                    let i = try real.inputs(of: v)
                    return !i.isEmpty && i.isSubset(of: given)
                }.map { "in\($0.offset)" })
                let raw = Set(first.args.compactMap(\.named).map(real.resolved).enumerated().filter { real.inputs.contains($0.element) }.map { "in\($0.offset)" })
                // The lines each index of rows the class is handed reads (`Kind.blend`).
                var lines: [String: [Int]] = [:]
                for (k, v) in first.args.compactMap(\.named).map(real.resolved).enumerated() {
                    if let t = tables[v], let l = placed.first(where: { $0.place == t })?.lines { lines["in\(k)"] = l }
                }
                // A table of the CPU of no rows the class reads (a point on a curve, each step): declared by the edges, in f32,
                // read as it is.
                let exact = Set(first.args.compactMap(\.named).map(real.resolved).enumerated()
                    .filter { real.crossing.contains($0.element) && real.types[$0.element]?.rows.isEmpty == true }.map { "in\($0.offset)" })
                let senses = try graph.senses(of: first.graph!, in: variant)
                let cut = try senses.cut(form: form, once: once, raw: raw, lines: lines, exact: exact)
                cuts[form] = (first.graph!, once, raw, lines, exact)
                var bind: [String: Block.Bind] = [:], read: [String: Int] = [:]
                let classes = Set(groups.filter { $0.form == form }.map(\.graph))
                // A result a class's calls keep for a later call: each call's alike (`kept`).
                var kept: Set<Int>?
                for n in calls where classes.contains(n.graph!) {
                    let k = try GraphBlock.kept(real, n)
                    guard kept == nil || kept == k else { throw refuse("the calls of form \(form) keep their results apart") }
                    kept = k
                }
                for n in calls where classes.contains(n.graph!) {
                    let c = n.graph!, args = n.args.compactMap(\.named).map(real.resolved), stream = try real.stream(of: n)
                    var b: [String: Block.Bind] = [:]
                    for i in cut.inputs {
                        let parts = i.name.split(separator: "."), k = Int(parts[0].dropFirst(2))!, v = args[k]
                        if v == stream { b[i.name] = .rows(s) }
                        else if let t = tables[v], parts.count == 2 { b[i.name] = .rows("\(t).\(parts[1])") }
                        else if let t = tables[v] { b[i.name] = .rows(t) }
                        else if !i.rows { b[i.name] = .tensor(real.place(v)) }
                        else if let r = real.result(v), let from = calls.first(where: { $0.name == r.call }), from.index == n.index,
                                NeutralGraph.list(of: from.graph!) == NeutralGraph.list(of: c), try GraphBlock.kept(real, from).contains(r.rank) {
                            // A result the call of its rank in another pass kept (a prefix's keys): its group's own.
                            b[i.name] = .rows("result.\(r.rank)")
                            read[i.name] = passOf[from.name]!
                        }
                        else { throw refuse("\(c)'s input \(i.name), of rows, neither its stream, nor a table, nor a result kept by the call of its rank") }
                    }
                    guard bind.isEmpty || bind == b else { throw refuse("the classes of form \(form) read their inputs apart") }
                    bind = b
                }
                if let a = senses.senses.first(where: { if case .attention(_, let p, _) = $0.kind { p > 1 } else { false } }) {
                    keyParts[form] = a.attended.prefix(a.attended.count / 2).map { read[$0] }
                }
                for i in cut.inputs where !i.rows {
                    // The program's own inputs are declared with them (`io`), in f32.
                    guard case .tensor(let t)? = bind[i.name], !real.inputs.contains(t), !exact.contains(i.name) else { continue }
                    if let k = classTensors.firstIndex(where: { $0.tensor.name == t }) { classTensors[k].forms.insert(form) }
                    else { classTensors.append((.values(t, count: i.width), [form])) }
                }
                for v in cut.values {
                    let w = cut.writers[v.name]!
                    if let rank = senses.outputs.firstIndex(of: v.name), kept?.contains(rank) == true {
                        // Kept for a later call: the group's own, at the rows of its pass.
                        bind[v.name] = .rows("result.\(rank)")
                        results[form, default: []].append((rank, v.width))
                        continue
                    }
                    if senses.outputs.contains(v.name) { bind[v.name] = .next(s); continue }
                    // A name a width: a step reads its rows at their own.
                    let shared = "\(w.step).\(w.rank)", n = perRow[shared].map { $0 == v.width } ?? true ? shared : "\(shared).\(v.width)"
                    bind[v.name] = .rows(n)
                    if perRow[n] == nil { order.append(n) }
                    perRow[n] = v.width
                }
                if var e = cut.edge {
                    e.name = "\(form).\(e.name)"
                    var tensors: [Stage.Tensor] = []
                    for (r, t) in cut.tensors.enumerated() {
                        bind[t.name] = .tensor("\(e.name).\(r)")
                        tensors.append(.values("\(e.name).\(r)", count: t.width))
                    }
                    formEdges[form] = (e, tensors)
                }
                if var e = cut.once {
                    e.name = "\(form).\(e.name)"
                    var tensors: [(name: String, width: Int)] = []
                    for (r, t) in cut.onceTensors.enumerated() {
                        bind[t.name] = .tensor("\(e.name).\(r)")
                        tensors.append(("\(e.name).\(r)", t.width))
                    }
                    formOnce[form] = (e, tensors, cut.onceWeights)
                }
                var drawn = cut.form
                drawn.bind = bind
                forms.append(drawn)
                weights[form] = Set(senses.files.values).sorted()
                products[form] = cut.products
            }

            var at = sizes
            for (k, p) in paliers { at[k] = p }
            func count(_ v: String) throws -> Int { try real.types[v]!.shape(at).reduce(1, *) }
            io = try real.inputs.filter(read.contains).map { Stage.Tensor($0, bytes: try count($0) * 4) }
                + real.outputs.sorted(by: { $0.value < $1.value }).map { Stage.Tensor($0.value, bytes: try count($0.key) * 4, .apart) }
            (self.stream, self.streamWidth, self.edges) = (s, streamWidth, edges)
            prefixes = try Dictionary(uniqueKeysWithValues: Set(groups.map(\.graph)).map { ($0, try graph.senses(of: $0, in: variant).prefix) })
            self.tables = placed.map { ($0.place, $0.width, $0.complex, $0.mask, $0.lines) }
            (self.forms, self.formEdges, self.values, self.classTensors) = (forms, formEdges, order.map { ($0, perRow[$0]!) }, classTensors)
            (self.formOnce, self.cuts, self.given, self.results, self.keyParts) = (formOnce, cuts, given, results, keyParts)
            (self.weights, self.products, self.starts) = (weights, products, starts)
        }
    }
}
