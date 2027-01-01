import CoreAI
import Foundation
import Synchronization

/// **A program's block drawn from its graph** (`NeutralGraph.program`): its calls, their order, its rows, its passes,
/// its tensors and its forms, by rules of the engine that name nothing of the module:
///
///     what the program says                         what the block declares
///     a class's call (`call`, its class, its rank)   a group `<class>.<rank>`, its form its class's; two classes of the
///                                                     same operations of sense, one form, named by the first called;
///                                                     groups of one form whose file lays its weights apart (codes
///                                                     here, floats there), a form each (`<form>.1`, …): a function
///                                                     reads its weights as the file lays them
///     a class's weights in a file, `<class>.<i>.`    its calls, one after another, prolonged or cut to the ranks the
///                                                     file holds (a fine-tune deeper than the model traced), each
///                                                     ordered as the class's last
///     the inputs a call depends on                   the order: a call that depends on none but those given once
///                                                     (`once`) runs once, before; the others at every cycle, in the
///                                                     layout's order
///     the calls whose stream is the call before's    a pass, named by its first class: its rows the stream's place in
///                                                     the concatenation the layout makes, or the whole concatenation
///                                                     where it reads that; the block's rows the longest stream at the
///                                                     paliers
///     the groups of rows of a pass of the cycle      the ANE's share: its first groups whose rows depend on no size
///                                                     rounded to a palier (a block's key on this Mac counts the rows
///                                                     it shares, `Block.key`: a palier's size would change it with
///                                                     each real size); a pass run once shares nothing
///
/// The program is read at the real sizes (the passes' rows, which the calls cover) and at the paliers (the block's rows,
/// which the per-row tensors hold), as `GraphEdges` reads them (`NeutralGraph.paliered`).
///
/// **The names** (`declaration`): what the program reads, gives and hands its classes, by its place (`Program.place`):
///
///     the program's inputs and outputs        tensors in f32 at the paliers, the outputs apart; an input the CPU
///                                               alone reads, none
///     the classes' streams                    one per-row tensor of two buffers (`<place>`, `<place>.next`), the place
///                                               of the first pass's stream; each group at its place
///     a class's input of no rows              a tensor by its place
///     a table of the CPU a class reads        a per-row tensor in f32 (`<place>`; a complex one, each part,
///                                               `<place>.real`, `.imag`): a table the rows at its pass's of one of
///                                               more rows, that one's place
///     a value passed from step to step        a per-row tensor by the step that writes it and its rank among the
///                                               step's writes (`0.toward.1`), which two forms share where it is of
///                                               one width; of another, its width after (`0.before.0.9216`)
///     a value the edge of one row writes      a tensor by the edge (`<form>.<edge>`) and its rank
///     a value the edge computed once writes   a tensor of each group by the edge and its rank (`<group>.<form>.once.0`),
///                                               the weights that edge alone reads held by the group (`Block.Group.held`)
///     a pass's mask                           `<pass>.mask`, its keys past the pass's rows −10⁴
///     the rows a pass run once writes         `<pass>.saved`, its rows at the paliers: set aside after it, put back
///                                               before a pass of the cycle reads them (the stream's buffers turn)
///     a low-rank path of a product            `<group>.<product>_down`, `_up` (`LowRank`), of the ranks given
public struct GraphBlock: Sendable {
    /// Every per-row tensor's rows: the longest stream at the paliers.
    public let rows: Int
    /// The program's edges (`GraphEdges`).
    public var edges: GraphEdges { drawn.edges }
    /// The groups in the layout's order, each a call: its name `<class>.<rank>`, its class, its form.
    public let calls: [Call]
    public let once: [String]
    public let cycle: [String]
    public let passes: [Block.Pass]

    /// A call: its group `<list>.<rank>`, its class, its form; its pass (an index of `passes`), and whether that pass runs
    /// once, before the cycles.
    public struct Call: Sendable, Equatable {
        public let name: String, graph: String, form: String
        public let pass: Int, once: Bool
    }

    let graph: NeutralGraph
    let variant: NeutralGraph.Variant
    let sizes: [String: Int], paliers: [String: Int]
    let real: NeutralGraph.Program
    /// Each pass's calls (the program's nodes), and its rows at the paliers.
    let runs: [[NeutralGraph.Node]]
    let palieredRows: [Range<Int>]
    /// What the declaration takes from the graph whatever its arithmetic: drawn once (`Drawn`).
    let drawn: Drawn
    /// The file the CPU reads a weight's rows from, where it gathers some (`WeightRows`).
    private(set) var file: SafeTensors?

    /// **The block of `graph` at `sizes`** (those of `paliers` at their palier for its rows), `once` the program's inputs
    /// given once, before the cycles; each class at the depth `file` holds (`depth`), the graph's without one.
    /// `rows`: the palier of the block's rows (the per-row tensors'), its passes' rows within them; each pass's limit (the
    /// rows its calls reach) its rows at the paliers rounded up to 64 and to that palier, the keys its attention reads whole
    /// its real rows rounded alike (`Pass.keys`), those past its rows masked.
    /// **The block drawn from these** (`init`), the last one drawn kept for the next of the same graph, sizes and file
    /// (`SafeTensors.identity`): a loop opens its block after judging it (`Stage.admit`), and again at each run of a
    /// session, and drawing reads every class's operations of sense again. Kept without its file (`Kept`).
    /// `values`: the values of inputs given once that the block's shape depends on (the lines a gather's index reads).
    public static func drawn(_ graph: NeutralGraph, sizes: [String: Int], paliers: [String: Int] = [:], rows palier: Int = 1,
                             once given: Set<String>, values: [String: HostTensor] = [:], file: SafeTensors? = nil) throws -> GraphBlock {
        let key = [graph.name, "\(sizes.sorted { $0.key < $1.key })", "\(paliers.sorted { $0.key < $1.key })", "\(palier)",
                   "\(given.sorted())", "\(values.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value.shape) \($0.value.real)" })"]
            + (file?.identity ?? [])
        var block = try last.value(key) {
            var b = try GraphBlock(graph, sizes: sizes, paliers: paliers, rows: palier, once: given, values: values, file: file)
            (b.identity, b.file) = (key, nil)
            return b
        }
        block.file = file
        return block
    }
    private static let last = Kept<GraphBlock>(most: 1)
    /// What the block was drawn from (`drawn`'s key), what its declaration is known by; nil, drawn apart.
    private(set) var identity: [String]?

    public init(_ graph: NeutralGraph, sizes: [String: Int], paliers: [String: Int] = [:], rows palier: Int = 1, once given: Set<String>,
                values: [String: HostTensor] = [:], file: SafeTensors? = nil) throws {
        func refuse(_ why: String) -> Failure { Failure("\(graph.name): \(why)") }
        let at = try graph.paliered(sizes, paliers: paliers)
        // Two streams of rows one (`joined`); the groups of no palier first (`ordered`).
        let graph = try graph.joined(paliers: Set(paliers.keys)).ordered(paliers: Set(paliers.keys), at: [sizes, at])
        let variant = try graph.variant(sizes), real = try graph.program(in: variant, at: sizes)
        let atPalier = try graph.variant(at), paliered = try graph.program(in: atPalier, at: at)
        for c in Set(paliered.layout.compactMap(\.graph)).sorted() {
            guard let g = atPalier.classes[c] else { throw refuse("no class \(c)") }
            let inputs = Dictionary(uniqueKeysWithValues: g.inputs.map { ($0.name, $0) })
            try NeutralGraph.refuseEmpty(g.nodes, types: inputs, at: at, what: "\(graph.name) \(c)")
        }
        guard Set(given).isSubset(of: real.inputs) else { throw refuse("\(given.subtracting(real.inputs).sorted()) given once, not inputs") }

        // The forms: a class's operations of sense, its own name put aside; the first class called names each.
        let layout = real.layout.filter { $0.op == "call" }
        var forms: [String: String] = [:], seen: [[String]: String] = [:]
        for n in layout {
            guard let c = n.graph, n.index != nil else { throw refuse("a call \(n.name) of no class or rank") }
            guard forms[c] == nil else { continue }
            let read = try graph.senses(of: c, in: variant)
            let senses = (read.senses.map(\.description) + read.beyond.sorted { $0.key < $1.key }.map { "\($0.key) beyond \($0.value)" })
                .map { $0.replacingOccurrences(of: c + ".", with: "{class}.") }
            if seen[senses] == nil { seen[senses] = c }
            forms[c] = seen[senses]!
        }

        // The passes: runs of calls each reading the call before's result as its stream.
        let runsAtReal = try real.runs(), atPaliers = try paliered.runs()
        guard runsAtReal.map({ $0.map(\.name) }) == atPaliers.map({ $0.map(\.name) }) else { throw refuse("its calls differ at the paliers") }
        let palieredRows = try atPaliers.map { try paliered.place(of: $0).rows }
        let total = palieredRows.map(\.upperBound).max() ?? 0

        // The order: what each run depends on of the program's inputs; a run of calls that depend on none but those given
        // once runs once, before the cycles. A call is a group `<list>.<rank>`: the calls of one rank of a list in several
        // passes (a prefix's layer, then the target's over its keys) one group of several forms.
        let onceRuns = try runsAtReal.map { run in try run.allSatisfy { try real.inputs(of: $0.name).isSubset(of: given) } }
        var calls: [Call] = []
        for (i, run) in runsAtReal.enumerated() {
            var traced = run.map { Call(name: "\(NeutralGraph.list(of: $0.graph!)).\($0.index!)", graph: $0.graph!, form: forms[$0.graph!]!, pass: i, once: onceRuns[i]) }
            // The depth: a list's calls in the run, its ranks from 0, prolonged or cut to the ranks the file holds — its
            // first class's calls, the classes after it keeping theirs (a last layer that computes its keys alone).
            if let file {
                for list in Set(traced.map { NeutralGraph.list(of: $0.graph) }).sorted() {
                    let mine = traced.indices.filter { NeutralGraph.list(of: traced[$0].graph) == list }
                    guard mine == Array(mine[0]..<mine[0] + mine.count),
                          mine.enumerated().allSatisfy({ k, j in traced[j].name == "\(list).\(k)" }) else {
                        throw refuse("list \(list)'s calls are not one after another from rank 0")
                    }
                    let classes = mine.map { traced[$0].graph }.reduce(into: [String]()) { if $0.last != $1 { $0.append($1) } }
                    guard classes.count == Set(classes).count else { throw refuse("list \(list)'s classes not each one run") }
                    let n = try Self.depth(of: classes[0], graph, variant, in: file)
                    guard n > 0 else { throw refuse("\(file.path) holds no \(list).0") }
                    let after = mine.count - mine.filter { traced[$0].graph == classes[0] }.count
                    guard n != mine.count else { continue }
                    guard n > after else { throw refuse("\(file.path) holds \(n) of \(list), fewer than its classes after the first") }
                    let kinds = [(classes[0], traced[mine[0]].form)] + mine.filter { traced[$0].graph != classes[0] }.map { (traced[$0].graph, traced[$0].form) }
                    let wanted = (0..<n).map { k -> Call in
                        let (c, form) = k < n - after ? kinds[0] : kinds[k - (n - after) + 1]
                        return Call(name: "\(list).\(k)", graph: c, form: form, pass: i, once: onceRuns[i])
                    }
                    traced.replaceSubrange(mine[0]...mine.last!, with: wanted)
                }
            }
            calls += traced
        }
        // A form a laying of its weights in the file: the calls whose products the file holds otherwise, a form of their own.
        if let file {
            var layings: [String: [[String]]] = [:], read: [String: NeutralGraph.Senses] = [:]
            for (k, c) in calls.enumerated() {
                let senses = try read[c.graph] ?? graph.senses(of: c.graph, in: variant), rank = c.name.dropFirst(NeutralGraph.list(of: c.graph).count + 1)
                read[c.graph] = senses
                let laid = Set(senses.files.values).sorted().map { file.tensors[senses.prefix.replacingOccurrences(of: "{i}", with: String(rank)) + $0]?.dtype ?? "" }
                var seen = layings[c.form] ?? []
                let i = seen.firstIndex(of: laid) ?? { seen.append(laid); return seen.count - 1 }()
                layings[c.form] = seen
                if i > 0 { calls[k] = Call(name: c.name, graph: c.graph, form: "\(c.form).\(i)", pass: c.pass, once: c.once) }
            }
        }
        self.calls = calls
        once = calls.filter(\.once).map(\.name)
        cycle = calls.filter { !$0.once }.map(\.name)
        for list in [once, cycle] where Set(list).count != list.count { throw refuse("a group called twice in one turn: \(list)") }

        let rows = (total + palier - 1) / palier * palier
        self.rows = rows
        passes = try runsAtReal.enumerated().map { i, run in
            let (r, groups) = try real.place(of: run), first = run[0].graph!
            // The frontier of a class of two ranges of rows: where the first ends, the pass's rows those two groups'.
            var frontier: Int?
            for c in Set(run.compactMap(\.graph)).sorted() {
                guard let first = variant.classes[c]?.first else { continue }
                guard groups.count == 2, groups[0].rows.lowerBound == r.lowerBound, groups[1].rows.upperBound == r.upperBound,
                      groups[0].rows.count == (try first.value(sizes)) else { throw refuse("\(c), of two ranges of rows, over \(groups.map(\.rows))") }
                frontier = groups[0].rows.upperBound
            }
            var shared: Range<Int>?
            if !onceRuns[i] {
                let fixed = try groups.prefix(while: { try real.sizes(ofRows: $0.value).isDisjoint(with: paliers.keys) })
                // The ANE's rows are the first range's alone: it reads its weights.
                if let end = fixed.last.map({ min($0.rows.upperBound, frontier ?? $0.rows.upperBound) }), end > r.lowerBound { shared = r.lowerBound..<end }
            }
            guard r.upperBound <= total else { throw refuse("pass \(first)'s rows \(r) past the block's \(total)") }
            // Its limit: its rows at the paliers, rounded as its calls round them (64) and as the block rounds its own (its
            // palier), within the block's. Its calls reach no further (`Pass.limit`).
            let limit = min(((palieredRows[i].upperBound + 63) / 64 * 64 + palier - 1) / palier * palier, rows)
            // The keys of a pass of the cycle: its own rows, rounded alike, not its palier's — 16 rows at a
            // palier of 512 beside 4096 others gave the attention 4608 keys for 4112 rows, those past them masked. Its calls' heights
            // follow its rows by 64 already: no function more. A pass run once keeps its palier: it computes once.
            let keys = onceRuns[i] ? limit : min(((r.upperBound + 63) / 64 * 64 + palier - 1) / palier * palier, limit)
            return Block.Pass(first, rows: r, shareable: shared, limit: limit, keys: keys,
                              bind: ["mask": .tensor(first + ".mask")], forms: Set(calls.filter { $0.pass == i }.map(\.form)),
                              frontier: frontier)
        }
        (self.graph, self.variant, self.sizes, self.paliers, self.real) = (graph, variant, sizes, paliers, real)
        (self.runs, self.palieredRows, self.file) = (runsAtReal, palieredRows, file)
        drawn = try Drawn(graph, variant, sizes: sizes, paliers: paliers, real, runs: runsAtReal, calls: calls, passes: passes, given: given, values: values)
    }

    /// **The ranks of a call's results kept for a later call** (a prefix layer's keys and values, read by the target's
    /// layer of its rank): those calls alone read, never as their stream; the rest is the stream. A call of one result
    /// keeps none.
    static func kept(_ p: NeutralGraph.Program, _ call: NeutralGraph.Node) throws -> Set<Int> {
        guard call.results.count > 1 else { return [] }
        var read: [Int: [Bool]] = [:]
        for n in p.layout where n.op == "call" {
            let s = try p.stream(of: n)
            for v in p.reads(n) { if let r = p.result(v), r.call == call.name { read[r.rank, default: []].append(v != s) } }
        }
        let others = p.parts.flatMap(\.reads) + p.layout.filter { $0.op != "call" && $0.op != "getitem" }.flatMap(p.reads) + Array(p.outputs.keys)
        for v in others { if let r = p.result(v), r.call == call.name { read[r.rank, default: []].append(false) } }
        return Set((0..<call.results.count).filter { k in read[k].map { !$0.isEmpty && $0.allSatisfy { $0 } } ?? false })
    }

    /// **The depth of class `c` in `file`**: its ranks `<c>.<i>.` from 0 that hold its first weight (by the file's name
    /// less the class's prefix, `Senses.files`).
    static func depth(of c: String, _ graph: NeutralGraph, _ variant: NeutralGraph.Variant, in file: SafeTensors) throws -> Int {
        let senses = try graph.senses(of: c, in: variant)
        guard let w = Set(senses.files.values).sorted().first else { throw Failure("\(graph.name): class \(c) reads no weight") }
        var n = 0
        while file.tensors[senses.prefix.replacingOccurrences(of: "{i}", with: "\(n)") + w] != nil { n += 1 }
        return n
    }

    /// **The passes run once whose rows a pass of the cycle reads**, by their index: set aside after them (`saved`).
    /// A pass of the cycle reads them where its stream is the layout's concatenation of them (rows refined once, beside
    /// the cycle's own): not a pass that reads what a pass run once kept (`kept`), on rows of its own.
    public var saved: [Int] {
        let once = Set(calls.filter(\.once).map(\.pass))
        let cycle = passes.indices.filter { !once.contains($0) }
        return passes.indices.filter { i in
            once.contains(i) && cycle.contains { j in ((try? real.place(of: runs[j]).groups) ?? []).contains { real.origin($0.value) == runs[i].last!.name } }
        }
    }

    /// The stream's per-row tensor and its other buffer (above).
    public var stream: (name: String, next: String) { (drawn.stream, drawn.stream + ".next") }

    /// **What a declaration holds of the block**: the whole; or one group alone over its pass, for a check that gives its
    /// inputs itself — its form, the edge of one row its form calls before it, the tables and the mask of its pass, none
    /// of the program's edges —, its steps writing the true values of `taps` (the graph's values of its class) as they
    /// pass, each under `NeutralGraph.Cut.tap`: a per-row tensor in f32, or a tensor where the value has no rows, which
    /// the form's edge tapped writes (`tapped(_:)`), the block run tapped (`Block.run`'s `tapped`); or the whole, the
    /// group's form tapped so, for a check listening inside one group of a whole evaluation: its functions that tap are
    /// those of a run tapped alone (`Block.Build.tapped`), the group's, the form's other groups running as they are.
    public enum Part: Sendable, Equatable {
        case whole
        case alone(String, taps: Set<String> = [])
        case tapped(String, taps: Set<String>)
    }

    /// **The block's declaration** (above), whole or a part of it (`Part`): its steps written in `emission`, the low-rank
    /// paths' factors of `ranks` (by the products' names in the file, less a group's prefix) in `element`.
    /// `sides`: the other sides of a guided step (`sided`), each a prefix of what it holds of its own.
    public func declaration(_ name: String, emission: Aicode.Flow.Emission?, element: NDArray.ScalarType,
                            ranks: [String: LowRank.Layout] = [:], part: Part = .whole, sides: [String] = []) throws -> Block.Declaration {
        var n = try drawing(part, name, emission: emission, element: element, ranks: ranks, sides: sides)
        n.identity = identity.map { $0 + [name, "\(emission.map { "\($0)" } ?? "none")", "\(element)", "\(ranks.sorted { $0.key < $1.key })", "\(part)", "\(sides)"] }
        return n
    }

    private func drawing(_ part: Part, _ name: String, emission: Aicode.Flow.Emission?, element: NDArray.ScalarType,
                      ranks: [String: LowRank.Layout], sides: [String]) throws -> Block.Declaration {
        if case .tapped(let group, let taps) = part {
            var n = try whole(name, emission: emission, element: element, ranks: ranks, sides: sides)
            let c = try call(of: group, once: false)
            let form = try listening(c, taps: taps, into: &n)
            n.forms[n.forms.firstIndex { $0.name == c.form }!] = form
            return n
        }
        guard case .alone(let group, let taps) = part else { return try whole(name, emission: emission, element: element, ranks: ranks, sides: sides) }
        let c = try call(of: group)
        let d = drawn, (s, next) = stream, pass = passes[c.pass]
        var form = d.forms.first { $0.name == c.form }!
        var n = Block.Declaration(name, rows: rows)
        n.emission = emission
        n.perRow = [.values(s, width: d.streamWidth, next: next)] + d.values.map { .values($0.name, width: $0.width) }
            + d.tableRows
        let edge = d.formEdges[c.form]
        n.tensors = d.classTensors.filter { $0.forms.contains(c.form) }.map(\.tensor) + [.values(pass.name + ".mask", count: try maskKeys(c.pass))] + (edge?.tensors ?? [])
            + lowRank(d.products[c.form]!, prefix: group + ".", ranks: ranks, element: element)
        n.flowEdges = edge.map { [$0.edge] } ?? []
        if !taps.isEmpty { form = try listening(c, taps: taps, into: &n) }
        n.groups = [d.group([c])]
        n.perRow += resultRows.filter { $0.name.hasPrefix(group + ".") }
        n.tensors += d.tensors(of: c)
        // The program's inputs its form reads (what its edge computed once reads), declared as the whole block does.
        n.tensors += d.io.filter { t in form.bind.values.contains(.tensor(t.name)) }
        if let e = d.formOnce[c.form]?.edge { n.flowEdges.append(e) }
        (n.once, n.cycle) = ([], [group])
        n.forms = [form]
        n.passes = [pass]
        return n
    }

    /// **Call `c`'s form, its steps writing `taps`** as they pass (`Part`), what they write declared in `n` (and its edge
    /// tapped, where a tap falls in it), `n` tapped.
    func listening(_ c: Call, taps: Set<String>, into n: inout Block.Declaration) throws -> Block.Form {
        let d = drawn, from = d.cuts[c.form]!, senses = try graph.senses(of: from.graph, in: variant)
        var form = d.forms.first { $0.name == c.form }!
        let cut = try senses.cut(form: c.form, taps: taps, once: from.once, raw: from.raw, lines: from.lines, exact: from.exact)
        form.steps = cut.form.steps
        for v in taps.sorted() {
            guard let t = senses.types[v] else { throw Failure("\(graph.name): no value \(v) in \(from.graph)") }
            let width = try t.shape.enumerated().filter { !t.rows.contains($0.offset) }.reduce(1) { a, d in
                guard case .fixed(let k) = d.element else { throw Failure("\(v): an axis of no fixed size") }
                return a * k
            }
            let tap = NeutralGraph.Cut.tap(v)
            if t.rows.isEmpty { n.tensors.append(Stage.Tensor(tap, bytes: width * 4)); form.bind[tap] = .tensor(tap) }
            else { n.perRow.append(Block.Rows(tap, width: width, .float32)); form.bind[tap] = .rows(tap) }
        }
        if var t = cut.tapped, let e = d.formEdges[c.form] { t.name = e.edge.name + " tapped"; n.flowEdges.append(t) }
        n.tapped = true
        return form
    }

    /// **A product a low-rank path adapts**: its name in the program (the file's less its group's prefix, the edges' whole),
    /// its key in the file (less `.weight`), its widths.
    public struct Adapted: Sendable, Hashable {
        public let name, key: String
        public let inn, out: Int
        /// The product whose argument its factors are read by: its own name; on the second range of a form's rows
        /// (`Block.Form.beyond`), the first's — one function reads both, their factors laid alike.
        public let read: String
    }

    /// **The products a low-rank path can adapt, by the prefix their factors take in the program**: each group's (`<group>.`, its
    /// keys under its class's prefix in the file at its rank), then the edges' (no prefix) — the declaration's low-rank
    /// tensors, by the same names.
    public func adapted() throws -> [(prefix: String, products: [Adapted])] {
        var all: [(prefix: String, products: [Adapted])] = []
        // A group of several forms (a prefix's layer computing its keys alone, then the target's whole): their products once.
        for c in calls {
            let rank = String(c.name.dropFirst(NeutralGraph.list(of: c.graph).count + 1))
            let prefix = try graph.senses(of: c.graph, in: variant).prefix.replacingOccurrences(of: "{i}", with: rank)
            let read = Dictionary(uniqueKeysWithValues: drawn.forms.first { $0.name == c.form }!.beyond.map { ($0.value, $0.key) })
            let mine = drawn.products[c.form]!.map { Adapted(name: $0.name, key: prefix + Self.module($0.name), inn: $0.inn, out: $0.out, read: read[$0.name] ?? $0.name) }
            if let k = all.firstIndex(where: { $0.prefix == c.name + "." }) { all[k].products += mine.filter { !all[k].products.contains($0) } }
            else { all.append((c.name + ".", mine)) }
        }
        if !edges.products.isEmpty {
            all.append(("", edges.products.map { Adapted(name: $0.name, key: Self.module($0.name), inn: $0.inn, out: $0.out, read: $0.name) }))
        }
        return all
    }

    static func module(_ weight: String) -> String { weight.hasSuffix(".weight") ? String(weight.dropLast(".weight".count)) : weight }

    func lowRank(_ ps: [NeutralGraph.Product], prefix: String, ranks: [String: LowRank.Layout], element: NDArray.ScalarType) -> [Stage.Tensor] {
        ps.flatMap { p -> [Stage.Tensor] in
            guard let layout = ranks[p.name] else { return [] }
            let b = LowRank.bytes(inn: p.inn, out: p.out, layout, element: element)
            return [Stage.Tensor(prefix + p.name + "_down", bytes: b.down), Stage.Tensor(prefix + p.name + "_up", bytes: b.up)]
        }
    }

    /// **A group's call**: of the turn `once` says, or its only one.
    func call(of group: String, once: Bool? = nil) throws -> Call {
        let mine = calls.filter { $0.name == group && (once == nil || $0.once == once) }
        guard let c = mine.first else { throw Failure("\(graph.name): no group \(group)\(once.map { $0 ? " run once" : " in the cycle" } ?? "")") }
        guard mine.count == 1 else { throw Failure("\(graph.name): group \(group) runs once and in the cycle: say which") }
        return c
    }

    /// The groups, each once, in the order of their first call.
    var groupNames: [String] { calls.map(\.name).reduce(into: [String]()) { if !$0.contains($1) { $0.append($1) } } }

    /// **The results kept for a later call** (`Drawn.results`): each group's own per-row tensor at the rows its pass's
    /// calls reach (`Pass.limit`), every pass's limit set.
    var resultRows: [Block.Rows] {
        calls.flatMap { c in (drawn.results[c.form] ?? []).map { Block.Rows.values("\(c.name).result.\($0.rank)", width: $0.width, rows: passes[c.pass].limit!) } }
    }

    /// **The keys a pass's attention reads**, its mask's width: its own, or each of its parts' (`Drawn.keyParts`): the
    /// call's own, those its forms read whole (`Declaration.reach`: its rows, where they serve it alone); a result a pass
    /// kept, that pass's rows (`Pass.limit`).
    func maskKeys(_ i: Int) throws -> Int {
        let parts = Set(passes[i].forms ?? []).map { drawn.keyParts[$0] }
        guard Set(parts.map { $0.map { "\($0)" } ?? "" }).count <= 1 else { throw Failure("\(graph.name): the forms of pass \(passes[i].name) attend apart") }
        let mine: [Int?] = (parts.first ?? nil) ?? [nil]
        return mine.reduce(0) { $0 + ($1.map { passes[$0].limit! } ?? reach(i)) }
    }

    /// **What pass `i`'s forms read whole** of the block's rows: the most keys of the passes they serve (`Pass.keys`).
    func reach(_ i: Int) -> Int {
        let p = passes[i], forms = drawn.forms.filter(p.serves)
        return forms.map { f in passes.filter { $0.serves(f) }.map { $0.keys! }.max()! }.max() ?? p.keys!
    }

    /// The whole block's declaration.
    func whole(_ name: String, emission: Aicode.Flow.Emission?, element: NDArray.ScalarType, ranks: [String: LowRank.Layout],
               sides: [String] = []) throws -> Block.Declaration {
        let d = drawn, (s, next) = stream
        var n = Block.Declaration(name, rows: rows)
        n.emission = emission
        n.perRow = [.values(s, width: d.streamWidth, next: next)] + d.values.map { .values($0.name, width: $0.width) }
            + saved.map { .values(passes[$0].name + ".saved", width: d.streamWidth, rows: palieredRows[$0].count) }
            + d.tableRows
        // A group of several forms reads its products once: their factors once.
        var lowRank = self.lowRank(d.edges.products, prefix: "", ranks: ranks, element: element)
        for t in calls.flatMap({ self.lowRank(d.products[$0.form]!, prefix: $0.name + ".", ranks: ranks, element: element) }) where !lowRank.contains(where: { $0.name == t.name }) {
            lowRank.append(t)
        }
        n.perRow += resultRows
        n.tensors = try d.classTensors.map(\.tensor) + passes.indices.map { .values(passes[$0].name + ".mask", count: try maskKeys($0)) }
            + d.forms.flatMap { d.formEdges[$0.name]?.tensors ?? [] } + d.io + lowRank + d.edges.tensors
        n.residents = d.edges.residents
        n.groups = groupNames.map { g in d.group(calls.filter { $0.name == g }) }
        n.tensors += calls.flatMap(d.tensors)
        (n.once, n.cycle) = (once, cycle)
        n.forms = d.forms
        n.passes = passes
        n.flowEdges = flowEdges
        if !sides.isEmpty {
            let own = try sided()
            for side in sides {
                func named(_ x: String) -> String { side + "." + x }
                n.perRow += [.values(named(s), width: d.streamWidth, next: named(next))]
                    + saved.map { .values(named(passes[$0].name + ".saved"), width: d.streamWidth, rows: palieredRows[$0].count) }
                    + d.tableRows.map { var r = $0; r.name = named(r.name); return r }
                n.tensors += try passes.indices.map { .values(named(passes[$0].name + ".mask"), count: try maskKeys($0)) }
                    + (d.io + d.edges.tensors).filter { own.contains($0.name) }.map { var t = $0; t.name = named(t.name); return t }
                n.passes += passes.map { p in
                    var bind = p.bind.mapValues { Self.sided($0, side, own) }
                    for f in d.forms where p.forms?.contains(f.name) ?? true {
                        for (arg, b) in f.bind where Self.sided(b, side, own) != b {
                            precondition(bind[arg] == nil || bind[arg] == Self.sided(b, side, own), "\(p.name): \(arg) bound apart by its forms")
                            bind[arg] = Self.sided(b, side, own)
                        }
                    }
                    // The side's own rows by their names too: a factor follows its rows where a binding of their name moves
                    // them (`Block.Resolver`), whatever name the form's arguments give them.
                    bind[s] = .rows(named(s))
                    bind[next] = .next(named(s))
                    return Block.Pass(named(p.name), rows: p.rows, shareable: p.shareable, limit: p.limit, keys: p.keys, bind: bind, forms: p.forms,
                                      frontier: p.frontier)
                }
            }
        }
        return n
    }

    // MARK: - The sides of a guided step

    /// **What a side of a guided step holds of its own**, by the names the block's first side gives them: the stream and
    /// its other buffer, the rows set aside, the tables of the CPU the classes read, the passes' masks, the program's inputs
    /// given once (`once`: what conditions a side, each side its own) and its outputs, the complements of the edges'
    /// masks of a palier. The
    /// rest is shared: the weights, the values passed from step to step and from edge to edge, the edges' tables of each
    /// step (the time: both sides at the same). A side's names are its prefix and these (`<side>.<name>`); its passes too,
    /// each bound to its own (`Block.Pass.bind`), so that one acquisition of a group's weights runs every side
    /// (`run(_:_:sides:)`). Refused: a form computed once (a cross-attention's keys, each side's own), an edge's table
    /// of each step that a side's input tells.
    func sided() throws -> Set<String> {
        let d = drawn, given = drawn.given
        guard d.formOnce.isEmpty else { throw Failure("\(graph.name): sides, with a form computed once") }
        for t in d.edges.tables where try !real.inputs(of: t.value).isDisjoint(with: given) {
            throw Failure("\(graph.name): sides, with the table \(t.tensor) of a step told by an input given once")
        }
        let (s, next) = stream
        return Set([s, next] + saved.map { passes[$0].name + ".saved" } + d.tableRows.map(\.name) + passes.map { $0.name + ".mask" }
                   + given + real.outputs.values + d.edges.keeps.map(\.tensor))
    }

    /// **The program's inputs of `role`** (`NeutralGraph.roles`), by name.
    public func inputs(role: String) -> [String] { graph.roles.filter { $0.value == role }.keys.sorted() }

    /// **Place `x` of side `side`**: the side's own where a side holds one (`sided`), else the place all sides share.
    public func place(_ x: String, side: String) throws -> String { try side.isEmpty || !sided().contains(x) ? x : side + "." + x }

    /// `b` bound to side `side`'s own where it names what a side holds of its own (`own`).
    static func sided(_ b: Block.Bind, _ side: String, _ own: Set<String>) -> Block.Bind {
        func named(_ x: String) -> String { side.isEmpty || !own.contains(x) ? x : side + "." + x }
        return switch b {
        case .rows(let t): .rows(named(t))
        case .next(let t): .next(named(t))
        case .whole(let t): .whole(named(t))
        case .tensor(let t): .tensor(named(t))
        case .row(let t, let i): .row(named(t), i)
        }
    }
}
