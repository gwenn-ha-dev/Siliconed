import Foundation

/// **A program written as it is traced**: the graph's operations one by one, at the exact sizes of the task, on the GPU
/// in the graph's own types: no rows, no passes, no ANE's share. The path of what runs once a task (a program its client
/// runs once before its loop), where what a block's drawing buys (`GraphBlock`) weighs nothing against what it costs to teach
/// the engine each new shape.
///
///     the program                             the functions
///     a class's call                          the class's function, one for all its calls, its weights arguments: the
///                                               call's rank bound (a group of the stage, `<class>.<rank>`)
///     a run of operations between calls       an edge's function, its weights arguments (residents); a run of views
///                                               alone (a reshape, a squeeze) none: its operand's bytes
///     a value one function writes, another    a tensor of the stage in its type (its operand's for a view), shared
///       reads (or the program gives)            with values whose lives do not meet (`shared`); the program's inputs
///                                               written from the client's floats, its outputs read back
///     what reads neither a weight nor data    the CPU's (`Program.tables`: in f64, rounded once), written into its
///       (a rotation's table)                    tensor before the first call
///     a weight's rows by an input's indices   read from the file, row by row (`embedding`): never the table whole
///       (an embedding), or by the CPU's of    at each run; the CPU's indices computed once
///       the sizes (a table at a grid's taps)
///     a value no argument carries (a mask    computed again in each function that reads it, from what it reads
///       of the ids: bool)
///
/// Every operation computes in the type the graph gives its result, its operands cast to it where they differ (PyTorch's
/// promotion as traced); a product `x · Wᵀ` accumulates as Core AI's does and rounds once to that type. A weight is read
/// in the graph's type of it from the file (`Recipe.bfloat16`, `.float`, `.half`), under the file's name for it
/// (`NeutralGraph.Rename`); a product's weight the file holds in int8 codes, as they lie with their scales (`Recipe.codes`),
/// the product `w8a8` on x in the graph's type, rotated first, where ComfyUI's note says the codes carry ConvRot's
/// rotation (`SafeTensors.convrot`), as ComfyUI's `int8_linear`; on codes without it (SDNQ's), the weight dequantized in the
/// function and the product in the graph's type (W8A16), as their publisher computes it. A product a low-rank path adapts takes its factors beside (`LowRank`), named as `products` says.
///
/// Its functions are specialized at each new size (the GPU's, tens of milliseconds each). Its calls' weights are their
/// groups, in the calls' order (`Stage.Declaration.once`): kept where memmax holds them, else read ahead through the ring.
public struct GraphTraced: Sendable {
    public let graph: NeutralGraph
    public let sizes: [String: Int]
    let variant: NeutralGraph.Variant
    /// Its weights' types, by the graph's names.
    private let weighed: [String: NeutralGraph.Tensor]
    /// The steps in the order they run.
    let steps: [Step]
    /// Each value a step writes or the program gives: the tensor that holds it (a view's, its operand's) and its type.
    let storage: [String: String]
    let types: [String: NeutralGraph.Tensor]
    /// A class's call's results by what the program names them (`getitem`): `<call>.out<k>`.
    let alias: [String: String]
    /// The program sorted (`NeutralGraph.program`): the CPU's operations; the values of them a function reads.
    let program: NeutralGraph.Program
    let host: [String]
    /// The CPU's values a function reads that no input gives (a rotation's table): computed once, written at each run.
    let fixed: [String: HostTensor]
    /// The CPU's values of no float element a function reads (indices, masks): known when it is written, never a tensor.
    let folded: [String: HostTensor]
    /// The gathers of a weight's rows by an input's indices: the value, the weight, the input (or the CPU's value of
    /// `indices`).
    let gathers: [(value: String, weight: String, ids: String)]
    /// The indices of the gathers the CPU computes from the sizes alone, by their value's name.
    let indices: [String: HostTensor]
    /// The weights the files hold in int8 codes (by the graph's name, ranked): whether they carry ConvRot's rotation.
    let codes: [String: Bool]
    /// How a product of one row on codes so rotated is written (`OneRowProduct`): its client's to ask of this Mac, for a
    /// program run a row at a time.
    public var oneRow = OneRowProduct.int8
    /// **Where it lies on a stage it shares with another program of its graph** (`GraphState.readers`): its tensors and functions
    /// under `prefix`, but `shared`, the values both read and write.
    var prefix = "", shared: Set<String> = []
    /// The calls of one of its functions in flight at once, where fewer than its stage's (`Stage.Declaration.inFlight`).
    var inFlight: Int?
    /// The stage's name of the tensor `v`; of the function of step `s`.
    func tensor(_ v: String) -> String { shared.contains(v) ? v : prefix + v }
    func function(_ s: Step) -> String { prefix + s.function }
    /// Whether some of its weights are such codes.
    public var rotated: Bool { codes.values.contains(true) }
    /// The weights a file holds under the graph's own name: theirs, whatever the names' rules say.
    let named: Set<String>
    /// The weights the file fuses that the products read whole (`fusing`), by their ranked names (the file's): their types.
    let fused: [String: NeutralGraph.Tensor]
    /// **The kernels read at their last slice alone** (by a step's names of them): read by one node, a convolution of
    /// one frame after its causal zeros (`TracedWriter.framed`), each held as that slice (`Recipe.floatLast`, axis 2):
    /// a third of the kernel, where the function's own slice of the whole was Core AI's intermediate at every call
    /// (a program of causal 3-D convolutions in f32, 688 MB of kernels; its stage's Core AI share 3.5 GiB, the hand-written
    /// functions' whole footprint 1.06 GiB).
    var sliced: Set<String> = []
    /// The program's inputs and outputs by their names, each output's value.
    public let inputs: [String]
    public let outputs: [(name: String, value: String)]

    struct Step: Sendable {
        /// The function's name: its class's, or `edge.<k>`.
        let function: String
        /// The call's group (`<class>.<rank>`), its rank; nil, an edge's.
        let call: String?, rank: Int?
        /// The function's arguments: each value it reads (by the program's name), then each weight (the graph's name,
        /// `{i}` for a class's), each output by the program's value it gives.
        let reads: [String], weights: [String], writes: [String]
        /// The operations: a class's graph's, or the edge's.
        let nodes: [NeutralGraph.Node]
        /// The values its operations know by another name: a class's inputs `in<k>` by what the call reads, its outputs.
        let inputs: [String], outputs: [String]
    }

    /// **A product a low-rank path may adapt**: `name` the same for a class's calls (the weight's graph name less `<class>.{i}.`),
    /// `key` the file's name of it less `.weight`, its sides.
    public struct Product: Sendable, Equatable {
        public let name, key: String
        public let inn, out: Int
    }

    /// **The program of `graph` at `sizes`**, its weights as `files` hold them (none: as the graph types them).
    public init(_ graph: NeutralGraph, sizes: [String: Int], files: [SafeTensors] = []) throws {
        func refuse(_ why: String) -> Failure { Failure("\(graph.name): \(why)") }
        let variant = try graph.variant(sizes)
        (self.graph, self.sizes, self.variant) = (graph, sizes, variant)
        weighed = Dictionary(variant.weights.map { ($0.name, $0.tensor) }) { first, _ in first }
        inputs = variant.inputs.map(\.name)
        let weights = Set(variant.weights.map(\.name))
        // The weights the file fuses, read whole (`fusing`): their types by their ranked names, the file's.
        var fused: [String: NeutralGraph.Tensor] = [:]
        var types: [String: NeutralGraph.Tensor] = Dictionary(uniqueKeysWithValues: variant.inputs.map { ($0.name, $0) })
        var storage = Dictionary(uniqueKeysWithValues: inputs.map { ($0, $0) })
        var alias: [String: String] = [:]
        func resolved(_ v: String) -> String { alias[v].map(resolved) ?? v }

        // The CPU's operations and the gathers out of the functions; the values of them a function reads, tensors.
        let program = try graph.program(in: variant, at: sizes), cpu = Set(program.cpu.map(\.name))
        var gathers: [(value: String, weight: String, ids: String)] = []
        var indices: [String: HostTensor] = [:]
        var constants: [String: HostTensor] = [:]
        for c in variant.constants { constants[c.name] = try HostTensor(c) }
        for n in variant.nodes where n.op == "embedding.default" {
            guard let w = n.args[0].named, weights.contains(w), let i = n.args[1].named.map(program.resolved), let t = n.tensor
            else { throw refuse("\(n.name): an embedding of no weight") }
            // By indices the CPU computes from the sizes alone (a table of positions read at a grid's taps): known
            // when the program is written, its rows read from the file at each run as an input's are.
            if !inputs.contains(i) {
                guard cpu.contains(i), try program.inputs(of: i).isEmpty else { throw refuse("\(n.name): an embedding by \(i), neither an input nor the CPU's of the sizes") }
                do { indices[i] = try program.tables([i], given: constants)[i] } catch { throw refuse("\(n.name): its indices \(i): \(error)") }
            }
            gathers.append((n.name, w, i))
            (types[n.name], storage[n.name]) = (t, n.name)
        }
        let gathered = Set(gathers.map(\.value))
        let functional = variant.nodes.filter { !cpu.contains($0.name) && !gathered.contains($0.name) }
        // A value of the CPU's that no argument carries and that an input gives (a mask of the ids, an int input the
        // program sorts as an index): no fold knows it before the call, and it crosses no function; each run that reads
        // it computes it again from that input (below), as a mask of data.
        let given = Set(inputs)
        var fromInputs = Set<String>()
        for n in program.cpu where !Self.carried.contains(n.tensor?.element ?? "")
            && n.operands.map(program.resolved).contains(where: { given.contains($0) || fromInputs.contains($0) }) {
            fromInputs.insert(n.name)
        }
        var host: [String] = [], folded: [String: HostTensor] = [:]
        for n in functional {
            for v in n.operands where cpu.contains(v) && !fromInputs.contains(v) && !host.contains(v) && folded[v] == nil {
                guard let t = program.cpu.first(where: { $0.name == v })?.tensor else { throw refuse("\(v), the CPU's, of no type") }
                if Self.floats.contains(t.element) {
                    host.append(v)
                    (types[v], storage[v]) = (t, v)
                } else {
                    do { folded[v] = try program.tables([v], given: constants)[v] } catch { throw refuse("\(v), \(t.element), read from the input's values: \(error)") }
                }
            }
        }

        // The program's runs: a class's call alone, the operations between calls together.
        var runs: [[NeutralGraph.Node]] = [], run: [NeutralGraph.Node] = []
        for n in functional {
            if n.op == "call" {
                if !run.isEmpty { runs.append(run); run = [] }
                runs.append([n])
            } else if n.op == "getitem", let c = n.args.first?.named, functional.contains(where: { $0.name == c && $0.op == "call" }),
                      case .int(let k) = n.args[1] {
                alias[n.name] = "\(c).out\(k)"
            } else {
                run.append(n)
            }
        }
        if !run.isEmpty { runs.append(run) }
        runs = try runs.map { r in r.count == 1 && r[0].op == "call" ? r : try Self.fusing(r, rank: nil, graph.names, variant.weights, into: &fused) }
        func reads(_ n: NeutralGraph.Node) -> [String] { n.operands.map(resolved) }

        // A value of an element no argument carries (a mask, bool) never crosses: each run that reads it computes it
        // again, from what it reads (a comparison of the ids: nothing against a tensor of the stage).
        let byName = Dictionary((functional + program.cpu.filter { fromInputs.contains($0.name) }).map { ($0.name, $0) }, uniquingKeysWith: { a, _ in a })
        for k in runs.indices where !(runs[k].count == 1 && runs[k][0].op == "call") {
            let made = Set(runs[k].map(\.name))
            var lifted: [NeutralGraph.Node] = []
            func lift(_ v: String) {
                guard !made.contains(v), !lifted.contains(where: { $0.name == v }), let n = byName[v], n.op != "call",
                      let t = n.tensor, !Self.carried.contains(t.element) else { return }
                for w in reads(n) { lift(w) }
                lifted.append(n)
            }
            for n in runs[k] { for v in reads(n) { lift(v) } }
            runs[k] = lifted + runs[k]
        }

        // What each value is read by, after the run that writes it: the values crossing from one function to another.
        let outputs = variant.outputs.map { ($0.name, resolved($0.value.named ?? "")) }
        var steps: [Step] = []
        for (k, run) in runs.enumerated() {
            let later = Set(runs[(k + 1)...].flatMap { r in let made = Set(r.map(\.name)); return r.flatMap(reads).filter { !made.contains($0) } }
                            + outputs.map(\.1))
            if run.count == 1, run[0].op == "call" {
                let n = run[0]
                guard let c = n.graph, let rank = n.index, let g = variant.classes[c] else { throw refuse("a call \(n.name) of no class") }
                let read = n.args.compactMap(\.named).map(resolved)
                guard read.count == g.inputs.count else { throw refuse("\(n.name) reads \(read.count) values, its class \(g.inputs.count)") }
                let nodes = try Self.fusing(g.nodes, rank: rank, graph.names, variant.weights, into: &fused)
                let made = Set(nodes.map(\.name)), given = Set(g.inputs.map(\.name))
                var ws: [String] = []
                for m in nodes { for v in m.operands where !made.contains(v) && !given.contains(v) && !ws.contains(v) {
                    let r = Self.ranked(v, rank)
                    guard weights.contains(r) || fused[r] != nil else { throw refuse("\(c): \(v), neither a value nor a weight") }
                    ws.append(v)
                } }
                let outs = g.outputs.indices.map { "\(n.name).out\($0)" }
                for (o, a) in zip(outs, g.outputs) {
                    guard let v = a.named, let t = nodes.first(where: { $0.name == v })?.tensor ?? g.inputs.first(where: { $0.name == v })
                    else { throw refuse("\(c): an output of no type") }
                    types[o] = t
                    storage[o] = o
                }
                steps.append(Step(function: c, call: "\(c).\(rank)", rank: rank, reads: read, weights: ws, writes: outs,
                                  nodes: nodes, inputs: g.inputs.map(\.name), outputs: g.outputs.compactMap(\.named)))
                continue
            }
            let made = Set(run.map(\.name))
            for n in run { if let t = n.tensor { types[n.name] = t } }
            // A run of views alone of one value: its bytes, under the last view's type.
            if run.allSatisfy({ Self.views.contains($0.op) || Self.unit($0, types) }) {
                for n in run { storage[n.name] = storage[resolved(n.args[0].named!)] }
                continue
            }
            var read: [String] = [], ws: [String] = []
            for v in run.flatMap(reads) where !made.contains(v) && folded[v] == nil {
                if weights.contains(v) || fused[v] != nil { if !ws.contains(v) { ws.append(v) } } else if !read.contains(v) {
                    guard storage[v] != nil else { throw refuse("\(v), read by an edge, is no value written before it") }
                    read.append(v)
                }
            }
            let writes = run.map(\.name).filter { later.contains($0) }
            for v in writes { storage[v] = v }
            steps.append(Step(function: "edge.\(steps.filter { $0.call == nil }.count)", call: nil, rank: nil, reads: read, weights: ws,
                              writes: writes, nodes: run, inputs: [], outputs: []))
        }
        for s in steps {
            // A class's operations read its inputs, an edge's the program's values, by their resolved names.
            let given = s.call == nil ? types.merging(alias.compactMapValues { types[resolved($0)] }) { a, _ in a }
                : Dictionary(uniqueKeysWithValues: variant.classes[s.function]!.inputs.map { ($0.name, $0) })
            try NeutralGraph.refuseEmpty(s.nodes, types: given, at: sizes, what: "\(graph.name) \(s.call ?? s.function)")
        }
        for (name, v) in outputs where storage[v] == nil { throw refuse("output \(name) (\(v)) is written by no function") }
        storage = try Self.shared(storage, steps: steps, types: types, sizes: sizes,
                                  pinned: Set(inputs + host + gathers.map(\.value) + outputs.map(\.1)))
        (self.storage, self.types, self.alias) = (storage, types, alias)
        (self.program, self.host, self.folded, self.gathers, self.indices) = (program, host, folded, gathers, indices)
        // Computed again at each run, a program run on a batch after another paid them every time (a rotation's
        // tables, 14 ms a run of 0.20 s, 8 runs a task).
        let unfed = try host.filter { try program.inputs(of: $0).isEmpty }
        fixed = unfed.isEmpty ? [:] : try program.tables(unfed, given: constants)
        var codes: [String: Bool] = [:]
        let named = Set(variant.weights.map(\.name).filter { w in files.contains { $0.tensors[w] != nil } })
        (self.named, self.fused) = (named, fused)
        for w in variant.weights.map(\.name) + fused.keys.sorted() {
            let key = named.contains(w) || fused[w] != nil ? w : NeutralGraph.published(w, graph.names)
            guard let f = files.first(where: { $0.tensors[key] != nil }), f.tensors[key]!.dtype == "I8" else { continue }
            let module = key.hasSuffix(".weight") ? String(key.dropLast(7)) : key
            codes[w] = try f.convrot(module)
        }
        self.codes = codes
        steps = Self.laid(steps, codes)
        self.steps = steps
        self.outputs = outputs.map { (name: $0.0, value: $0.1) }
        // Each function written once whole: the kernels its one-frame convolutions read at their last slice, which no
        // other node reads.
        var sliced = Set<String>(), seen = Set<String>()
        for s in steps where seen.insert(s.function).inserted {
            var reads: [String: Int] = [:]
            func count(_ a: NeutralGraph.Argument) {
                if case .list(let l) = a { l.forEach(count) } else if let v = a.named { reads[v, default: 0] += 1 }
            }
            for n in s.nodes { n.args.forEach(count) }
            sliced.formUnion(try written(s, ranks: [:]).lastSliced.filter { s.weights.contains($0) && reads[$0] == 1 })
        }
        self.sliced = sliced
    }

    /// **A function a laying of a class's weights in the file**: the calls whose weights the file holds otherwise than
    /// the class's first (codes, codes turned by ConvRot, floats) read a function of their own — its arguments and its
    /// rotations are written for one laying.
    static func laid(_ steps: [Step], _ codes: [String: Bool]) -> [Step] {
        var layings: [String: [[Bool?]]] = [:]
        return steps.map { s in
            guard s.call != nil else { return s }
            let laying = s.weights.map { codes[ranked($0, s.rank)] }
            let i = layings[s.function]?.firstIndex(of: laying) ?? {
                layings[s.function, default: []].append(laying)
                return layings[s.function]!.count - 1
            }()
            guard i > 0 else { return s }
            return Step(function: "\(s.function).\(i)", call: s.call, rank: s.rank, reads: s.reads, weights: s.weights, writes: s.writes,
                        nodes: s.nodes, inputs: s.inputs, outputs: s.outputs)
        }
    }

    /// **The products of one value whose weights are the parts of one the file fuses** (`NeutralGraph.Rename`'s `part`,
    /// `of`: every part, in order, no bias), read as `GraphSenses.products` reads them: one product on the fused weight,
    /// under the file's name (`<first>.fused`, before the first part's), each part's columns sliced from its result under
    /// its own name. The fused weights' types, by their ranked names, into `fused`. `rank`: a class's call's (its weights
    /// `{i}`), nil an edge's.
    static func fusing(_ nodes: [NeutralGraph.Node], rank: Int?, _ names: [NeutralGraph.Rename], _ weights: [NeutralGraph.Weight],
                       into fused: inout [String: NeutralGraph.Tensor]) throws -> [NeutralGraph.Node] {
        // A weight's place in a fused one: the file's name of it, `{i}` kept (a sentinel rank through the rules).
        func part(_ w: String) -> (whole: String, part: Int, of: Int)? {
            let r = w.replacingOccurrences(of: ".{i}.", with: ".8191.")
            for rule in names {
                guard let re = rule.expression,
                      let m = re.firstMatch(in: r, range: NSRange(r.startIndex..., in: r)) else { continue }
                guard let p = rule.part, let of = rule.of else { return nil }
                return (re.replacementString(for: m, in: r, offset: 0, template: rule.source).replacingOccurrences(of: ".8191.", with: ".{i}."), p, of)
            }
            return nil
        }
        func type(_ w: String) throws -> NeutralGraph.Tensor {
            guard let t = weights.first(where: { $0.tensor.name == ranked(w, rank) })?.tensor else { throw Failure("\(w): no weight at rank \(rank.map(String.init) ?? "-")") }
            return t
        }
        var groups: [String: [Int]] = [:], order: [String] = []
        for (i, n) in nodes.enumerated() where n.op == "linear.default" {
            guard let x = n.args.first?.named, let w = n.args.dropFirst().first?.named, let p = part(w) else { continue }
            guard n.args.count == 2 || n.args[2] == .none else { throw Failure("\(n.name): a part of \(p.whole) with a bias") }
            let key = x + " " + p.whole
            if groups[key] == nil { order.append(key) }
            groups[key, default: []].append(i)
        }
        guard !groups.isEmpty else { return nodes }
        var first: [Int: (whole: String, width: Int)] = [:], slices: [Int: NeutralGraph.Node] = [:]
        for key in order {
            let members = groups[key]!, ws = members.map { nodes[$0].args[1].named! }, parts = ws.map { part($0)! }
            let whole = parts[0].whole
            guard parts.map(\.part) == Array(0..<parts[0].of) else { throw Failure("\(members.map { nodes[$0].name }): parts \(parts.map(\.part)) of \(whole), not all of it in order") }
            let types = try ws.map(type), outs = try types.map { try $0.shape([:])[0] }
            guard let inn = try types.first?.shape([:]).last, try types.allSatisfy({ try $0.shape([:]).last == inn && $0.element == types[0].element }) else {
                throw Failure("\(whole): parts of different widths or elements")
            }
            let ranked = Self.ranked(whole, rank)
            fused[ranked] = NeutralGraph.Tensor(name: ranked, element: types[0].element, shape: [.fixed(outs.reduce(0, +)), .fixed(inn)], rows: [])
            first[members[0]] = (whole, outs.reduce(0, +))
            var start = 0
            for (k, i) in members.enumerated() {
                let n = nodes[i], name = nodes[members[0]].name + ".fused"
                guard let t = n.tensor else { throw Failure("\(n.name): a product of no type") }
                slices[i] = NeutralGraph.Node(name: n.name, op: "slice.Tensor", args: [.value(name), .int(t.shape.count - 1), .int(start), .int(start + outs[k])],
                                              kwargs: [:], results: n.results, graph: nil, index: nil)
                start += outs[k]
            }
        }
        var out: [NeutralGraph.Node] = []
        for (i, n) in nodes.enumerated() {
            if let (whole, width) = first[i], let t = n.tensor {
                let shape = Array(t.shape.dropLast()) + [.fixed(width)], name = n.name + ".fused"
                out.append(NeutralGraph.Node(name: name, op: "linear.default", args: [n.args[0], .value(whole)], kwargs: [:],
                                             results: [.tensor(NeutralGraph.Tensor(name: name, element: t.element, shape: shape, rows: t.rows))],
                                             graph: nil, index: nil))
            }
            out.append(slices[i] ?? n)
        }
        return out
    }

    /// The elements a function computes in and the CPU's values cross into one in.
    static let floats: Set<String> = ["float32", "bfloat16", "float16"]
    /// The elements a function's argument carries (`Block.scalar`): a value of another crosses no function.
    static let carried: Set<String> = floats.union(["int32"])

    /// The operations that give their operand's bytes under another shape.
    static let views: Set<String> = ["view.default", "reshape.default", "_unsafe_view.default", "squeeze.dim", "squeeze.default",
                                     "unsqueeze.default", "flatten.using_ints", "clone.default", "alias.default"]

    /// A selection along an axis of one: its operand's bytes.
    static func unit(_ n: NeutralGraph.Node, _ types: [String: NeutralGraph.Tensor]) -> Bool {
        guard n.op == "select.int", let x = n.args[0].named, let t = types[x], case .int(var axis) = n.args[1] else { return false }
        if axis < 0 { axis += t.shape.count }
        return t.shape.indices.contains(axis) && t.shape[axis] == .fixed(1)
    }

    /// Value `v`'s shape at the program's sizes.
    public func shape(_ v: String) throws -> [Int] { try type(of: v).shape(sizes) }

    /// Value `v`'s type: its element and its shape in the sizes' names.
    public func type(of v: String) throws -> NeutralGraph.Tensor {
        guard let t = types[v] else { throw Failure("\(graph.name): no value \(v)") }
        return t
    }

    // MARK: - The weights and the products

    /// A weight's graph name at a call's rank.
    static func ranked(_ w: String, _ rank: Int?) -> String { rank.map { w.replacingOccurrences(of: ".{i}.", with: ".\($0).") } ?? w }

    func weight(_ w: String) throws -> NeutralGraph.Tensor {
        if let t = fused[w] { return t }
        guard let t = weighed[w] else { throw Failure("\(graph.name): no weight \(w)") }
        return t
    }

    /// The file's name of weight `w` (the graph's, ranked): its own where a file holds it, else the names' rules'; a part
    /// of a fused one refused.
    func file(_ w: String) throws -> String {
        if named.contains(w) || fused[w] != nil { return w }
        for r in graph.names where r.part != nil {
            if w.firstMatch(of: try Regex("^" + r.match + "$")) != nil { throw Failure("\(graph.name): \(w) is a part of a fused weight") }
        }
        return NeutralGraph.published(w, graph.names)
    }

    /// **The products a low-rank path may adapt**, by the tensors' prefix their factors take: each call's (`<class>.<rank>.`) and
    /// the edges' (none).
    public func products() throws -> [(prefix: String, products: [Product])] {
        var all: [(prefix: String, products: [Product])] = []
        for s in steps {
            let p = try products(of: s), prefix = Self.prefix(s)
            guard !p.isEmpty else { continue }
            if let i = all.firstIndex(where: { $0.prefix == prefix }) { all[i].products += p } else { all.append((prefix, p)) }
        }
        return all
    }

    /// The prefix of a step's factors' tensors: its call's group and a dot; an edge's, none.
    static func prefix(_ s: Step) -> String { s.call.map { $0 + "." } ?? "" }

    /// **A product's name by its weight `w` as step `s` reads it**: an edge's, the weight's; a class's, what follows `.{i}.`
    /// — the class's name or, for a weight the file fuses (`fusing`), the file's before it.
    static func product(_ w: String, of s: Step) -> String {
        s.call == nil ? w : w.range(of: ".{i}.").map { String(w[$0.upperBound...]) } ?? w
    }

    /// The products of step `s` a low-rank path may adapt: those of a bf16 weight of two axes.
    func products(of s: Step) throws -> [Product] {
            var products: [Product] = []
            for n in s.nodes where n.op == "linear.default" {
                guard let w = n.args[1].named, s.weights.contains(w) else { continue }
                let t = try weight(Self.ranked(w, s.rank)), shape = try t.shape([:])
                guard shape.count == 2, t.element == "bfloat16", codes[Self.ranked(w, s.rank)] == nil else { continue }
                let name = Self.product(w, of: s)
                let key = try file(Self.ranked(w, s.rank))
                products.append(Product(name: name, key: key.hasSuffix(".weight") ? String(key.dropLast(7)) : key, inn: shape[1], out: shape[0]))
            }
            return products
    }

    /// **One tensor for the values whose lives do not meet**: a value a step writes takes the tensor of one of its bytes
    /// whose last reader ran before that step, else its own; what the client writes or reads (`pinned`: the inputs, the
    /// CPU's tables, the gathers, the outputs) keeps its own. The arena's heap orders the calls whatever their tensors, as
    /// a batch after another already rewrites every tensor. Each value its own, a program of 35 calls of one class on a
    /// batch of 5 held 35 streams of 70 MiB where one call's reads and writes need two (its arena 2 593 MiB).
    static func shared(_ storage: [String: String], steps: [Step], types: [String: NeutralGraph.Tensor], sizes: [String: Int],
                       pinned: Set<String>) throws -> [String: String] {
        let fixed = Set(pinned.compactMap { storage[$0] })
        var last: [String: Int] = [:]
        for (k, s) in steps.enumerated() {
            for w in s.writes where last[w] == nil { last[w] = k }
            for r in s.reads { if let t = storage[r] { last[t] = k } }
        }
        var holder: [String: String] = [:], free: [Int: [String]] = [:], live: [(tensor: String, until: Int, bytes: Int)] = []
        for (k, s) in steps.enumerated() {
            for l in live where l.until < k { free[l.bytes, default: []].append(l.tensor) }
            live.removeAll { $0.until < k }
            for w in s.writes where storage[w] == w && !fixed.contains(w) {
                guard let t = types[w] else { throw Failure("\(w) has no type") }
                let bytes = try t.shape(sizes).reduce(1, *) * size(try element(t.element)), h = free[bytes]?.popLast() ?? w
                holder[w] = h
                live.append((h, last[w]!, bytes))
            }
        }
        return storage.mapValues { holder[$0] ?? $0 }
    }

    // MARK: - The declaration

    /// **What it needs** (`Stage.Declaration`): each value crossing functions a tensor of its type, the outputs apart;
    /// every weight resident, read in the graph's type; the low-rank factors at `ranks` (by `Product.name`), in bf16.
    /// `again`: the program runs on the stage as many times as its client asks (a batch after another), its
    /// calls the stage's cycle; else once.
    public func declaration(_ name: String, ranks: [String: LowRank.Layout] = [:], again: Bool = false) throws -> Stage.Declaration {
        var d = Stage.Declaration(name)
        let outputs = Set(outputs.map(\.value))
        for v in Set(storage.values).sorted() {
            let t = types[v]!, bytes = try t.shape(sizes).reduce(1, *) * Self.size(try Self.element(t.element))
            d.tensors.append(Stage.Tensor(tensor(v), bytes: bytes, outputs.contains(v) ? .apart : .heap))
        }
        for (prefix, products) in try products() {
            for p in products {
                guard let l = ranks[p.name] else { continue }
                let s = l.shapes(inn: p.inn, out: p.out)
                d.tensors += [Stage.Tensor(prefix + p.name + "_down", bytes: s.down.reduce(1, *) * 2),
                              Stage.Tensor(prefix + p.name + "_up", bytes: s.up.reduce(1, *) * 2)]
            }
        }
        var seen = Set<String>()
        for s in steps {
            var group: [Weights.Entry] = []
            for w in s.weights {
                let r = Self.ranked(w, s.rank)
                let recipe: Recipe = if sliced.contains(w) { .floatLast(axis: 2) } else {
                    switch try weight(r).element {
                    case "bfloat16": .bfloat16
                    case "float32": .float
                    case "float16": .half
                    case let e: throw Failure("\(graph.name): \(r) in \(e)")
                    }
                }
                let key = try file(r)
                let entry: Weights.Entry = codes[r] != nil ? (s.call != nil ? w : r, String(key.dropLast(".weight".count)), .codes) : (s.call != nil ? w : r, key, recipe)
                if s.call != nil { group.append(entry) } else if seen.insert(r).inserted { d.residents.append(entry) }
            }
            if let call = s.call {
                d.groups[call] = group
                if again { d.cycle.append(call) } else { d.once.append(call) }
            }
            guard d.functions[function(s)] == nil else { continue }
            let module = try module(s, ranks: ranks), traced = self
            d.functions[function(s)] = Stage.Function(Functions.name(module, prefix: graph.name + "-" + Self.argument(s.function)), work: module.work) {
                try traced.module(s, ranks: ranks)
            }
        }
        // The ring's slots take the layout of the class called most (its calls ride it; another class's are kept).
        let calls = Dictionary(grouping: steps.filter { $0.call != nil }, by: \.function)
        d.slot = calls.max { ($0.value.count, $1.key) < ($1.value.count, $0.key) }?.value.first?.call
        return d
    }

    // MARK: - The run

    /// The calls' groups in the order they run (`<class>.<rank>`).
    public var calls: [String] { steps.compactMap(\.call) }
    // MARK: - The functions

    static func argument(_ name: String) -> String { name.replacingOccurrences(of: ".", with: "_").replacingOccurrences(of: "{i}", with: "i") }

    /// **A step's function**: its reads (`r<k>`), its weights (`w<k>`), the low-rank factors of its products
    /// (`<product>_down`, `_up`), its outputs (`o<k>`).
    func module(_ s: Step, ranks: [String: LowRank.Layout]) throws -> Aicode.Module { try written(s, ranks: ranks).m }

    /// **Weight `w`'s argument and the shape its function reads it at**: a kernel held at its last slice (`sliced`)
    /// drops its third axis; past two axes, the argument is flat, `[first, rest]`, its shape taken back in the function.
    /// Core AI pads an argument's last axis to 64 bytes, copying what falls short: a kernel `[O, I, 3, 3]` in f32 (12
    /// bytes) became five times its size in Core AI's share (a program of causal convolutions: 680 MiB for 136 MB of
    /// kernels in a function).
    func held(_ w: String, rank: Int?) throws -> (flat: [Int], full: [Int]) {
        var full = try weight(Self.ranked(w, rank)).shape([:])
        if sliced.contains(w) {
            guard full.count == 5 else { throw Failure("\(graph.name): \(w), a kernel of \(full) read at a slice") }
            full.remove(at: 2)
        }
        return (full.count > 2 ? [full[0], full.dropFirst().reduce(1, *)] : full, full)
    }

    /// The writer of step `s`, its function written.
    func written(_ s: Step, ranks: [String: LowRank.Layout]) throws -> TracedWriter {
        var arguments: [(String, Aicode.Entry)] = []
        for (k, v) in s.reads.enumerated() {
            let t = types[v]!
            arguments.append(("r\(k)", Aicode.tensor(try t.shape(sizes), try Self.element(t.element))))
        }
        var coded: [String: (scale: Int, rotated: Bool)] = [:]
        for (k, w) in s.weights.enumerated() {
            let r = Self.ranked(w, s.rank), t = try weight(r), shape = try t.shape([:])
            if let rotated = codes[r] {
                guard shape.count == 2 else { throw Failure("\(graph.name): \(r), codes of \(shape)") }
                arguments.append(("w\(k)", Aicode.tensor(Weights.codesShape(inn: shape[1], out: shape[0]), .si8)))
                coded[w] = (-1, rotated)
            } else {
                let (flat, _) = try held(w, rank: s.rank)
                arguments.append(("w\(k)", Aicode.tensor(flat, sliced.contains(w) ? .f32 : try Self.element(t.element))))
            }
        }
        for (k, w) in s.weights.enumerated() where coded[w] != nil {
            arguments.append(("w\(k)_scale", Aicode.tensor([try weight(Self.ranked(w, s.rank)).shape([:])[0]], .f16)))
            coded[w]!.scale = arguments.count - 1
        }
        var lowRank: [String: (down: Int, up: Int, bands: Int)] = [:]
        for p in try products(of: s) {
            guard let l = ranks[p.name] else { continue }
            let shapes = l.shapes(inn: p.inn, out: p.out)
            arguments += [(Self.argument(p.name) + "_down", Aicode.tensor(shapes.down, .bf16)), (Self.argument(p.name) + "_up", Aicode.tensor(shapes.up, .bf16))]
            // By the weight the product reads: a fused one is named by the file, not by the class (`fusing`).
            guard let w = s.weights.first(where: { Self.product($0, of: s) == p.name }) else { throw Failure("\(graph.name): \(p.name), a product of no weight") }
            lowRank[w] = (arguments.count - 2, arguments.count - 1, l.bands)
        }
        var env: [String: Int] = [:]
        for (k, v) in s.reads.enumerated() { env[s.call == nil ? v : s.inputs[k]] = k }
        for (k, w) in s.weights.enumerated() { env[w] = s.reads.count + k }
        var writer = TracedWriter(m: Aicode.Module(arguments: arguments), sizes: sizes, env: env, alias: s.call == nil ? alias : [:], lowRank: lowRank, codes: coded,
                                  what: "\(graph.name) \(s.function)", known: s.call == nil ? folded : [:],
                                  presliced: Set(s.weights.filter(sliced.contains)), oneRow: oneRow)
        for (k, w) in s.weights.enumerated() where coded[w] == nil {
            let (flat, full) = try held(w, rank: s.rank)
            if flat != full { writer.env[w] = writer.b.reshape(s.reads.count + k, full) }
        }
        for n in s.nodes { try writer.write(n) }
        // A path declared and written that no product reads would leave its factors unapplied, silently.
        if let unread = Set(lowRank.keys).subtracting(writer.adapted).sorted().first { throw Failure("\(graph.name): the low-rank path of \(unread), read by no product") }
        let gives = s.call == nil ? s.writes : s.outputs
        var outputs: [(String, Int)] = []
        for (k, v) in gives.enumerated() { outputs.append(("o\(k)", try writer.materialized(v))) }
        writer.m.outputs = outputs
        if let whole = writer.presliced.subtracting(writer.lastSliced).sorted().first {
            throw Failure("\(graph.name) \(s.function): \(whole) held at its last slice, read otherwise")
        }
        return writer
    }

    // MARK: - Elements

    static func element(_ e: String) throws -> Aicode.Element {
        switch e {
        case "bfloat16": .bf16
        case "float32": .f32
        case "float16": .f16
        case "bool": .bool
        case "int32": .si32
        default: throw Failure("an element \(e) no function computes in")
        }
    }

    static func size(_ e: Aicode.Element) -> Int {
        switch e {
        case .f32, .si32, .ui32: 4
        case .bf16, .f16: 2
        default: 1
        }
    }

    static func write(_ values: [Double], _ e: Aicode.Element, into p: UnsafeMutableRawPointer) throws {
        switch e {
        case .f32: let x = p.assumingMemoryBound(to: Float.self); for i in values.indices { x[i] = Float(values[i]) }
        case .bf16: let x = p.assumingMemoryBound(to: UInt16.self); for i in values.indices { x[i] = BFloat16Bits.rounded(Float(values[i])) }
        case .f16: let x = p.assumingMemoryBound(to: Float16.self); for i in values.indices { x[i] = Float16(values[i]) }
        case .si32: let x = p.assumingMemoryBound(to: Int32.self); for i in values.indices { x[i] = Int32(values[i]) }
        default: throw Failure("an input in \(e)")
        }
    }

    static func read(_ p: UnsafeMutableRawPointer, count: Int, _ e: Aicode.Element) -> [Float] {
        switch e {
        case .f32: return Array(UnsafeBufferPointer(start: p.assumingMemoryBound(to: Float.self), count: count))
        case .bf16:
            let x = p.assumingMemoryBound(to: UInt16.self)
            return (0..<count).map { Float(bitPattern: UInt32(x[$0]) << 16) }
        case .f16:
            let x = p.assumingMemoryBound(to: Float16.self)
            return (0..<count).map { Float(x[$0]) }
        default: preconditionFailure("an output in \(e)")
        }
    }
}

extension NeutralGraph.Node {
    /// Its first result's type, if a tensor.
    var tensor: NeutralGraph.Tensor? { if case .tensor(let t)?? = results.first { t } else { nil } }
}
