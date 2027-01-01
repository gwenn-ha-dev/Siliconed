import Foundation

/// **A class's operations of sense cut into a block's steps** (`NeutralGraph.Senses`), by rules of the engine that name
/// nothing of the module:
///
/// - what touches no row (a value of no rows axis, its inputs none) is an edge of one row a group, the `modulation`,
///   each of its values a step reads a tensor apart (the ANE read a view at an offset into one wrong, on the M1
///   Pro); a value it computes by `tanh` bounded; what of it depends on nothing but inputs given once (`once`, a
///   conditioning's keys and values), an edge of its own, `once`, its values tensors of each group (`<group>.<name>`),
///   computed once before the cycles;
/// - a step a branch of the residual stream, each ending at an update (the attention's output and the feed-forward
///   apart: the ANE failed on the two in one function, on the M1 Pro);
/// - a branch holding an operation that mixes rows (an attention) cut further: up to its last product before it, either
///   unit (`before`); from that product to it, the GPU (`toward`); the mixing operation and the reshapes after it, the GPU
///   (`across`), what it reads in whole written rows first, read whole, the keys past the pass's rows masked by a tensor
///   `mask` `[1, keys]` — keys and values an edge writes, tensors heads first, unmasked; what it reads at the call's
///   rows written as it reads them, heads first; the rest of the branch,
///   either unit (`after`); a branch's end and the next branch's `before`, where that branch mixes rows, one step (the
///   sublayer's output and the product the next attention starts from: the update of one attention's output and the
///   next attention's query, one function on the ANE). Rows first, a call's keys and values
///   are a block of the whole, written in one piece (measured
///   at 4608 keys of 30 heads of 128: the write 1.41 → 0.64 ms against heads first, a view with gaps; the
///   attention 4.18 → 4.21, the same bits); the masked keys cost what real ones do (on the M1 Pro: 1024 queries
///   against 4608 keys of which 4224 real, 21.8 ms; against the 4224 alone, 22.7).
///
/// **The names** the steps read and write are the graph's: the class's inputs (`in1`), the values passed from step to
/// step (`v75`, the parts of one fused product passed whole as `v20+v21+v22`), the edge's tensors (`v9`), a complex table
/// as its real and imaginary parts (`in2.real`, `in2.imag`, f32), the weights as the file names them less the class's
/// prefix (`attention.qkv.weight`, a bias `…bias`); the declaration binds them to its own (`Block.Bind`).
///
/// **The writer**: each operation of sense by the call of `Aicode.Flow` that says it — a span the graph computes in f32
/// read `wide()` and brought back `rounded()`, a norm's statistics in f32 and one rounding (`headNorm(wide: false)`).
/// Under `taps`, a step writes the true value of each value of the graph tapped (`Flow.tap`, `[1, rows, width]`), and an
/// edge of its own (`tapped`) the edge's tapped values in f32, each under `tap.<value>` (`NeutralGraph.Cut.tap`): a value
/// tapped may also be one a later step reads, written by the same function.
extension NeutralGraph.Senses {
    /// **The block of form `form`** cut from these operations (above).
    /// `raw`: the class's inputs of no rows the declaration holds in f32 (the program's own inputs), read so and rounded.
    /// `lines`: the lines of a table each index of rows reads (`gather`), by the class's input that index is, in order.
    /// `exact`: the class's inputs of no rows the CPU computes in f32 (a point on a curve), read in f32 as they are.
    public func cut(form: String, taps: Set<String> = [], once: Set<String> = [], raw: Set<String> = [], lines: [String: [Int]] = [:],
                    exact: Set<String> = []) throws -> NeutralGraph.Cut {
        var cutter = GraphCutter(try blended(lines), taps: taps, once: once, raw: raw)
        cutter.exact = exact
        return try cutter.cut(form: form)
    }

    /// **Each gather written by the lines its index reads** (`Kind.blend`): the table's lines, each a value of its own
    /// `<table>#<line>` `[1, width]` sliced where the table is computed (an edge's tensor apart each: the ANE read a view
    /// at an offset into one wrong, on the M1 Pro), and a tag a row `<index>.<line>` for each line but the first,
    /// a per-row input `[rows, 1]` in f16, 0 or 1 (exact in either element).
    func blended(_ lines: [String: [Int]]) throws -> Self {
        guard senses.contains(where: { $0.kind == .gather }) else { return self }
        var types = self.types, inputs = self.inputs, out: [NeutralGraph.Sense] = []
        var sliced = Set<String>(), tagged = Set<String>()
        for s in senses {
            guard s.kind == .gather else { out.append(s); continue }
            let (table, index) = (s.args[0], s.args[1])
            guard let read = lines[index], !read.isEmpty else { throw Failure("\(s): the lines its index \(index) reads, not given") }
            guard read.count > 1 else { throw Failure("\(s): one line read by every row") }
            guard let t = types[table], t.shape.count == 2, let i = types[index] else { throw Failure("\(s): a table \(table) not [lines, width]") }
            for k in read where sliced.insert("\(table)#\(k)").inserted {
                let name = "\(table)#\(k)"
                types[name] = NeutralGraph.Tensor(name: name, element: t.element, shape: [.fixed(1), t.shape[1]], rows: [])
                out.append(NeutralGraph.Sense(values: [name], kind: .slice(axis: 0, start: k, size: 1), args: [table]))
            }
            for k in read.dropFirst() where tagged.insert("\(index).\(k)").inserted {
                let name = "\(index).\(k)", tag = NeutralGraph.Tensor(name: name, element: "float16", shape: i.shape + [.fixed(1)], rows: i.rows)
                types[name] = tag
                inputs.append(tag)
            }
            out.append(NeutralGraph.Sense(values: s.values, kind: .blend(lines: read.count),
                                          args: read.map { "\(table)#\($0)" } + read.dropFirst().map { "\(index).\($0)" }))
        }
        var b = NeutralGraph.Senses(inputs: inputs, senses: out, outputs: outputs, types: types, files: files, prefix: prefix)
        (b.shapes, b.beyond) = (shapes, beyond)
        return b
    }
}

extension NeutralGraph {
    /// A class cut into a block: its form; its edge of one row (none without values of no rows) and that edge tapped; the
    /// per-row values passed between its steps and their widths, and the step that writes each and its rank among that
    /// step's writes; the tensors the edge writes and their counts, in the order it writes them; the class's inputs as the
    /// steps and the edge read them, per-row (`rows`) or tensors, and their widths; the products it reads.
    public struct Cut: Sendable {
        /// The name a tapped value is written under (`cut(form:taps:)`).
        public static func tap(_ value: String) -> String { "tap." + value }
        public let form: Block.Form
        public let edge: Block.Edge?
        public let tapped: Block.Edge?
        /// The edge computed once (`once`), the tensors it writes in its order, the weights it reads (by the file's names).
        public let once: Block.Edge?
        public let onceTensors: [Named]
        public let onceWeights: Set<String>
        public let values: [Named]
        public let writers: [String: Writer]
        public let tensors: [Named]
        public let inputs: [Named]
        public let products: [Product]
        public struct Writer: Sendable, Hashable { public let step: String, rank: Int }
        public struct Named: Sendable, Hashable {
            public let name: String, width: Int, rows: Bool
            public init(name: String, width: Int, rows: Bool) { (self.name, self.width, self.rows) = (name, width, rows) }
        }
    }
}

extension NeutralGraph {
    /// **A product a function reads**: its weight by the file's name, its input's and output's widths (`[out, in]`).
    public struct Product: Sendable, Hashable {
        public let name: String, inn: Int, out: Int
    }

    /// **The products `senses` read**, once each: a product's widths its input's and its value's last axes; the parts of
    /// one fused product, their sum.
    static func products(_ senses: [Sense], types: [String: Tensor], file: (String) -> String) throws -> [Product] {
        func width(_ v: String) throws -> Int {
            guard case .fixed(let n)? = types[v]?.shape.last else { throw Failure("\(v): no fixed last axis") }
            return n
        }
        var all: [Product] = []
        func add(_ p: Product) { if !all.contains(p) { all.append(p) } }
        for s in senses {
            switch s.kind {
            case .products:
                for (w, v) in zip(s.args.dropFirst(), s.values) { add(Product(name: file(w), inn: try width(s.args[0]), out: try width(v))) }
            case .parts(let w, _):
                add(Product(name: file(w), inn: try width(s.args[0]), out: try s.values.map(width).reduce(0, +)))
            default:
                break
            }
        }
        return all
    }
}

/// What a step of the cut is: its operations of sense, the values it writes, which of them heads first.
struct CutStep: Sendable {
    let name: String
    let unit: Block.Unit
    let senses: [NeutralGraph.Sense]
    var writes: [String] = []
    var whole: Set<String> = []
}

/// What every step and the edge know of the class (`GraphCutter`).
struct CutInfo: Sendable {
    typealias G = NeutralGraph
    let types: [String: G.Tensor]
    let files: [String: String]
    /// The weights' shapes in the graph (`Senses.shapes`).
    var shapes: [String: [Int]] = [:]
    /// Where a value read and not computed in a step comes from.
    enum Source: Sendable, Equatable {
        case rows                                  // a class input or a value passed, per-row
        case tensor(bounded: Bool)                 // the edge's
        case input                                 // a class input without rows, an edge's
        case table                                 // a complex table, its real and imaginary parts
    }
    let sources: [String: Source]
    /// Each part of a fused product: the product's name (`v20+v21+v22`), its index, how many.
    let parts: [String: Part]
    struct Part: Sendable, Equatable { let whole: String, index: Int, count: Int }
    /// The values the mixing operation reads at the call's rows: written heads first; the keys and values it reads that
    /// an edge writes, written heads first by it.
    let headsFirst: Set<String>
    var keysFirst: Set<String> = []
    /// The products an ANE's function writes by their columns (`Aicode.Flow.wide`), a fused one's by its parts' names joined.
    var columned: Set<String> = []
    /// The inputs of no rows held in f32: read so and rounded (`raw`), or as they are (`exact`).
    var raw: Set<String> = []
    var exact: Set<String> = []
    let taps: Set<String>

    func file(_ w: String) -> String { files[w] ?? w }
    /// The fixed dimensions of `v`'s type, its rows axes nil.
    func dims(_ v: String) throws -> [Int?] {
        guard let t = types[v] else { throw Failure("\(v): no type") }
        return try t.shape.enumerated().map { i, d in
            if t.rows.contains(i) { return nil }
            guard case .fixed(let n) = d else { throw Failure("\(v): an axis of size \(d) holds no rows") }
            return n
        }
    }
    /// What a row of `v` holds: its fixed dimensions' product.
    func width(_ v: String) throws -> Int { try dims(v).reduce(1) { $0 * ($1 ?? 1) } }
}

struct GraphCutter {
    typealias G = NeutralGraph
    let senses: G.Senses
    let taps: Set<String>
    let once: Set<String>
    let raw: Set<String>
    var exact: Set<String> = []

    init(_ s: G.Senses, taps: Set<String>, once: Set<String>, raw: Set<String>) { (senses, self.taps, self.once, self.raw) = (s, taps, once, raw) }

    func rowless(_ v: String) -> Bool { senses.types[v]?.rows.isEmpty ?? true }

    /// The width of `v`'s rows, its last axis; 0 where the graph leaves it open.
    private func width(_ v: String) -> Int { if case .fixed(let n)? = senses.types[v]?.shape.last { n } else { 0 } }

    /// **The slices that read the whole of product `v`** in `branch`, slices of slices too (queries, keys, values and feed-forward
    /// of one product, the feed-forward's own halves): nil unless the ANE takes them and not `v` (`Aicode.Flow.widest`), nothing
    /// else reads it and no bias joins it.
    private func columns(of v: String, in branch: [G.Sense]) -> [G.Sense]? {
        guard width(v) > Aicode.Flow.widest else { return nil }
        var cut: Set<String> = [v], slices: [G.Sense] = []
        for s in branch where !cut.isDisjoint(with: s.args) {
            guard case .slice(let axis, _, _) = s.kind, axis == (senses.types[s.args[0]]?.shape.count ?? 0) - 1 else { return nil }
            slices.append(s)
            let n = width(s.values[0])
            if n > Aicode.Flow.widest { cut.insert(s.values[0]) } else if n > Aicode.Flow.widestPart { return nil }
        }
        return slices.isEmpty ? nil : slices
    }

    func cut(form: String) throws -> G.Cut {
        let all = senses.senses
        let rowless = all.filter { $0.values.allSatisfy(self.rowless) }
        let rowSenses = all.filter { !$0.values.allSatisfy(self.rowless) }
        // What touches no row and depends on nothing but inputs given once: the edge computed once.
        var given: [String: Set<String>] = [:]
        let inputNames = Set(senses.inputs.map(\.name))
        for s in rowless {
            let deps = s.args.reduce(into: Set<String>()) { d, a in if inputNames.contains(a) { d.insert(a) } else if let g = given[a] { d.formUnion(g) } }
            for v in s.values { given[v] = deps }
        }
        let onceSenses = rowless.filter { s in s.values.allSatisfy { !given[$0]!.isEmpty && given[$0]!.isSubset(of: once) } }
        let edgeSenses = rowless.filter { s in !onceSenses.contains(s) }
        // The branches of the stream: each to its update, the rest a branch of its own.
        var branches: [[G.Sense]] = [[]]
        for s in rowSenses {
            branches[branches.count - 1].append(s)
            if s.kind == .update { branches.append([]) }
        }
        if branches.last!.isEmpty { branches.removeLast() }
        var steps: [CutStep] = []
        var headsFirst = Set<String>()
        // The products cut by their columns in an ANE's function, each with its slices right after it: its step writes them, never
        // the product whole. Every other branch as it is.
        var columned = Set<String>(), sliced = Set<String>()
        for (b, read) in branches.enumerated() {
            var branch = read
            for s in read {
                if case .parts(_, let n) = s.kind {
                    let whole = s.values.map(width).reduce(0, +)
                    if whole > Aicode.Flow.widest, whole / n <= Aicode.Flow.widestPart { columned.insert(s.values.joined(separator: "+")) }
                }
                guard case .products(let biases) = s.kind, biases == [nil], let slices = columns(of: s.values[0], in: read) else { continue }
                columned.insert(s.values[0])
                sliced.formUnion(slices.flatMap(\.values))
                branch.removeAll(where: slices.contains)
                branch.insert(contentsOf: slices, at: branch.firstIndex(of: s)! + 1)
            }
            guard let mix = branch.firstIndex(where: { if case .attention = $0.kind { true } else { false } }) else {
                steps.append(CutStep(name: "\(b)", unit: .either, senses: branch))
                continue
            }
            guard branch[(mix + 1)...].allSatisfy({ if case .attention = $0.kind { false } else { true } }) else {
                throw Failure("branch \(b): two operations mixing rows")
            }
            let last = branch[..<mix].lastIndex { if case .products = $0.kind { true } else if case .parts = $0.kind { true } else { false } }
            guard var last else { throw Failure("branch \(b): no product before its mixing operation") }
            while last + 1 < mix, !sliced.isDisjoint(with: branch[last + 1].values) { last += 1 }
            var end = mix + 1
            while end < branch.count, { if case .reshape = branch[end].kind { true } else { false } }() { end += 1 }
            let a = branch[mix]
            headsFirst.insert(a.args[0])
            steps.append(CutStep(name: "\(b).before", unit: .either, senses: Array(branch[...last])))
            steps.append(CutStep(name: "\(b).toward", unit: .gpu, senses: Array(branch[(last + 1)..<mix])))
            steps.append(CutStep(name: "\(b).across", unit: .gpu, senses: Array(branch[mix..<end]), whole: Set(a.attended.filter { !self.rowless($0) })))
            if end < branch.count { steps.append(CutStep(name: "\(b).after", unit: .either, senses: Array(branch[end...]))) }
        }
        steps.removeAll { $0.senses.isEmpty }
        // A branch's end and the next one's part before its mixing operation, either unit both: one step.
        var k = 0
        while k + 1 < steps.count {
            let (a, b) = (steps[k], steps[k + 1])
            if a.unit == .either, b.unit == .either, b.name.hasSuffix(".before"), a.name.split(separator: ".")[0] != b.name.split(separator: ".")[0] {
                steps[k] = CutStep(name: a.name, unit: .either, senses: a.senses + b.senses)
                steps.remove(at: k + 1)
            }
            k += 1
        }
        // Who computes each value; what each step reads from another, or from the edge.
        var computedIn: [String: Int] = [:]
        for (i, s) in steps.enumerated() { for x in s.senses { for v in x.values { computedIn[v] = i } } }
        var sources: [String: CutInfo.Source] = [:]
        var values: [G.Cut.Named] = [], tensors: [G.Cut.Named] = [], inputs: [G.Cut.Named] = []
        var edgeWrites: [String] = [], onceWrites: [String] = [], onceTensors: [G.Cut.Named] = []
        let bounded = Set(edgeSenses.filter { $0.kind == .tanh }.flatMap(\.values))
        var parts: [String: CutInfo.Part] = [:]
        for s in all {
            guard case .parts(_, let n) = s.kind else { continue }
            for (i, v) in s.values.enumerated() { parts[v] = .init(whole: s.values.joined(separator: "+"), index: i, count: n) }
        }
        let info0 = CutInfo(types: senses.types, files: senses.files, sources: [:], parts: parts, headsFirst: [], taps: [])
        for (i, step) in steps.enumerated() {
            for a in step.senses.flatMap(\.args) where senses.types[a] != nil && computedIn[a] != i {
                if inputNames.contains(a) {
                    let t = senses.types[a]!
                    if t.element.hasPrefix("complex") {
                        sources[a] = .table
                        let w = try info0.width(a)
                        for p in ["real", "imag"] where !inputs.contains(where: { $0.name == "\(a).\(p)" }) { inputs.append(.init(name: "\(a).\(p)", width: w, rows: true)) }
                    } else {
                        sources[a] = .rows
                        // A mask of rows and keys: its width the keys', which only the declaration knows (0 here).
                        let width = (t.rows.count > 1) ? 0 : try info0.width(a)
                        if !inputs.contains(where: { $0.name == a }) { inputs.append(.init(name: a, width: width, rows: true)) }
                    }
                } else if let j = computedIn[a] {
                    guard j < i else { throw Failure("\(steps[i].name) reads \(a), a later step's") }
                    if let p = parts[a] {
                        sources[p.whole] = .rows
                        if !steps[j].writes.contains(p.whole) {
                            steps[j].writes.append(p.whole)
                            values.append(.init(name: p.whole, width: try p.whole.split(separator: "+").map { try info0.width(String($0)) }.reduce(0, +), rows: true))
                        }
                    } else {
                        sources[a] = .rows
                        if !steps[j].writes.contains(a) { steps[j].writes.append(a); values.append(.init(name: a, width: try info0.width(a), rows: true)) }
                    }
                } else if edgeSenses.contains(where: { $0.values.contains(a) }) {
                    sources[a] = .tensor(bounded: bounded.contains(a))
                    if !edgeWrites.contains(a) { edgeWrites.append(a); tensors.append(.init(name: a, width: try info0.width(a), rows: false)) }
                } else if onceSenses.contains(where: { $0.values.contains(a) }) {
                    sources[a] = .tensor(bounded: false)
                    if !onceWrites.contains(a) { onceWrites.append(a); onceTensors.append(.init(name: a, width: try info0.width(a), rows: false)) }
                } else {
                    throw Failure("\(steps[i].name) reads \(a), which no step nor the edge computes")
                }
            }
        }
        // What a step reads of the edges, on the second range of rows: that range's, its edge's too.
        for (own, rows) in senses.beyond.sorted(by: { $0.key < $1.key }) {
            if edgeWrites.contains(own) { edgeWrites.append(rows); tensors.append(.init(name: rows, width: try info0.width(rows), rows: false)) }
            if onceWrites.contains(own) { onceWrites.append(rows); onceTensors.append(.init(name: rows, width: try info0.width(rows), rows: false)) }
        }
        for o in senses.outputs {
            guard let j = computedIn[o] else { throw Failure("output \(o): not computed over the rows") }
            if !steps[j].writes.contains(o) { steps[j].writes.append(o); values.append(.init(name: o, width: try info0.width(o), rows: true)) }
        }
        // The edges' inputs: the class's without rows.
        for a in (edgeSenses + onceSenses).flatMap(\.args) where inputNames.contains(a) {
            sources[a] = .input
            if !inputs.contains(where: { $0.name == a }) { inputs.append(.init(name: a, width: try info0.width(a), rows: false)) }
        }
        var drawnInfo = CutInfo(types: senses.types, files: senses.files, sources: sources, parts: parts, headsFirst: headsFirst, taps: taps)
        drawnInfo.keysFirst = Set(all.filter { if case .attention = $0.kind { true } else { false } }.flatMap(\.attended).filter(onceWrites.contains))
        drawnInfo.raw = raw
        // One a step passes whole to the next is written whole.
        drawnInfo.columned = columned.subtracting(steps.flatMap(\.writes))
        drawnInfo.exact = exact
        drawnInfo.shapes = senses.shapes
        let info = drawnInfo, givenWrites = onceWrites
        let blockSteps = steps.map { s in
            let tapped = s.senses.contains { !Set($0.values).isDisjoint(with: taps) }
            return Block.Step(s.name, on: s.unit, whole: s.whole, taps: tapped) { f in
                var w = SenseWriter(f, info)
                try w.step(s)
            }
        }
        let writes = edgeWrites
        let edge = writes.isEmpty ? nil : Block.Edge("modulation", rows: 1, form: form) { f in
            var w = SenseWriter(f, info)
            try w.edge(edgeSenses, writes: writes, wide: false)
        }
        let onceEdge = givenWrites.isEmpty ? nil : Block.Edge("once", rows: 1, form: form) { f in
            var w = SenseWriter(f, info)
            try w.edge(onceSenses, writes: givenWrites, wide: false)
        }
        let edgeTaps = edgeSenses.flatMap(\.values).filter(taps.contains)
        let tapped = edgeTaps.isEmpty ? nil : Block.Edge("modulation tapped", rows: 1, form: form) { f in
            var w = SenseWriter(f, info)
            try w.edge(edgeSenses, writes: edgeTaps, wide: true)
        }
        var writers: [String: G.Cut.Writer] = [:]
        for s in steps { for (r, v) in s.writes.enumerated() { writers[v] = .init(step: s.name, rank: r) } }
        let own = try G.products(all, types: senses.types, file: info.file)
        let products = own + own.compactMap { p in senses.beyond[p.name].map { G.Product(name: $0, inn: p.inn, out: p.out) } }
        let read = Set(senses.files.values).union(tensors.map(\.name)).union(onceTensors.map(\.name))
        var drawn = Block.Form(form, steps: blockSteps)
        drawn.beyond = senses.beyond.filter { read.contains($0.key) }
        let onceWeights = Set(onceSenses.flatMap { $0.args + $0.named }.compactMap { senses.files[$0] })
        return G.Cut(form: drawn, edge: edge, tapped: tapped, once: onceEdge, onceTensors: onceTensors, onceWeights: onceWeights,
                     values: values, writers: writers, tensors: tensors, inputs: inputs, products: products)
    }
}

/// **The writer of one function** (`GraphCutter`): each operation of sense by its call of `Aicode.Flow`, the values
/// read from the step's arguments where it does not compute them.
struct SenseWriter {
    typealias G = NeutralGraph
    typealias Value = Aicode.Flow.Value
    let f: Aicode.Flow
    let info: CutInfo
    var env: [String: Value] = [:]
    /// The products too wide for the ANE, and their slices, until they are read (`Aicode.Flow.wide`).
    var wide: [String: Aicode.Flow.Wide] = [:]

    init(_ f: Aicode.Flow, _ info: CutInfo) { (self.f, self.info) = (f, info) }

    /// `v`'s shape in this function: its rows axes at the call's rows.
    func shape(_ v: String) throws -> [Int] { try info.dims(v).map { $0 ?? f.rows } }
    func flowShape(_ x: Value) -> [Int] { Aicode.shape(f.block.types[x.unit]).shape }

    mutating func value(_ v: String) throws -> Value {
        if let x = env[v] { return x }
        if let w = wide[v] {
            let x = f.product(w)
            env[v] = x
            return x
        }
        let x: Value
        if let p = info.parts[v] {
            // A part of a fused product: sliced where it is read.
            if let w = wide[p.whole] {
                let n = w.columns.count / p.count, x = f.product(w.columns(p.index * n..<(p.index + 1) * n))
                env[v] = x
                return x
            }
            let all = try value(p.whole), s = flowShape(all), w = s.last! / p.count
            x = f.slice(all, axis: s.count - 1, start: p.index * w, size: w)
            env[v] = x
            return x
        }
        if info.files[v] != nil {
            // A weight an operation reads as it is placed (a table added to a value): at the graph's shape.
            let w = f.weight(info.file(v))
            guard let want = info.shapes[v] else { throw Failure("\(v): a weight of no shape in the graph") }
            x = flowShape(w) == want ? w : f.reshape(w, want)
            env[v] = x
            return x
        }
        switch info.sources[v] {
        case .rows?: x = f.rows(v)
        case .tensor(let bounded)?: x = f.tensor(v, try shape(v), bounded: bounded)
        case .input?:
            // A vector `[1, 1, n]`; an input of more than one row without rows axis (a conditioning), its own shape.
            let d = try info.dims(v).map { $0 ?? 1 }, w = try info.width(v)
            let shape = d.last == w ? [1, 1, w] : d
            x = info.exact.contains(v) ? f.tensor(v, shape, .f32) : info.raw.contains(v) ? f.rounded(f.tensor(v, shape, .f32)) : f.tensor(v, shape)
        case .table?: throw Failure("\(v): a complex table read but by a rotation")
        case nil: throw Failure("\(v): read and never given")
        }
        env[v] = x
        return x
    }

    func weight(_ w: String) -> String { info.file(w) }

    /// **A step's function**: its operations in order, its taps, the values later steps read written.
    mutating func step(_ s: CutStep) throws {
        for x in s.senses {
            try write(x)
            for v in x.values where info.taps.contains(v) { tap(v, try value(v)) }
        }
        for v in s.writes {
            if v.contains("+") {
                // The parts of one fused product, passed whole: the product they are parts of.
                f.write(v, try value(v))
                continue
            }
            var x = try value(v)
            let want = try shape(v), have = flowShape(x)
            if info.headsFirst.contains(v) {
                // `[rows, heads, dim]` or `[1, rows, heads, dim]` written `[1, heads, rows, dim]`.
                x = have.count == 3 ? f.reshape(f.transpose(x, [1, 0, 2]), [1, have[1], have[0], have[2]]) : f.transpose(x, [0, 2, 1, 3])
            } else if have != want {
                guard have.reduce(1, *) == want.reduce(1, *) else { throw Failure("\(v): written \(have), its shape \(want)") }
                x = f.reshape(x, want)
            }
            f.write(v, x)
        }
    }

    /// **The edge's function**: what its writes need, in order; `wide`, each written in f32 (a check's).
    mutating func edge(_ senses: [G.Sense], writes: [String], wide: Bool) throws {
        var needed = Set(writes)
        for s in senses.reversed() where !needed.isDisjoint(with: s.values) { needed.formUnion(s.args) }
        for s in senses where !needed.isDisjoint(with: s.values) { try write(s) }
        for v in writes {
            var x = try value(v)
            if info.keysFirst.contains(v) {
                // Keys or values an attention reads: `[rows, heads, dim]` or `[1, rows, heads, dim]` written `[1, heads, rows, dim]`.
                let have = flowShape(x)
                x = have.count == 3 ? f.reshape(f.transpose(x, [1, 0, 2]), [1, have[1], have[0], have[2]]) : f.transpose(x, [0, 2, 1, 3])
            }
            f.write(wide ? G.Cut.tap(v) : v, x, as: wide ? .f32 : nil)
        }
    }

    /// `x`'s true value tapped into `v`'s per-row tensor, `[1, rows, width]`.
    func tap(_ v: String, _ x: Value) {
        guard f.tapped else { return }
        let s = flowShape(x)
        f.tap(G.Cut.tap(v), s.count == 3 && s[0] == 1 && s[1] == f.rows ? x : f.reshape(x, [1, f.rows, s.reduce(1, *) / f.rows]))
    }

    mutating func write(_ s: G.Sense) throws {
        let a = s.args
        func one(_ x: Value) { env[s.values[0]] = x }
        if case .products = s.kind, info.columned.contains(s.values[0]), let y = f.wide(try value(a[0]), weight(a[1])) {
            wide[s.values[0]] = y
            return
        }
        if let ys = try f.computed(s, value: { try value($0) }, file: weight) {
            for (v, y) in zip(s.values, ys) { env[v] = y }
            return
        }
        switch s.kind {
        case .parts(let w, _):
            // One product; its parts sliced where they are read (`value`), passed whole between steps.
            let whole = s.values.joined(separator: "+"), x = try value(a[0])
            if info.columned.contains(whole), let y = f.wide(x, weight(w)) { wide[whole] = y } else { env[whole] = f.product(x, weight(w)) }
        case .rope(let wide, let halves, let tables, let packed):
            let x = try value(a[0]), d = flowShape(x).last!
            let (c, sn, layout): (Value, Value, Aicode.Flow.Rotary)
            if let packed {
                // One table `[rows, d]`, its halves cos and sin, each the halves' table (`.halves` reads `[rows, 1, d / 2]`).
                let table = f.rows(a[1], shape: [f.rows, 1, d])
                (c, sn, layout) = (f.slice(table, axis: 2, start: packed[0] * d / 2, size: d / 2),
                                   f.slice(table, axis: 2, start: packed[1] * d / 2, size: d / 2), .halves)
            } else if tables {
                (c, sn, layout) = (f.rows(a[1], shape: [f.rows, 1, d]), f.rows(a[2], shape: [f.rows, 1, d]), halves ? .rotateHalf(dims: d) : .rotatePairs)
            } else {
                (c, sn, layout) = (f.rows(a[1] + ".real", shape: [f.rows, 1, d / 2]), f.rows(a[1] + ".imag", shape: [f.rows, 1, d / 2]), .pairs)
            }
            one(wide ? f.rounded(f.rope(f.wide(x), cos: c, sin: sn, layout, wide: false)) : f.rope(x, cos: c, sin: sn, layout, wide: false))
        case .attention(let scale, let parts, let masked):
            // q at the call's rows heads first; k and v whole, rows first, each its parts put together along the keys; the
            // keys past the pass's rows masked (`mask`, `[1, keys]`), or by the class's own mask read at the call's rows,
            // `[rows, keys]`, which masks them itself. Keys of fewer heads than the queries, each the next `g` queries'
            // (`repeat_interleave`): q read `[1, heads / g, g · rows, dim]` as it lies, each key head's queries one run of rows.
            let hq = try shape(a[0]), (all, dim) = (hq[2], hq[3]), heads = try shape(a[1])[2], g = all / heads
            let q = f.rows(a[0], shape: [1, all, f.rows, dim]), grouped = g == 1 ? q : f.reshape(q, [1, heads, g * f.rows, dim])
            // Keys an edge writes: a tensor heads first, every key real.
            let edge = info.keysFirst.contains(a[1])
            func keys(_ v: String) throws -> Value {
                if edge { return f.tensor(v, [1, heads, try info.dims(v)[1]!, dim]) }
                guard case .rows(_, _, let count, true, _) = f.declared(v, .read) else { throw Failure("\(v): not read whole") }
                return f.transpose(f.rows(v, shape: [1, count, heads, dim]), [0, 2, 1, 3])
            }
            func joined(_ vs: ArraySlice<String>) throws -> Value { vs.count == 1 ? try keys(vs.first!) : f.concat(try vs.map(keys), axis: 2) }
            let (k, v) = (try joined(a[1...parts]), try joined(a[(parts + 1)...(2 * parts)]))
            let count = flowShape(k)[2]
            let mask = edge ? nil : masked ? f.rows(a[2 * parts + 1], shape: [f.rows, count]) : f.tensor("mask", [1, count])
            let o = f.attention(grouped, k, v, mask: mask, scale: scale ?? 1 / Double(dim).squareRoot(),
                                symbol: edge ? "sdpa_given" : "sdpa_tile")
            one(f.transpose(f.reshape(o, [all, f.rows, dim]), [1, 0, 2]))
        case .blend(let n):
            // The first line times the rest of the tags, each other line times its tag.
            let lines = try a.prefix(n).map { try value($0) }.map { f.reshape($0, [1, 1, flowShape($0).last!]) }
            let tags = try a.dropFirst(n).map { try value($0) }
            let others = tags.dropFirst().reduce(tags[0]) { f.add($0, $1) }
            let rest = f.shifted(f.scaled(others, by: -1), by: 1)
            one(zip(lines.dropFirst(), tags).reduce(f.mul(lines[0], rest)) { f.add($0, f.mul($1.0, $1.1)) })
        case .reshape:
            let x = try value(a[0]), want = try shape(s.values[0])
            one(flowShape(x) == want ? x : f.reshape(x, want))
        case .permute(let p):
            let x = try value(a[0])
            guard flowShape(x).count == p.count else { throw Failure("\(s): a permutation of \(flowShape(x))") }
            one(f.transpose(x, p))
        case .slice(let axis, let start, let size):
            if let w = wide[a[0]], try axis == shape(a[0]).count - 1 {
                wide[s.values[0]] = w.columns(start..<start + size)
                return
            }
            // The flow's shape and the graph's differ by leading axes of 1 at most (a vector carried `[1, 1, n]`).
            let x = try value(a[0]), have = flowShape(x), graph = try shape(a[0])
            guard have.drop(while: { $0 == 1 }) == graph.drop(while: { $0 == 1 }), axis + have.count - graph.count >= 0
            else { throw Failure("\(s): a slice of \(have)") }
            one(f.slice(x, axis: axis + have.count - graph.count, start: start, size: size))
        case .cast(let element) where element == "float32":
            one(f.wide(try value(a[0])))
        case .cast(let element) where ["bfloat16", "float16"].contains(element):
            // Back to the GPU's element, the engine's whatever the graph's (a modulation computed in f32, cast to the
            // stream's format where the class reads it).
            one(f.rounded(try value(a[0])))
        case .concat(let axis):
            // Along an axis of the row's (a rotation of a head's first channels put back before the rest): the operands'
            // shapes the flow's, which differ from the graph's by leading axes of 1 at most, as a slice's.
            let xs = try a.map { try value($0) }, have = flowShape(xs[0]), graph = try shape(a[0])
            guard xs.allSatisfy({ flowShape($0).count == have.count }), have.drop(while: { $0 == 1 }).count <= graph.count,
                  axis + have.count - graph.count >= 0, try a.allSatisfy({ try info.dims($0)[axis] != nil })
            else { throw Failure("\(s): a concatenation of \(xs.map(flowShape)) along the rows") }
            one(f.concat(xs, axis: axis + have.count - graph.count))
        case .sum(let axes):
            // Along axes of no rows (a table's lines, one marked), counted from the graph's shape as a slice's: a step holds
            // only some of the rows.
            let x = try value(a[0]), have = flowShape(x), graph = try shape(a[0]), lead = have.count - graph.count, dims = try info.dims(a[0])
            guard have.drop(while: { $0 == 1 }) == graph.drop(while: { $0 == 1 }), axes.allSatisfy({ $0 + lead >= 0 && dims[$0] != nil })
            else { throw Failure("\(s): a sum of \(have) along the rows") }
            let y = f.sum(x, axes: axes.map { $0 + lead }), want = try shape(s.values[0])
            one(flowShape(y) == want ? y : f.reshape(y, want))
        default:
            throw Failure("\(s): no step writes it")
        }
    }
}

extension Aicode.Flow {
    /// **An operation of sense that computes each row from its own**, as every writer of the graph writes it (a step's,
    /// `SenseWriter`; an edge's, `EdgeWriter`): `value` gives an operand by its name, `file` a weight's name in the
    /// file; nil, an operation of another kind (a shape's, a rotation, an attention), which each writer writes its way.
    func computed(_ s: NeutralGraph.Sense, value: (String) throws -> Value, file: (String) -> String) rethrows -> [Value]? {
        let a = s.args
        switch s.kind {
        case .products(let biases):
            let x = try value(a[0]), names = a.dropFirst().map(file), bs = biases.map { $0.map(file) }
            return names.count == 1 ? [product(x, names[0], bias: bs[0])] : products(x, names, biases: bs)
        case .rmsNorm(let eps, let gain, let heads, let onePlus, let wide):
            let g: Gain = gain.map { onePlus ? .onePlus(file($0)) : .weight(file($0)) } ?? .none, x = try value(a[0])
            let n = heads.map { headNorm(wide ? self.wide(x) : x, heads: $0, eps: eps, gain: g, wide: false) } ?? rmsNorm(wide ? self.wide(x) : x, eps: eps, gain: g)
            return [wide ? rounded(n) : n]
        case .layerNorm(let eps): return [layerNorm(try value(a[0]), eps: eps)]
        case .modulate: return [modulate(try value(a[0]), scale: try value(a[1]), shift: a.count > 2 ? try value(a[2]) : nil)]
        case .gelu: return [gelu(try value(a[0]))]
        case .geluTanh: return [geluTanh(try value(a[0]))]
        case .swiGLU: return [swiGLU(gate: try value(a[0]), up: try value(a[1]))]
        case .update: return [update(try value(a[0]), plus: try value(a[1]), gate: a.count > 2 ? try value(a[2]) : nil)]
        case .tanh: return [tanh(try value(a[0]))]
        case .silu: return [silu(try value(a[0]))]
        case .sigmoid: return [sigmoid(try value(a[0]))]
        case .add: return [add(try value(a[0]), try value(a[1]))]
        case .mul: return [mul(try value(a[0]), try value(a[1]))]
        case .shifted(let c): return [shifted(try value(a[0]), by: c)]
        case .scaled(let c): return [scaled(try value(a[0]), by: c)]
        default: return nil
        }
    }
}
