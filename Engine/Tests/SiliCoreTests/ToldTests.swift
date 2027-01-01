import Foundation
@testable import SiliCore
import Testing

/// **What a form's Flow steps tell the engine** (`Block.told`): a declaration that names its weights by their file's keys
/// (`Recipe.used`) and its per-row tensors of the steps' values (`Rows.values`), on four steps laid as a transformer
/// block's — `pre` (either) the products of one input q, k, v into `qh`, `kh`, `vh`; `heads` (GPU) their head norms into
/// `q`, `k`; `attention` (GPU) reads `k` and `vh` whole, writes `attended`; `out` (either) the stream's update through
/// product `o`. Built without Metal, on a file's header alone.
@Suite struct ToldBySteps {
    static let (rows, w, heads) = (128, 256, 2)

    /// The block's weights in a file: q, k and v on int8 codes (`codes`) or bf16, o in bf16, the head norms' gains.
    static func file(codes: Bool) throws -> SafeTensors {
        var t: [(String, String, [Int], [UInt8])] = []
        for p in ["q", "k", "v", "o"] {
            if codes && p != "o" {
                t.append(("L.\(p).weight", "I8", [w, w], [UInt8](repeating: 0, count: w * w)))
                t.append(("L.\(p).weight_scale", "F32", [w, 1], [UInt8](repeating: 0, count: w * 4)))
            } else {
                t.append(("L.\(p).weight", "BF16", [w, w], [UInt8](repeating: 0, count: w * w * 2)))
            }
        }
        t += ["q_norm", "k_norm"].map { ("L.\($0).weight", "BF16", [w / heads], [UInt8](repeating: 0, count: w / heads * 2)) }
        // A file a call: the suite's tests run in parallel, one's file rewritten under another's reading of it.
        return try SafeTensors(safetensors("told-\(codes ? "codes" : "bf16")-\(UUID().uuidString).safetensors", t))
    }

    static let weights = ["q", "k", "v", "o", "q_norm", "k_norm"]

    /// `vh`: the name of v's rows.
    static func declaration(_ emission: Aicode.Flow.Emission, weights: [String] = weights, rows: Int = rows, vh: String = "vh") -> Block.Declaration {
        var d = Block.Declaration("told", rows: rows)
        d.emission = emission
        d.perRow = [.values("x", width: w, next: "y")] + ["qh", "kh", vh, "q", "k", "attended"].map { .values($0, width: w) }
        d.tensors = [Stage.Tensor("gate", bytes: w * 2)]
        d.groups = [Block.Group("L", form: "block", weights: weights.map { ($0, "L.\($0).weight", .used) })]
        d.cycle = ["L"]
        d.passes = [Block.Pass("p", rows: 0..<rows, shareable: 0..<rows)]
        d.forms = [Block.Form("block", steps: [
            .init("pre") { f in
                let qkv = f.products(f.layerNorm(f.rows("x"), eps: 1e-6), ["q", "k", "v"])
                f.write("qh", qkv[0]); f.write("kh", qkv[1]); f.write(vh, qkv[2])
            },
            .init("heads", on: .gpu) { f in
                f.write("q", f.headNorm(f.rows("qh"), heads: heads, eps: 1e-5, gain: .weight("q_norm")))
                f.write("k", f.headNorm(f.rows("kh"), heads: heads, eps: 1e-5, gain: .weight("k_norm")))
            },
            // q bound: the product q would take the name first (a weight before a per-row tensor).
            .init("attention", on: .gpu, whole: ["k", vh], bind: ["q": .rows("q"), "o": .rows("attended")]) { f in
                _ = (f.rows("k"), f.rows(vh))
                f.write("o", f.gelu(f.rows("q")))
            },
            .init("out") { f in
                f.write("y", f.update(f.rows("x"), plus: f.product(f.rows("attended"), "o"), gate: f.tensor("gate", [1, 1, w])))
            },
        ])]
        return d
    }

    static func told(_ emission: Aicode.Flow.Emission, codes: Bool = false) throws -> Block.Declaration {
        try Block.told(declaration(emission), emission: emission, files: [file(codes: codes)])
    }

    static func recipes(_ d: Block.Declaration) -> [String: Weights.Entry] {
        Dictionary(uniqueKeysWithValues: d.groups[0].weights.map { ($0.name, $0) })
    }

    /// **Under the guard**: a factor where a step writes a kept value and no step reads it whole — the stream (its other
    /// buffer's beside), q̂ and k̂ —, none on what the attention reads whole (v̂, kept) nor on true values (q, k after their
    /// norms, the attention's output); the values in f16; the products' float weights in f16 `[in, out]`, the gains in
    /// f16; a target for each set of products of one input, after the weights.
    @Test func underTheGuardTheStepsTellFactorsRecipesAndTargets() throws {
        let d = try Self.told(.guarded(neural: false))
        let rows = Dictionary(uniqueKeysWithValues: d.perRow.map { ($0.name, $0) })
        #expect(rows["x"]?.factor == "x_factor" && rows["x_factor"]?.next == "y_factor")
        #expect(rows["qh"]?.factor == "qh_factor" && rows["kh"]?.factor == "kh_factor")
        for t in ["vh", "q", "k", "attended"] { #expect(rows[t]?.factor == nil && rows["\(t)_factor"] == nil, "\(t)") }
        #expect(d.perRow.allSatisfy { !$0.values })
        #expect(["x", "qh", "kh", "vh", "q", "k", "attended"].allSatisfy { rows[$0]?.type == .float16 })
        let r = Self.recipes(d)
        for p in ["q", "k", "v", "o"] { #expect(r[p]?.recipe == .halfTransposed && r[p]?.key == "L.\(p).weight", "\(p)") }
        #expect(r["q_norm"]?.recipe == .half && r["k_norm"]?.recipe == .half)
        #expect(r["q+k+v_target"]?.recipe == .target(["q", "k", "v"]) && r["o_target"]?.recipe == .target(["o"]))
        #expect(d.groups[0].weights.suffix(2).allSatisfy { if case .target = $0.recipe { true } else { false } })
        _ = try Block.flowing(Self.declaration(.guarded(neural: false)), files: [Self.file(codes: false)])
    }

    /// **In the file's format**: no factor, the values in bf16, the products' weights bf16 `[in, out]`, the gains bf16 as
    /// they lie, no target.
    @Test func inTheFilesFormatTheStepsTellNoFactorNorTarget() throws {
        let d = try Self.told(.plain(.bf16))
        #expect(d.perRow.allSatisfy { $0.factor == nil && $0.type == .bfloat16 } && d.perRow.count == 7)
        let r = Self.recipes(d)
        for p in ["q", "k", "v", "o"] { #expect(r[p]?.recipe == .bfloatTransposed, "\(p)") }
        #expect(r["q_norm"]?.recipe == .bfloat16)
        #expect(!d.groups[0].weights.contains { if case .target = $0.recipe { true } else { false } })
        _ = try Block.flowing(Self.declaration(.plain(.bf16)), files: [Self.file(codes: false)])
    }

    /// **On the file's codes**, in both formats: a product reads them (`Recipe.codes`, the key's module); a float weight
    /// beside them keeps the format's.
    @Test func codesAreTheFilesInBothFormats() throws {
        for e: Aicode.Flow.Emission in [.plain(.bf16), .guarded(neural: false)] {
            let r = Self.recipes(try Self.told(e, codes: true))
            for p in ["q", "k", "v"] { #expect(r[p]?.recipe == .codes && r[p]?.key == "L.\(p)", "\(p), \(e)") }
            #expect(r["o"]?.recipe == (e.isGuarded ? .halfTransposed : .bfloatTransposed))
        }
    }

    /// **What the steps cannot tell is refused**: a weight no step reads, a target the client declares.
    @Test func whatNoStepTellsIsRefused() throws {
        let file = try Self.file(codes: false)
        #expect(throws: Failure.self) { try Block.told(Self.declaration(.plain(.bf16), weights: Self.weights + ["k_norm2"]), emission: .plain(.bf16), files: [file]) }
        var d = Self.declaration(.guarded(neural: false))
        d.groups[0].weights.append(("o_target", "", .target(["o"])))
        #expect(throws: Failure.self) { try Block.told(d, emission: .guarded(neural: false), files: [file]) }
    }

    /// **One name, one thing in a step**: a step that reads weight v and writes rows `v`, or reads rows `q` under weight
    /// q's name (unbound), is refused at the opening, by its step and the name.
    @Test func aWeightAndAValueOfOneNameAreRefused() throws {
        let file = try Self.file(codes: false)
        let written = #expect(throws: Failure.self) { try Block.told(Self.declaration(.plain(.bf16), vh: "v"), emission: .plain(.bf16), files: [file]) }
        #expect(written?.description == "told, block.pre: v: a weight and a value of one name")
        var d = Self.declaration(.plain(.bf16))
        d.forms[0].steps[2] = .init("attention", on: .gpu, whole: ["k", "vh"], bind: ["o": .rows("attended")]) { f in
            _ = (f.rows("k"), f.rows("vh"))
            f.write("o", f.gelu(f.rows("q")))
        }
        let read = #expect(throws: Failure.self) { try Block.told(d, emission: .plain(.bf16), files: [file]) }
        #expect(read?.description == "told, block.attention: q: read as a value, the name of a weight")
    }

    /// **What another group or pass binds is told as what the trace reads**, under the guard: a cache the step `heads`
    /// writes as a true value through `c`, bound by pass p to each group's own (`L.cache`, `M.cache`) and by pass p2 to
    /// `cache2`, the attention reading both whole — each told in f16 without a factor, the second group's and the second
    /// pass's, which the trace of the first group and pass alone left untold.
    @Test func whatAnotherGroupOrPassBindsIsTold() throws {
        var d = Self.declaration(.guarded(neural: false))
        d.groups.append(Block.Group("M", form: "block", weights: Self.weights.map { ($0, "L.\($0).weight", .used) }))
        d.cycle = ["L", "M"]
        d.perRow += ["L.cache", "M.cache", "cache2"].map { .values($0, width: Self.w) }
        d.passes = [Block.Pass("p", rows: 0..<Self.rows, shareable: 0..<Self.rows, bind: ["c": .rows("cache")]),
                    Block.Pass("p2", rows: 0..<Self.rows, bind: ["c": .rows("cache2")])]
        d.forms[0].steps[1] = .init("heads", on: .gpu) { f in
            f.write("q", f.headNorm(f.rows("qh"), heads: Self.heads, eps: 1e-5, gain: .weight("q_norm")))
            f.write("k", f.headNorm(f.rows("kh"), heads: Self.heads, eps: 1e-5, gain: .weight("k_norm")))
            f.write("c", f.headNorm(f.rows("kh"), heads: Self.heads, eps: 1e-5, gain: .weight("k_norm")))
        }
        d.forms[0].steps[2] = .init("attention", on: .gpu, whole: ["k", "vh", "cache", "cache2"], bind: ["q": .rows("q"), "o": .rows("attended")]) { f in
            _ = (f.rows("k"), f.rows("vh"), f.rows("cache"), f.rows("cache2"))
            f.write("o", f.gelu(f.rows("q")))
        }
        let told = try Block.told(d, emission: .guarded(neural: false), files: [Self.file(codes: false)])
        let rows = Dictionary(uniqueKeysWithValues: told.perRow.map { ($0.name, $0) })
        for t in ["L.cache", "M.cache", "cache2"] {
            #expect(rows[t]?.type == .float16 && rows[t]?.factor == nil && rows["\(t)_factor"] == nil, "\(t)")
        }
    }

    /// **A format's ratio is kept by the block's form** (`Block.Format.key`): the same key at another size and whatever
    /// the emission declared, another on the file's codes; the format chosen by this Mac's ratio under that key, nothing
    /// measured again (a key without one is measured: `FormatRun`).
    @Test func aFormatIsKeptByTheBlocksForm() async throws {
        let (plain, codes) = (try Self.file(codes: false), try Self.file(codes: true))
        let key = try Block.Format.key(Self.declaration(.plain(.bf16)), files: [plain])
        #expect(try Block.Format.key(Self.declaration(.guarded(neural: false), rows: 4 * Self.rows), files: [plain]) == key)
        #expect(try Block.Format.key(Self.declaration(.plain(.bf16)), files: [codes]) != key)
        var mac = ThisMac()
        func format() async throws -> Block.Format {
            try await Block.Format.measured(file: Self.declaration(.plain(.bf16)), f16: Self.declaration(.guarded(neural: false)),
                                            files: [plain], budget: 1 << 40, mac: mac)
        }
        mac.keep(ratio: 1.8, under: key)
        #expect(try await format() == .f16)
        mac.keep(ratio: 0.95, under: key)
        #expect(try await format() == .file)
    }
}

/// **What the edges written in Flow tell, and are told** (`Block.Edge`): the block of `ToldBySteps` with three edges — `embed`
/// (patches `[rows, 16]` in f32 through the resident product `in`, written to the stream as a true value), `modulate`
/// (within the block's groups: their gains q_norm, k_norm written to the gate, a tensor of the steps' values) and `final`
/// (the stream's norm through the resident product `out`, written to `velocity` in f32) —, and `saved`, rows of the
/// steps' values no step writes.
@Suite struct ToldByEdges {
    static let (rows, w, patch) = (ToldBySteps.rows, ToldBySteps.w, 16)

    static func files(codes: Bool = false) throws -> [SafeTensors] {
        let edges: [(String, String, [Int], [UInt8])] = [("E.in.weight", "BF16", [w, patch], [UInt8](repeating: 0, count: w * patch * 2)),
                                                         ("E.out.weight", "BF16", [patch, w], [UInt8](repeating: 0, count: w * patch * 2))]
        return [try ToldBySteps.file(codes: codes), try SafeTensors(safetensors("told-edges-\(UUID().uuidString).safetensors", edges))]
    }

    static func edge(_ d: Block.Declaration, _ name: String) throws -> Aicode.Module {
        let build = try #require(d.edges[name])
        return try build(Block.Build(rows: 0))
    }

    static func elements(_ m: Aicode.Module) -> [Aicode.Element] {
        m.outputs.map { o -> Aicode.Element in Aicode.shape(m.body.types[o.value]).element }
    }

    static func declaration(_ emission: Aicode.Flow.Emission) -> Block.Declaration {
        var d = ToldBySteps.declaration(emission)
        d.tensors = [.values("gate", count: w), Stage.Tensor("patches", bytes: rows * patch * 4), Stage.Tensor("velocity", bytes: rows * patch * 4)]
        d.perRow.append(.values("saved", width: w))
        d.residents = [("in", "E.in.weight", .used), ("out", "E.out.weight", .used)]
        d.flowEdges = [
            Block.Edge("embed", rows: rows) { f in f.write("x", f.product(f.tensor("patches", [1, rows, patch], .f32), "in")) },
            Block.Edge("modulate", rows: 1, form: "block") { f in f.write("gate", f.concat([f.weight("q_norm"), f.weight("k_norm")], axis: 0)) },
            Block.Edge("final", rows: rows) { f in f.write("velocity", f.product(f.rmsNorm(f.rows("x"), eps: 1e-6), "out"), as: .f32) },
        ]
        return d
    }

    /// **Under the guard**: the stream keeps the factor the steps tell, though `embed` writes it a true value; `saved`,
    /// which no step writes, takes one; the edges' products' weights in f16 `[in, out]` with a target each among the
    /// residents; the gate's bytes f16's; the edges' functions made, the stream read with its factor.
    @Test func underTheGuardTheEdgesTakeTheStepsFactorsAndTellTheirWeights() throws {
        let files = try Self.files()
        let d = try Block.told(Self.declaration(.guarded(neural: false)), emission: .guarded(neural: false), files: files)
        let rows = Dictionary(uniqueKeysWithValues: d.perRow.map { ($0.name, $0) })
        #expect(rows["x"]?.factor == "x_factor" && rows["saved"]?.factor == "saved_factor" && rows["saved_factor"]?.type == .float16)
        let r = Dictionary(uniqueKeysWithValues: d.residents.map { ($0.name, $0) })
        #expect(r["in"]?.recipe == .halfTransposed && r["out"]?.recipe == .halfTransposed)
        #expect(r["in_target"]?.recipe == .target(["in"]) && r["out_target"]?.recipe == .target(["out"]))
        #expect(d.tensors.first { $0.name == "gate" }?.bytes == Self.w * 2)
        let flowing = try Block.flowing(Self.declaration(.guarded(neural: false)), files: files)
        let final = try Self.edge(flowing, "final"), embed = try Self.edge(flowing, "embed")
        #expect(Set(["x", "x_factor", "out_target"]).isSubset(of: Set(final.argumentNames)))
        #expect(Set(embed.outputs.map(\.name)) == ["x", "x_factor"])
    }

    /// **In the file's format**: no factor anywhere, `saved` included; the edges' weights bf16 `[in, out]`, no target;
    /// the gate in bf16, `velocity` in f32 as the edge says.
    @Test func inTheFilesFormatTheEdgesAreThePlainOnes() throws {
        let files = try Self.files()
        let d = try Block.told(Self.declaration(.plain(.bf16)), emission: .plain(.bf16), files: files)
        #expect(d.perRow.allSatisfy { $0.factor == nil })
        let r = Dictionary(uniqueKeysWithValues: d.residents.map { ($0.name, $0) })
        #expect(r["in"]?.recipe == .bfloatTransposed && r["out"]?.recipe == .bfloatTransposed && d.residents.count == 2)
        let flowing = try Block.flowing(Self.declaration(.plain(.bf16)), files: files)
        #expect(try Self.elements(Self.edge(flowing, "modulate")) == [.bf16])
        #expect(try Self.elements(Self.edge(flowing, "final")) == [.f32])
    }

    /// **A target only where a group holds its products**: an edge within the form reads product `m`, which one of its
    /// groups lacks (a block without modulation): that group takes the steps' targets alone.
    @Test func aGroupWithoutAnEdgesProductTakesNotItsTarget() throws {
        var d = Self.declaration(.guarded(neural: false))
        let steps = d.groups[0].weights
        d.groups = [Block.Group("L", form: "block", weights: steps + [("m", "E.in.weight", .used)]), Block.Group("C", form: "block", weights: steps)]
        d.cycle = ["L", "C"]
        d.flowEdges[1] = Block.Edge("modulate", rows: 1, form: "block") { f in f.write("gate", f.product(f.tensor("patches", [1, 1, Self.patch], .f32), "m")) }
        let told = try Block.told(d, emission: .guarded(neural: false), files: try Self.files())
        let names = Dictionary(uniqueKeysWithValues: told.groups.map { ($0.name, Set($0.weights.map(\.name))) })
        #expect(names["L"]?.contains("m_target") == true && names["L"]?.contains("q+k+v_target") == true)
        #expect(names["C"]?.contains("m_target") == false && names["C"]?.contains("q+k+v_target") == true)
    }

    /// **A weight a group holds, told by its use** (`Group.held`): an edge within the form reads product `c`, which each
    /// group holds once a prompt — under the guard in f16 `[in, out]`, its target among what the group holds, named under
    /// the group among the stage's residents; in the file's format bf16, no target.
    @Test func aHeldWeightIsToldByItsUseAndHoldsItsTarget() throws {
        var d = Self.declaration(.guarded(neural: false))
        let steps = d.groups[0].weights
        d.groups = ["L", "M"].map { Block.Group($0, form: "block", weights: steps, held: [("c", "E.in.weight", .used)]) }
        d.cycle = ["L", "M"]
        d.flowEdges[1] = Block.Edge("context", rows: 1, form: "block") { f in f.write("gate", f.product(f.tensor("patches", [1, 1, Self.patch], .f32), "c")) }
        let files = try Self.files()
        let guarded = try Block.told(d, emission: .guarded(neural: false), files: files)
        for g in guarded.groups {
            #expect(g.held.map(\.name) == ["c", "c_target"] && g.held[0].recipe == .halfTransposed && g.held[1].recipe == .target(["c"]))
            #expect(!g.weights.contains { $0.name == "c_target" })
        }
        #expect(Block.held(guarded.groups[1].held[1], of: "M") == ("M.c_target", "", .target(["M.c"])))
        d.emission = .plain(.bf16)
        let plain = try Block.told(d, emission: .plain(.bf16), files: files)
        #expect(plain.groups.allSatisfy { $0.held.map(\.name) == ["c"] && $0.held[0].recipe == .bfloatTransposed })
    }

    /// **Beside the ANE, in the file's format**: the ANE's side holds what its steps read, and nothing of the edges — the
    /// GPU's alone: their products keep the GPU's recipe, no copy nor target for the ANE beside them.
    @Test func besideTheANETheEdgesWeightsAreTheGPUsAlone() throws {
        let d = try Block.flowing(Self.declaration(.plain(.bf16)), files: try Self.files())
        #expect(d.beside)
        #expect(d.residents.map(\.name) == ["in", "out"] && d.residents.allSatisfy { $0.recipe == .bfloatTransposed })
    }

    /// **A stream's factor turns with it, whoever wrote the pass**: the GPU alone writes `x` and no factor, the ANE both,
    /// each once; what is no stream turns alone.
    @Test func aMixedStreamsFactorTurnsWithIt() throws {
        let d = try Block.flowing(Self.declaration(.plain(.bf16)), files: try Self.files())
        #expect(Block.turned(["x"], d) == ["x", "x_factor"])
        #expect(Block.turned(["x", "x_factor"], d) == ["x", "x_factor"])
        #expect(Block.turned([], d).isEmpty)
        let guarded = try Block.flowing(Self.declaration(.guarded(neural: false)), files: try Self.files())
        #expect(Block.turned(["x", "x_factor"], guarded) == ["x", "x_factor"])
    }

    /// **Beside the ANE, a low-rank path keeps its side** (`Declaration.neuralFactors`): the factors of the group's `o`,
    /// bf16 on the GPU, which the ANE reads from its copy in f16.
    @Test func besideTheANEALowRankPathsFactorsAreItsCopys() throws {
        var d = Self.declaration(.plain(.bf16))
        d.tensors += ["L.o_down", "L.o_up"].map { Stage.Tensor($0, bytes: Self.w * 32 * 2) }
        let flowing = try Block.flowing(d, files: try Self.files())
        #expect(flowing.beside && flowing.neuralFactors == ["L.o_down", "L.o_up"])
    }

    /// **A form no shared pass serves is the GPU's alone**: the ANE's side is told by the forms it calls. `M` (form
    /// `once`, over a pass of no shareable rows) has a step of either unit that the ANE's side could not follow — a
    /// biased product, which the file's format lays in bf16 with its bias as its last rows and the guard `[in, out]` in
    /// f16; or a table of the CPU's in f32 —: the block keeps its side, `M` the GPU's weights and rows alone.
    @Test(arguments: [false, true]) func aFormNoSharedPassServesLeavesTheAnesSide(table: Bool) throws {
        let w = Self.w
        let own: [(String, String, [Int], [UInt8])] = [("E.sq.weight", "BF16", [w, w], [UInt8](repeating: 0, count: w * w * 2)),
                                                       ("E.sq.bias", "BF16", [w], [UInt8](repeating: 0, count: w * 2))]
        let files = try Self.files() + [try SafeTensors(safetensors("told-once-\(UUID().uuidString).safetensors", own))]
        var d = Self.declaration(.plain(.bf16))
        d.perRow.append(.values("z", width: w))
        if table { d.perRow.append(Block.Rows("t", width: w, .float32)) }
        d.groups.append(Block.Group("M", form: "once", weights: [("sq", "E.sq.weight", .used)] + (table ? [] : [("sb", "E.sq.bias", .used)])))
        d.once = ["M"]
        d.passes[0].forms = ["block"]
        d.passes.append(Block.Pass("o", rows: 0..<Self.rows, forms: ["once"]))
        d.forms.append(Block.Form("once", steps: [.init("embed") { f in
            let p = f.product(f.rows("x"), "sq", bias: table ? nil : "sb")
            f.write("z", table ? f.add(p, f.rounded(f.rows("t"))) : p)
        }]))
        let flowing = try Block.flowing(d, files: files)
        #expect(flowing.beside && flowing.shareable == Self.rows)
        let m = try #require(flowing.groups.first { $0.name == "M" })
        #expect(m.weights.map(\.name) == ["sq"])
        #expect(m.weights.first?.recipe == (table ? .bfloatTransposed : .bfloatBiased("E.sq.bias")))
        #expect(flowing.perRow.first { $0.name == "t" }?.mixed != true)
    }

    /// **A product's bias** (`Aicode.Flow.products`' `bias`): `embed` adds `in`'s bias `ib`. In the file's format the
    /// bias is `in`'s last two rows of inputs, `[patch + 2, w]` (`Recipe.bfloatBiased`), with no place of its own; under the
    /// guard each keeps its own, `in` in f16 `[in, out]` and its bias as it lies, in f16. A weight of the same name in
    /// another form is another weight, told by its own use and read by the ANE's side only where its steps read it.
    @Test func aProductsBiasIsItsLastRowInTheFilesFormat() throws {
        let (w, patch) = (Self.w, Self.patch)
        let edges: [(String, String, [Int], [UInt8])] = [("E.in.weight", "BF16", [w, patch], [UInt8](repeating: 0, count: w * patch * 2)),
                                                         ("E.in.bias", "BF16", [w], [UInt8](repeating: 0, count: w * 2)),
                                                         ("E.out.weight", "BF16", [patch, w], [UInt8](repeating: 0, count: w * patch * 2))]
        let files = [try ToldBySteps.file(codes: false), try SafeTensors(safetensors("told-bias-\(UUID().uuidString).safetensors", edges))]
        func declaration(_ emission: Aicode.Flow.Emission) -> Block.Declaration {
            var d = Self.declaration(emission)
            d.residents.append(("ib", "E.in.bias", .used))
            d.flowEdges[0] = Block.Edge("embed", rows: Self.rows) { f in
                f.write("x", f.product(f.rounded(f.tensor("patches", [1, Self.rows, Self.patch], .f32)), "in", bias: "ib"))
            }
            return d
        }
        let plain = try Block.told(declaration(.plain(.bf16)), emission: .plain(.bf16), files: files)
        #expect(plain.residents.map(\.name) == ["in", "out"] && plain.residents[0].recipe == .bfloatBiased("E.in.bias"))
        #expect(try Weights.layout([plain.residents[0]], in: files[1]).first?.shape == [patch + 2, w])
        let embed = try Self.edge(try Block.flowing(declaration(.plain(.bf16)), files: files), "embed")
        #expect(!embed.argumentNames.contains("ib"))
        let guarded = try Block.told(declaration(.guarded(neural: false)), emission: .guarded(neural: false), files: files)
        let r = Dictionary(uniqueKeysWithValues: guarded.residents.map { ($0.name, $0) })
        #expect(r["in"]?.recipe == .halfTransposed && r["ib"]?.recipe == .half)

        // Two forms' weights of one name are two weights: the block's `q` a product, group M's (form `side`) a biased one.
        var two = declaration(.plain(.bf16))
        two.forms.append(Block.Form("side", steps: []))
        two.groups.append(Block.Group("M", form: "side", weights: [("q", "E.in.weight", .used), ("qb", "E.in.bias", .used)]))
        two.flowEdges.append(Block.Edge("side", rows: 1, form: "side") { f in
            f.write("gate", f.product(f.rounded(f.tensor("patches", [1, 1, patch], .f32)), "q", bias: "qb"))
        })
        let both = try Block.told(two, emission: .plain(.bf16), files: files)
        let groups = Dictionary(uniqueKeysWithValues: both.groups.map { ($0.name, $0.weights) })
        #expect(groups[two.groups[0].name]?.first { $0.name == "q" }?.recipe == .bfloatTransposed)
        #expect(groups["M"]?.map(\.name) == ["q"] && groups["M"]?.first?.recipe == .bfloatBiased("E.in.bias"))
        // Beside the ANE, its copy of the block's `q`, which its steps read, and none of M's, which an edge reads.
        let beside = try Block.flowing(two, files: files)
        #expect(beside.beside && beside.copied("block", "q") && !beside.copied("side", "q"))
    }

    /// **A product of an f32 input** (`Use.wide`, where the model computes in f32): in the file's format its weight as the
    /// file keeps it — `f` in f32, `h` in f16, `in` in bf16 —, `[in, out]`, its f32 bias `fb` its own, added in f32 (no
    /// last rows); the function reads each in its element and computes in f32. Under the guard, every product's recipe.
    @Test func aProductOfAnF32InputReadsItsWeightAsTheFileKeepsIt() throws {
        let (w, patch) = (Self.w, Self.patch)
        let edges: [(String, String, [Int], [UInt8])] = [("E.in.weight", "BF16", [w, patch], [UInt8](repeating: 0, count: w * patch * 2)),
                                                         ("E.out.weight", "BF16", [patch, w], [UInt8](repeating: 0, count: w * patch * 2)),
                                                         ("E.f.weight", "F32", [w, patch], [UInt8](repeating: 0, count: w * patch * 4)),
                                                         ("E.f.bias", "F32", [w], [UInt8](repeating: 0, count: w * 4)),
                                                         ("E.h.weight", "F16", [w, patch], [UInt8](repeating: 0, count: w * patch * 2))]
        let files = [try ToldBySteps.file(codes: false), try SafeTensors(safetensors("told-wide-\(UUID().uuidString).safetensors", edges))]
        func declaration(_ emission: Aicode.Flow.Emission) -> Block.Declaration {
            var d = Self.declaration(emission)
            d.residents += [("f", "E.f.weight", .used), ("fb", "E.f.bias", .used), ("h", "E.h.weight", .used)]
            d.flowEdges[0] = Block.Edge("embed", rows: Self.rows) { f in
                let p = f.tensor("patches", [1, Self.rows, patch], .f32)
                f.write("x", f.add(f.add(f.product(p, "in"), f.product(p, "f", bias: "fb")), f.product(p, "h")))
            }
            return d
        }
        let plain = try Block.told(declaration(.plain(.bf16)), emission: .plain(.bf16), files: files)
        let r = Dictionary(uniqueKeysWithValues: plain.residents.map { ($0.name, $0.recipe) })
        #expect(r["in"] == .bfloatTransposed && r["f"] == .floatTransposed && r["fb"] == .float && r["h"] == .halfTransposed)
        let embed = try Self.edge(try Block.flowing(declaration(.plain(.bf16)), files: files), "embed")
        #expect(embed.argumentNames.contains("fb"))
        let guarded = try Block.told(declaration(.guarded(neural: false)), emission: .guarded(neural: false), files: files)
        let g = Dictionary(uniqueKeysWithValues: guarded.residents.map { ($0.name, $0.recipe) })
        #expect(g["in"] == .halfTransposed && g["f"] == .halfTransposed && g["fb"] == .half && g["h"] == .halfTransposed)
    }
}
