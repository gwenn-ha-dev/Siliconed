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
        #expect(r["q_norm"]?.recipe == .bfloat16(joined: []))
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
    /// the emission declared, another on the file's codes; the format chosen by this Mac's ratio under that key, the
    /// file's where none was measured.
    @Test func aFormatIsKeptByTheBlocksForm() throws {
        let (plain, codes) = (try Self.file(codes: false), try Self.file(codes: true))
        let key = try Block.Format.key(Self.declaration(.plain(.bf16)), files: [plain])
        #expect(try Block.Format.key(Self.declaration(.guarded(neural: false), rows: 4 * Self.rows), files: [plain]) == key)
        #expect(try Block.Format.key(Self.declaration(.plain(.bf16)), files: [codes]) != key)
        var mac = ThisMac()
        #expect(try Block.Format.chosen(Self.declaration(.plain(.bf16)), files: [plain], measured: mac) == .file)
        mac.formats = [key: 1.8]
        #expect(try Block.Format.chosen(Self.declaration(.plain(.bf16)), files: [plain], measured: mac) == .f16)
        #expect(try Block.Format.chosen(Self.declaration(.plain(.bf16)), files: [codes], measured: mac) == .file)
    }
}
