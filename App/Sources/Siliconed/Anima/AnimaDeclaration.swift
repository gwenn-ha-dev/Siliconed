import CoreAI
import Foundation
import Metal
import SiliCore

/// **Anima's DiT as its block declares it**: what it reads, its LoRAs' products, its weights' entries, its forms
/// and edges.
extension AnimaEvaluation {
    /// The product whose element says the Compact (`Arithmetic.codes`): block 1's, block 0 left in bf16 by the Compact.
    static let codesMarker = "blocks.1.self_attn.q_proj.weight"

    /// Block i's products the file holds as codes (the Compact leaves blocks 0 and 27 and the MLP of blocks 1 to 3 in bf16).
    static func quantized(_ i: Int, in file: SafeTensors) -> Set<String> {
        Set(products.filter { file.tensors["blocks.\(i)." + $0.value + ".weight"]?.dtype == "I8" }.map(\.key))
    }

    /// A block's products: their arguments' names, their modules.
    static let products = ["q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.output_proj",
                           "cq": "cross_attn.q_proj", "ck": "cross_attn.k_proj", "cv": "cross_attn.v_proj", "co": "cross_attn.output_proj",
                           "m1": "mlp.layer1", "m2": "mlp.layer2"]

    /// Block i's function of `kind`: its own products on codes.
    static func function(_ kind: AnimaFunction.Kind, _ path: Path, block q: Set<String>, context: Int = 0,
                         ranks: [String: Int] = [:]) -> AnimaFunction {
        let own = q.intersection(AnimaFunction.products(kind)), adapted = AnimaFunction.adapted(kind)
        return AnimaFunction(kind: kind, path: path, quantized: own, context: context, ranks: ranks.filter { adapted.contains($0.key) })
    }

    // MARK: - The LoRAs

    /// The modules a LoRA adapts in a block, by their arguments' names: its products and its modulation's.
    static let adapted = products.merging(["sa1": "adaln_modulation_self_attn.1", "sa2": "adaln_modulation_self_attn.2",
                                           "ca1": "adaln_modulation_cross_attn.1", "ca2": "adaln_modulation_cross_attn.2",
                                           "ml1": "adaln_modulation_mlp.1", "ml2": "adaln_modulation_mlp.2"]) { a, _ in a }

    /// Block i's adapted products, as the LoRAs read them (the module's name, without `.weight`).
    static func loraProducts(block i: Int) -> [LoRAProduct] {
        adapted.sorted { $0.key < $1.key }.map { name, module in
            let (inn, out) = AnimaFunction.dims(name)
            return LoRAProduct(name: name, key: "blocks.\(i).\(module)", inn: inn, out: out)
        }
    }

    /// Each adapted product's rank in the functions: the same in every block (`LoRAStack.rank`), none where nothing lands.
    static func ranks(_ loras: LoRAStack) -> [String: Int] { loras.ranks(blocks.indices.flatMap { loraProducts(block: $0) }, on: .anima) }

    static func factorElement(_ path: Path) -> NDArray.ScalarType { path == .bf16 ? .bfloat16 : .float16 }

    // MARK: - The weights

    /// A product's entry: the codes (`<key>.weight`, `.weight_scale`), or the float weight transposed in the path's element.
    private static func product(_ name: String, _ key: String, _ path: Path, quantized: Bool) -> Weights.Entry {
        switch path {
        case .bf16: (name, key + ".weight", .bfloatTransposed)
        case .f16: quantized ? (name, key, .codes) : (name, key + ".weight", .halfTransposed)
        }
    }

    private static func gain(_ name: String, _ key: String, _ path: Path) -> Weights.Entry {
        (name, key, path == .bf16 ? .bfloat16(joined: []) : .half)
    }

    /// What product `name` reads under the guard: its codes where the block's file holds codes (`codes`), else its weight
    /// in f16.
    static func weights(_ name: String, codes: Set<String>) -> SharedWeights { codes.contains(name) ? .codes : .half }

    /// **Block i's weights**: its modulation's, each product's in the arithmetic's form — the Standard's bf16 `[in, out]`;
    /// under the guard its codes where the file holds codes (`codes`), else its weight rounded to f16 (`SharedWeights`),
    /// and the target of the products of one input after them (`Recipe.target`, computed as the weights are read) —, the
    /// heads' gains.
    static func entries(block i: Int, _ arithmetic: Arithmetic, codes: Set<String>) -> [Weights.Entry] {
        let p = "blocks.\(i)."
        var all = modulationEntries(block: i)
        for name in ["q", "k", "v", "o", "cq", "co", "m1", "m2"] {
            let key = p + products[name]!
            all.append(arithmetic.shared ? weights(name, codes: codes).entry(name, key: key) : (name, key + ".weight", .bfloatTransposed))
        }
        if arithmetic.shared { all += AnimaBlock.products.map { (Aicode.Flow.target($0), "", .target($0)) } }
        let path = Self.path(arithmetic)
        return all + [gain("q_norm", p + "self_attn.q_norm.weight", path), gain("k_norm", p + "self_attn.k_norm.weight", path),
                      gain("cq_norm", p + "cross_attn.q_norm.weight", path)]
    }

    /// Block i's modulation, bf16 on both paths: the one-row function widens it.
    static func modulationEntries(block i: Int) -> [Weights.Entry] {
        var all: [Weights.Entry] = []
        for (name, key) in [("sa", "adaln_modulation_self_attn"), ("ca", "adaln_modulation_cross_attn"), ("ml", "adaln_modulation_mlp")] {
            let k: String = "blocks.\(i)." + key
            all.append((name + "1", k + ".1.weight", .bfloatTransposed))
            all.append((name + "2", k + ".2.weight", .bfloatTransposed))
        }
        return all
    }

    /// Block i's cross keys' and values' products, read once a prompt: held, whatever B.
    static func contextEntries(block i: Int, _ path: Path, quantized q: Set<String>) -> [Weights.Entry] {
        let p = "blocks.\(i).cross_attn."
        return [product("ck", p + "k_proj", path, quantized: q.contains("ck")), product("cv", p + "v_proj", path, quantized: q.contains("cv")),
                gain("ck_norm", p + "k_norm.weight", path)]
    }

    /// The time path's, the embedder's and the final layer's.
    static func others(_ path: Path) -> [Weights.Entry] {
        [("t1", "t_embedder.1.linear_1.weight", .bfloatTransposed), ("t2", "t_embedder.1.linear_2.weight", .bfloatTransposed),
         ("t_norm", "t_embedding_norm.weight", .bfloat16(joined: [])), ("f1", "final_layer.adaln_modulation.1.weight", .bfloatTransposed),
         ("f2", "final_layer.adaln_modulation.2.weight", .bfloatTransposed),
         product("xe", "x_embedder.proj.1", path, quantized: false), product("fl", "final_layer.linear", path, quantized: false)]
    }

    // MARK: - The declaration

    /// The form of a block whose products on codes are `q` (the cross keys' and values' apart: the context's edge).
    static func form(_ q: Set<String>) -> String {
        let own = q.subtracting(["ck", "cv"]).sorted()
        return "block" + (own.isEmpty ? "" : "-" + own.joined(separator: "+"))
    }

    /// The context's edge of a block whose products on codes are `q`.
    static func contextEdge(_ q: Set<String>) -> String {
        let own = q.intersection(["ck", "cv"]).sorted()
        return "context" + (own.isEmpty ? "" : "-" + own.joined(separator: "+"))
    }

    /// **The DiT's declaration**: its per-row tensors (the stream, q k v, the RoPE tables, the steps' own; under the guard
    /// each with its factor, and the edges' f32 factors `f`; block 0's branches under taps), its other tensors (each
    /// block's cross keys and values its own), the edges' weights read once, a group a block (its context products
    /// held), a form of Flow steps (`AnimaBlock`) a set of products on codes, the image's pass. The Standard's bf16 on the
    /// GPU alone, emitted plain; every other arithmetic under the guard.
    static func declaration(_ g: Geometry, _ arithmetic: Arithmetic, quantized: [Set<String>], taps: Bool, ranks: [String: Int]) -> Block.Declaration {
        let path = Self.path(arithmetic), guarded = arithmetic.shared
        let (k, c, e) = (g.keys, g.context, factorElement(path)), (bytes, gainRow) = (Layout.element(e), AnimaFunction.gainRow)
        var n = Block.Declaration("Anima's DiT (\(arithmetic), \(g.height)×\(g.width), \(k) keys)", rows: k)
        n.emission = guarded ? .guarded(neural: false) : .plain(.bf16)
        /// A per-row tensor of the steps' values, its factor under the guard; a factor's, one column of f16.
        func values(_ name: String, factor: String? = nil, next: String? = nil) -> Block.Rows {
            .init(name, width: d, e, next: next, factor: guarded ? factor : nil)
        }
        func factor(_ name: String, next: String? = nil) -> Block.Rows { .init(name, width: 1, .float16, next: next) }
        n.perRow = [values("x", factor: "x_factor", next: "y"), values("q"), values("k"), values("v"),
                    .init("cos", width: hd / 2, .float32), .init("sin", width: hd / 2, .float32),
                    values("qh", factor: "qkv_factor"), values("kh", factor: "qkv_factor"), values("vh", factor: "qkv_factor"),
                    values("attended"), values("mid", factor: "mid_factor"), values("mid2", factor: "mid2_factor"), values("cqh", factor: "cq_factor")]
        // Under the guard, the steps' factors, and the edges' stream of factors in f32 (`AnimaEvaluation.halve`).
        if guarded {
            n.perRow += [factor("x_factor", next: "y_factor"), factor("qkv_factor"), factor("mid_factor"), factor("mid2_factor"),
                         factor("cq_factor"), .init("f", width: 1, .float32, next: "f_next")]
        }
        if taps { n.perRow += ["attn1", "attn2", "ff"].map { .init($0, width: d, .float32) } }
        n.tapped = taps
        let latent = AnimaFunction.channels * g.height * g.width * 4
        var t: [(String, Int)] = [("latent", latent), ("t_freq", d * 4), ("temb", 3 * d * 4), ("embedded", d * 4), ("final", 2 * gainRow * bytes),
                                  ("mask", k * bytes), ("context", c * AnimaFunction.textDim * bytes), ("ctx_mask", c * bytes)]
        t += (1...3).flatMap { k in ["shift", "scale", "gate"].map { ("\($0)\(k)", d * bytes) } }
        t += blocks.flatMap { b in ["ctx_k", "ctx_v"].map { ("\(b).\($0)", c * d * bytes) } }
        n.tensors = t.map { SiliCore.Stage.Tensor($0.0, bytes: $0.1) } + [SiliCore.Stage.Tensor("velocity", bytes: latent, .apart)]
            + blocks.indices.flatMap { LoRAStack.tensors(loraProducts(block: $0), ranks: ranks, element: e, prefix: "\(block($0)).") }
        n.residents = others(path)
        n.groups = blocks.indices.map { i in
            Block.Group(block(i), form: form(quantized[i]), weights: entries(block: i, arithmetic, codes: quantized[i]),
                        held: contextEntries(block: i, path, quantized: quantized[i]))
        }
        n.cycle = blocks
        // A form a set of products on codes: the steps without products (heads, attention, cross) the same module in
        // each, so the same compiled function (`Functions.name`: the module's digest).
        for name in Set(n.groups.map(\.form)).sorted() {
            n.forms.append(Block.Form(name, steps: AnimaBlock.steps(keys: k, context: c, taps: taps)))
        }
        n.passes = [Block.Pass("image", rows: 0..<g.tokens, shareable: 0..<g.tokens)]
        n.edges["time"] = { _ in AnimaFunction(kind: .time, path: path).module() }
        n.edges["modulation"] = { b in function(.modulation, path, block: [], ranks: ranks).module() }
        n.edges["embed"] = { _ in AnimaFunction(kind: .embed, path: path, rows: g.tokens, height: g.height, width: g.width).module() }
        n.edges["final"] = { _ in AnimaFunction(kind: .final, path: path, rows: g.tokens, height: g.height, width: g.width).module() }
        for q in Set(quantized.map { $0.intersection(["ck", "cv"]) }) {
            n.edges[contextEdge(q)] = { b in function(.context, path, block: q, context: c, ranks: ranks).module() }
        }
        return n
    }
}
