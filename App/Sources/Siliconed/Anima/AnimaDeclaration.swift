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

    // MARK: - The LoRAs

    /// The modules a LoRA adapts in a block, by their arguments' names: its products and its modulation's.
    static let adapted = products.merging(["sa1": "adaln_modulation_self_attn.1", "sa2": "adaln_modulation_self_attn.2",
                                           "ca1": "adaln_modulation_cross_attn.1", "ca2": "adaln_modulation_cross_attn.2",
                                           "ml1": "adaln_modulation_mlp.1", "ml2": "adaln_modulation_mlp.2"]) { a, _ in a }

    /// An adapted product's `[in, out]`, by its argument's name.
    static func dims(_ name: String) -> (inn: Int, out: Int) {
        let (d, low) = (AnimaBlock.d, AnimaBlock.low)
        switch name {
        case "ck", "cv": return (AnimaBlock.textDim, d)
        case "m1": return (d, AnimaBlock.hidden)
        case "m2": return (AnimaBlock.hidden, d)
        case "sa1", "ca1", "ml1": return (d, low)
        case "sa2", "ca2", "ml2": return (low, 3 * d)
        default: return (d, d)
        }
    }

    /// Block i's adapted products, as the LoRAs read them (the module's name, without `.weight`).
    static func loraProducts(block i: Int) -> [LoRAProduct] {
        adapted.sorted { $0.key < $1.key }.map { name, module in
            let (inn, out) = dims(name)
            return LoRAProduct(name: name, key: "blocks.\(i).\(module)", inn: inn, out: out)
        }
    }

    /// Each adapted product's rank over the DiT's `layers` blocks: the same in every block (`LoRAStack.rank`), none where nothing lands.
    static func ranks(_ loras: LoRAStack, layers: Int) -> [String: LowRank.Layout] { loras.ranks((0..<layers).flatMap { loraProducts(block: $0) }, on: .anima) }

    // MARK: - The weights

    /// **Block i's weights** by their file's keys, whose recipes its steps and its modulation's edge tell the engine by
    /// their use (`Recipe.used`): a product's on the file's codes or in the GPU's format, a gain's in it, the targets of
    /// the products of one input under the guard.
    static func entries(block i: Int) -> [Weights.Entry] {
        let p = "blocks.\(i)."
        return ["q", "k", "v", "o", "cq", "co", "m1", "m2", "sa1", "sa2", "ca1", "ca2", "ml1", "ml2"].map { ($0, p + adapted[$0]! + ".weight", .used) }
            + [("q_norm", p + "self_attn.q_norm.weight", .used), ("k_norm", p + "self_attn.k_norm.weight", .used),
               ("cq_norm", p + "cross_attn.q_norm.weight", .used)]
    }

    /// Block i's cross keys' and values' products and the keys' gain, which its context's edge reads once a prompt: held,
    /// whatever B (`Block.Group.held`), by their use.
    static func contextEntries(block i: Int) -> [Weights.Entry] {
        let p = "blocks.\(i).cross_attn."
        return [("ck", p + "k_proj.weight", .used), ("cv", p + "v_proj.weight", .used), ("ck_norm", p + "k_norm.weight", .used)]
    }

    /// The edges' weights, resident: the time path's, the embedder's, the final layer's, by their use.
    static let others: [Weights.Entry] = [
        ("t1", "t_embedder.1.linear_1.weight", .used), ("t2", "t_embedder.1.linear_2.weight", .used), ("t_norm", "t_embedding_norm.weight", .used),
        ("f1", "final_layer.adaln_modulation.1.weight", .used), ("f2", "final_layer.adaln_modulation.2.weight", .used),
        ("xe", "x_embedder.proj.1.weight", .used), ("fl", "final_layer.linear.weight", .used),
    ]

    // MARK: - The declaration

    /// The form of a block whose products on codes are `q`.
    static func form(_ q: Set<String>) -> String { "block" + (q.isEmpty ? "" : "-" + q.sorted().joined(separator: "+")) }

    /// **The DiT's declaration**: its per-row tensors (the steps' values, whose element and factors the engine tells from
    /// the steps; the RoPE tables; block 0's branches under taps), its tensors (the steps' values: the time's, the
    /// modulation's rows, the masks, the context, each block's cross keys and values its own; the loop's in f32), the
    /// edges' weights resident, a group a block (its context's products held), a form of Flow steps (`AnimaBlock`) a set
    /// of products on codes, the image's pass, the edges (`AnimaBlock.edges`); its steps in the GPU's format the engine
    /// fixed (`Arithmetic.format`). As many blocks as `quantized` says, the file's.
    static func declaration(_ g: Geometry, _ arithmetic: Arithmetic, quantized: [Set<String>], taps: Bool, ranks: [String: LowRank.Layout]) -> Block.Declaration {
        let (k, c) = (g.keys, g.context)
        let blocks = quantized.indices.map(block)
        var n = Block.Declaration("Anima's DiT (\(arithmetic), \(g.height)×\(g.width), \(k) keys)", rows: k)
        n.emission = arithmetic.format.emission
        n.perRow = [.values("x", width: d, next: "y")] + ["q", "k", "qh", "kh", "vh", "attended", "mid", "mid2", "cqh"].map { .values($0, width: d) }
            + [.init("cos", width: hd / 2, .float32), .init("sin", width: hd / 2, .float32)]
        if taps { n.perRow += ["attn1", "attn2", "ff"].map { .init($0, width: d, .float32) } }
        n.tapped = taps
        let latent = AnimaBlock.channels * g.height * g.width * 4
        let values = [("temb", 3 * d), ("embedded", d), ("final_shift", d), ("final_scale", d), ("mask", k), ("context", c * AnimaBlock.textDim), ("ctx_mask", c)]
            + (1...3).flatMap { k in ["shift", "scale", "gate"].map { ("\($0)\(k)", d) } }
            + blocks.flatMap { b in ["ctx_k", "ctx_v"].map { ("\(b).\($0)", c * d) } }
        n.tensors = values.map { SiliCore.Stage.Tensor.values($0.0, count: $0.1) }
            + [SiliCore.Stage.Tensor("latent", bytes: latent), SiliCore.Stage.Tensor("t_freq", bytes: d * 4), SiliCore.Stage.Tensor("velocity", bytes: latent, .apart)]
            + blocks.indices.flatMap { LoRAStack.tensors(loraProducts(block: $0), ranks: ranks, element: arithmetic.element, prefix: "\(block($0)).") }
        n.residents = others
        n.groups = blocks.indices.map { i in Block.Group(block(i), form: form(quantized[i]), weights: entries(block: i), held: contextEntries(block: i)) }
        n.cycle = blocks
        // A form a set of products on codes: the steps without products (heads, attention, cross) the same module in
        // each, so the same compiled function (`Functions.name`: the module's digest).
        let forms = Set(n.groups.map(\.form)).sorted()
        n.forms = forms.map { Block.Form($0, steps: AnimaBlock.steps(keys: k, context: c, taps: taps)) }
        n.passes = [Block.Pass("image", rows: 0..<g.tokens, shareable: 0..<g.tokens)]
        n.flowEdges = AnimaBlock.edges(g, forms: forms)
        return n
    }
}
