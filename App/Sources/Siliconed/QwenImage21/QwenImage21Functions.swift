import Foundation
import SiliCore

/// **Qwen-Image-2.1's DiT, what it reads**: its dimensions, its weights by the file's keys — every one told by its use in
/// the steps and the edges (`QwenImage21Block`) —, the tensors a file is recognized against, and the products a LoRA
/// adapts, their factors read beside them as the steps and edges read a product's (`Aicode.Flow.product`: outside the
/// layers `<product>_down`, `_up`, a layer's under its group), in the layers' element.
package enum QwenImage21Functions {
    static let c = QwenImage21DiT.Config.published
    static var d: Int { c.dim }
    static var heads: Int { c.heads }
    static var hd: Int { c.headDim }

    /// The rank of each adapted product's factors, by its argument's name (`ranks(_:)`); none: no LoRA.
    package typealias Ranks = [String: Int]

    // MARK: - The LoRAs

    /// The products outside the layers: (argument, module, in, out).
    static let outerProducts: [(String, String, Int, Int)] = [
        ("linear_1", "time_text_embed.timestep_embedder.linear_1", c.timeDim, c.dim), ("linear_2", "time_text_embed.timestep_embedder.linear_2", c.dim, c.dim),
        ("modulation", "modulation.1", c.dim, 4 * c.dim), ("norm_out", "norm_out.linear", c.dim, c.dim),
        ("txt_in1", "txt_in.in_layer", c.context, c.dim), ("txt_in2", "txt_in.out_layer", c.dim, c.dim),
        ("img_in", "img_in", c.channels, c.dim), ("proj_out", "proj_out", c.dim, c.channels)]

    /// The products outside the layers as a LoRA lands on them.
    static func outerLoRA() -> [LoRAProduct] { outerProducts.map { LoRAProduct(name: $0.0, key: $0.1, inn: $0.2, out: $0.3) } }

    /// Layer `i`'s products as a LoRA lands on them.
    static func layerLoRA(_ i: Int) -> [LoRAProduct] {
        let (d, hidden) = (c.dim, c.hidden)
        let shapes: [String: (Int, Int)] = ["to_q": (d, d), "to_k": (d, d), "to_v": (d, d), "to_out": (d, d), "gate_up": (d, 2 * hidden), "down": (hidden, d)]
        return products.map { LoRAProduct(name: $0.0, key: "transformer_blocks.\(i).\($0.1)", inn: shapes[$0.0]!.0, out: shapes[$0.0]!.1) }
    }

    /// **The ranks `stack` asks of the functions**: each product's, the largest landing on it in any layer.
    package static func ranks(_ stack: LoRAStack) -> Ranks { stack.ranks(outerLoRA() + (0..<c.layers).flatMap(layerLoRA), on: .qwenImage21) }

    // MARK: - The weights

    /// A layer's products: (argument, module).
    static let products = [("to_q", "attn.to_q"), ("to_k", "attn.to_k"), ("to_v", "attn.to_v"), ("to_out", "attn.to_out.0"),
                           ("gate_up", "img_mlp.gate_up"), ("down", "img_mlp.out")]
    static let gains = [("norm_q", "attn.norm_q.weight"), ("norm_k", "attn.norm_k.weight")]

    /// **Layer `i`'s weights** by the file's keys, the steps' products and gains, whose recipes the steps tell the
    /// engine by their use (`Recipe.used`).
    static func layer(_ i: Int) -> [Weights.Entry] {
        let p = "transformer_blocks.\(i)."
        return products.map { ($0.0, p + $0.1 + ".weight", Recipe.used) } + gains.map { ($0.0, p + $0.1, Recipe.used) }
    }

    /// **The edges' weights**, resident, by the file's keys: their recipes the edges tell the engine by their use.
    static func others() -> [Weights.Entry] {
        [("linear_1", "time_text_embed.timestep_embedder.linear_1.weight"), ("linear_2", "time_text_embed.timestep_embedder.linear_2.weight"),
         ("modulation", "modulation.1.weight"), ("norm_out", "norm_out.linear.weight"), ("txt_norm", "txt_in.text_norm.weight"),
         ("txt_in1", "txt_in.in_layer.weight"), ("txt_in2", "txt_in.out_layer.weight"), ("img_in", "img_in.weight"),
         ("proj_out", "proj_out.weight")].map { ($0.0, $0.1, Recipe.used) }
    }

    /// **Every tensor the DiT reads, by its published name and shape** (`[out, in]` for a product): what a file is
    /// recognized against.
    static func tensors() -> [String: [Int]] {
        let d = c.dim
        var all: [String: [Int]] = [
            "time_text_embed.timestep_embedder.linear_1.weight": [d, c.timeDim], "time_text_embed.timestep_embedder.linear_2.weight": [d, d],
            "modulation.1.weight": [4 * d, d], "norm_out.linear.weight": [d, d], "txt_in.text_norm.weight": [c.context],
            "txt_in.in_layer.weight": [d, c.context], "txt_in.out_layer.weight": [d, d], "img_in.weight": [d, c.channels],
            "proj_out.weight": [c.channels, d]]
        for (_, shape, name) in layerModules() { all[name + ".weight"] = shape }
        for i in 0..<c.layers {
            for (_, key) in gains { all["transformer_blocks.\(i).\(key)"] = [c.headDim] }
        }
        return all
    }

    /// Each layer's products, `[out, in]`, by module name.
    static func layerModules() -> [(Int, [Int], String)] {
        let (d, hidden) = (c.dim, c.hidden)
        let shapes: [String: [Int]] = ["to_q": [d, d], "to_k": [d, d], "to_v": [d, d], "to_out": [d, d], "gate_up": [2 * hidden, d], "down": [d, hidden]]
        return (0..<c.layers).flatMap { i in products.map { (i, shapes[$0.0]!, "transformer_blocks.\(i).\($0.1)") } }
    }

    /// **Every module a LoRA may adapt**: each product by its published name, and the two halves of the fused SwiGLU
    /// input under diffusers' names (`gate_layer`, `proj`), which a LoRA trained on diffusers' module adapts each.
    static func loraModules() -> [String: LoRAStack.Shape] {
        let (d, hidden) = (c.dim, c.hidden)
        var all: [String: LoRAStack.Shape] = [
            "time_text_embed.timestep_embedder.linear_1": .init(out: d, inn: c.timeDim),
            "time_text_embed.timestep_embedder.linear_2": .init(out: d, inn: d), "modulation.1": .init(out: 4 * d, inn: d),
            "txt_in.in_layer": .init(out: d, inn: c.context), "txt_in.out_layer": .init(out: d, inn: d), "img_in": .init(out: d, inn: c.channels),
            "norm_out.linear": .init(out: d, inn: d), "proj_out": .init(out: c.channels, inn: d)]
        for (i, shape, name) in layerModules() {
            all[name] = .init(out: shape[0], inn: shape[1])
            if name.hasSuffix("gate_up") {
                // [gate | up]: the gate's rows first (`split`'s order in the layer), each half landing on its own rows.
                for (k, half) in ["gate_layer", "proj"].enumerated() {
                    all["transformer_blocks.\(i).img_mlp.\(half)"] = .init(out: hidden, inn: d, product: name, row: k * hidden)
                }
            }
        }
        return all
    }
}
