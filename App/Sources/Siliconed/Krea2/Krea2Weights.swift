import Foundation
import SiliCore

/// **Krea 2's DiT, what it reads**: its weights by their file's keys, whose recipes its block and its edges tell
/// (`Krea2Block`), and the edges' products a LoRA reaches.
extension Krea2Session {
    /// **A transformer block's**: (argument, key, recipe), `blocks.<i>.` its prefix. Its steps' products and norms by their
    /// file's keys, whose recipes the steps tell the engine by their use (`Recipe.used`: the products on the Compact's codes
    /// or in the GPU's format, the norms in f32 as the file holds them in its format, `_keep_in_fp32_modules`), and the
    /// table its modulation's edge reads.
    static func weights(_ prefix: String) -> [Weights.Entry] {
        Krea2Block.products.map { ($0.0, prefix + $0.1 + ".weight", Recipe.used) } + Krea2Block.norms(prefix, .used) + [("mod", prefix + "mod.lin", .used)]
    }

    /// **The edges' products a LoRA reaches** (`Krea2Block.edges`), by the edge computing each: the timestep's three, the
    /// embedding's, the final layer's. Their factors in the GPU's element, as a block's.
    static let edgeProducts: [(function: String, products: [LoRAProduct])] = {
        let shapes = Krea2Transformer.products()
        func p(_ name: String, _ key: String) -> LoRAProduct { LoRAProduct(name: name, key: key, inn: shapes[key]!.inn, out: shapes[key]!.out) }
        return [("timestep", [p("tmlp0", "tmlp.0"), p("tmlp2", "tmlp.2"), p("tproj", "tproj.1")]), ("embed", [p("first", "first")]),
                ("final", [p("last_linear", "last.linear")])]
    }()

    /// The DiT's other weights, resident: the timestep's, the embedding's, the final layer's, by their file's keys, whose
    /// recipes the edges tell the engine by their use (`Recipe.used`).
    static let others: [Weights.Entry] = [
        ("tmlp0", "tmlp.0.weight"), ("tmlp0_bias", "tmlp.0.bias"), ("tmlp2", "tmlp.2.weight"), ("tmlp2_bias", "tmlp.2.bias"),
        ("tproj", "tproj.1.weight"), ("tproj_bias", "tproj.1.bias"), ("first", "first.weight"), ("first_bias", "first.bias"),
        ("last_mod", "last.modulation.lin"), ("last_norm", "last.norm.scale"), ("last_linear", "last.linear.weight"),
        ("last_linear_bias", "last.linear.bias")].map { ($0.0, $0.1, Recipe.used) }
}
