import Foundation
import SiliCore

/// **Krea 2's text fusion's functions** (`Krea2Transformer2DModel`, read in `transformer_krea2.py`), each a Core AI
/// function of fixed shapes written op by op, its weights arguments read from the arena, called by `Krea2Fusion`; and the
/// DiT's weights, whose block and edges are written in Flow (`Krea2Block`), its loop `Krea2Session`.
///
///     layerwise   32 tokens   the fusion's first stage: a block whose sequence is one token's 12 taps (batch 32, length 12)
///     projector   32 tokens   the 12 taps summed by their weights, a feature at a time
///     refiner     the palier  the fusion's second stage: a block over the tokens, the keys past them masked
///     txtmlp      the palier  RMS · Linear · GELU · Linear: the stream's text rows
///
/// **bf16 on the GPU**: every value rounded where the reference rounds it — a norm once from f32 with its `1 + w`. The
/// Compact's file keeps these functions' weights in bf16, as the reference (`witness-w8a8`) runs them; once a prompt,
/// their cost is nothing.
///
/// **A LoRA beside a product** (`ranks`, by argument: `LoRA.swift`): `<name>_down` `[in, R]` and `<name>_up` `[R, out]` in
/// bf16, `y + (x · down) · up` on x as the product reads it (`Aicode.Block.lowRank`).
package enum Krea2Functions {
    package static let d = 6144, heads = 48, kvHeads = 12, hd = 128, hidden = 16384, timeDim = 256, patch = 64, eps = 1e-5
    package static let textWidth = 2560, textHeads = 20, textHidden = 6912, taps = 12
    /// A tile of the fusion's first stage, in tokens.
    static let tokens = 32
    package typealias Argument = (name: String, shape: [Int], element: Aicode.Element)

    // MARK: - The arguments

    /// The arguments of `function` in the order it declares them. `rows`: a tile's or the text's palier; `keys`: the
    /// sequence's length the attention reads; `ranks`: the LoRAs' by product (none: the function as it is).
    package static func arguments(_ function: String, rows: Int, keys: Int, ranks: [String: Int] = [:]) -> [Argument] {
        func product(_ name: String, _ inn: Int, _ out: Int) -> [Argument] {
            [(name, [out, inn], .bf16)] + (ranks[name].map { [(name + "_down", [inn, $0], .bf16), (name + "_up", [$0, out], .bf16)] } ?? [])
        }
        switch function {
        case "layerwise", "refiner":
            let w = textWidth
            let block: [Argument] = [("x", [rows, w], .bf16), ("prenorm", [w], .f32)] + product("wq", w, w) + product("wk", w, w)
                + product("wv", w, w) + [("qnorm", [hd], .f32), ("knorm", [hd], .f32)] + product("gate", w, w) + product("wo", w, w)
                + [("postnorm", [w], .f32)] + product("up", w, textHidden) + product("mgate", w, textHidden) + product("down", textHidden, w)
            return function == "refiner" ? block + [("mask", [1, rows], .bf16)] : block
        case "projector":
            return [("x", [taps * rows, textWidth], .bf16), ("projector", [taps], .bf16)]
        case "txtmlp":
            return [("x", [rows, textWidth], .bf16), ("txt_norm", [textWidth], .f32), ("txt1", [d, textWidth], .bf16), ("txt1_bias", [d], .bf16),
                    ("txt3", [d, d], .bf16), ("txt3_bias", [d], .bf16)]
        default: preconditionFailure("krea2: no function \(function)")
        }
    }

    // MARK: - The functions

    /// `function` written op by op. `layerwise`'s rows are its tokens' taps (`taps` · `tokens`), `projector`'s its tokens.
    package static func module(_ function: String, rows: Int, keys: Int, ranks: [String: Int] = [:]) -> Aicode.Module {
        let arguments = arguments(function, rows: rows, keys: keys, ranks: ranks)
        var m = Aicode.Module(arguments: arguments.map { ($0.name, Aicode.tensor($0.shape, $0.element)) })
        let b = m.body
        let names = m.argumentNames
        func a(_ name: String) -> Int { names.firstIndex(of: name)! }
        func shape(_ v: Int) -> [Int] { Aicode.shape(b.types[v]).shape }

        /// `x · Wᵀ`, bf16, x `[rows, in]`, W `[out, in]` as the file lays it (`Recipe.bfloat16`), its LoRA beside.
        func mm(_ x: Int, _ w: String) -> Int {
            let y = b.matmul(x, b.transpose(a(w), [1, 0]), result: Aicode.tensor([shape(x)[0], shape(a(w))[0]], .bf16))
            return ranks[w] == nil ? y : b.lowRank(y, x, down: a(w + "_down"), up: a(w + "_up"))
        }
        func linear(_ x: Int, _ w: String) -> Int { b.binary(.add, mm(x, w), a(w + "_bias")) }
        /// `Krea2RMSNorm`: f32 statistics, `1 + w` in f32, the result f32 (its caller rounds it once).
        func normed(_ x: Int, _ gain: String, axis: Int) -> Int {
            b.timesOnePlus(b.rmsNorm(b.castUnlessSame(x, to: .f32), axes: [axis], eps: eps), a(gain))
        }
        func bf16(_ x: Int) -> Int { b.castUnlessSame(x, to: .bf16) }

        switch function {
        case "layerwise", "refiner":
            // A block of the fusion, no modulation, no RoPE: `layerwise` over one token's 12 taps (batch `rows / 12`,
            // length 12), `refiner` over the tokens (batch 1), the keys past them masked.
            let n = rows, (batch, length) = function == "layerwise" ? (rows / taps, taps) : (1, rows)
            let h = bf16(normed(a("x"), "prenorm", axis: 1))
            func split(_ t: Int) -> Int { b.reshape(t, [n, textHeads, hd]) }
            func layout(_ t: Int) -> Int { b.transpose(b.reshape(t, [batch, length, textHeads, hd]), [0, 2, 1, 3]) }
            let q = layout(bf16(normed(split(mm(h, "wq")), "qnorm", axis: 2))), k = layout(bf16(normed(split(mm(h, "wk")), "knorm", axis: 2)))
            let v = layout(mm(h, "wv"))
            let o = b.attention([q, k, v] + (function == "refiner" ? [a("mask")] : []), scale: 1 / Double(hd).squareRoot(), symbol: "sdpa_text")
            let rowsFirst = b.reshape(b.transpose(o, [0, 2, 1, 3]), [n, textWidth])
            let x1 = b.binary(.add, a("x"), mm(b.binary(.mul, rowsFirst, b.sigmoid(mm(h, "gate"))), "wo"))
            let f = bf16(normed(x1, "postnorm", axis: 1))
            m.outputs = [("y", b.binary(.add, x1, mm(b.binary(.mul, b.silu(mm(f, "mgate")), mm(f, "up")), "down")))]

        case "projector":
            // `permute(0, 1, 3, 2)` then `Linear(12, 1)`: each feature a sum over the taps, in f32, rounded once.
            let x = b.cast(b.reshape(a("x"), [rows, taps, textWidth]), to: .f32), w = b.reshape(b.cast(a("projector"), to: .f32), [1, taps, 1])
            m.outputs = [("y", bf16(b.reshape(b.sum(b.binary(.mul, x, w), axes: [1]), [rows, textWidth])))]

        case "txtmlp":
            let n = bf16(normed(a("x"), "txt_norm", axis: 1))
            m.outputs = [("y", linear(b.gelu(linear(n, "txt1"), tanh: true), "txt3"))]

        default: preconditionFailure("krea2: no function \(function)")
        }
        return m
    }

    // MARK: - The weights

    /// **A transformer block's**: (argument, key, recipe), `blocks.<i>.` its prefix. Its steps' products and norms by their
    /// file's keys, whose recipes the steps tell the engine by their use (`Recipe.used`: the products on the Compact's codes
    /// or in the GPU's format, the norms in f32 as the file holds them in its format, `_keep_in_fp32_modules`), and the
    /// table its modulation's edge reads.
    static func block(_ prefix: String) -> [Weights.Entry] {
        products.map { ($0.0, prefix + $0.1 + ".weight", Recipe.used) } + norms(prefix, .used) + [("mod", prefix + "mod.lin", .used)]
    }

    /// An asset's name for the LoRAs' ranks of its function: none, nothing.
    package static func named(_ ranks: [String: Int]) -> String {
        ranks.isEmpty ? "" : "-lora" + ranks.sorted { $0.key < $1.key }.map { "-\($0.key)\($0.value)" }.joined()
    }

    /// A block's products: (argument, module), the module as the file and a LoRA name it.
    static let products = [("wq", "attn.wq"), ("wk", "attn.wk"), ("wv", "attn.wv"), ("gate", "attn.gate"), ("wo", "attn.wo"),
                           ("up", "mlp.up"), ("mgate", "mlp.gate"), ("down", "mlp.down")]

    /// **The edges' products a LoRA reaches** (`Krea2Block.edges`), by the edge computing each: the timestep's three, the
    /// final layer's. Their factors in the GPU's element, as a block's.
    static let edgeProducts: [(function: String, products: [LoRAProduct])] = {
        let shapes = Krea2Transformer.products()
        func p(_ name: String, _ key: String) -> LoRAProduct { LoRAProduct(name: name, key: key, inn: shapes[key]!.inn, out: shapes[key]!.out) }
        return [("timestep", [p("tmlp0", "tmlp.0"), p("tmlp2", "tmlp.2"), p("tproj", "tproj.1")]), ("final", [p("last_linear", "last.linear")])]
    }()

    /// A block of the text fusion, `txtfusion.layerwise_blocks.<i>.` or `txtfusion.refiner_blocks.<i>.`: bf16 in both files.
    static func fusionBlock(_ prefix: String) -> [Weights.Entry] {
        ["wq", "wk", "wv", "gate", "wo"].map { ($0, prefix + "attn.\($0).weight", Recipe.bfloat16(joined: [])) }
            + [("up", prefix + "mlp.up.weight", .bfloat16(joined: [])), ("mgate", prefix + "mlp.gate.weight", .bfloat16(joined: [])),
               ("down", prefix + "mlp.down.weight", .bfloat16(joined: []))] + norms(prefix)
    }

    static func norms(_ prefix: String, _ recipe: Recipe = .float) -> [Weights.Entry] {
        [("prenorm", prefix + "prenorm.scale", recipe), ("postnorm", prefix + "postnorm.scale", recipe),
         ("qnorm", prefix + "attn.qknorm.qnorm.scale", recipe), ("knorm", prefix + "attn.qknorm.knorm.scale", recipe)]
    }

    /// The DiT's other weights, resident: the timestep's, the embedding's, the final layer's, by their file's keys, whose
    /// recipes the edges tell the engine by their use (`Recipe.used`).
    static let others: [Weights.Entry] = [
        ("tmlp0", "tmlp.0.weight"), ("tmlp0_bias", "tmlp.0.bias"), ("tmlp2", "tmlp.2.weight"), ("tmlp2_bias", "tmlp.2.bias"),
        ("tproj", "tproj.1.weight"), ("tproj_bias", "tproj.1.bias"), ("first", "first.weight"), ("first_bias", "first.bias"),
        ("last_mod", "last.modulation.lin"), ("last_norm", "last.norm.scale"), ("last_linear", "last.linear.weight"),
        ("last_linear_bias", "last.linear.bias")].map { ($0.0, $0.1, Recipe.used) }

    /// The fusion's besides its blocks: the projector, `txtmlp`.
    static let fusionOthers: [Weights.Entry] = [
        ("projector", "txtfusion.projector.weight", .bfloat16(joined: [])), ("txt_norm", "txtmlp.0.scale", .float),
        ("txt1", "txtmlp.1.weight", .bfloat16(joined: [])), ("txt1_bias", "txtmlp.1.bias", .bfloat16(joined: [])),
        ("txt3", "txtmlp.3.weight", .bfloat16(joined: [])), ("txt3_bias", "txtmlp.3.bias", .bfloat16(joined: []))]
}
