import Foundation
import SiliCore

/// **Krea 2's functions** (`Krea2Transformer2DModel`, read in `transformer_krea2.py`) besides its block's steps
/// (`Krea2Block`, written in Flow), each a Core AI function of fixed shapes written op by op, its weights arguments read
/// from the arena; the loop that calls them is `Krea2Session`, the text fusion's `Krea2Fusion`.
///
///     timestep    one row     temb = tmlp₂(GELU(tmlp₀ t_freq)), temb_mod = tproj(GELU(temb)) `[6, d]`
///     embed       the image   first · patches + b: the stream's image rows
///     modulation  one row     a block's temb_mod + mod.lin: its six rows, 1 + scale, shift, gate, `[1, 1, d]` each
///     final       the image   (1 + scale) · RMS(x) + shift, last · + b: the velocity's patches
///     layerwise   32 tokens   the fusion's first stage: a block whose sequence is one token's 12 taps (batch 32, length 12)
///     projector   32 tokens   the 12 taps summed by their weights, a feature at a time
///     refiner     the palier  the fusion's second stage: a block over the tokens, the keys past them masked
///     txtmlp      the palier  RMS · Linear · GELU · Linear: the stream's text rows
///
/// **bf16 on the GPU**: every value rounded where the reference rounds it — a norm once from f32 with its `1 + w`. The
/// Compact's file keeps these functions' weights in bf16, as the reference (`witness-w8a8`) runs them; once a step or once
/// a prompt, their cost is nothing. **Under the guard of f16** (`guarded`, the GPU's format the engine fixed for the
/// render, `Arithmetic.format`), the edges that meet the stream read or write it as the guard holds it, (x̂, X), X f16
/// `[1, rows, 1]` (`embed`, `final`), and the modulation's rows are f16; the timestep and the fusion stay these.
///
/// **A LoRA beside a product** (`ranks`, by argument: `LoRA.swift`): `<name>_down` `[in, R]` and `<name>_up` `[R, out]` in
/// bf16, `y + (x · down) · up` on x as the product reads it (`Aicode.Block.lowRank`) — a block's, the fusion's, the
/// timestep's and the final layer's (`edgeProducts`).
///
/// What a port by analogy would miss: **the modulation is shared** — `temb_mod` once an evaluation, each block adding its
/// own table `mod.lin` `[6 · d]` (bf16 + bf16, as the reference sums them).
package enum Krea2Functions {
    package static let d = 6144, heads = 48, kvHeads = 12, hd = 128, hidden = 16384, timeDim = 256, patch = 64, eps = 1e-5
    package static let textWidth = 2560, textHeads = 20, textHidden = 6912, taps = 12
    /// A tile of the fusion's first stage, in tokens.
    static let tokens = 32
    package typealias Argument = (name: String, shape: [Int], element: Aicode.Element)

    // MARK: - The arguments

    /// The arguments of `function` in the order it declares them. `rows`: a tile's, the image's, the text's palier; `keys`:
    /// the sequence's length the attention reads; `ranks`: the LoRAs' by product (none: the function as it is); `guarded`:
    /// the edges' under the guard (`module`).
    package static func arguments(_ function: String, rows: Int, keys: Int, ranks: [String: Int] = [:], guarded: Bool = false) -> [Argument] {
        func product(_ name: String, _ inn: Int, _ out: Int) -> [Argument] {
            [(name, [out, inn], .bf16)] + (ranks[name].map { [(name + "_down", [inn, $0], .bf16), (name + "_up", [$0, out], .bf16)] } ?? [])
        }
        let x: [Argument] = guarded ? [("x", [1, rows, d], .f16), ("x_factor", [1, rows, 1], .f16)] : [("x", [rows, d], .bf16)]
        switch function {
        case "timestep":
            return [("t_freq", [1, timeDim], .f32)] + product("tmlp0", timeDim, d) + [("tmlp0_bias", [d], .bf16)]
                + product("tmlp2", d, d) + [("tmlp2_bias", [d], .bf16)] + product("tproj", d, 6 * d) + [("tproj_bias", [6 * d], .bf16)]
        case "embed":
            return [("patches", [rows, patch], .f32), ("first", [d, patch], .bf16), ("first_bias", [d], .bf16)]
        case "final":
            return x + [("temb", [1, d], .bf16), ("last_mod", [2, d], .bf16), ("last_norm", [d], .f32)]
                + product("last_linear", d, patch) + [("last_linear_bias", [patch], .bf16)]
        case "modulation":
            return [("temb_mod", [6, d], .bf16), ("mod", [6, d], .bf16)]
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
    /// `guarded`: `embed`, `final` and `modulation` as the stream and the steps under the guard of f16 read them.
    package static func module(_ function: String, rows: Int, keys: Int, ranks: [String: Int] = [:], guarded: Bool = false) -> Aicode.Module {
        precondition(!guarded || ["embed", "final", "modulation"].contains(function), "krea2: \(function) has no guarded form")
        let arguments = arguments(function, rows: rows, keys: keys, ranks: ranks, guarded: guarded)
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
            b.binary(.mul, b.rmsNorm(b.castUnlessSame(x, to: .f32), axes: [axis], eps: eps), b.scale("add", a(gain), 1))
        }
        func bf16(_ x: Int) -> Int { b.castUnlessSame(x, to: .bf16) }

        switch (function, guarded) {
        case ("timestep", _):
            let temb = linear(b.gelu(linear(bf16(a("t_freq")), "tmlp0"), tanh: true), "tmlp2")
            m.outputs = [("temb", temb), ("temb_mod", b.reshape(linear(b.gelu(temb, tanh: true), "tproj"), [6, d]))]

        case ("embed", false):
            m.outputs = [("x", linear(bf16(a("patches")), "first"))]

        case ("embed", true):
            // `first` in bf16 as the file's format, the stream then held as the guard holds it: under 2¹⁴.
            let (u, f) = b.ranged16(b.reshape(b.cast(linear(bf16(a("patches")), "first"), to: .f16), [1, rows, d]), under: 14)
            m.outputs = [("x", u), ("x_factor", f)]

        case ("modulation", false):
            // The six rows of `temb_mod + mod.lin` in bf16 (the reference's sum), 1 + scale in bf16 as the reference adds it.
            let parts = b.binary(.add, a("temb_mod"), a("mod"))
            func row(_ i: Int, plusOne: Bool) -> Int {
                let p = b.reshape(b.slice(parts, axis: 0, start: i, size: 1), [1, 1, d])
                return plusOne ? b.scale("add", p, 1) : p
            }
            m.outputs = zip(Krea2Block.gains, (0..<6).map { row($0, plusOne: $0 % 3 == 0) }).map { ($0, $1) }

        case ("modulation", true):
            // In f32, then f16 once: what the steps under the guard read.
            let parts = b.cast(b.binary(.add, a("temb_mod"), a("mod")), to: .f32)
            func row(_ i: Int, plusOne: Bool) -> Int {
                let p = b.reshape(b.slice(parts, axis: 0, start: i, size: 1), [1, 1, d])
                return b.cast(plusOne ? b.scale("add", p, 1) : p, to: .f16)
            }
            m.outputs = zip(Krea2Block.gains, (0..<6).map { row($0, plusOne: $0 % 3 == 0) }).map { ($0, $1) }

        case ("final", true):
            // The stream (x̂, X) read in f32, eps over X² (`epsilon`); then as the file's format, its LoRA beside.
            let wide = b.cast(b.reshape(a("x"), [rows, d]), to: .f32), f = b.cast(b.reshape(a("x_factor"), [rows, 1]), to: .f32)
            let n = b.binary(.mul, b.rmsNorm(wide, axes: [1], epsilon: b.epsilon(f, eps)), b.scale("add", a("last_norm"), 1))
            let mod = b.binary(.add, a("last_mod"), a("temb"))
            let scale = b.slice(mod, axis: 0, start: 0, size: 1), shift = b.slice(mod, axis: 0, start: 1, size: 1)
            let y = linear(b.binary(.add, b.binary(.mul, b.scale("add", scale, 1), bf16(n)), shift), "last_linear")
            m.outputs = [("velocity", b.cast(y, to: .f32))]

        case ("final", false):
            let mod = b.binary(.add, a("last_mod"), a("temb"))
            let scale = b.slice(mod, axis: 0, start: 0, size: 1), shift = b.slice(mod, axis: 0, start: 1, size: 1)
            let n = bf16(normed(a("x"), "last_norm", axis: 1))
            let y = linear(b.binary(.add, b.binary(.mul, b.scale("add", scale, 1), n), shift), "last_linear")
            m.outputs = [("velocity", b.cast(y, to: .f32))]

        case ("layerwise", _), ("refiner", _):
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

        case ("projector", _):
            // `permute(0, 1, 3, 2)` then `Linear(12, 1)`: each feature a sum over the taps, in f32, rounded once.
            let x = b.cast(b.reshape(a("x"), [rows, taps, textWidth]), to: .f32), w = b.reshape(b.cast(a("projector"), to: .f32), [1, taps, 1])
            m.outputs = [("y", bf16(b.reshape(b.sum(b.binary(.mul, x, w), axes: [1]), [rows, textWidth])))]

        case ("txtmlp", _):
            let n = bf16(normed(a("x"), "txt_norm", axis: 1))
            m.outputs = [("y", linear(b.gelu(linear(n, "txt1"), tanh: true), "txt3"))]

        default: preconditionFailure("krea2: no function \(function)")
        }
        return m
    }

    // MARK: - The weights

    /// **A transformer block's**: (argument, key, recipe), `blocks.<i>.` its prefix. Its steps' products and norms by their
    /// file's keys, whose recipes the steps tell the engine by their use (`Recipe.used`: the products on the Compact's codes
    /// or in the GPU's format, the norms in f32 as the file holds them in its format, `_keep_in_fp32_modules`); the table
    /// its modulation's edge reads, bf16 in both files.
    static func block(_ prefix: String) -> [Weights.Entry] {
        products.map { ($0.0, prefix + $0.1 + ".weight", Recipe.used) } + norms(prefix, .used) + [("mod", prefix + "mod.lin", .bfloat16(joined: []))]
    }

    /// An asset's name for the LoRAs' ranks of its function: none, nothing.
    package static func named(_ ranks: [String: Int]) -> String {
        ranks.isEmpty ? "" : "-lora" + ranks.sorted { $0.key < $1.key }.map { "-\($0.key)\($0.value)" }.joined()
    }

    /// A block's products: (argument, module), the module as the file and a LoRA name it.
    static let products = [("wq", "attn.wq"), ("wk", "attn.wk"), ("wv", "attn.wv"), ("gate", "attn.gate"), ("wo", "attn.wo"),
                           ("up", "mlp.up"), ("mgate", "mlp.gate"), ("down", "mlp.down")]

    /// **The edges' products a LoRA reaches** (`Krea2Transformer.edges`), by the function computing each: the timestep's
    /// three, the final layer's. Their factors bf16 in both forms: the Compact computes these in bf16 too.
    static let edgeProducts: [(function: String, products: [LoRAProduct])] = {
        let shapes = Krea2Transformer.products()
        func p(_ name: String, _ key: String) -> LoRAProduct { LoRAProduct(name: name, key: key, inn: shapes[key]!.inn, out: shapes[key]!.out) }
        return [("timestep", [p("tmlp0", "tmlp.0"), p("tmlp2", "tmlp.2"), p("tproj", "tproj.1")]), ("final", [p("last_linear", "last.linear")])]
    }()

    /// The ranks of what edge `function` computes.
    static func edgeRanks(_ function: String, _ ranks: [String: Int]) -> [String: Int] {
        let own = Set((edgeProducts.first { $0.function == function }?.products ?? []).map(\.name))
        return ranks.filter { own.contains($0.key) }
    }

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

    /// The DiT's other weights, read once an evaluation's arena: the timestep's, the embedding's, the final layer's.
    static let others: [Weights.Entry] = [
        ("tmlp0", "tmlp.0.weight", .bfloat16(joined: [])), ("tmlp0_bias", "tmlp.0.bias", .bfloat16(joined: [])),
        ("tmlp2", "tmlp.2.weight", .bfloat16(joined: [])), ("tmlp2_bias", "tmlp.2.bias", .bfloat16(joined: [])),
        ("tproj", "tproj.1.weight", .bfloat16(joined: [])), ("tproj_bias", "tproj.1.bias", .bfloat16(joined: [])),
        ("first", "first.weight", .bfloat16(joined: [])), ("first_bias", "first.bias", .bfloat16(joined: [])),
        ("last_mod", "last.modulation.lin", .bfloat16(joined: [])), ("last_norm", "last.norm.scale", .float),
        ("last_linear", "last.linear.weight", .bfloat16(joined: [])), ("last_linear_bias", "last.linear.bias", .bfloat16(joined: []))]

    /// The fusion's besides its blocks: the projector, `txtmlp`.
    static let fusionOthers: [Weights.Entry] = [
        ("projector", "txtfusion.projector.weight", .bfloat16(joined: [])), ("txt_norm", "txtmlp.0.scale", .float),
        ("txt1", "txtmlp.1.weight", .bfloat16(joined: [])), ("txt1_bias", "txtmlp.1.bias", .bfloat16(joined: [])),
        ("txt3", "txtmlp.3.weight", .bfloat16(joined: [])), ("txt3_bias", "txtmlp.3.bias", .bfloat16(joined: []))]
}
