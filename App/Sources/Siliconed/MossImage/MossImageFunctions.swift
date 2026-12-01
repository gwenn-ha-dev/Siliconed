import CoreAI
import Foundation
import SiliCore

/// **MOSS-Image's DiT in functions of fixed shapes** besides its 42 blocks' steps (`MossImageBlock`, written in Flow;
/// `MossImageTransformer.swift` declares them to the engine and holds the loop): the reference's arithmetic
/// (`pipeline_moss_image.py`, `MossImageDiTProgram`'s notes) written op by op on the engine's blocks, every weight an
/// argument read from the arena.
///
///     time          one row    time = mlp₂(SiLU(mlp₀ sinusoid)); modulation = time · W + b, [6, d]; head, [2, d]
///     gains         one row    the modulation's six rows, a tensor `[1, 1, d]` each: shift, scale, gate of each half
///     embed-image   the image  tokens [HW, 128] · W + b: the stream's image rows
///     embed-text    the palier text [Tp, 4096] · W + b: the text's stream
///     enter         the image  under the guard: embed-image's bf16 rows as the stream (x̂, X), X `[1, rows, 1]`
///     final         the image  RMS(x)·γ · (1 + scale) + shift · W, the velocity [128, h, w]
///
/// The blocks, the 42 and the two text blocks, are Flow steps (`MossImageBlock`).
///
/// **bf16 on the GPU**: the products in bf16 (the published weights as they are, `[in, out]`), every elementwise chain
/// in f32 between them, rounded once to bf16 where a product, a norm or the attention reads it — the reference rounds
/// after every torch operation, and what is judged is the distance to the fp64 witness (the former engine's finding:
/// forcing each rounding cost time and moved the result away from the witness). The RoPE tables stay f32 where the
/// reference rounds them to bf16. **Under the guard of f16** (`guarded`, the GPU's format the engine fixed for the render,
/// `Arithmetic.format`), `gains` writes f16 rows, `embed-text` writes the text's stream (x̂, X) and `final` reads the
/// stream so; the others are these.
enum MossFunctions {
    static let d = 3072, heads = 24, hd = 128, hidden = 8192, timeDim = 256, textDim = 4096, channels = 128
    static let eps = 1e-6
    typealias Argument = (name: String, shape: [Int], element: Aicode.Element)

    // MARK: - The low-rank path (`LoRA.swift`)

    /// Each adapted product's key in the published file, block i's.
    static func key(_ product: String, _ i: Int) -> String {
        "layers.\(i).proj." + ["qkv": "qkv", "o": "o", "up_gate": "ffn_up_gate", "down": "ffn_down"][product]!
    }
    /// The 42 blocks' products a LoRA may adapt, block i's: its argument, its in, its out.
    static func loraProducts(_ i: Int) -> [LoRAProduct] {
        [("qkv", d, 3 * d), ("o", d, d), ("up_gate", d, 2 * hidden), ("down", hidden, d)].map {
            LoRAProduct(name: $0.0, key: key($0.0, i), inn: $0.1, out: $0.2)
        }
    }

    // MARK: - The arguments

    /// The function's arguments in the order it declares them. `rows`: the image's (embed-image, enter, final), the text's
    /// palier (embed-text); `guarded`: `gains`, `embed-text`, `enter` and `final` under the guard (`module`).
    static func arguments(_ f: String, rows: Int, keys: Int, height h: Int = 0, width w: Int = 0, guarded: Bool = false) -> [Argument] {
        let d = Self.d
        switch f {
        case "time":
            return [("t", [1, timeDim], .f32), ("t0", [timeDim, d], .bf16), ("t0_bias", [d], .f32), ("t2", [d, d], .bf16), ("t2_bias", [d], .f32),
                    ("mod", [d, 6 * d], .bf16), ("mod_bias", [6 * d], .f32), ("head", [d, 2 * d], .bf16), ("head_bias", [2 * d], .f32)]
        case "gains":
            return [("modulation", [6, d], .bf16)]
        case "embed-image":
            return [("latent", [channels, h, w], .f32), ("video", [channels, d], .bf16), ("video_bias", [d], .f32)]
        case "embed-text":
            return [("text", [rows, textDim], .f32), ("text_proj", [textDim, d], .bf16), ("text_proj_bias", [d], .f32)]
        case "enter":
            return [("x", [rows, d], .bf16)]
        case "final":
            let x: [Argument] = guarded ? [("x", [1, rows, d], .f16), ("x_factor", [1, rows, 1], .f16)] : [("x", [rows, d], .bf16)]
            return x + [("norm", [d], .f32), ("head", [2, d], .bf16), ("final_linear", [d, channels], .bf16)]
        default: preconditionFailure("no function \(f)")
        }
    }

    // MARK: - The functions

    /// `f` written op by op; `tapped`: the head's norm too (`final_norm_out`, a check's).
    static func module(_ f: String, rows: Int, keys: Int, height h: Int = 0, width w: Int = 0, tapped: Bool = false,
                       guarded: Bool = false) -> Aicode.Module {
        precondition(!guarded || ["gains", "embed-text", "enter", "final"].contains(f), "\(f): no guarded form")
        let arguments = arguments(f, rows: rows, keys: keys, height: h, width: w, guarded: guarded)
        var m = Aicode.Module(arguments: arguments.map { ($0.name, Aicode.tensor($0.shape, $0.element)) })
        let b = m.body
        let names = m.argumentNames
        func a(_ name: String) -> Int { names.firstIndex(of: name)! }
        let d = Self.d
        func f32(_ x: Int) -> Int { b.castUnlessSame(x, to: .f32) }
        func bf16(_ x: Int) -> Int { b.castUnlessSame(x, to: .bf16) }
        /// `x · W` in bf16, `x` rounded once to bf16 first; with a bias, its sum in f32.
        func product(_ x: Int, _ w: String, bias: String? = nil) -> Int {
            let x = bf16(x)
            let n = Aicode.shape(b.types[x]).shape[0], out = Aicode.shape(b.types[a(w)]).shape[1]
            let p = b.matmul(x, a(w), result: Aicode.tensor([n, out], .bf16))
            return bias.map { b.binary(.add, f32(p), a($0)) } ?? p
        }
        /// `RMS(x)` rounded once to x's element as the reference's `y.to(x.dtype)`, times the gain in f32.
        func normed(_ x: Int, _ gain: String, axis: Int) -> Int { b.binary(.mul, f32(b.rmsNorm(x, axes: [axis], eps: eps)), a(gain)) }

        switch (f, guarded) {
        case ("time", _):
            let s = b.silu(product(a("t"), "t0", bias: "t0_bias"))
            let time = bf16(product(s, "t2", bias: "t2_bias"))
            m.outputs = [("time", time), ("modulation", b.reshape(bf16(product(time, "mod", bias: "mod_bias")), [6, d])),
                         ("head", b.reshape(bf16(product(time, "head", bias: "head_bias")), [2, d]))]
        case ("gains", _):
            // The rows as they are (scale without its 1 +, which the steps add in f32), f16 under the guard. MOSS's gates are
            // unbounded (no tanh; 8.75 and 30.5 at σ = 1, the goldens' `shared_modulation`): the steps' update holds them.
            func row(_ i: Int) -> Int {
                let r = b.reshape(b.slice(a("modulation"), axis: 0, start: i, size: 1), [1, 1, d])
                return guarded ? b.cast(r, to: .f16) : r
            }
            m.outputs = zip(MossImageBlock.gains, (0..<6).map(row)).map { ($0, $1) }
        case ("enter", _):
            let (u, factor) = b.ranged16(b.reshape(b.cast(a("x"), to: .f16), [1, rows, d]), under: 14)
            m.outputs = [("y", u), ("y_factor", factor)]
        case ("embed-image", _):
            let tokens = b.transpose(b.reshape(a("latent"), [channels, h * w]), [1, 0])
            m.outputs = [("x", bf16(product(tokens, "video", bias: "video_bias")))]
        case ("embed-text", false):
            m.outputs = [("x", bf16(product(a("text"), "text_proj", bias: "text_proj_bias")))]
        case ("embed-text", true):
            // The bf16 rows as the stream under the guard holds them: under 2¹⁴.
            let (u, factor) = b.ranged16(b.reshape(b.cast(bf16(product(a("text"), "text_proj", bias: "text_proj_bias")), to: .f16), [1, rows, d]), under: 14)
            m.outputs = [("x", u), ("x_factor", factor)]
        case ("final", true):
            // The stream (x̂, X) in f32; then as the file's format.
            let x = b.reshape(b.binary(.mul, f32(a("x")), f32(a("x_factor"))), [rows, d])
            let n = b.binary(.mul, b.rmsNorm(x, axes: [1], eps: eps), a("norm"))
            let head = f32(a("head"))
            let shift = b.slice(head, axis: 0, start: 0, size: 1), scale = b.slice(head, axis: 0, start: 1, size: 1)
            let y = f32(product(b.binary(.add, b.binary(.mul, n, b.scale("add", scale, 1)), shift), "final_linear"))
            m.outputs = [("velocity", b.reshape(b.transpose(y, [1, 0]), [channels, h, w]))]
            if tapped { m.outputs.append(("final_norm_out", bf16(n))) }
        case ("final", false):
            let n = normed(a("x"), "norm", axis: 1)
            let head = f32(a("head"))
            let shift = b.slice(head, axis: 0, start: 0, size: 1), scale = b.slice(head, axis: 0, start: 1, size: 1)
            let y = f32(product(b.binary(.add, b.binary(.mul, n, b.scale("add", scale, 1)), shift), "final_linear"))
            m.outputs = [("velocity", b.reshape(b.transpose(y, [1, 0]), [channels, h, w]))]
            if tapped { m.outputs += [("final_norm_out", bf16(n))] }
        default: preconditionFailure("no function \(f)")
        }
        return m
    }

    // MARK: - The weights

    /// **One of the 42 blocks'**: its steps' products and gains by their file's keys, whose recipes the steps tell the
    /// engine by their use (`Recipe.used`).
    static func layer(_ i: Int) -> [Weights.Entry] {
        let p = "layers.\(i)."
        return [("qkv", "proj.qkv"), ("o", "proj.o"), ("up_gate", "proj.ffn_up_gate"), ("down", "proj.ffn_down")].map { ($0.0, p + $0.1 + ".weight", Recipe.used) }
            + ["norm1", "norm2", "q_norm", "k_norm"].map { ($0, p + $0 + ".weight", Recipe.used) }
    }

    /// **A text block's**, by its steps' names for them, their recipes by their use (`Recipe.used`).
    static func textBlock(_ i: Int) -> [Weights.Entry] {
        let p = "text_embedder.blocks.\(i)."
        var all: [Weights.Entry] = []
        for (name, key) in [("qkv", "qkv"), ("proj", "proj"), ("up", "ffn_up"), ("gate", "ffn_gate"), ("down", "ffn_down")] {
            all.append((name, p + key + ".weight", .used))
            all.append((name + "_bias", p + key + ".bias", .used))
        }
        return all + ["norm1", "norm2", "q_norm", "k_norm"].map { ($0, p + $0 + ".weight", Recipe.used) }
    }

    /// Everything but the blocks, read once and kept: the time path, the embedders, the head.
    static var others: [Weights.Entry] {
        let products: [(String, String, Bool)] = [("t0", "time_embedding.0", true), ("t2", "time_embedding.2", true),
                                                   ("mod", "shared_block_modulation", true), ("head", "video_head_modulation", true),
                                                   ("video", "video_embedder", true), ("text_proj", "text_embedder.proj", true),
                                                   ("final_linear", "final_linear_video", false)]
        var all: [Weights.Entry] = []
        for (name, key, bias) in products {
            all.append((name, key + ".weight", .bfloatTransposed))
            if bias { all.append((name + "_bias", key + ".bias", .float)) }
        }
        all.append(("norm", "final_norm_video.weight", .float))
        return all
    }
}
