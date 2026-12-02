import CoreAI
import Foundation
import SiliCore

/// **Qwen-Image-2.1's DiT in functions at fixed shapes** besides its 32 layers' steps (`QwenImage21Block`, written in
/// Flow; `QwenImage21Loop` declares them to the engine and holds the loop), every weight an argument read from the arena:
///
///     timestep        one row, f32   temb = linear_2(SiLU(linear_1 t_freq)); m = modulation(SiLU temb) as the rows
///                                    1 + s₁, tanh g₁, 1 + s₂, tanh g₂ (`mod`, in the layers' element); final_scale =
///                                    1 + norm_out(SiLU temb)
///     embed-prefix    the prefix     text rows: txt_in (zero-centred RMS · Linear · GELU tanh · Linear); reference
///                                    rows: img_in — each row one or the other (`which`), the stream
///     embed-target    the target     img_in on its tokens, the stream
///     final           the target     LN(x) · final_scale · proj_out
///
/// They compute in f32 whatever the layers' format, their weights widened from the file's bf16 (exact): their cost is
/// nothing beside the layers', and one arithmetic for them is one less to judge. **The stream** they write and read is
/// the layers': bf16 rows in the file's format; under the guard of f16 (`guarded`: the GPU's format the engine fixed for
/// the render, `Arithmetic.format`), the rows x̂ in f16 beside their factors.
///
/// **Under a LoRA** (`LoRAStack`), a product outside the layers reads its factors in f32 beside its weight
/// (`Aicode.Block.lowRank`), at the function's ranks (`Ranks`: the largest rank landing on its product); the layers'
/// products read theirs as the steps do (`Aicode.Flow.product`: `<layer>.<product>_down`, `_up`, in the layers' element).
package enum QwenImage21Functions {
    static let c = QwenImage21DiT.Config.published
    static var d: Int { c.dim }
    static var heads: Int { c.heads }
    static var hd: Int { c.headDim }

    typealias Argument = (name: String, shape: [Int], element: Aicode.Element)
    /// The rank of each adapted product's factors, by its argument's name (`ranks(_:)`); none: no LoRA.
    package typealias Ranks = [String: Int]

    // MARK: - The LoRAs

    /// The products outside the layers: (argument, module, in, out).
    static let outerProducts: [(String, String, Int, Int)] = [
        ("linear_1", "time_text_embed.timestep_embedder.linear_1", c.timeDim, c.dim), ("linear_2", "time_text_embed.timestep_embedder.linear_2", c.dim, c.dim),
        ("modulation", "modulation.1", c.dim, 4 * c.dim), ("norm_out", "norm_out.linear", c.dim, c.dim),
        ("txt_in1", "txt_in.in_layer", c.context, c.dim), ("txt_in2", "txt_in.out_layer", c.dim, c.dim),
        ("img_in", "img_in", c.channels, c.dim), ("proj_out", "proj_out", c.dim, c.channels)]

    /// The products edge `f` computes (its arguments, in order).
    static func adapted(_ f: String) -> [String] {
        switch f {
        case "timestep": return ["linear_1", "linear_2", "modulation", "norm_out"]
        case "embed-prefix": return ["txt_in1", "txt_in2", "img_in"]
        case "embed-target": return ["img_in"]
        case "final": return ["proj_out"]
        default: return []
        }
    }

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

    /// The factors' arguments of edge `f`'s adapted products, `[in, R]` and `[R, out]` in f32.
    static func factors(_ f: String, ranks: Ranks) -> [Argument] {
        let outer = outerLoRA()
        return adapted(f).flatMap { name -> [Argument] in
            guard let r = ranks[name], r > 0, let p = outer.first(where: { $0.name == name }) else { return [] }
            return [(name + "_down", [p.inn, r], .f32), (name + "_up", [r, p.out], .f32)]
        }
    }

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

    /// Everything else, in f32 whatever the layers' format.
    static func others() -> [Weights.Entry] {
        [("linear_1", "time_text_embed.timestep_embedder.linear_1.weight", .floatTransposed),
         ("linear_2", "time_text_embed.timestep_embedder.linear_2.weight", .floatTransposed),
         ("modulation", "modulation.1.weight", .floatTransposed), ("norm_out", "norm_out.linear.weight", .floatTransposed),
         ("txt_norm", "txt_in.text_norm.weight", .float), ("txt_in1", "txt_in.in_layer.weight", .floatTransposed),
         ("txt_in2", "txt_in.out_layer.weight", .floatTransposed), ("img_in", "img_in.weight", .floatTransposed),
         ("proj_out", "proj_out.weight", .floatTransposed)]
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

    // MARK: - The edges

    /// The edges' names.
    static let edges = ["timestep", "embed-prefix", "embed-target", "final"]
    /// A row of `mod`, `[4, gainRow]` in the layers' element (bf16 or f16, two bytes either way): each starts a page of
    /// its own, the prefix's pass reading one row each (`Layout.pageRow`).
    static let gainRow = Layout.pageRow(QwenImage21Functions.d, .float16)
    static var gainBytes: Int { gainRow * 2 }

    /// Edge `f`'s arguments in the order it declares them. `rows`: the prefix's or the target's keys (one for the
    /// timestep); `guarded`: the stream under the guard of f16.
    static func arguments(_ f: String, guarded: Bool, rows: Int, ranks: Ranks = [:]) -> [Argument] {
        own(f, guarded: guarded, rows: rows) + factors(f, ranks: ranks)
    }

    private static func own(_ f: String, guarded: Bool, rows: Int) -> [Argument] {
        let d = Self.d
        func stream(_ name: String) -> [Argument] {
            guarded ? [(name, [rows, d], .f16), (name + "_factor", [1, rows], .f16)] : [(name, [rows, d], .bf16)]
        }
        switch f {
        case "timestep":
            return [("t_freq", [1, c.timeDim], .f32), ("linear_1", [c.timeDim, d], .f32), ("linear_2", [d, d], .f32),
                    ("modulation", [d, 4 * d], .f32), ("norm_out", [d, d], .f32)]
        case "embed-prefix":
            return [("text", [rows, c.context], .f32), ("references", [rows, c.channels], .f32), ("which", [1, rows], .f32),
                    ("txt_norm", [c.context], .f32), ("txt_in1", [c.context, d], .f32), ("txt_in2", [d, d], .f32), ("img_in", [c.channels, d], .f32)]
        case "embed-target":
            return [("tokens", [rows, c.channels], .f32), ("img_in", [c.channels, d], .f32)]
        case "final":
            return stream("x") + [("final_scale", [1, d], .f32), ("proj_out", [d, c.channels], .f32)]
        default:
            preconditionFailure("\(f): no edge of Qwen-Image-2.1's DiT")
        }
    }

    /// **Edge `f`**, in f32. `tapped`: `final` also gives `normed`, the head's norm, which only the check reads (a render
    /// left it in P, `[targetKeys, d]` in f32 written at every step).
    static func module(_ f: String, guarded: Bool, rows: Int, ranks: Ranks = [:], tapped: Bool = false) -> Aicode.Module {
        let arguments = arguments(f, guarded: guarded, rows: rows, ranks: ranks)
        var m = Aicode.Module(arguments: arguments.map { ($0.name, Aicode.tensor($0.shape, $0.element)) })
        let b = m.body
        let names = m.argumentNames
        func a(_ name: String) -> Int { names.firstIndex(of: name)! }
        let (d, eps) = (Self.d, c.eps)
        /// The product `w` on `x` in f32, with its LoRA's change when one adapts it.
        func f32(_ x: Int, _ w: String) -> Int {
            let y = b.matmul(x, a(w), result: Aicode.tensor([Aicode.shape(b.types[x]).shape[0], Aicode.shape(b.types[a(w)]).shape[1]], .f32))
            return (ranks[w] ?? 0) > 0 ? b.lowRank(y, x, down: a(w + "_down"), up: a(w + "_up")) : y
        }
        /// The stream's true values in f32.
        func trueStream() -> Int {
            guarded ? b.binary(.mul, b.cast(a("x"), to: .f32), b.reshape(b.cast(a("x_factor"), to: .f32), [rows, 1])) : b.cast(a("x"), to: .f32)
        }
        /// The stream from its true values in f32: bf16 rows; under the guard, x̂ in f16 under its factor, within
        /// [2⁻¹³, 2¹⁵] as `ranged16` keeps it (a row under 2, a padding row of zeros, then lies under 2¹³).
        func streamOut(_ x: Int) -> [(String, Int)] {
            guard guarded else { return [("x", b.cast(x, to: .bf16))] }
            let sf = b.scale("minimum", b.scale("maximum", b.ranged(x, under: b.stream).factor, 0x1p-13), 0x1p15)
            return [("x", b.cast(b.binary(.divide, x, sf), to: .f16)), ("x_factor", b.reshape(b.cast(sf, to: .f16), [1, rows]))]
        }

        switch f {
        case "timestep":
            let temb = f32(b.silu(f32(a("t_freq"), "linear_1")), "linear_2")
            let s = b.silu(temb)
            let m4 = b.reshape(f32(s, "modulation"), [4, d])
            func quarter(_ k: Int) -> Int { b.slice(m4, axis: 0, start: k, size: 1) }
            let one = b.scalar(1, .f32)
            let rows = b.concat([b.binary(.add, one, quarter(0)), b.tanh(quarter(1)), b.binary(.add, one, quarter(2)), b.tanh(quarter(3))], axis: 0)
            m.outputs = [("temb", temb), ("modulation", b.reshape(m4, [1, 4 * d])),
                         ("mod", b.zeroPadded(b.cast(rows, to: guarded ? .f16 : .bf16), to: [4, gainRow])),
                         ("final_scale", b.binary(.add, one, f32(s, "norm_out")))]
        case "embed-prefix":
            // txt_in: the zero-centred RMSNorm in f32 (`x · rrms · (1 + w)`), Linear, GELU tanh, Linear.
            let n = b.binary(.mul, b.rmsNorm(a("text"), axes: [1], eps: eps), b.scale("add", a("txt_norm"), 1))
            let u = f32(n, "txt_in1")
            let inner = b.scale("mul", b.binary(.add, u, b.scale("mul", b.binary(.mul, b.binary(.mul, u, u), u), 0.044715)), (2 / Double.pi).squareRoot())
            let gelu = b.binary(.mul, b.scale("mul", u, 0.5), b.scale("add", b.tanh(inner), 1))
            let text = f32(gelu, "txt_in2"), image = f32(a("references"), "img_in")
            let which = b.reshape(a("which"), [rows, 1])
            let x = b.binary(.add, b.binary(.mul, which, text), b.binary(.mul, b.scale("sub", which, 1, scalarFirst: true), image))
            m.outputs = streamOut(x)
        case "embed-target":
            m.outputs = streamOut(f32(a("tokens"), "img_in"))
        default:
            let n = b.binary(.mul, b.layerNorm(trueStream(), axes: [1], epsilon: b.scalar(eps, .f32)), a("final_scale"))
            m.outputs = [("velocity", f32(n, "proj_out"))] + (tapped ? [("normed", n)] : [])
        }
        return m
    }
}
