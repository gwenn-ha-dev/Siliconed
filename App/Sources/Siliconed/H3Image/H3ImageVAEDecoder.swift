import CoreAI
import Foundation
import Metal
import SiliCore

/// **MiniMax-H3-Image's VAE decoder, tiled as published**: the DiT's latent to the picture, as diffusers 0.43 runs
/// `AutoencoderKLMiniMaxH3Image._decode` and the pipeline's decode step around it (`autoencoder_kl_minimax_h3_image.py`,
/// `modular_pipelines/minimax_h3_image/decoders.py`).
///
///     latent [24, h, w] ─ · std + mean ─ post_quant_conv (1×1) ─ tiles of 16 × 16 (256 px, overlap ≥ 64 px)
///     tile:  proj_in (24 → 1024) ─ [256 patches | 4 registers | 1 zero] ─ block ×24 ─ LayerNorm ─ proj_out (1024 → 3·16·16)
///     block: x₁ = x + s₁ ⊙ o(sdpa(rope(RMS_head(q)), rope(RMS_head(k)), v))      q k v = RMS(x) γ₁ · Wqkv + b
///            y  = x₁ + s₂ ⊙ w₂(SiLU(g) ⊙ u)                                      [g; u] = RMS(x₁) γ₂ · w₁ + b
///     the tiles blended linearly where they overlap ─ · pixel_std + pixel_mean ─ clamp [0, 1]
///
/// The tiling is the picture (the class's docstring: "the released images are the blended-tile ones"): every tile is
/// 16 × 16 latents, its RoPE relative to the tile, so one shape serves every tile of every size. The tiles go through
/// the engine's `Layers` by fixed batches of `batch` (a palier of `batch · 261` rows, the last batch's empty slots
/// computed and not read): one compilation for every format, the blocks' 808 MB of bf16 weights kept where B holds
/// them, else through the ring.
///
/// What a port by analogy would miss:
///   - **The publisher's file keeps the original keys** (`MiniMaxH3ImageVAE`): `to_qkv` laid head by head `[q k v]`,
///     `ff.w1` as `[gate; up]`, `x_embedder` for `proj_in`; `decoder.mask_token` is never read (diffusers' converter,
///     `convert_video_vae_key`).
///   - **The appended token is zeros**, not `proj_in` of zeros: the registers and it sit at position (0, 0), which
///     the RoPE leaves as they are.
///   - **The RoPE turns the first 32 of each head's 64 channels**, `rotate_half` on them, `[h₈ w₈ h₈ w₈]` angles of
///     `2π · p · 100^(−k/8)`, p = 2 (i + ½)/16 − 1 per axis of the tile; the other 32 pass.
///   - **The residual stream is f32 and so are the norms** (`_keep_in_fp32_modules`: norm1, norm2, norm_out, scale1,
///     scale2); the q and k norms have no gain. `norm_out` is a LayerNorm with its bias, the others RMSNorm.
///   - **The blend reads the tiles as decoded**: a tile's top overlap mixes it with the one above, then its left
///     overlap mixes that with the one on its left as decoded (`_blend` returns a new tensor; the classic VAEs' blend in
///     place), so a corner never reads the tile diagonally before it.
///   - **The pipeline truncates to 8 bits** where the image processor rounds (`decoders.py`): `pixels` hands values
///     that the app's rounding brings back to the truncated bytes.
///
/// Arithmetic: the products in bf16 with their biases, the attention in bf16, the RoPE in f32 rounded once; `proj_in`,
/// the final norm and `proj_out` in f32 (a few MFLOP a tile against 2 · 404 M a token for the blocks).
package final class H3ImageVAEDecoder {
    package static let latentChannels = 24, factor = 16
    static let width = 1024, heads = 16, hd = 64, hidden = 4096, depth = 24, registers = 4
    /// A tile: 256 px, 16 × 16 latents, its patches then the registers and the zero token.
    static let tile = 256, minOverlap = 64, side = 16, patches = 256, span = 261
    /// The tiles a call: 4 176 rows. A batch of a fixed count, so that one shape serves every format.
    static let batch = 16
    static let rotated = 32, eps = 1e-5

    /// `vae/config.json` (`latents_mean`, `latents_std`) of the publisher's repository at the installed commit.
    static let mean: [Float] = [0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075, -0.2727581858634949,
                                -1.3675414323806763, -0.2553254961967468, -0.26907554268836975, -0.5376840829849243, -0.0464097298681736,
                                0.6657370328903198, 0.19690127670764923, -0.5460608005523682, -0.4035342037677765, -0.23683024942874908,
                                0.25928452610969543, -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
                                -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264]
    static let std: [Float] = [1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037, 1.5636216402053833,
                               2.194143533706665, 0.9653137922286987, 1.0569885969161987, 0.841948926448822, 0.7729952931404114,
                               1.8955937623977661, 0.946841835975647, 0.7996809482574463, 0.44988900423049927, 0.7197399735450745,
                               0.6936293244361877, 2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
                               3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523]
    /// The pipeline's `pixel_mean` and `pixel_std`: ImageNet's.
    static let pixelMean: [Float] = [0.485, 0.456, 0.406], pixelStd: [Float] = [0.229, 0.224, 0.225]

    // MARK: - The tiles

    /// **`_split_tiles` along `length` pixels**: the fewest tiles of 256 whose overlaps are all at least 64, the slack
    /// spread over the overlaps by 16 px in turn. Each tile's start, and each overlap with the next.
    package static func split(_ length: Int) -> (starts: [Int], overlaps: [Int]) {
        precondition(length > tile && length % factor == 0, "h3-image vae: \(length) px is no tiled length")
        var n = (length + tile - 1) / tile
        while tile * n - minOverlap * (n - 1) - length < 0 { n += 1 }
        var overlaps = [Int](repeating: minOverlap, count: n - 1)
        let remaining = tile * n - overlaps.reduce(0, +) - length
        for i in 0..<(remaining / factor) { overlaps[i % (n - 1)] += factor }
        var starts = [0]
        for o in overlaps { starts.append(starts.last! + tile - o) }
        return (starts, overlaps)
    }

    // MARK: - The functions

    typealias Argument = (name: String, shape: [Int], element: Aicode.Element)

    static func arguments(_ function: String, rows: Int) -> [Argument] {
        let d = width
        switch function {
        case "embed":
            return [("tokens", [rows, latentChannels], .f32), ("proj_in", [d, latentChannels], .f32), ("proj_in_bias", [d], .f32),
                    ("registers", [1, registers, d], .f32)]
        case "block":
            return [("x", [rows, d], .f32), ("norm1", [d], .f32), ("qkv", [3 * d, d], .bf16), ("qkv_bias", [3 * d], .bf16),
                    ("o", [d, d], .bf16), ("o_bias", [d], .bf16), ("scale1", [d], .f32), ("norm2", [d], .f32),
                    ("w1", [2 * hidden, d], .bf16), ("w1_bias", [2 * hidden], .bf16), ("w2", [d, hidden], .bf16),
                    ("w2_bias", [d], .bf16), ("scale2", [d], .f32)]
        case "final":
            return [("x", [rows, d], .f32), ("norm_out", [d], .f32), ("norm_out_bias", [d], .f32),
                    ("proj_out", [3 * factor * factor, d], .f32), ("proj_out_bias", [3 * factor * factor], .f32)]
        default: preconditionFailure("h3-image vae: no function \(function)")
        }
    }

    /// **The RoPE of a tile's rows**, `[261, 32]` cos and sin in f32 as torch computes them: `inv_freq` an f32 `pow`,
    /// the grid `2 (i + ½)/16 − 1` in f32, the angle `2π · p · f`; the registers and the zero token at (0, 0).
    static func rope() -> (cos: [Float], sin: [Float]) {
        let frequencies = (0..<(rotated / 4)).map { 1 / powf(100, Float($0) * 0.125) }
        let grid = (0..<side).map { 2 * ((Float($0) + 0.5) / Float(side)) - 1 }
        var cos: [Float] = [], sin: [Float] = []
        for r in 0..<span {
            let (y, x) = r < patches ? (grid[r / side], grid[r % side]) : (0, 0)
            let angles = frequencies.map { Float(2 * Double.pi) * y * $0 } + frequencies.map { Float(2 * Double.pi) * x * $0 }
            for _ in 0..<2 { for a in angles { let (c, s) = cosSin(Double(a)); cos.append(c); sin.append(s) } }
        }
        return (cos, sin)
    }

    /// `function` written op by op over `rows` (`batch` tiles of `span`).
    static func module(_ function: String, rows: Int) -> Aicode.Module {
        var m = Aicode.Module(arguments: arguments(function, rows: rows).map { ($0.name, Aicode.tensor($0.shape, $0.element)) })
        let b = m.body, names = m.argumentNames, tiles = rows / span, d = width
        func a(_ name: String) -> Int { names.firstIndex(of: name)! }
        func f32(_ x: Int) -> Int { b.castUnlessSame(x, to: .f32) }
        func bf16(_ x: Int) -> Int { b.castUnlessSame(x, to: .bf16) }
        /// `nn.RMSNorm` in f32 with its gain, rounded once for the products.
        func normed(_ x: Int, _ gain: String) -> Int { bf16(b.binary(.mul, b.rmsNorm(x, axes: [1], eps: eps), a(gain))) }
        func linear(_ x: Int, _ name: String) -> Int { b.binary(.add, b.linear(x, a(name)), a(name + "_bias")) }
        switch function {
        case "embed":
            let tokens = b.slice(b.reshape(a("tokens"), [tiles, span, latentChannels]), axis: 1, start: 0, size: patches)
            let x = b.reshape(linear(b.reshape(tokens, [tiles * patches, latentChannels]), "proj_in"), [tiles, patches, d])
            // The registers then one zero token, the same after every tile's patches.
            let suffix = b.zeroPadded(a("registers"), to: [1, registers + 1, d])
            let spread = b.reshape(b.repeated(b.reshape(suffix, [1, (registers + 1) * d]), tiles), [tiles, registers + 1, d])
            m.outputs = [("x", b.reshape(b.concat([x, spread], axis: 1), [rows, d]))]
        case "block":
            let (cosValues, sinValues) = rope()
            let cos = m.constant("rope_cos", cosValues.withUnsafeBytes { Array($0) }, Aicode.tensor([span, 1, rotated], .f32))
            let sin = m.constant("rope_sin", sinValues.withUnsafeBytes { Array($0) }, Aicode.tensor([span, 1, rotated], .f32))
            let x = a("x")
            let qkv = b.reshape(linear(normed(x, "norm1"), "qkv"), [tiles, span, heads, 3, hd])
            func part(_ i: Int) -> Int { b.reshape(b.slice(qkv, axis: 3, start: i, size: 1), [tiles, span, heads, hd]) }
            /// The head's RMS without gain in f32, then `rotate_half` on its first 32 channels, rounded once.
            func turned(_ t: Int) -> Int {
                let n = b.rmsNorm(f32(t), axes: [3], eps: eps)
                let r = b.slice(n, axis: 3, start: 0, size: rotated), pass = b.slice(n, axis: 3, start: rotated, size: hd - rotated)
                let half = b.concat([b.scale("mul", b.slice(r, axis: 3, start: rotated / 2, size: rotated / 2), -1),
                                     b.slice(r, axis: 3, start: 0, size: rotated / 2)], axis: 3)
                let turned = b.binary(.add, b.binary(.mul, r, cos), b.binary(.mul, half, sin))
                return bf16(b.concat([turned, pass], axis: 3))
            }
            func headsFirst(_ t: Int) -> Int { b.transpose(t, [0, 2, 1, 3]) }
            let o = b.attention([headsFirst(turned(part(0))), headsFirst(turned(part(1))), headsFirst(part(2))],
                                scale: 1 / Double(hd).squareRoot(), symbol: "sdpa_h3_vae")
            let rowsFirst = b.reshape(b.transpose(o, [0, 2, 1, 3]), [rows, d])
            let x1 = b.binary(.add, x, b.binary(.mul, f32(linear(rowsFirst, "o")), a("scale1")))
            let gu = linear(normed(x1, "norm2"), "w1")
            let gate = b.slice(gu, axis: 1, start: 0, size: hidden), up = b.slice(gu, axis: 1, start: hidden, size: hidden)
            // torch's SiLU on bf16: computed in f32, rounded once; the product in bf16.
            let h = b.binary(.mul, bf16(b.silu(f32(gate))), up)
            m.outputs = [("y", b.binary(.add, x1, b.binary(.mul, f32(linear(h, "w2")), a("scale2"))))]
        case "final":
            let normed = b.layerNorm(a("x"), axes: [1], epsilon: b.scalar(eps, .f32))
            let affine = b.binary(.add, b.binary(.mul, normed, a("norm_out")), a("norm_out_bias"))
            m.outputs = [("out", linear(affine, "proj_out"))]
        default: preconditionFailure("h3-image vae: no function \(function)")
        }
        return m
    }

    // MARK: - The weights

    /// Block `i`'s, by the file's original keys: the products and their biases in bf16 (f32 rounded once), the gains and
    /// the layer scales in f32.
    static func entries(_ i: Int) -> [Weights.Entry] {
        let p = "decoder.transformer_blocks.\(i)."
        func bf16(_ name: String, _ key: String) -> [Weights.Entry] {
            [(name, p + key + ".weight", .bfloat16(joined: [])), (name + "_bias", p + key + ".bias", .bfloat16(joined: []))]
        }
        return [("norm1", p + "norm1.weight", .float), ("scale1", p + "scale1", .float), ("norm2", p + "norm2.weight", .float),
                ("scale2", p + "scale2", .float)] + bf16("qkv", "attn.to_qkv") + bf16("o", "attn.to_out") + bf16("w1", "ff.w1") + bf16("w2", "ff.w2")
    }

    static let edges: [Weights.Entry] = [
        ("proj_in", "decoder.x_embedder.weight", .float), ("proj_in_bias", "decoder.x_embedder.bias", .float),
        ("registers", "decoder.register_tokens", .float), ("norm_out", "decoder.norm_out.weight", .float),
        ("norm_out_bias", "decoder.norm_out.bias", .float), ("proj_out", "decoder.proj_out.weight", .float),
        ("proj_out_bias", "decoder.proj_out.bias", .float)]

    /// **What the decoder needs**: a batch's latent tokens, the stream in f32, the pixels apart (what the stage's last
    /// call writes); the edges' weights resident; the 24 blocks a group each, read again at every batch.
    static func declaration() -> Layers.Declaration {
        let rows = batch * span
        var d = Layers.Declaration("MiniMax-H3-Image's VAE decoder on \(batch) tiles", rows: rows)
        d.perRow = [.init("tokens", width: latentChannels, .float32), .init("x", width: width, .float32, next: "y"),
                    .init("out", width: 3 * factor * factor, .float32, apart: true)]
        d.residents = edges
        d.layers = (0..<depth).map { Block.Group("vae\($0)", form: "block", weights: entries($0)) }
        d.kinds["block"] = { b in module("block", rows: b.rows) }
        d.edges["embed"] = { _ in module("embed", rows: rows) }
        d.edges["final"] = { _ in module("final", rows: rows) }
        d.again = true
        return d
    }


    // MARK: - The run

    let file: SafeTensors
    let latentHeight, latentWidth: Int
    let rows: (starts: [Int], overlaps: [Int]), columns: (starts: [Int], overlaps: [Int])
    /// `post_quant_conv`, read once: `[24, 24]` and its bias.
    let kernel, kernelBias: [Float]
    /// What the CPU holds beside the stage, made before its plan so that its floor counts it: the latent once
    /// normalized and convolved, two rows of tiles as decoded (a tile blends with the one above and the one on its left),
    /// the picture.
    private var latent: [Float], decoded: [[Float]], picture: [Float]
    private let layers: Layers

    private init(file: SafeTensors, latentHeight: Int, latentWidth: Int, layers: Layers, kernel: [Float], kernelBias: [Float],
                 buffers: (latent: [Float], decoded: [[Float]], picture: [Float])) {
        (self.file, self.latentHeight, self.latentWidth, self.layers) = (file, latentHeight, latentWidth, layers)
        (self.kernel, self.kernelBias) = (kernel, kernelBias)
        rows = Self.split(latentHeight * Self.factor)
        columns = Self.split(latentWidth * Self.factor)
        (latent, decoded, picture) = buffers
    }

    /// What the CPU holds beside the stage at `latentHeight × latentWidth` (`latent`, `decoded`, `picture`), in floats.
    static func held(latentHeight: Int, latentWidth: Int) -> Int {
        latentChannels * latentHeight * latentWidth + 2 * split(latentWidth * factor).starts.count * 3 * tile * tile
            + 3 * latentHeight * factor * latentWidth * factor
    }

    /// The decoder of latents `latentHeight × latentWidth` from the VAE at `path`, its stage planned under `budget`.
    package static func open(path: String, latentHeight: Int, latentWidth: Int, budget: Int) async throws -> H3ImageVAEDecoder {
        guard let device = MTLCreateSystemDefaultDevice() else { throw ProgramError("no Metal device") }
        let file = try SafeTensors(path)
        let kernel = try file.floats("post_quant_conv.weight"), kernelBias = try file.floats("post_quant_conv.bias")
        let across = split(latentWidth * factor).starts.count
        let buffers = ([Float](repeating: 0, count: latentChannels * latentHeight * latentWidth),
                       [[Float]](repeating: [Float](repeating: 0, count: 3 * tile * tile), count: 2 * across),
                       [Float](repeating: 0, count: 3 * latentHeight * factor * latentWidth * factor))
        let layers = try await Layers.open(device, declaration(), files: [file], budget: budget)
        return H3ImageVAEDecoder(file: file, latentHeight: latentHeight, latentWidth: latentWidth, layers: layers,
                                 kernel: kernel, kernelBias: kernelBias, buffers: buffers)
    }

    /// What the decoder is: its plan under B.
    package var described: String { layers.stage.plan.line }
    package var stage: SiliCore.Stage { layers.stage }

    /// **The DiT's latent `[24, h, w]` to the picture `[3, 16h, 16w]` in [0, 1]**, before the pipeline's 8-bit
    /// truncation: what the check judges.
    package func picture(_ latentIn: [Float]) async throws -> [Float] {
        let (h, w) = (latentHeight, latentWidth), plane = h * w, c = Self.latentChannels
        precondition(latentIn.count == c * plane, "h3-image vae: \(latentIn.count) values for [\(c), \(h), \(w)]")
        // `latent · std + mean` in f32 as the pipeline does, then `post_quant_conv` (1×1, its bias), every position.
        latent.withUnsafeMutableBufferPointer { z in
            for o in 0..<c {
                for i in 0..<plane { z[o * plane + i] = kernelBias[o] }
                for k in 0..<c {
                    let weight = kernel[o * c + k], (s, m) = (Self.std[k], Self.mean[k])
                    for i in 0..<plane { z[o * plane + i] += weight * (latentIn[k * plane + i] * s + m) }
                }
            }
        }
        let (across, down) = (columns.starts.count, rows.starts.count), count = across * down
        var next = 0
        while next < count {
            let first = next, last = min(next + Self.batch, count)
            try await decode(tiles: first..<last)
            next = last
        }
        // `· pixel_std + pixel_mean`, clamped.
        let pixels = plane * Self.factor * Self.factor
        picture.withUnsafeMutableBufferPointer { p in
            for ch in 0..<3 { for i in 0..<pixels { p[ch * pixels + i] = min(max(p[ch * pixels + i] * Self.pixelStd[ch] + Self.pixelMean[ch], 0), 1) } }
        }
        return picture
    }

    /// **The picture as the app writes it**: `picture`'s values truncated to 8 bits as the pipeline truncates them, in
    /// [−1, 1], so that the PNG's rounding (`ImagePNG`) gives back the truncated bytes.
    package func pixels(_ latent: [Float]) async throws -> [Float] {
        try await picture(latent).map { 2 * (Float(UInt8(min(max($0, 0), 1) * 255)) / 255) - 1 }
    }

    /// Tiles `range` (row-major) through the layers in one batch, then each blended into the picture in order.
    private func decode(tiles range: Range<Int>) async throws {
        let (w, plane) = (latentWidth, latentHeight * latentWidth), across = columns.starts.count
        let s = Self.side, c = Self.latentChannels
        let tokens = (await layers.rows("tokens")).assumingMemoryBound(to: Float.self)
        latent.withUnsafeBufferPointer { z in
            for (slot, t) in range.enumerated() {
                let (y0, x0) = (rows.starts[t / across] / Self.factor, columns.starts[t % across] / Self.factor)
                for yy in 0..<s {
                    for xx in 0..<s {
                        let row = tokens + (slot * Self.span + yy * s + xx) * c, at = (y0 + yy) * w + x0 + xx
                        for k in 0..<c { row[k] = z[k * plane + at] }
                    }
                }
            }
        }
        try await layers.call("embed")
        try await layers.forward()
        try await layers.call("final")
        let out = (await layers.rows("out")).assumingMemoryBound(to: Float.self)
        let f = Self.factor, values = 3 * f * f
        for (slot, t) in range.enumerated() {
            let (i, j) = (t / across, t % across)
            // As decoded: token (yy, xx)'s values laid (channel, p₁, p₂), pixel (yy·16 + p₁, xx·16 + p₂) of the tile.
            decoded[(i % 2) * across + j].withUnsafeMutableBufferPointer { tileOut in
                for r in 0..<Self.patches {
                    let (yy, xx) = (r / s, r % s), source = out + (slot * Self.span + r) * values
                    for ch in 0..<3 {
                        for p1 in 0..<f {
                            for p2 in 0..<f { tileOut[(ch * Self.tile + yy * f + p1) * Self.tile + xx * f + p2] = source[(ch * f + p1) * f + p2] }
                        }
                    }
                }
            }
            blend(i, j)
        }
    }

    /// **Tile (i, j) into the picture as `_stitch_tiles` puts it**: its top overlap blended with the tile above as
    /// decoded, then its left overlap with the tile on its left as decoded (weights `y / e` in f32), its bottom and right
    /// overlaps left to the tiles after it.
    private func blend(_ i: Int, _ j: Int) {
        let across = columns.starts.count, n = Self.tile, width = latentWidth * Self.factor, plane = latentHeight * Self.factor * width
        let keepH = n - (i < rows.overlaps.count ? rows.overlaps[i] : 0), keepW = n - (j < columns.overlaps.count ? columns.overlaps[j] : 0)
        let eV = i > 0 ? rows.overlaps[i - 1] : 0, eH = j > 0 ? columns.overlaps[j - 1] : 0
        let (y0, x0) = (rows.starts[i], columns.starts[j])
        let current = decoded[(i % 2) * across + j]
        let above = i > 0 ? decoded[((i - 1) % 2) * across + j] : current, left = j > 0 ? decoded[(i % 2) * across + j - 1] : current
        picture.withUnsafeMutableBufferPointer { p in
            for ch in 0..<3 {
                let t = ch * n * n
                for y in 0..<keepH {
                    let wy = y < eV ? Float(y) / Float(eV) : 1
                    for x in 0..<keepW {
                        var v = current[t + y * n + x]
                        if y < eV { v = above[t + (n - eV + y) * n + x] * (1 - wy) + v * wy }
                        if x < eH {
                            let wx = Float(x) / Float(eH)
                            v = left[t + y * n + n - eH + x] * (1 - wx) + v * wx
                        }
                        p[ch * plane + (y0 + y) * width + x0 + x] = v
                    }
                }
            }
        }
    }

    /// Everything let go.
    package func close() { layers.close() }
}

// MARK: - The render's decoder

/// **The decoder as a render opens it** (`RenderLoop`): judged before the DiT, opened beside its last evaluation. The
/// render's grid is the DiT's, a cell of 32 px (`LatentSpace.h3Image`); the VAE's latent is twice as fine, `[24, 2h, 2w]`,
/// the layout the DiT writes and reads.
extension H3ImageVAEDecoder: LatentDecoder {
    package struct Admitted: Sendable {
        let path: String, latentHeight: Int, latentWidth: Int, budget: Int
    }

    package static func admit(path: String, latentHeight: Int, latentWidth: Int, budget: Int) throws -> Admitted {
        let (h, w) = (2 * latentHeight, 2 * latentWidth)
        // Over the floor the DiT gives back, plus what the CPU holds beside the stage: made before its plan.
        try Layers.admit(declaration(), files: [try SafeTensors(path)], budget: budget,
                         floor: Stage.restingFloor() + 4 * held(latentHeight: h, latentWidth: w))
        return Admitted(path: path, latentHeight: h, latentWidth: w, budget: budget)
    }

    package static func open(_ a: Admitted) async throws -> H3ImageVAEDecoder {
        try await open(path: a.path, latentHeight: a.latentHeight, latentWidth: a.latentWidth, budget: a.budget)
    }

    /// The same at every size (`Layers.prepare`): one batch of tiles.
    package static func prepare(path: String, latentHeight: Int, latentWidth: Int, budget: Int) throws -> [Preparation] {
        try Layers.prepare(declaration(), files: [try SafeTensors(path)], budget: budget)
    }
}
