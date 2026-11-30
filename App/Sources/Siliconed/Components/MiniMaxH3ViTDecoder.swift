import CoreAI
import Foundation
import Metal
import SiliCore

/// **The ViT decoder of MiniMax-H3's VAEs, tiled as published**: one form for the image's (`MiniMaxH3ImageViTDecoder2d`,
/// diffusers 0.43 `autoencoder_kl_minimax_h3_image.py`) and the video's (`MiniMaxH3VideoViTDecoder3d`,
/// `autoencoder_kl_minimax_h3.py`), which differ by their width, their depth and the latent frames a tile spans.
///
///     latent [24, F, h, w] ─ · std + mean ─ post_quant_conv (1×1) ─ tiles of F × 16 × 16 (256 px, overlap ≥ 64 px)
///     tile:  proj_in (24 → d) ─ [F·256 patches | 4 registers | 1 zero] ─ block ×depth ─ LayerNorm ─ proj_out (d → 3·pt·16·16)
///     block: x₁ = x + s₁ ⊙ o(sdpa(rope(RMS_head(q)), rope(RMS_head(k)), v))      q k v = RMS(x) γ₁ · Wqkv + b
///            y  = x₁ + s₂ ⊙ w₂(SiLU(g) ⊙ u)                                      [g; u] = RMS(x₁) γ₂ · w₁ + b
///     the tiles blended linearly where they overlap: the clip [3, F·pt, 16h, 16w], before the pixels' ImageNet scale
///
/// The tiling is the picture (the classes' docstrings: "the released images are the blended-tile ones"): every tile is
/// F × 16 × 16 latents, its RoPE relative to the tile, so one shape serves every tile of every size. The tiles go through
/// the engine's `Layers` by batches of at most `batch` (`batch(tiles:)`: the fewest calls, then the tiles shared evenly
/// among them, so that a call computes as few empty slots as can be — 16 tiles at 5 a call go 4 × 4, not 4 × 5): one
/// compilation for every format whose tiles share alike, the blocks' weights kept where B holds them, else through the
/// ring.
///
/// What a port by analogy would miss:
///   - **The publishers' files keep the original keys** (`MiniMaxH3ImageVAE`, Comfy-Org's video VAE): `to_qkv` laid
///     head by head `[q k v]`, `ff.w1` as `[gate; up]`, `x_embedder` for `proj_in`; `decoder.mask_token` is never read
///     (diffusers' converter, `convert_video_vae_key`, the same for both).
///   - **The appended token is zeros**, not `proj_in` of zeros: the registers and it sit at position 0 on every axis,
///     which the RoPE leaves as they are.
///   - **The RoPE turns the first `rotated` of each head's 64 channels**, `rotate_half` on them: angles
///     `2π · p · 100^(−k/8)`, 8 per axis, `p = 2 (i + ½)/n − 1` per axis of the tile (n its length), laid
///     `[axes… | axes…]` — `[h w h w]` for the image (32), `[t h w t h w]` for the video (48); the others pass.
///   - **The residual stream is f32 and so are the norms** (`_keep_in_fp32_modules`: norm1, norm2, norm_out, scale1,
///     scale2); the q and k norms have no gain. `norm_out` is a LayerNorm with its bias, the others RMSNorm.
///   - **The blend reads the tiles as decoded**: a tile's top overlap mixes it with the one above, then its left
///     overlap mixes that with the one on its left as decoded (`_blend` returns a new tensor; the classic VAEs' blend in
///     place), so a corner never reads the tile diagonally before it.
///   - **A token is `pt` frames of 16 × 16 pixels**: `proj_out`'s values laid (channel, pt, p₁, p₂), pixel frame
///     `f · pt + pt'` of the clip.
///
/// Arithmetic: the products in bf16 with their biases, the attention in bf16, the RoPE in f32 rounded once; `proj_in`,
/// the final norm and `proj_out` in f32 (`proj_out` 2 · 6 M a token against 2 · 67 M for the video's blocks).
package struct MiniMaxH3ViT: Sendable {
    /// What the stage is called in a plan.
    package let name: String
    let width, heads, hidden, depth: Int
    /// The latent frames a tile spans, and the pixel frames each gives.
    package let frames, patchT: Int
    /// The channels of each head the RoPE turns.
    let rotated: Int
    /// The most tiles a call (`batch(tiles:)`).
    let batch: Int

    package init(name: String, width: Int, heads: Int, hidden: Int, depth: Int, frames: Int, patchT: Int, rotated: Int, batch: Int) {
        (self.name, self.width, self.heads, self.hidden, self.depth) = (name, width, heads, hidden, depth)
        (self.frames, self.patchT, self.rotated, self.batch) = (frames, patchT, rotated, batch)
    }

    package static let latentChannels = 24, factor = 16
    static let hd = 64, registers = 4, eps = 1e-5
    /// A tile: 256 px, 16 × 16 latents a frame.
    package static let tile = 256, minOverlap = 64, side = 16
    var patches: Int { frames * Self.side * Self.side }
    /// A tile's rows: its patches, then the registers and the zero token.
    var span: Int { patches + Self.registers + 1 }
    /// What `proj_out` gives a token: 3 channels of `patchT` frames of 16 × 16.
    var values: Int { 3 * patchT * Self.factor * Self.factor }
    /// The pixel frames of a clip.
    package var pixelFrames: Int { frames * patchT }

    /// `vae/config.json` (`latents_mean`, `latents_std`), the same in the image's VAE and the video's (the publisher's
    /// configurations at the installed commits, and Comfy-Org's metadata).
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
    /// The pipelines' `pixel_mean` and `pixel_std`: ImageNet's.
    package static let pixelMean: [Float] = [0.485, 0.456, 0.406], pixelStd: [Float] = [0.229, 0.224, 0.225]

    // MARK: - The tiles

    /// **`_split_tiles` along `length` pixels**: the fewest tiles of 256 whose overlaps are all at least 64, the slack
    /// spread over the overlaps by 16 px in turn. Each tile's start, and each overlap with the next.
    package static func split(_ length: Int) -> (starts: [Int], overlaps: [Int]) {
        precondition(length > tile && length % factor == 0, "h3 vae: \(length) px is no tiled length")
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

    func arguments(_ function: String, rows: Int) -> [Argument] {
        let d = width, c = Self.latentChannels
        switch function {
        case "embed":
            return [("tokens", [rows, c], .f32), ("proj_in", [d, c], .f32), ("proj_in_bias", [d], .f32),
                    ("registers", [1, Self.registers, d], .f32)]
        case "block":
            return [("x", [rows, d], .f32), ("norm1", [d], .f32), ("qkv", [3 * d, d], .bf16), ("qkv_bias", [3 * d], .bf16),
                    ("o", [d, d], .bf16), ("o_bias", [d], .bf16), ("scale1", [d], .f32), ("norm2", [d], .f32),
                    ("w1", [2 * hidden, d], .bf16), ("w1_bias", [2 * hidden], .bf16), ("w2", [d, hidden], .bf16),
                    ("w2_bias", [d], .bf16), ("scale2", [d], .f32)]
        case "final":
            return [("x", [rows, d], .f32), ("norm_out", [d], .f32), ("norm_out_bias", [d], .f32),
                    ("proj_out", [values, d], .f32), ("proj_out_bias", [values], .f32)]
        default: preconditionFailure("h3 vae: no function \(function)")
        }
    }

    /// **The RoPE of a tile's rows**, `[span, rotated]` cos and sin in f32 as torch computes them: `inv_freq` an f32
    /// `pow`, each axis's grid `2 (i + ½)/n − 1` in f32, the angle `2π · p · f`; the registers and the zero token at 0.
    /// The image's axes are (h, w), the video's (t, h, w): diffusers builds each decoder on its own axes.
    func rope() -> (cos: [Float], sin: [Float]) {
        let s = Self.side, axes = frames > 1 ? [frames, s, s] : [s, s]
        let perAxis = rotated / (2 * axes.count)
        let frequencies = (0..<perAxis).map { 1 / powf(100, Float($0) * (Float(2 * axes.count) / Float(rotated))) }
        let grids = axes.map { n in (0..<n).map { 2 * ((Float($0) + 0.5) / Float(n)) - 1 } }
        var cos: [Float] = [], sin: [Float] = []
        for r in 0..<span {
            // Row r of the patches is (t, y, x) laid t-major, as diffusers flattens `[F, H, W]`.
            let at: [Int] = frames > 1 ? [r / (s * s), (r / s) % s, r % s] : [r / s, r % s]
            let p = r < patches ? zip(grids, at).map { $0[$1] } : [Float](repeating: 0, count: axes.count)
            let angles = p.flatMap { position in frequencies.map { Float(2 * Double.pi) * position * $0 } }
            for _ in 0..<2 { for a in angles { let (c, sn) = cosSin(Double(a)); cos.append(c); sin.append(sn) } }
        }
        return (cos, sin)
    }

    /// `function` written op by op over `rows` (`batch` tiles of `span`).
    func module(_ function: String, rows: Int) -> Aicode.Module {
        var m = Aicode.Module(arguments: arguments(function, rows: rows).map { ($0.name, Aicode.tensor($0.shape, $0.element)) })
        let b = m.body, names = m.argumentNames, tiles = rows / span, d = width, hd = Self.hd, eps = Self.eps
        func a(_ name: String) -> Int { names.firstIndex(of: name)! }
        func f32(_ x: Int) -> Int { b.castUnlessSame(x, to: .f32) }
        func bf16(_ x: Int) -> Int { b.castUnlessSame(x, to: .bf16) }
        /// `nn.RMSNorm` in f32 with its gain, rounded once for the products.
        func normed(_ x: Int, _ gain: String) -> Int { bf16(b.binary(.mul, b.rmsNorm(x, axes: [1], eps: eps), a(gain))) }
        func linear(_ x: Int, _ name: String) -> Int { b.binary(.add, b.linear(x, a(name)), a(name + "_bias")) }
        switch function {
        case "embed":
            let c = Self.latentChannels, suffixRows = Self.registers + 1
            let tokens = b.slice(b.reshape(a("tokens"), [tiles, span, c]), axis: 1, start: 0, size: patches)
            let x = b.reshape(linear(b.reshape(tokens, [tiles * patches, c]), "proj_in"), [tiles, patches, d])
            // The registers then one zero token, the same after every tile's patches.
            let suffix = b.zeroPadded(a("registers"), to: [1, suffixRows, d])
            let spread = b.reshape(b.repeated(b.reshape(suffix, [1, suffixRows * d]), tiles), [tiles, suffixRows, d])
            m.outputs = [("x", b.reshape(b.concat([x, spread], axis: 1), [rows, d]))]
        case "block":
            let (cosValues, sinValues) = rope()
            let cos = m.constant("rope_cos", cosValues.withUnsafeBytes { Array($0) }, Aicode.tensor([span, 1, rotated], .f32))
            let sin = m.constant("rope_sin", sinValues.withUnsafeBytes { Array($0) }, Aicode.tensor([span, 1, rotated], .f32))
            let x = a("x")
            let qkv = b.reshape(linear(normed(x, "norm1"), "qkv"), [tiles, span, heads, 3, hd])
            func part(_ i: Int) -> Int { b.reshape(b.slice(qkv, axis: 3, start: i, size: 1), [tiles, span, heads, hd]) }
            /// The head's RMS without gain in f32, then `rotate_half` on its first `rotated` channels, rounded once.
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
        default: preconditionFailure("h3 vae: no function \(function)")
        }
        return m
    }

    // MARK: - The weights

    /// Block `i`'s, by the file's original keys: the products and their biases in bf16 (rounded once), the gains and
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

    /// **The tiles a call for `tiles` a clip**: the fewest calls of at most `batch`, the tiles shared evenly among them.
    /// The formats offered: the video's 15 tiles 3 × 5, its squares' 16 4 × 4; the image's 4 × 16 to 30 × 16, but 2:3's
    /// 117 tiles 8 × 15 (8 × 16 computed 11 empty slots).
    func batch(tiles: Int) -> Int {
        let calls = (tiles + batch - 1) / batch
        return (tiles + calls - 1) / calls
    }

    /// The tiles of a clip of latents `latentHeight × latentWidth`.
    static func tiles(latentHeight: Int, latentWidth: Int) -> Int {
        split(latentHeight * factor).starts.count * split(latentWidth * factor).starts.count
    }

    /// The tiles a call at latents `latentHeight × latentWidth`.
    func batch(latentHeight: Int, latentWidth: Int) -> Int { batch(tiles: Self.tiles(latentHeight: latentHeight, latentWidth: latentWidth)) }

    /// **What the decoder needs**: a batch's latent tokens, the stream in f32, the pixels apart (what the stage's last
    /// call writes); the edges' weights resident; the blocks a group each, read again at every batch.
    func declaration(batch: Int) -> Layers.Declaration {
        let rows = batch * span
        var d = Layers.Declaration("\(name) on \(batch) tiles", rows: rows)
        d.perRow = [.init("tokens", width: Self.latentChannels, .float32), .init("x", width: width, .float32, next: "y"),
                    .init("out", width: values, .float32, apart: true)]
        d.residents = Self.edges
        d.layers = (0..<depth).map { Block.Group("vae\($0)", form: "block", weights: Self.entries($0)) }
        d.kinds["block"] = { b in module("block", rows: b.rows) }
        d.edges["embed"] = { _ in module("embed", rows: rows) }
        d.edges["final"] = { _ in module("final", rows: rows) }
        d.again = true
        return d
    }

    /// **Whether the decoder of latents `latentHeight × latentWidth` holds under `budget`**, over the floor `floor` the
    /// caller already counts (`Layers.admit`): what the CPU holds beside it (`held`) added.
    func admit(path: String, latentHeight: Int, latentWidth: Int, budget: Int, floor: Int) throws {
        try Layers.admit(declaration(batch: batch(latentHeight: latentHeight, latentWidth: latentWidth)), files: [try SafeTensors(path)], budget: budget,
                         floor: floor + 4 * held(latentHeight: latentHeight, latentWidth: latentWidth))
    }

    /// What `open` would specialize at latents `latentHeight × latentWidth` under `budget` (`Layers.prepare`): one batch
    /// of tiles, the same at every size whose tiles share alike.
    func prepare(path: String, latentHeight: Int, latentWidth: Int, budget: Int) throws -> [Preparation] {
        try Layers.prepare(declaration(batch: batch(latentHeight: latentHeight, latentWidth: latentWidth)), files: [try SafeTensors(path)], budget: budget)
    }

    /// The values of a clip `[3, frames · pt, 16h, 16w]` of latents `latentHeight × latentWidth`.
    package func clipValues(latentHeight: Int, latentWidth: Int) -> Int {
        3 * pixelFrames * latentHeight * Self.factor * latentWidth * Self.factor
    }

    /// What the CPU holds beside the stage at `latentHeight × latentWidth` (`MiniMaxH3ViTDecoder`'s `latent`,
    /// `decoded`, `clip`), in floats.
    func held(latentHeight: Int, latentWidth: Int) -> Int {
        let tileValues = 3 * pixelFrames * Self.tile * Self.tile
        return Self.latentChannels * frames * latentHeight * latentWidth + 2 * Self.split(latentWidth * Self.factor).starts.count * tileValues
            + clipValues(latentHeight: latentHeight, latentWidth: latentWidth)
    }
}

// MARK: - The run

/// **A clip of `frames` latent frames to its pixel frames**, every tile through the stage and blended as decoded: what
/// both VAEs do to their latent before the pixels' scale (the image's one frame, the video's clips of 7).
package final class MiniMaxH3ViTDecoder {
    package let vit: MiniMaxH3ViT
    package let latentHeight, latentWidth: Int
    let rows: (starts: [Int], overlaps: [Int]), columns: (starts: [Int], overlaps: [Int])
    /// `post_quant_conv`, read once: `[24, 24]` (a 1 × 1 × 1 kernel) and its bias.
    let kernel, kernelBias: [Float]
    /// What the CPU holds beside the stage, made before its plan so that its floor counts it: the clip's latent once
    /// normalized and convolved, two rows of tiles as decoded (a tile blends with the one above and the one on its left).
    /// The clip's frames are the caller's (`clipValues`), counted in `held` all the same.
    private var latent: [Float], decoded: [[Float]]
    private let layers: Layers

    private init(vit: MiniMaxH3ViT, latentHeight: Int, latentWidth: Int, layers: Layers, kernel: [Float], kernelBias: [Float],
                 buffers: (latent: [Float], decoded: [[Float]])) {
        (self.vit, self.latentHeight, self.latentWidth, self.layers) = (vit, latentHeight, latentWidth, layers)
        (self.kernel, self.kernelBias) = (kernel, kernelBias)
        rows = MiniMaxH3ViT.split(latentHeight * MiniMaxH3ViT.factor)
        columns = MiniMaxH3ViT.split(latentWidth * MiniMaxH3ViT.factor)
        (latent, decoded) = buffers
    }

    /// The decoder `vit` of latents `latentHeight × latentWidth` from the VAE at `path`, its stage planned under `budget`;
    /// its buffers made first, so that the plan's floor counts them (the caller's clip, made before this call, too), and
    /// `pending` bytes the caller will hold beside it that are not allocated yet.
    package static func open(_ vit: MiniMaxH3ViT, path: String, latentHeight: Int, latentWidth: Int, budget: Int,
                             pending: Int = 0) async throws -> MiniMaxH3ViTDecoder {
        guard let device = MTLCreateSystemDefaultDevice() else { throw ProgramError("no Metal device") }
        let file = try SafeTensors(path)
        let kernel = try file.floats("post_quant_conv.weight"), kernelBias = try file.floats("post_quant_conv.bias")
        let tileValues = 3 * vit.pixelFrames * MiniMaxH3ViT.tile * MiniMaxH3ViT.tile
        let across = MiniMaxH3ViT.split(latentWidth * MiniMaxH3ViT.factor).starts.count
        let buffers = ([Float](repeating: 0, count: MiniMaxH3ViT.latentChannels * vit.frames * latentHeight * latentWidth),
                       [[Float]](repeating: [Float](repeating: 0, count: tileValues), count: 2 * across))
        let layers = try await Layers.open(device, vit.declaration(batch: vit.batch(latentHeight: latentHeight, latentWidth: latentWidth)),
                                           files: [file], budget: budget, pending: pending)
        return MiniMaxH3ViTDecoder(vit: vit, latentHeight: latentHeight, latentWidth: latentWidth, layers: layers,
                                   kernel: kernel, kernelBias: kernelBias, buffers: buffers)
    }

    /// What the decoder is: its plan under B.
    package var described: String { layers.stage.plan.line }
    package var stage: SiliCore.Stage { layers.stage }

    /// The values of a clip `[3, frames · pt, 16h, 16w]`: what `clip(_:count:start:into:)` fills.
    package var clipValues: Int { vit.clipValues(latentHeight: latentHeight, latentWidth: latentWidth) }

    /// **Latent frames `start ..< start + frames` of `latentIn` `[24, count, h, w]` into `clip` `[3, frames · pt, 16h, 16w]`**,
    /// the DiT's latent as the pipeline hands it (`· std + mean`, then `post_quant_conv`), its tiles decoded and blended:
    /// the values before `· pixel_std + pixel_mean`.
    package func clip(_ latentIn: [Float], count: Int, start: Int, into clip: inout [Float]) async throws {
        let (h, w, f) = (latentHeight, latentWidth, vit.frames), plane = h * w, c = MiniMaxH3ViT.latentChannels
        precondition(latentIn.count == c * count * plane && start + f <= count && clip.count == clipValues,
                     "h3 vae: \(latentIn.count) values for [\(c), \(count), \(h), \(w)] from \(start), a clip of \(clip.count)")
        // `latent · std + mean` in f32 as the pipeline does, then `post_quant_conv` (1×1×1, its bias), every position.
        latent.withUnsafeMutableBufferPointer { z in
            for o in 0..<c {
                for t in 0..<f {
                    let into = (o * f + t) * plane
                    for i in 0..<plane { z[into + i] = kernelBias[o] }
                    for k in 0..<c {
                        let weight = kernel[o * c + k], (s, m) = (MiniMaxH3ViT.std[k], MiniMaxH3ViT.mean[k]), from = (k * count + start + t) * plane
                        for i in 0..<plane { z[into + i] += weight * (latentIn[from + i] * s + m) }
                    }
                }
            }
        }
        let tiles = columns.starts.count * rows.starts.count, batch = vit.batch(tiles: tiles)
        var next = 0
        while next < tiles {
            let last = min(next + batch, tiles)
            try await decode(tiles: next..<last, into: &clip)
            next = last
        }
    }

    /// Tiles `range` (row-major) through the layers in one batch, then each blended into the clip in order.
    private func decode(tiles range: Range<Int>, into clip: inout [Float]) async throws {
        let (w, f) = (latentWidth, vit.frames), plane = latentHeight * latentWidth, across = columns.starts.count
        let s = MiniMaxH3ViT.side, c = MiniMaxH3ViT.latentChannels, span = vit.span
        let tokens = (await layers.rows("tokens")).assumingMemoryBound(to: Float.self)
        latent.withUnsafeBufferPointer { z in
            for (slot, t) in range.enumerated() {
                let (y0, x0) = (rows.starts[t / across] / MiniMaxH3ViT.factor, columns.starts[t % across] / MiniMaxH3ViT.factor)
                for tt in 0..<f {
                    for yy in 0..<s {
                        for xx in 0..<s {
                            let row = tokens + (slot * span + (tt * s + yy) * s + xx) * c, at = tt * plane + (y0 + yy) * w + x0 + xx
                            for k in 0..<c { row[k] = z[k * f * plane + at] }
                        }
                    }
                }
            }
        }
        try await layers.call("embed")
        try await layers.forward()
        try await layers.call("final")
        let out = (await layers.rows("out")).assumingMemoryBound(to: Float.self)
        let p = MiniMaxH3ViT.factor, pt = vit.patchT, values = vit.values, n = MiniMaxH3ViT.tile, frames = vit.pixelFrames
        for (slot, t) in range.enumerated() {
            let (i, j) = (t / across, t % across)
            // As decoded: token (tt, yy, xx)'s values laid (channel, pt', p₁, p₂), pixel (tt·pt + pt', yy·16 + p₁, xx·16 + p₂).
            decoded[(i % 2) * across + j].withUnsafeMutableBufferPointer { tileOut in
                for r in 0..<vit.patches {
                    let (tt, yy, xx) = (r / (s * s), (r / s) % s, r % s), source = out + (slot * span + r) * values
                    for ch in 0..<3 {
                        for q in 0..<pt {
                            let frame = (ch * frames + tt * pt + q) * n
                            for p1 in 0..<p {
                                for p2 in 0..<p { tileOut[(frame + yy * p + p1) * n + xx * p + p2] = source[((ch * pt + q) * p + p1) * p + p2] }
                            }
                        }
                    }
                }
            }
            blend(i, j, into: &clip)
        }
    }

    /// **Tile (i, j) into the clip as `_stitch_tiles` puts it**: its top overlap blended with the tile above as decoded,
    /// then its left overlap with the tile on its left as decoded (weights `y / e` in f32), its bottom and right overlaps
    /// left to the tiles after it; every pixel frame alike.
    private func blend(_ i: Int, _ j: Int, into clip: inout [Float]) {
        let across = columns.starts.count, n = MiniMaxH3ViT.tile, width = latentWidth * MiniMaxH3ViT.factor
        let plane = latentHeight * MiniMaxH3ViT.factor * width
        let keepH = n - (i < rows.overlaps.count ? rows.overlaps[i] : 0), keepW = n - (j < columns.overlaps.count ? columns.overlaps[j] : 0)
        let eV = i > 0 ? rows.overlaps[i - 1] : 0, eH = j > 0 ? columns.overlaps[j - 1] : 0
        let (y0, x0) = (rows.starts[i], columns.starts[j])
        let current = decoded[(i % 2) * across + j]
        let above = i > 0 ? decoded[((i - 1) % 2) * across + j] : current, left = j > 0 ? decoded[(i % 2) * across + j - 1] : current
        clip.withUnsafeMutableBufferPointer { p in
            for frame in 0..<(3 * vit.pixelFrames) {
                let t = frame * n * n
                for y in 0..<keepH {
                    let wy = y < eV ? Float(y) / Float(eV) : 1
                    for x in 0..<keepW {
                        var v = current[t + y * n + x]
                        if y < eV { v = above[t + (n - eV + y) * n + x] * (1 - wy) + v * wy }
                        if x < eH {
                            let wx = Float(x) / Float(eH)
                            v = left[t + y * n + n - eH + x] * (1 - wx) + v * wx
                        }
                        p[frame * plane + (y0 + y) * width + x0 + x] = v
                    }
                }
            }
        }
    }

    /// Everything let go.
    package func close() async { await layers.close() }
}
