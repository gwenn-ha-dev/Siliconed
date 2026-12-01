import CoreAI
import Foundation
import SiliCore

/// **MiniMax-H3's video VAE encoder on one picture, tiled as published**: a picture to the condition latent the DiT
/// reads — H3's keyframe, as diffusers 0.43 runs `encode_vae_condition` on one frame (`modular_pipelines/minimax_h3/
/// encoders.py`, `AutoencoderKLMiniMaxH3._encode_clip`, `MiniMaxH3VideoEncoder3d`), and H3-Image's edit reference, as
/// `MiniMaxH3ImageEditVaeEncoderStep` runs it (`AutoencoderKLMiniMaxH3Image._encode`: "the MiniMax-H3 video encoder run
/// over a single frame"; its file holds the same 118 tensors in f32, the video's in fp16, equal at fp16's rounding,
/// read 28/11) —, in f32 as both pipelines pin it (`_keep_in_fp32_modules`), on the file the family installs.
///
///     pixels [3, H, W] ─ /255, ImageNet's scale ─ tiles of 256 px (overlap ≥ 64) ─ the CNN ─ moments [48, 16, 16] a tile
///       ─ the tiles blended in the latent (overlap / 16) ─ mean + exp(½·clamp(logvar)) · randn ─ f16 ─ normalized
///
///     CNN:    conv_in (3 → 128) ─ 6 levels 128 ↓ 256 ↓ 256 ↓ 512 ↓ 512 · 1024 ─ GroupNorm ─ SiLU ─ conv_out (→ 48) ─ quant_conv
///     level:  resnet₁(resnet₀(x)), then ↓ on the first four          resnet: x + conv₂(SiLU(GN(conv₁(SiLU(GN(x))))))
///
/// What a port by analogy would miss:
///   - **One frame through the causal 3-D CNN is a 2-D one**: every kernel is `[O, I, 3, 3, 3]` padded two zero frames
///     before (`MiniMaxH3VideoCausalConv3d`), so a lone frame meets only its last time slice (`Recipe.floatLast`); a
///     temporal stride of 2 on one frame gives one. diffusers encodes a keyframe so, without the 17-frame chunking
///     (`_encode`: "not the conditioning MiniMax-H3 was trained with" otherwise).
///   - **The spatial padding mirrors** (`spatial_padding_mode="reflect"`), not zeros — on the 3×3s and on the ↓, which
///     pads one row and one column after the plane, then convolves at stride 2 without padding.
///   - **The GroupNorm is per frame** (`MiniMaxH3VideoGroupNorm`, one frame here: a 2-D GroupNorm), 32 groups, ε 10⁻⁶.
///   - **The tiling is the conditioning**: 256-px tiles laid as the decoder lays them (`MiniMaxH3ViT.split`), each
///     encoded alone and stitched as `_stitch_tiles` does it in the latent — a tile's top overlap with the one above as
///     encoded, then its left with the one on its left.
///   - **The latent is a sample, not the mode**, drawn by torch's CPU generator, rounded to f16 ("~11 bits of every
///     conditioning latent"), then normalized by the VAE's `latents_mean` and `latents_std`. Whose generator is the
///     family's: H3's keyframe under a seed of its own, 42, whatever the request's (`keyframe_encode_seed`); H3-Image's
///     reference off the request's own, before the image's noise (`sampled(_:noise:)`).
///
/// **As the engine's bands, each layer whole on its tile**: a tile is always 256², so every layer is one function of a
/// fixed shape that reads its plane whole and mirrors it itself — one compilation for every format, the planes a tile's
/// (32 MiB at most), the weights resident (≈ 60 M in f32, 0.24 GB). Not `FluxVAE`'s bands: its windows pad with zeros
/// from band to band, and a tile has nothing to cut.
package enum MiniMaxH3VAEEncoder {
    static let widths = [128, 256, 256, 512, 512, 1024]
    /// The levels a ↓ ends (`spatial_downsample_factors` (2, 2, 2, 2, 1, 1)).
    static let downs = 4
    static let groups = 32, eps = 1e-6
    /// The moments a position gives: the latent's mean and log-variance.
    package static let momentChannels = 2 * MiniMaxH3ViT.latentChannels
    /// `keyframe_encode_seed`: H3's generator, a keyframe's own.
    package static let keyframeSeed: UInt64 = 42
    static let tile = MiniMaxH3ViT.tile, factor = MiniMaxH3ViT.factor

    enum Kind: String, Sendable { case first, resnet, down, tail }

    /// A weight a function reads: its argument, the file's key, its shape as the function uses it (a kernel's
    /// `[O, I, k, k]`, given flat: `Bands.flat`).
    struct Weight {
        let name, key: String
        let full: [Int]
        var kernel: Bool { full.count == 4 }
        var shape: [Int] { kernel ? Bands.flat(full, .f32) : full }
        init(_ name: String, _ key: String, _ full: [Int]) { (self.name, self.key, self.full) = (name, key, full) }
    }

    /// **The weights a layer of `kind` reads**, by the file's original keys under `p` (`encoder.down.1.block.0`,
    /// `encoder.down.1.downsample.conv`).
    static func weights(_ kind: Kind, layer p: String, cin: Int, cout: Int) -> [Weight] {
        switch kind {
        case .first:
            return [Weight("kernel", "encoder.conv_in.weight", [cout, cin, 3, 3]), Weight("bias", "encoder.conv_in.bias", [cout])]
        case .resnet:
            return [Weight("gamma1", "\(p).norm1.weight", [cin]), Weight("beta1", "\(p).norm1.bias", [cin]),
                    Weight("kernel1", "\(p).conv1.weight", [cout, cin, 3, 3]), Weight("bias1", "\(p).conv1.bias", [cout]),
                    Weight("gamma2", "\(p).norm2.weight", [cout]), Weight("beta2", "\(p).norm2.bias", [cout]),
                    Weight("kernel2", "\(p).conv2.weight", [cout, cout, 3, 3]), Weight("bias2", "\(p).conv2.bias", [cout])]
                + (cin == cout ? [] : [Weight("shortcut", "\(p).nin_shortcut.weight", [cout, cin, 1, 1]),
                                       Weight("shortcut_bias", "\(p).nin_shortcut.bias", [cout])])
        case .down:
            return [Weight("kernel", "\(p).weight", [cout, cin, 3, 3]), Weight("bias", "\(p).bias", [cout])]
        case .tail:
            return [Weight("gamma", "encoder.norm_out.weight", [cin]), Weight("beta", "encoder.norm_out.bias", [cin]),
                    Weight("kernel", "encoder.conv_out.weight", [cout, cin, 3, 3]), Weight("bias", "encoder.conv_out.bias", [cout]),
                    Weight("quant", "quant_conv.weight", [cout, cout, 1, 1]), Weight("quant_bias", "quant_conv.bias", [cout])]
        }
    }

    /// A kernel read at its last time slice in f32, the rest as it is.
    static func recipe(_ key: String, in file: SafeTensors) -> Recipe {
        file.tensors[key]?.shape.count == 5 ? .floatLast(axis: 2) : .float
    }

    // MARK: - The functions

    static func function(_ kind: Kind, cin: Int, cout: Int) -> Bands.Function {
        Bands.Function("h3-vae-encoder-\(kind.rawValue)-\(cin)x\(cout)") { g in module(kind, cin: cin, cout: cout, g) }
    }

    /// **The module of a layer of `kind`**, its plane `x` read whole, its output `y` written whole, in f32.
    static func module(_ kind: Kind, cin: Int, cout: Int, _ g: Bands.Geometry) -> Aicode.Module {
        let ws = weights(kind, layer: "", cin: cin, cout: cout)
        var m = Aicode.Module(arguments: Bands.arguments(g) + ws.map { ($0.name, Aicode.tensor($0.shape, .f32)) })
        let b = m.body
        let x = Bands.join(m, "x", g.windows["x"]!).value
        var kernels: [String: Int] = [:]
        for w in ws where w.kernel { kernels[w.name] = b.reshape(m.argument(w.name), w.full) }
        func a(_ name: String) -> Int { kernels[name] ?? m.argument(name) }
        func shape(_ v: Int) -> [Int] { Aicode.shape(b.types[v]).shape }
        func alongChannels(_ v: Int) -> Int { b.reshape(v, [1, shape(v)[0], 1, 1]) }
        /// `nn.GroupNorm` over the plane `[1, C, h, w]` in f32, its affine.
        func groupNorm(_ x: Int, _ gamma: String, _ beta: String) -> Int {
            let s = shape(x)
            let n = b.reshape(b.layerNorm(b.reshape(x, [groups, s[1] / groups * s[2] * s[3]]), axes: [1], epsilon: b.scalar(eps, .f32)), s)
            return b.binary(.add, b.binary(.mul, n, alongChannels(a(gamma))), alongChannels(a(beta)))
        }
        /// A convolution without padding (what it reads is already padded), its bias.
        func conv(_ x: Int, _ kernel: String, _ bias: String, stride: Int = 1) -> Int {
            let s = shape(x), k = shape(a(kernel))
            let y = b.convolution(x, a(kernel), stride: [stride, stride], padding: [0, 0], dilation: [1, 1], groups: 1,
                                  result: Aicode.tensor([1, k[0], (s[2] - k[2]) / stride + 1, (s[3] - k[3]) / stride + 1], .f32))
            return b.binary(.add, y, alongChannels(a(bias)))
        }
        /// The 3×3s' padding: one row and one column mirrored on each side.
        func mirrored(_ x: Int) -> Int { b.reflected(b.reflected(x, axis: 2, before: 1, after: 1), axis: 3, before: 1, after: 1) }
        let y: Int
        switch kind {
        case .first:
            y = conv(mirrored(x), "kernel", "bias")
        case .resnet:
            let h = conv(mirrored(b.silu(groupNorm(x, "gamma1", "beta1"))), "kernel1", "bias1")
            let r = conv(mirrored(b.silu(groupNorm(h, "gamma2", "beta2"))), "kernel2", "bias2")
            y = b.binary(.add, cin == cout ? x : conv(x, "shortcut", "shortcut_bias"), r)
        case .down:
            // `F.pad(x, (0, 1, 0, 1), mode="reflect")`, then 3×3 at stride 2: `ceil(size / 2)`.
            y = conv(b.reflected(b.reflected(x, axis: 2, before: 0, after: 1), axis: 3, before: 0, after: 1), "kernel", "bias", stride: 2)
        case .tail:
            y = conv(conv(mirrored(b.silu(groupNorm(x, "gamma", "beta"))), "kernel", "bias"), "quant", "quant_bias")
        }
        m.outputs = Bands.split(b, "y", value: y, factor: nil, g.outputs["y"]!)
        return m
    }

    // MARK: - The plan

    /// **A tile's network as layers over planes**, each whole: the picture's tile in, its moments out (`apart`).
    struct Plan {
        let bands: Bands
        let picture, moments: Bands.Plane

        init(positions: Int) {
            var ends: (Bands.Plane, Bands.Plane)!
            bands = Bands.surveyed(positions: positions, element: .float32, factors: false) { p in
                func layer(_ kind: Kind, _ name: String, _ x: Bands.Plane, _ y: Bands.Plane) {
                    let w = Dictionary(uniqueKeysWithValues: MiniMaxH3VAEEncoder.weights(kind, layer: name, cin: x.channels, cout: y.channels).map { ($0.name, $0.key) })
                    p.layer(MiniMaxH3VAEEncoder.function(kind, cin: x.channels, cout: y.channels), reads: [Bands.Read("x", x)], writes: [Bands.Write("y", y)],
                            weights: w, whole: true)
                }
                let picture = p.plane(3, rows: tile, width: tile)
                var x = p.plane(widths[0], rows: tile, width: tile)
                layer(.first, "encoder", picture, x)
                for (level, cout) in widths.enumerated() {
                    for i in 0..<2 {
                        let y = p.plane(cout, rows: x.rows, width: x.width)
                        layer(.resnet, "encoder.down.\(level).block.\(i)", x, y)
                        p.release(x)
                        x = y
                    }
                    if level < downs {
                        let y = p.plane(cout, rows: x.rows / 2, width: x.width / 2)
                        layer(.down, "encoder.down.\(level).downsample.conv", x, y)
                        p.release(x)
                        x = y
                    }
                }
                let moments = p.plane(MiniMaxH3VAEEncoder.momentChannels, rows: x.rows, width: x.width, apart: true)
                layer(.tail, "encoder", x, moments)
                ends = (picture, moments)
            }
            (picture, moments) = ends
        }

        /// The weights the calls read, each with its recipe.
        func residents(_ file: SafeTensors) -> [Weights.Entry] { bands.weights.map { ($0, $0, MiniMaxH3VAEEncoder.recipe($0, in: file)) } }
    }

    /// Every layer whole: the plan's bound on a band never binds; one candidate.
    static let positions = tile * tile

    /// **The stage's candidates under `budget`**: the one plan, its functions built and named (`BandStage.candidates`).
    static func candidates(path: String, budget: Int) throws -> (Plan, BandStage.Candidates) {
        let file = try SafeTensors(path), plan = Plan(positions: positions)
        let c = try BandStage.candidates("MiniMax-H3's video VAE encoder on tiles of \(tile)", prefix: "h3-vae-encoder", candidates: [positions],
                                         files: [file], residents: plan.residents(file), budget: budget) { _ in plan.bands }
        return (plan, c)
    }

    /// What `condition` would specialize under `budget`, nothing allocated.
    package static func prepare(path: String, budget: Int) throws -> [Preparation] {
        try BandStage.prepare(candidates(path: path, budget: budget).1)
    }

    /// Whether `condition` would hold under `budget`, nothing allocated (`BandStage.admit`).
    package static func admit(path: String, budget: Int) throws { try BandStage.admit(candidates(path: path, budget: budget).1) }

    // MARK: - The run

    /// **Each keyframe's condition latent** `[24, H/16, W/16]` (one latent frame), as `encode_vae_condition` gives it: the
    /// 8-bit RGB `pictures` (`[H, W, 3]` interleaved, already on the canvas) to ImageNet's scale in f32 (`/255`, `− mean`,
    /// `/ std`, each an f32 operation), the moments (`moments`, one opening for all), a sample of the posterior under
    /// torch's CPU generator of seed 42 for each (`DiagonalGaussianDistribution`: log-variance clamped to [−30, 20],
    /// σ = exp(½ · logvar), mean + σ · randn), rounded to f16, then `(z − latents_mean) / latents_std` in f32.
    package static func conditions(rgb pictures: [[UInt8]], height: Int, width: Int, path: String, budget: Int) async throws -> [[Float]] {
        try await moments(pictures.map { (planes(rgb: $0, height: height, width: width), height, width) }, path: path, budget: budget)
            .map { z in
                var noise = TorchNoise(seed: keyframeSeed)
                return sampled(z, noise: &noise)
            }
    }

    /// 8-bit RGB `[H, W, 3]` to the encoder's planes `[3, H, W]`: `/255`, `− pixel_mean`, `/ pixel_std`, each in f32.
    package static func planes(rgb pixels: [UInt8], height: Int, width: Int) -> [Float] {
        precondition(pixels.count == 3 * height * width, "h3 vae encoder: \(pixels.count) bytes for \(height) × \(width) RGB")
        var planes = [Float](repeating: 0, count: 3 * height * width)
        for ch in 0..<3 {
            let (m, s) = (MiniMaxH3ViT.pixelMean[ch], MiniMaxH3ViT.pixelStd[ch])
            for i in 0..<(height * width) { planes[ch * height * width + i] = (Float(pixels[3 * i + ch]) / 255 - m) / s }
        }
        return planes
    }

    /// The moments' posterior sampled off `noise` (its next `24 · plane` draws, as `randn` of the mean's shape takes
    /// them), rounded to f16 and normalized: what the DiT's condition rows read.
    package static func sampled(_ z: [Float], noise: inout TorchNoise) -> [Float] {
        let c = MiniMaxH3ViT.latentChannels, plane = z.count / momentChannels
        var draws = [Float](repeating: 0, count: c * plane)
        draws.withUnsafeMutableBufferPointer { noise.fill($0.baseAddress!, count: $0.count) }
        var out = [Float](repeating: 0, count: c * plane)
        for ch in 0..<c {
            for i in 0..<plane {
                let mean = z[ch * plane + i], logvar = min(max(z[(c + ch) * plane + i], -30), 20)
                let x = mean + expf(0.5 * logvar) * draws[ch * plane + i]
                out[ch * plane + i] = (Float(Float16(x)) - MiniMaxH3ViT.mean[ch]) / MiniMaxH3ViT.std[ch]
            }
        }
        return out
    }

    /// **The moments `[48, H/16, W/16]` of each picture's planes** (`[3, H, W]` already in ImageNet's scale, each its own
    /// size: sides multiples of 16, past one tile), its tiles through the stage at `path` opened once under `budget`,
    /// stitched as `_stitch_tiles` does in the latent.
    package static func moments(_ pictures: [(planes: [Float], height: Int, width: Int)], path: String, budget: Int) async throws -> [[Float]] {
        let (plan, c) = try candidates(path: path, budget: budget)
        let stage = try await BandStage.open(c)
        defer { _ = await stage.stage.close() }
        var all: [[Float]] = []
        for p in pictures { all.append(try await moments(p.planes, height: p.height, width: p.width, stage: stage, plan: plan)) }
        return all
    }

    private static func moments(_ pixels: [Float], height: Int, width: Int, stage: BandStage, plan: Plan) async throws -> [Float] {
        precondition(pixels.count == 3 * height * width, "h3 vae encoder: \(pixels.count) values for 3 × \(height) × \(width)")
        let rows = MiniMaxH3ViT.split(height), columns = MiniMaxH3ViT.split(width)
        let (lh, lw, n, k) = (height / factor, width / factor, tile / factor, momentChannels)
        var encoded = [[Float]](repeating: [], count: rows.starts.count * columns.starts.count)
        var out = [Float](repeating: .nan, count: k * lh * lw)
        var tileIn = [Float](repeating: 0, count: 3 * tile * tile)
        for (i, y0) in rows.starts.enumerated() {
            for (j, x0) in columns.starts.enumerated() {
                for ch in 0..<3 {
                    for y in 0..<tile {
                        let from = (ch * height + y0 + y) * width + x0, into = (ch * tile + y) * tile
                        for x in 0..<tile { tileIn[into + x] = pixels[from + x] }
                    }
                }
                stage.write(plan.picture, tileIn)
                _ = try await stage.run()
                let t = i * columns.starts.count + j
                encoded[t] = stage.values(plan.moments)
                // `_stitch_tiles`: the top overlap blended with the tile above as encoded, then the left with the one on
                // the left as encoded — both as the encoder gave them, never as blended (`row` is the encoded row) —,
                // weights `y / e` in f32; the bottom and right overlaps left to the tiles after.
                let eV = i > 0 ? rows.overlaps[i - 1] / factor : 0, eH = j > 0 ? columns.overlaps[j - 1] / factor : 0
                let keepH = n - (i < rows.overlaps.count ? rows.overlaps[i] / factor : 0)
                let keepW = n - (j < columns.overlaps.count ? columns.overlaps[j] / factor : 0)
                let current = encoded[t], above = i > 0 ? encoded[t - columns.starts.count] : current, left = j > 0 ? encoded[t - 1] : current
                let (ly, lx) = (y0 / factor, x0 / factor)
                for ch in 0..<k {
                    let p = ch * n * n
                    for y in 0..<keepH {
                        for x in 0..<keepW {
                            var v = current[p + y * n + x]
                            if y < eV {
                                let wb = Float(y) / Float(eV)
                                v = above[p + (n - eV + y) * n + x] * (1 - wb) + v * wb
                            }
                            if x < eH {
                                let wb = Float(x) / Float(eH)
                                v = left[p + y * n + n - eH + x] * (1 - wb) + v * wb
                            }
                            out[(ch * lh + ly + y) * lw + lx + x] = v
                        }
                    }
                }
            }
        }
        return out
    }
}
