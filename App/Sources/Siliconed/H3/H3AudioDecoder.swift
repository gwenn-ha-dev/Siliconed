import CoreAI
import Foundation
import Metal
import SiliCore

/// **MiniMax-H3's audio VAE decoder, BigVGAN as published**: the DiT's audio latent `[2, 32, n]` (the two stereo channels
/// as two rows, 40 latents a second) to its waveforms `[2, 800 n]` at 32 kHz in [−1, 1], as diffusers 0.43 runs
/// `AutoencoderKLMiniMaxH3Audio.decode` and the pipeline's decode step around it (`autoencoder_kl_minimax_h3_audio.py`,
/// `modular_pipelines/minimax_h3/decoders.py`).
///
///     latent · std + mean ─ dec_in_proj (1×1, 32 → 2048) ─ conv_pre (k 7, → 1024)                       the edge `pre`
///     stage i (×7): ConvTranspose (×r, k) ─ the mean of 3 AMP blocks (k 3, 7, 11)                       a group each
///     AMP block: for d in 1, 3, 5: x += conv(k, 1)(act(conv(k, d)(act(x))))    act: ↑2 · SnakeBeta · ↓2
///     act(SnakeBeta) ─ conv_post (k 7, → 1, no bias) ─ clamp [−1, 1]                                    the edge `post`
///
/// The channels halve at each stage, 1024 → 8, the length grows by 5 5 2 2 2 2 2: every stage's output is about the
/// same size (1.3 M values a channel at 5 s), so the whole clip runs at once, one call a stage, the shapes fixed by its
/// length.
///
/// What a port by analogy would miss:
///   - **Every convolution is weight-normed in the publisher's file**; Comfy-Org's, the one the app installs, has them
///     folded (`weight` alone): read as they are.
///   - **The transposed convolutions are written as convolutions of r · out channels** (Core AI has none): output
///     `m · r + q` of phase q reads inputs m − 1, m, m + 1 through taps `(1 − t) · r + q + p` of the kernel
///     (`p = (k − r) / 2`; 9 and 5, 4 and 2 both reach three inputs), the kernel laid so in the function, then the
///     phases interleaved.
///   - **The anti-aliased activation is two phases, never interleaved**: ↑2 is a transposed depthwise convolution of
///     the 12-tap Kaiser filter (×2, replicate padding), written as two 6-tap phases of a replicate-padded input;
///     SnakeBeta `x + sin²(eᵅ x) / (eᵝ + 10⁻⁹)` on each; ↓2 is the same filter at stride 2, a sum over both phases.
///     **The replicate padding of ↓2 crosses phases**: the samples before the first are the first (an even one), those
///     after the last the last (an odd one).
///   - **Every filter of the file is the same 12 taps** (`h3-video.py` asserts it: 254 buffers): one per stage is read.
///   - **The mean of the AMP blocks divides by 3**, after their sum.
///
/// Arithmetic: f32 throughout, the GPU's alone — the publisher keeps the whole audio VAE in f32 under a bf16 pipeline
/// (`_keep_in_fp32_modules`: "roughly 20 dB quieter decodes" in bf16). 65 M parameters, 260 MB.
package final class H3AudioDecoder {
    static let latentChannels = 32, inner = 2048, width = 1024
    /// `decoder_rates`, `decoder_kernel_sizes`, `resblock_kernel_sizes`, `resblock_dilation_sizes`.
    static let rates = [5, 5, 2, 2, 2, 2, 2], kernels = [9, 9, 4, 4, 4, 4, 4]
    static let blockKernels = [3, 7, 11], dilations = [1, 3, 5]
    /// The two stereo channels, decoded as two rows of one batch by the same mono network.
    package static let channels = 2
    /// Samples a latent (`prod(decoder_rates)`), and a second's.
    package static let hop = 800, sampleRate = 32_000

    /// `audio_latent_num_frames`: the audio latents of a video of `frames` frames at 24 a second, 40 a second, rounded.
    package static func latents(frames: Int) -> Int { Int((Double(frames) / 24 * 40).rounded(.toNearestOrAwayFromZero)) }

    /// The channels of stage i's input (i = 7: `conv_post`'s).
    static func channels(_ i: Int) -> Int { width >> i }

    /// The functions at `latents` latents a channel.
    struct Network: Sendable {
        let latents: Int

        func length(_ i: Int) -> Int { latents * rates.prefix(i).reduce(1, *) }

        typealias Argument = (name: String, shape: [Int])

        /// Stage i's weights by the file's keys, under the names its function reads.
        static func entries(_ i: Int) -> [Weights.Entry] {
            var out: [Weights.Entry] = [("up", "decoder.ups.\(i).0.weight", .float), ("up_bias", "decoder.ups.\(i).0.bias", .float),
                                        ("filter", "decoder.resblocks.\(3 * i).activations.0.upsample.filter", .float)]
            for j in 0..<3 {
                let p = "decoder.resblocks.\(3 * i + j)."
                for n in 0..<3 {
                    let q = "b\(j)_\(n)_"
                    out += [(q + "c1", p + "convs1.\(n).weight", .float), (q + "c1_bias", p + "convs1.\(n).bias", .float),
                            (q + "c2", p + "convs2.\(n).weight", .float), (q + "c2_bias", p + "convs2.\(n).bias", .float),
                            (q + "a1_alpha", p + "activations.\(2 * n).act.alpha", .float),
                            (q + "a1_beta", p + "activations.\(2 * n).act.beta", .float),
                            (q + "a2_alpha", p + "activations.\(2 * n + 1).act.alpha", .float),
                            (q + "a2_beta", p + "activations.\(2 * n + 1).act.beta", .float)]
                }
            }
            return out
        }

        static let edges: [Weights.Entry] = [
            ("dec_in_proj", "dec_in_proj.weight", .float), ("dec_in_proj_bias", "dec_in_proj.bias", .float),
            ("conv_pre", "decoder.conv_pre.weight", .float), ("conv_pre_bias", "decoder.conv_pre.bias", .float),
            ("post_alpha", "decoder.activation_post.act.alpha", .float), ("post_beta", "decoder.activation_post.act.beta", .float),
            ("post_filter", "decoder.activation_post.upsample.filter", .float), ("conv_post", "decoder.conv_post.weight", .float)]

        func arguments(_ function: String) -> [Argument] {
            let rows = H3AudioDecoder.channels, n = latents
            if function == "pre" {
                return [("latent", [rows, latentChannels * n]), ("dec_in_proj", [inner, latentChannels, 1]), ("dec_in_proj_bias", [inner]),
                        ("conv_pre", [width, inner, 7]), ("conv_pre_bias", [width])]
            }
            if function == "post" {
                let c = channels(7)
                return [("s7", [rows, c * length(7)]), ("post_alpha", [c]), ("post_beta", [c]), ("post_filter", [1, 1, 12]),
                        ("conv_post", [1, c, 7])]
            }
            guard function.hasPrefix("stage"), let i = Int(function.dropFirst(5)) else { preconditionFailure("h3 audio: no function \(function)") }
            let c = channels(i), o = channels(i + 1)
            var out: [Argument] = [("s\(i)", [rows, c * length(i)]), ("up", [c, o, kernels[i]]), ("up_bias", [o]), ("filter", [1, 1, 12])]
            for (j, k) in blockKernels.enumerated() {
                for n in 0..<3 {
                    let q = "b\(j)_\(n)_"
                    out += [(q + "c1", [o, o, k]), (q + "c1_bias", [o]), (q + "c2", [o, o, k]), (q + "c2_bias", [o]),
                            (q + "a1_alpha", [o]), (q + "a1_beta", [o]), (q + "a2_alpha", [o]), (q + "a2_beta", [o])]
                }
            }
            return out
        }

        /// `function` written op by op over both channels at once.
        func module(_ function: String) -> Aicode.Module {
            var m = Aicode.Module(arguments: arguments(function).map { ($0.name, Aicode.tensor($0.shape, .f32)) })
            let b = m.body, names = m.argumentNames, rows = H3AudioDecoder.channels
            func a(_ name: String) -> Int { names.firstIndex(of: name)! }
            func f32(_ shape: [Int]) -> Aicode.Entry { Aicode.tensor(shape, .f32) }
            /// `nn.Conv1d(c, o, k, dilation: d, padding: (k·d − d) / 2)` over `[rows, c, l]`, its bias.
            func conv(_ x: Int, _ w: String, out o: Int, kernel k: Int, dilation d: Int, length l: Int, bias: Bool = true) -> Int {
                let y = b.convolution(x, a(w), stride: [1], padding: [(k * d - d) / 2], dilation: [d], groups: 1, result: f32([rows, o, l]))
                return bias ? b.binary(.add, y, b.reshape(a(w + "_bias"), [o, 1])) : y
            }
            /// `x` along its last axis with `left` copies of its first value before and `right` of `last` after.
            func edges(_ x: Int, left: Int, first: Int, right: Int, last: Int) -> Int {
                b.concat(Array(repeating: first, count: left) + [x] + Array(repeating: last, count: right), axis: 2)
            }
            func ends(_ x: Int, _ l: Int) -> (Int, Int) { (b.slice(x, axis: 2, start: 0, size: 1), b.slice(x, axis: 2, start: l - 1, size: 1)) }

            /// The filter's taps as the two phases read them: ↑2's `[2, 7]` (even outputs 2·h[11 − 2t] at t < 6, odd
            /// outputs 2·h[12 − 2t] at t ≥ 1, over the input padded by 3), ↓2's `[2, 6]` (the even samples' h[2t + 1],
            /// the odd ones' h[2t]); each a row `[1, ·]` to repeat over the channels.
            func phases(_ filter: String) -> (up: Int, down: Int) {
                let h = b.reshape(a(filter), [12])
                let tap = (0..<12).map { b.slice(h, axis: 0, start: $0, size: 1) }, zero = b.scale("mul", tap[0], 0)
                let up = (0..<6).map { tap[11 - 2 * $0] } + [zero, zero] + (0..<6).map { tap[10 - 2 * $0] }
                let down = (0..<6).map { tap[2 * $0 + 1] } + (0..<6).map { tap[2 * $0] }
                return (b.scale("mul", b.reshape(b.concat(up, axis: 0), [1, 14]), 2), b.reshape(b.concat(down, axis: 0), [1, 12]))
            }
            /// **`Activation1d(SnakeBeta)` over `[rows, c, l]`**: ↑2 by phases, SnakeBeta on each, ↓2 summing both.
            func activation(_ x: Int, _ name: String, channels c: Int, length l: Int, filter: (up: Int, down: Int)) -> Int {
                let (first, last) = ends(x, l)
                let up = b.reshape(b.repeated(filter.up, c), [2 * c, 1, 7])
                let u = b.reshape(b.convolution(edges(x, left: 3, first: first, right: 3, last: last), up, stride: [1], padding: [0],
                                                dilation: [1], groups: c, result: f32([rows, 2 * c, l])), [rows, c, 2, l])
                // SnakeBeta: alpha and beta in log space, `[c]`, over both phases alike.
                let alpha = b.reshape(b.exp(a(name + "_alpha")), [c, 1, 1])
                let inverse = b.reshape(b.binary(.divide, b.scalar(1, .f32), b.scale("add", b.exp(a(name + "_beta")), 1e-9)), [c, 1, 1])
                let s = b.primitive("sin", b.binary(.mul, alpha, u))
                let snake = b.binary(.add, u, b.binary(.mul, inverse, b.binary(.mul, s, s)))
                let even = b.reshape(b.slice(snake, axis: 2, start: 0, size: 1), [rows, c, l])
                let odd = b.reshape(b.slice(snake, axis: 2, start: 1, size: 1), [rows, c, l])
                // The samples before the first are the first (even), after the last the last (odd): 5 and 6 of them.
                let (head, _) = ends(even, l), (_, tail) = ends(odd, l)
                let both = b.concat([b.reshape(edges(even, left: 2, first: head, right: 3, last: tail), [rows, c, 1, l + 5]),
                                     b.reshape(edges(odd, left: 3, first: head, right: 2, last: tail), [rows, c, 1, l + 5])], axis: 2)
                let down = b.reshape(b.repeated(filter.down, c), [c, 2, 6])
                return b.convolution(b.reshape(both, [rows, 2 * c, l + 5]), down, stride: [1], padding: [0], dilation: [1], groups: c,
                                     result: f32([rows, c, l]))
            }

            switch function {
            case "pre":
                let x = b.reshape(a("latent"), [rows, latentChannels, latents])
                let h = conv(x, "dec_in_proj", out: inner, kernel: 1, dilation: 1, length: latents)
                m.outputs = [("s0", b.reshape(conv(h, "conv_pre", out: width, kernel: 7, dilation: 1, length: latents), [rows, width * latents]))]
            case "post":
                let c = channels(7), l = length(7)
                let filter = phases("post_filter")
                let y = conv(activation(b.reshape(a("s7"), [rows, c, l]), "post", channels: c, length: l, filter: filter),
                             "conv_post", out: 1, kernel: 7, dilation: 1, length: l, bias: false)
                m.outputs = [("audio", b.reshape(b.elementwise("minimum", b.elementwise("maximum", y, b.scalar(-1, .f32)), b.scalar(1, .f32)),
                                                 [rows, l]))]
            default:
                let i = Int(function.dropFirst(5))!, c = channels(i), o = channels(i + 1), l = length(i), r = rates[i], k = kernels[i]
                let p = (k - r) / 2, lo = l * r
                // The transposed convolution: kernel `[c, o, k]` laid `[o · r, c, 3]`, tap t of phase q its `(1 − t)·r + q + p`.
                let w = a("up"), zero = b.scale("mul", b.slice(w, axis: 2, start: 0, size: 1), 0)
                let taps = (0..<3).map { t in
                    b.reshape(b.concat((0..<r).map { q in
                        let at = (1 - t) * r + q + p
                        return at >= 0 && at < k ? b.slice(w, axis: 2, start: at, size: 1) : zero
                    }, axis: 2), [c, o * r, 1])
                }
                let phased = b.transpose(b.concat(taps, axis: 2), [1, 0, 2])
                let y = b.convolution(b.reshape(a("s\(i)"), [rows, c, l]), phased, stride: [1], padding: [1], dilation: [1], groups: 1,
                                      result: f32([rows, o * r, l]))
                let interleaved = b.reshape(b.transpose(b.reshape(y, [rows, o, r, l]), [0, 1, 3, 2]), [rows, o, lo])
                let x = b.binary(.add, interleaved, b.reshape(a("up_bias"), [o, 1]))
                let filter = phases("filter")
                var sum: Int? = nil
                for (j, kj) in blockKernels.enumerated() {
                    var h = x
                    for (n, d) in dilations.enumerated() {
                        let q = "b\(j)_\(n)_"
                        let r1 = conv(activation(h, q + "a1", channels: o, length: lo, filter: filter), q + "c1", out: o, kernel: kj, dilation: d, length: lo)
                        let r2 = conv(activation(r1, q + "a2", channels: o, length: lo, filter: filter), q + "c2", out: o, kernel: kj, dilation: 1, length: lo)
                        h = b.binary(.add, r2, h)
                    }
                    sum = sum.map { b.binary(.add, $0, h) } ?? h
                }
                m.outputs = [("s\(i + 1)", b.reshape(b.scale("divide", sum!, 3), [rows, o * lo]))]
            }
            return m
        }

        /// **What the decoder needs**: the latent, each stage's output in f32 (the last, the waveforms, apart); the
        /// edges' weights resident; each stage a group, read once.
        func declaration() -> Layers.Declaration {
            var d = Layers.Declaration("MiniMax-H3's audio VAE decoder on \(latents) latents", rows: H3AudioDecoder.channels)
            d.perRow = [.init("latent", width: latentChannels * latents, .float32)]
                + (0...7).map { .init("s\($0)", width: channels($0) * length($0), .float32) }
                + [.init("audio", width: length(7), .float32, apart: true)]
            d.residents = Self.edges
            d.layers = (0..<7).map { Block.Group("audio\($0)", form: "stage\($0)", weights: Self.entries($0)) }
            for i in 0..<7 { d.kinds["stage\(i)"] = { _ in module("stage\(i)") } }
            d.edges["pre"] = { _ in module("pre") }
            d.edges["post"] = { _ in module("post") }
            return d
        }
    }

    private let network: Network
    private let layers: Layers
    /// `latents_mean`, `latents_std` of the file (the publisher's `audio_vae/config.json`, the same 32 floats).
    private let mean, std: [Float]

    private init(_ network: Network, layers: Layers, mean: [Float], std: [Float]) {
        (self.network, self.layers, self.mean, self.std) = (network, layers, mean, std)
    }

    /// The decoder of `latents` latents a channel from the VAE at `path`, its stage planned under `budget`.
    package static func open(path: String, latents: Int, budget: Int) async throws -> H3AudioDecoder {
        guard let device = MTLCreateSystemDefaultDevice() else { throw ProgramError("no Metal device") }
        let file = try SafeTensors(path), network = Network(latents: latents)
        let mean = try file.floats("latents_mean"), std = try file.floats("latents_std")
        let layers = try await Layers.open(device, network.declaration(), files: [file], budget: budget)
        return H3AudioDecoder(network, layers: layers, mean: mean, std: std)
    }

    /// Whether the decoder holds under `budget` over the floor the render gives back (`Layers.admit`).
    package static func admit(path: String, latents: Int, budget: Int) throws {
        try Layers.admit(Network(latents: latents).declaration(), files: [try SafeTensors(path)], budget: budget)
    }

    /// What `open` would specialize under `budget` (`Layers.prepare`): its functions at `latents` latents a channel.
    package static func prepare(path: String, latents: Int, budget: Int) throws -> [Preparation] {
        try Layers.prepare(Network(latents: latents).declaration(), files: [try SafeTensors(path)], budget: budget)
    }

    package var described: String { layers.stage.plan.line }
    package var stage: SiliCore.Stage { layers.stage }

    /// **The DiT's audio latent `[2, 32, n]` to the two channels' waveforms `[2, 800 n]`** in [−1, 1], handed to `sink`
    /// as the stage holds them: `· std + mean` as the pipeline does, then the network.
    package func waveforms(_ latent: [Float], sink: (UnsafeBufferPointer<Float>) throws -> Void) async throws {
        let n = network.latents, c = Self.latentChannels
        precondition(latent.count == Self.channels * c * n, "h3 audio: \(latent.count) values for [2, \(c), \(n)]")
        let rows = (await layers.rows("latent")).assumingMemoryBound(to: Float.self)
        for channel in 0..<Self.channels {
            for k in 0..<c {
                let at = (channel * c + k) * n, (s, m) = (std[k], mean[k])
                for t in 0..<n { rows[at + t] = latent[at + t] * s + m }
            }
        }
        try await layers.call("pre")
        try await layers.forward()
        try await layers.call("post")
        let audio = (await layers.rows("audio")).assumingMemoryBound(to: Float.self)
        try sink(UnsafeBufferPointer(start: audio, count: Self.channels * network.length(7)))
    }

    /// Everything let go.
    package func close() async { await layers.close() }
}
