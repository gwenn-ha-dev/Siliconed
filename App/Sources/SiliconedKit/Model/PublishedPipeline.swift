import Foundation
import Synchronization
import SiliCore

/// **A published pipeline's data**: what its own code does around its models, recorded by running it as published, its
/// models replaced by stand-ins that note what they receive (the reader that traces it is not in this repository).
/// One file a pipeline, `Pipelines/<owner>--<name>.pipeline.json`, at the revision it was traced from:
///
///     sigmas            for each number of steps asked up to 200, the σ the scheduler walks, ending in 0, as the
///                       published scheduler computes them (float32, to the bit), decreasing: `steps + 1` values, or
///                       fewer (a scheduler that removes duplicates), or a schedule of its own whatever the number asked;
///                       none for a number the pipeline refuses
///     timesteps         the scheduler's timestep t at σ: `σ · train_timesteps` (diffusers'), or `1 − σ` (t = 1 clean)
///     time              what the denoiser is told at σ, a form of t
///     given             what the pipeline hands its denoiser anew at each step or once a generation, by role (the
///                       latent, the time, the text states): a graph's inputs carry their role (`NeutralGraph.roles`)
///     streams           the same four for each other scheduler of the pipeline, by its name (rows of another kind, an
///                       audio track, stepped by their own scheduler in the same denoiser call)
///     guidance          how a step combines its denoiser calls, without guidance and with it; the sign of what reaches
///                       the scheduler
///     template          the text around the prompt the text encoder is handed, its cut and padding, what an
///                       empty prompt becomes, the states it keeps, and the reference pictures' places
///     keyframes         a video's: the seed each one's latent is sampled under, the t it is held at
///     references        an edit's: the t each one's latent is held at
///
/// A pipeline whose code does something else (σ that depend on the size, a guidance that is not linear, a time in no
/// known form) is refused by the reader: such a file is never written.
package struct PublishedPipeline: Sendable, Decodable, Equatable {
    package let repo: String
    package let revision: String
    /// The schedule of the denoiser's main rows (the pipeline's `scheduler`).
    package let schedule: Schedule
    /// Another scheduler's, by its name.
    package let streams: [String: Schedule]
    /// **What the denoiser is handed anew at each step, or once a generation**, by role.
    package let given: [String: Given]
    package enum Given: String, Sendable, Decodable, Equatable { case step, generation }
    package let guidance: Guidance
    package let template: Template
    /// The published pipeline's own defaults (its `__call__`'s): those of the model it was written for.
    package let defaults: Defaults
    /// **What its VAE's decoder is handed of the final latent**; `nil`, a pipeline the reader did not trace to its decoder.
    package let latent: Latent?
    /// **What its soundtrack's decoder is handed and gives** (a video's sound); `nil`, a pipeline with no sound.
    package let sound: Sound?
    /// **What it fixes for a video's keyframes**; `nil`, a pipeline that takes none.
    package let keyframes: Keyframes?
    /// **What it fixes for an edit's references**; `nil`, a pipeline that takes none or hands them clean.
    package let references: References?

    /// **A video's keyframes**, constants of the pipeline, traced: the `seed` each one's posterior is sampled under, a
    /// generator of its own, never the request's; the t each latent is noised to and `held` at, `max(t, held)` at a step.
    package struct Keyframes: Sendable, Decodable, Equatable {
        package let seed: UInt64
        package let held: Float
    }

    /// **An edit's references**, a constant of the pipeline, traced: the t each one's latent is noised to and `held` at,
    /// the same at every step.
    package struct References: Sendable, Decodable, Equatable {
        package let held: Float
    }

    /// **A soundtrack's decode step**, traced: the form of what the pipeline hands its sound's decoder of the final latent
    /// as it lays it out `[channels, C, n]` (of `Latent.Form`'s: `z*std+mean` in f32, the one a sound's decoder is handed
    /// so far), with the decoder's tables by channel; the decoder's batch, a channel of the sound each (stereo: 2); and
    /// the rate of the waveforms the step leaves, the decoder's as given.
    package struct Sound: Sendable, Decodable, Equatable {
        package let form: Latent.Form
        package let mean: [Float], std: [Float]
        package let channels: Int
        package let rate: Int

        /// **What the decoder reads of a final latent** `[channels, C, n]`.
        package func decoded(_ latent: [Float]) -> [Float] {
            let n = latent.count / (channels * mean.count)
            var out = latent
            for b in 0..<channels {
                for c in mean.indices {
                    let at = (b * mean.count + c) * n, (m, s) = (mean[c], std[c])
                    for t in at..<(at + n) { out[t] = latent[t] * s + m }
                }
            }
            return out
        }
    }

    /// **The latent's normalization**: the form of what the pipeline hands its VAE's decoder (traced to the bit), with
    /// the VAE's values it reads: tables by channel, two factors, or its batch-norm's statistics (tensors of its file, by
    /// name); and what the pipeline does to the decoder's picture before its postprocessing (`picture`). The encoder's is
    /// the form's own counterpart, as the same pipelines' image steps write it: a pipeline that takes no image to start
    /// from (Krea 2's, MOSS-Image's) does not show it.
    package struct Latent: Sendable, Decodable, Equatable {
        package enum Form: String, Sendable, Decodable, Equatable {
            /// `latents / (1 / std) + mean` in bf16: the latent and both tables brought to bf16, `1 / std` a bf16
            /// quotient, each operation rounded (diffusers' Qwen-Image VAE steps). Its encoder's: `(z − mean) / std`,
            /// the tables bf16, each operation rounded (`encode_vae_image`).
            case inverseStd = "bf16(z/bf16(1/std)+mean)"
            /// `latents · std + mean` in bf16: the latent and both tables brought to bf16, the product and the sum each
            /// rounded (diffusers' Qwen-Image-2.1 pipeline). Its encoder's: `(z − mean) / std`, the same roundings as
            /// `inverseStd`'s (`_encode_vae_image`).
            case product = "bf16(z*std+mean)"
            /// `latents · std + mean` in f32, the tables f32 (MiniMax-H3-Image's decode step, its VAE run in f32). Its
            /// encoder's: `(z − mean) / std` in f32, on the posterior's sample (`MiniMaxH3ImageEditVaeEncoderStep`).
            case product32 = "z*std+mean"
            /// `latents / scaling + shift`, the latent brought to bf16, the two factors f32 (Python floats), the quotient
            /// and the sum each rounded to bf16 (Flux's VAE under Z-Image's pipeline). Its encoder's: `(z − shift) ·
            /// scaling`, the same roundings.
            case factors = "bf16(z/scaling+shift)"
            /// `z · √(var + eps) + mean` in f32, the batch-norm's running statistics of the VAE's file, then each cell of
            /// the DiT's latent laid out again as `patch` rows and columns of the VAE's (channel `(k·p + a)·q + b` of
            /// `(i, j)` to channel `k` of `(p·i + a, q·j + b)`; FLUX.2's VAE under MOSS-Image's pipeline). Its encoder's:
            /// the cells gathered, then `(z − mean) / √(var + eps)` (`Flux2Pipeline._patchify_latents`).
            case batchNorm = "unpatchify(z*sqrt(var+eps)+mean)"
            /// The same in bf16: the latent, the statistics and each operation rounded (FLUX.2 [klein]'s own pipeline).
            case batchNorm16 = "bf16(unpatchify(z*sqrt(var+eps)+mean))"
            /// `z · std + mean` in f32, the pipeline's own tables, then each cell of the DiT's latent laid out again as `patch`
            /// rows and columns of the VAE's, its place before its channel (channel `(a·q + b)·C + k` of `(i, j)` to channel `k`
            /// of `(p·i + a, q·j + b)`), brought to bf16 (Ideogram 4.6). Its encoder's: the cells gathered, then `(z − mean) / std`.
            case cells = "bf16(cells(z*std+mean))"

            /// Whether its tables are the batch-norm's statistics, in the VAE's file.
            var batchNorms: Bool { self == .batchNorm || self == .batchNorm16 }
        }
        /// What the pipeline does to the decoder's picture before its postprocessing (which clamps it to [0, 1] once
        /// brought there, so that a picture rendered is the same either way; a check of the decoder reads it here).
        package enum Picture: String, Sendable, Decodable, Equatable {
            case clamp = "clamp(-1,1)"
            /// A decoder that gives ImageNet's scale: `x · pixel_std + pixel_mean` in f32, clamped to [0, 1], then
            /// truncated to 8 bits where the postprocessing would round (`(x · 255).to(uint8) / 255`).
            case imageNet = "trunc8(clamp(x*pixel_std+pixel_mean,0,1))"
            /// The same, not truncated: a postprocessing that rounds the frames to 8 bits itself (a video's,
            /// `VideoProcessor.postprocess_video`; MiniMax H3's decode step).
            case imageNetUnrounded = "clamp(x*pixel_std+pixel_mean,0,1)"

            /// Whether it undoes ImageNet's scale by the pipeline's tables (`pixelMean`, `pixelStd`).
            package var imageNetScale: Bool { self != .clamp }
        }
        package let form: Form
        /// The tables by channel (`inverseStd`, `product`).
        package let mean: [Float]?
        package let std: [Float]?
        /// The two factors (`factors`).
        package let scaling: Float?
        package let shift: Float?
        /// The batch-norm's statistics by their tensors' names in the VAE's file, its eps, a cell's rows and columns (`batchNorm`, `batchNorm16`).
        package let runningMean: String?, runningVar: String?
        package let eps: Float?
        package let patch: [Int]?
        package let picture: Picture?
        /// The pipeline's tables of the pixels by plane (`imageNet`, `imageNetUnrounded`).
        package let pixelMean: [Float]?, pixelStd: [Float]?

        private enum CodingKeys: String, CodingKey {
            case form, mean, std, scaling, shift, eps, patch, picture
            case runningMean = "running_mean", runningVar = "running_var", pixelMean = "pixel_mean", pixelStd = "pixel_std"
        }

        /// **Whether the `bf16(…)` forms round**: the pipeline brings the latent and its tables to its VAE's own type
        /// (`latents.to(vae.dtype)`), traced in bf16. A VAE's file in fp32 is one the pipeline would run in f32: no rounding.
        private var rounds = true
        /// **The normalization beside a VAE whose file is of `format`**, as the VAE's own arithmetic follows it (`GraphPlanes.emission`).
        package func beside(_ format: WeightFormat?) -> Latent {
            var latent = self
            latent.rounds = format != .fp32
            return latent
        }
        private func rounded(_ x: Float) -> Float { rounds ? BFloat.round(x) : x }

        /// The channels its tables say; nil under two factors, which hold for any, and where its file holds them.
        package var channels: Int? { mean?.count }
        /// **The tensors of the VAE's file it reads**, by name: the batch-norm's statistics; none for the other forms.
        package var tensors: [String] { form.batchNorms ? [runningMean!, runningVar!] : [] }
        /// The VAE's latent rows and columns a cell of the DiT's latent holds: `patch`, 1 × 1 for the other forms.
        package var cell: (rows: Int, columns: Int) { patch.map { ($0[0], $0[1]) } ?? (1, 1) }

        /// The batch-norm's means and `√(var + eps)`, by channel, from the file's `tensors`.
        private func statistics(_ tensors: [String: [Float]]) -> (mean: [Float], sigma: [Float]) {
            guard let mean = tensors[runningMean!], let variance = tensors[runningVar!] else { preconditionFailure("the VAE's statistics before its latent") }
            guard form == .batchNorm16 else { return (mean, variance.map { ($0 + eps!).squareRoot() }) }
            return (mean.map(rounded), variance.map { rounded(rounded(rounded($0) + eps!).squareRoot()) })
        }

        /// **What the decoder reads of a final latent** `[C, h, w]` of `width` columns, its file's `tensors` given (`batchNorm`):
        /// `[C, h, w]` under the forms by channel, `[C / (p·q), p·h, q·w]` under the batch-norm's and `cells`.
        package func decoded(_ latent: [Float], width: Int, tensors: [String: [Float]] = [:]) -> [Float] {
            var out = latent
            switch form {
            case .inverseStd:
                let (mean, std) = (mean!, std!), plane = latent.count / mean.count
                for c in 0..<mean.count {
                    let inverse = rounded(1 / rounded(std[c])), shift = rounded(mean[c])
                    for i in c * plane..<(c + 1) * plane { out[i] = rounded(rounded(rounded(latent[i]) / inverse) + shift) }
                }
            case .product:
                let (mean, std) = (mean!, std!), plane = latent.count / mean.count
                for c in 0..<mean.count {
                    let scale = rounded(std[c]), shift = rounded(mean[c])
                    for i in c * plane..<(c + 1) * plane { out[i] = rounded(rounded(rounded(latent[i]) * scale) + shift) }
                }
            case .product32:
                let (mean, std) = (mean!, std!), plane = latent.count / mean.count
                for c in 0..<mean.count {
                    for i in c * plane..<(c + 1) * plane { out[i] = latent[i] * std[c] + mean[c] }
                }
            case .factors:
                let (scaling, shift) = (scaling!, shift!)
                for i in latent.indices { out[i] = rounded(rounded(rounded(latent[i]) / scaling) + shift) }
            case .batchNorm, .batchNorm16:
                let round = form == .batchNorm16 ? rounded : { $0 }
                let s = statistics(tensors), (p, q) = cell, w = width, h = latent.count / (s.mean.count * width)
                for c in 0..<s.mean.count {
                    let (k, a, b) = (c / (p * q), (c / q) % p, c % q)
                    for i in 0..<h { for j in 0..<w {
                        out[(k * p * h + p * i + a) * q * w + q * j + b] = round(round(round(latent[(c * h + i) * w + j]) * s.sigma[c]) + s.mean[c])
                    } }
                }
            case .cells:
                let (mean, std) = (mean!, std!), (p, q) = cell, w = width, h = latent.count / (mean.count * width), channels = mean.count / (p * q)
                for c in 0..<mean.count {
                    let (k, a, b) = (c % channels, c / channels / q, c / channels % q)
                    for i in 0..<h { for j in 0..<w {
                        out[(k * p * h + p * i + a) * q * w + q * j + b] = rounded(latent[(c * h + i) * w + j] * std[c] + mean[c])
                    } }
                }
            }
            return out
        }

        /// **A picture's latent as the DiT reads it**, from its encoder's output `[C, H, W]` of `width` columns, its file's
        /// `tensors` given (`batchNorm`): the same shape out under the forms by channel, `[C·p·q, H / p, W / q]` under `batchNorm` and `cells`.
        package func encoded(_ latent: [Float], width: Int, tensors: [String: [Float]] = [:]) -> [Float] {
            var out = latent
            switch form {
            case .inverseStd, .product:
                let (mean, std) = (mean!, std!), plane = latent.count / mean.count
                for c in 0..<mean.count {
                    let scale = rounded(std[c]), shift = rounded(mean[c])
                    for i in c * plane..<(c + 1) * plane { out[i] = rounded(rounded(rounded(latent[i]) - shift) / scale) }
                }
            case .product32:
                let (mean, std) = (mean!, std!), plane = latent.count / mean.count
                for c in 0..<mean.count {
                    for i in c * plane..<(c + 1) * plane { out[i] = (latent[i] - mean[c]) / std[c] }
                }
            case .factors:
                let (scaling, shift) = (scaling!, shift!)
                for i in latent.indices { out[i] = rounded(rounded(rounded(latent[i]) - shift) * scaling) }
            case .batchNorm, .batchNorm16:
                let round = form == .batchNorm16 ? rounded : { $0 }
                let s = statistics(tensors), (p, q) = cell, height = latent.count * p * q / (s.mean.count * width)
                let (h, w) = (height / p, width / q)
                for c in 0..<s.mean.count {
                    let (k, a, b) = (c / (p * q), (c / q) % p, c % q)
                    for i in 0..<h { for j in 0..<w {
                        out[(c * h + i) * w + j] = round(round(round(latent[(k * height + p * i + a) * width + q * j + b]) - s.mean[c]) / s.sigma[c])
                    } }
                }
            case .cells:
                let (mean, std) = (mean!, std!), (p, q) = cell, height = latent.count * p * q / (mean.count * width), channels = mean.count / (p * q)
                let (h, w) = (height / p, width / q)
                for c in 0..<mean.count {
                    let (k, a, b) = (c % channels, c / channels / q, c / channels % q)
                    for i in 0..<h { for j in 0..<w {
                        out[(c * h + i) * w + j] = (latent[(k * height + p * i + a) * width + q * j + b] - mean[c]) / std[c]
                    } }
                }
            }
            return out
        }
    }

    /// **A scheduler's walk**: its σ by number of steps asked — a table, or one handed to a shift by the picture's
    /// size —, its timestep at σ, what the denoiser is told.
    package struct Schedule: Sendable, Decodable, Equatable {
        package let timesteps: Timesteps
        /// `num_train_timesteps`, under `σ · train_timesteps` alone.
        package let trainTimesteps: Int?
        package let spacing: Spacing
        package let time: Time

        /// **Its σ by number of steps asked**: those walked at any size (`table`, ending in 0), or, where they depend on
        /// the size, those the pipeline hands its scheduler — the same at every size, one a step, no final 0 — and the
        /// shift the scheduler applies to them.
        package enum Spacing: Sendable, Equatable {
            case table([Int: [Float]])
            case shifted(inputs: [Int: [Float]], Shift)
            /// A logit-normal schedule the pipeline computes itself: a table of `steps + 1` σ from 1 to 0, moved by the size.
            case logit(inputs: [Int: [Double]], Logit)
        }

        /// The walked σ of a scheduler whose σ do not depend on the size; empty for one that shifts by it.
        package var sigmas: [Int: [Float]] {
            if case .table(let tables) = spacing { return tables }
            return [:]
        }

        /// **The steps walked by number of steps asked**, at any size.
        var steps: [Int: Int] {
            switch spacing {
            case .table(let tables): tables.mapValues { $0.count - 1 }
            case .shifted(let inputs, _): inputs.mapValues(\.count)
            case .logit(let inputs, _): inputs.mapValues { $0.count - 1 }
            }
        }

        /// **The σ walked when `n` steps are asked**, for a picture of `height` × `width` pixels.
        func sigmas(asked n: Int, height: Int, width: Int) -> [Float]? {
            switch spacing {
            case .table(let tables): tables[n]
            case .shifted(let inputs, let shift): inputs[n].map { shift.walked($0, height: height, width: width) }
            case .logit(let inputs, let shift): inputs[n].map { shift.walked($0, height: height, width: width) }
            }
        }

        /// **A logit-normal schedule's shift** (Ideogram 4.6): `mu` linear in the logarithm of the picture's pixels, every σ moved
        /// by it, then held within two bounds — the walk begins just under 1 and ends just over 0.
        package struct Logit: Sendable, Decodable, Equatable {
            package let baseMu: Double, alpha: Double, basePixels: Int, least: Double, most: Double
            enum Keys: String, CodingKey { case type, terminal, alpha, least, most, baseMu = "base_mu", basePixels = "base_pixels" }

            package init(from decoder: any Decoder) throws {
                let c = try decoder.container(keyedBy: Keys.self)
                baseMu = try c.decode(Double.self, forKey: .baseMu)
                alpha = try c.decode(Double.self, forKey: .alpha)
                basePixels = try c.decode(Int.self, forKey: .basePixels)
                least = try c.decode(Double.self, forKey: .least)
                most = try c.decode(Double.self, forKey: .most)
                guard try c.decode(String.self, forKey: .type) == "exponential", try c.decode(Double?.self, forKey: .terminal) == nil,
                      basePixels > 0, 0 < least, least < most, most < 1 else {
                    throw DecodingError.dataCorruptedError(forKey: .type, in: c, debugDescription: "no logit-normal shift of this form")
                }
            }

            /// In f64, each σ rounded once: the time `1 − σ` told in bf16 is then the published one but for 1 in 4 000.
            package func walked(_ inputs: [Double], height: Int, width: Int) -> [Float] {
                let e = exp(baseMu + alpha * log(Double(height * width) / Double(basePixels)))
                return inputs.map { Float(min(max($0 == 0 ? 0 : e / (e + (1 / $0 - 1)), least), most)) }
            }
        }

        /// **diffusers' dynamic shift** (`FlowMatchEulerDiscreteScheduler`): `mu` by the picture's tokens (`Law`), every σ moved by it, then, with a `terminal`, stretched so that the last is it.
        package struct Shift: Sendable, Decodable, Equatable {
            package enum Kind: String, Sendable, Decodable, Equatable { case exponential, linear }
            package enum Rounding: String, Sendable, Decodable, Equatable { case down, up }
            package let type: Kind
            package let terminal: Double?
            package let law: Law
            /// A token every `pixels` of a side, the side first rounded to `multiple`.
            package let pixels: Int, multiple: Int
            package let rounding: Rounding

            /// **`mu` by the picture's tokens.**
            package enum Law: Sendable, Equatable {
                /// `base_shift` at `base_seq` tokens and `max_shift` at `max_seq`, linear through both, beyond too.
                case linear(baseSeq: Int, maxSeq: Int, baseShift: Double, maxShift: Double)
                /// FLUX.2's: a line for `few` steps and one for `many`, linear in the number of steps through both; past
                /// `beyond` tokens, the line of `many` at any number of steps.
                case bySteps(few: Line, many: Line, beyond: Int)
                package struct Line: Sendable, Equatable { package let steps: Int, slope: Double, base: Double }
            }

            private enum Keys: String, CodingKey, CaseIterable {
                case type, terminal, pixels, multiple, rounding
                case baseSeq = "base_seq", maxSeq = "max_seq", baseShift = "base_shift", maxShift = "max_shift"
                case fewSteps = "few_steps", fewSlope = "few_slope", fewBase = "few_base"
                case manySteps = "many_steps", manySlope = "many_slope", manyBase = "many_base", beyond
                static let linear: Set<Keys> = [.baseSeq, .maxSeq, .baseShift, .maxShift]
                static let bySteps: Set<Keys> = [.fewSteps, .fewSlope, .fewBase, .manySteps, .manySlope, .manyBase, .beyond]
            }
            private struct AnyKey: CodingKey {
                let stringValue: String
                var intValue: Int? { nil }
                init(stringValue: String) { self.stringValue = stringValue }
                init?(intValue: Int) { nil }
            }

            /// A key that is none of these is an operation the walk would miss: refused.
            package init(from decoder: any Decoder) throws {
                let c = try decoder.container(keyedBy: Keys.self)
                let stepped = c.contains(.beyond)
                let known = Set(Set(Keys.allCases).subtracting(stepped ? Keys.linear : Keys.bySteps).map(\.rawValue))
                let extra = try decoder.container(keyedBy: AnyKey.self).allKeys.map(\.stringValue).filter { !known.contains($0) }
                type = try c.decode(Kind.self, forKey: .type)
                terminal = try c.decode(Double?.self, forKey: .terminal)
                let ordered: Bool
                if stepped {
                    let few = Law.Line(steps: try c.decode(Int.self, forKey: .fewSteps), slope: try c.decode(Double.self, forKey: .fewSlope),
                                       base: try c.decode(Double.self, forKey: .fewBase))
                    let many = Law.Line(steps: try c.decode(Int.self, forKey: .manySteps), slope: try c.decode(Double.self, forKey: .manySlope),
                                        base: try c.decode(Double.self, forKey: .manyBase))
                    law = .bySteps(few: few, many: many, beyond: try c.decode(Int.self, forKey: .beyond))
                    ordered = many.steps > few.steps
                } else {
                    let (base, most) = (try c.decode(Int.self, forKey: .baseSeq), try c.decode(Int.self, forKey: .maxSeq))
                    law = .linear(baseSeq: base, maxSeq: most, baseShift: try c.decode(Double.self, forKey: .baseShift),
                                  maxShift: try c.decode(Double.self, forKey: .maxShift))
                    ordered = most > base
                }
                pixels = try c.decode(Int.self, forKey: .pixels)
                multiple = try c.decode(Int.self, forKey: .multiple)
                rounding = try c.decode(Rounding.self, forKey: .rounding)
                guard extra.isEmpty, ordered, pixels >= 1, multiple >= 1, terminal.map({ $0 > 0 && $0 < 1 }) ?? true else {
                    throw DecodingError.dataCorrupted(.init(codingPath: c.codingPath,
                                                            debugDescription: "no dynamic shift of this form" + (extra.isEmpty ? "" : ": \(extra.sorted())")))
                }
            }

            /// **`mu` for a picture of `height` × `width` pixels in `steps` steps**, in float64, in the published order of
            /// operations.
            package func mu(height: Int, width: Int, steps: Int) -> Double {
                let side = { (v: Int) in (v + (rounding == .up ? multiple - 1 : 0)) / multiple * multiple / pixels }
                let tokens = side(height) * side(width)
                switch law {
                case .linear(let baseSeq, let maxSeq, let baseShift, let maxShift):
                    let slope = (maxShift - baseShift) / Double(maxSeq - baseSeq)
                    let intercept = baseShift - slope * Double(baseSeq)
                    return Double(tokens) * slope + intercept
                case .bySteps(let few, let many, let beyond):
                    let most = many.slope * Double(tokens) + many.base
                    guard tokens <= beyond else { return most }
                    let least = few.slope * Double(tokens) + few.base
                    let slope = (most - least) / Double(many.steps - few.steps)
                    return slope * Double(steps) + (most - Double(many.steps) * slope)
                }
            }

            /// **The σ walked from `inputs`**, the final 0 appended: every operation in float32, the constants
            /// (`exp(mu)` or `mu`, `1 − terminal`) computed in float64 and rounded once.
            package func walked(_ inputs: [Float], height: Int, width: Int) -> [Float] {
                let mu = mu(height: height, width: width, steps: inputs.count)
                let e = Float(type == .exponential ? exp(mu) : mu)
                var s = inputs.map { e / (e + (1 / $0 - 1)) }
                if let terminal, let last = s.last {
                    let scale = (1 - last) / Float(1 - terminal)
                    s = s.map { 1 - (1 - $0) / scale }
                }
                return s + [0]
            }
        }

        /// **The scheduler's timestep at σ**, in float32.
        package enum Timesteps: String, Sendable, Decodable, Equatable {
            case scaled = "sigma*train"
            /// t = 1 is clean.
            case complement = "1-sigma"
        }

        /// **What the denoiser is told at σ**, each form as torch computes it in float32.
        package enum Time: String, Sendable, Decodable, Equatable {
            /// `t` itself, float32.
            case timestep = "t"
            /// `(1000 − t)/1000`, each operation a float32 rounding: not `1 − σ`, which rounds once.
            case inverted = "(1000-t)/1000"
            /// `t/1000` in bfloat16: t rounded to bfloat16, the quotient rounded again (a denoiser run in bfloat16).
            case bfloat16 = "bf16(bf16(t)/1000)"
            /// `t/1000` in float32, then rounded to bfloat16 (the quotient cast to a bfloat16 latent's format).
            case bfloat16Quotient = "bf16(t/1000)"
            /// `t` itself in bfloat16.
            case bfloat16Timestep = "bf16(t)"
        }

        private enum Keys: String, CodingKey { case timesteps, trainTimesteps = "train_timesteps", sigmas, sigmasIn = "sigmas_in", shift, time }

        package init(from decoder: any Decoder) throws {
            let c = try decoder.container(keyedBy: Keys.self)
            timesteps = try c.decode(Timesteps.self, forKey: .timesteps)
            trainTimesteps = try c.decodeIfPresent(Int.self, forKey: .trainTimesteps)
            guard (timesteps == .scaled) == (trainTimesteps != nil) else {
                throw DecodingError.dataCorruptedError(forKey: .trainTimesteps, in: c, debugDescription: "train_timesteps under \(timesteps)")
            }
            // A table of walked σ, or a table of input σ and the shift applied to it: one form, whole.
            let shifted = c.contains(.sigmasIn) || c.contains(.shift)
            guard shifted != c.contains(.sigmas) else {
                throw DecodingError.dataCorruptedError(forKey: .sigmas, in: c, debugDescription: "sigmas, or sigmas_in and shift")
            }
            // The shift by the logarithm of the pixels: its table in f64, both ends in it.
            if shifted, try c.nestedContainer(keyedBy: Logit.Keys.self, forKey: .shift).contains(.baseMu) {
                let tables = try c.decode([String: [Double]].self, forKey: .sigmasIn)
                let read = try Dictionary(uniqueKeysWithValues: tables.map { name, values in
                    guard let n = Int(name), n >= 1, values.count == n + 1, values.first == 1, values.last == 0,
                          zip(values, values.dropFirst()).allSatisfy({ $0 > $1 }) else {
                        throw DecodingError.dataCorruptedError(forKey: .sigmasIn, in: c, debugDescription: "σ for \(name) steps: \(values.count) values")
                    }
                    return (n, values)
                })
                spacing = .logit(inputs: read, try c.decode(Logit.self, forKey: .shift))
                time = try c.decode(Time.self, forKey: .time)
                return
            }
            let shift = shifted ? try c.decode(Shift.self, forKey: .shift) : nil
            let key: Keys = shifted ? .sigmasIn : .sigmas
            let tables = try c.decode([String: [Double]].self, forKey: key)
            let read = try Dictionary(uniqueKeysWithValues: tables.map { name, values in
                let ends = if let shift {
                    // Every input σ a step's, in (0, 1]; a terminal stretch of a single σ is 0 / 0.
                    values.count >= (shift.terminal == nil ? 1 : 2) && values.allSatisfy { $0 > 0 && $0 <= 1 }
                } else {
                    values.count >= 2 && values.last == 0
                }
                guard let n = Int(name), n >= 1, ends, zip(values, values.dropFirst()).allSatisfy({ $0 > $1 }) else {
                    throw DecodingError.dataCorruptedError(forKey: key, in: c, debugDescription: "σ for \(name) steps: \(values.count) values")
                }
                return (n, values.map { Float($0) })
            })
            spacing = shift.map { .shifted(inputs: read, $0) } ?? .table(read)
            time = try c.decode(Time.self, forKey: .time)
        }

        /// The scheduler's timestep at σ.
        package func timestep(_ sigma: Float) -> Float {
            switch timesteps {
            case .scaled: return sigma * Float(trainTimesteps ?? 0)
            case .complement: return 1 - sigma
            }
        }

        /// **What the denoiser is told at σ.**
        package func told(_ sigma: Float) -> Float { told(t: timestep(sigma)) }

        /// **What the denoiser is told at σ under a sampler's rule**: the published form of the scheduler's timestep,
        /// the integer one under DPM++ and UniPC (`Solver.integerTimestep`), which the pipeline's code casts and
        /// divides as it does the float one.
        package func told(_ sigma: Float, solver: Solver, first: Bool) -> Float {
            told(t: solver.integerTimestep(sigma, first: first).map(Float.init) ?? timestep(sigma))
        }

        private func told(t: Float) -> Float {
            switch time {
            case .timestep: return t
            case .inverted: return (1000 - t) / 1000
            case .bfloat16: return BFloat.round(BFloat.round(t) / 1000)
            case .bfloat16Quotient: return BFloat.round(t / 1000)
            case .bfloat16Timestep: return BFloat.round(t)
            }
        }
    }

    package struct Guidance: Sendable, Decodable, Equatable {
        package let without: Combination
        package let with: Combination
    }

    /// **How a step's denoiser calls make what reaches the scheduler.**
    package struct Combination: Sendable, Decodable, Equatable {
        package enum Form: String, Sendable, Decodable, Equatable {
            /// One call, the conditional side's output as is.
            case none
            /// `c + g·(c − u)`: a scale of `1 + g` in the usual convention.
            case fromConditional = "c+g(c-u)"
            /// `u + g·(c − u)`: the usual convention, off at `g = 1`.
            case fromUnconditional = "u+g(c-u)"
        }
        package enum Passes: String, Sendable, Decodable, Equatable {
            case none
            /// One call on a batch of both sides, in `order`.
            case batch
            /// A call each, in `order`.
            case two
        }
        package let combination: Form
        /// The derivative the sampler walks (`x += (σᵢ₊₁ − σᵢ) · d`) is minus the combination: what reaches the scheduler
        /// is, or its scheduler steps it the other way (MiniMax's `x + (σᵢ − σᵢ₊₁) · v`, a velocity toward the data).
        package let negated: Bool
        package let passes: Passes
        package let order: [String]
        /// The denoiser's layers the unconditional pass skips.
        package let skipped: [Int]

        /// **The scale at which the combination is the conditional output alone**: 1 for `u + g·(c − u)`, 0 for
        /// `c + g·(c − u)`; nil for a single call. At it the step needs no unconditional pass.
        package var neutral: Double? {
            switch combination {
            case .none: return nil
            case .fromConditional: return 0
            case .fromUnconditional: return 1
            }
        }

        /// **What a step's two outputs make at scale `g`**, in f32 as the pipeline's `noise_pred` (its outputs widened
        /// first): the combination, then its sign.
        package func combined(_ c: [Float], _ u: [Float], scale g: Double) -> [Float] {
            precondition(c.count == u.count, "\(c.count) conditional values, \(u.count) unconditional")
            let s = Float(g), sign: Float = negated ? -1 : 1
            switch combination {
            case .none: preconditionFailure("a single call combines nothing")
            case .fromConditional: return zip(c, u).map { sign * ($0 + s * ($0 - $1)) }
            case .fromUnconditional: return zip(c, u).map { sign * ($1 + s * ($0 - $1)) }
            }
        }
    }

    /// **What the text encoder is handed**: the identifiers of `prefix + prompt + suffix`, then those of `appended`,
    /// tokenized on its own (after the padding, when the pipeline pads); its first `dropped` states never reach the
    /// denoiser. Every model's text goes through here: a family writes no template of its own.
    package struct Template: Sendable, Equatable {
        package let prefix: String
        package let suffix: String
        package let appended: String
        package let dropped: Int
        /// The tokenizer's padding as the pipeline asks for it.
        package let maxLength: Int?
        package let padding: String?
        /// The tokenizer's padding identifier.
        package let pad: Int?
        /// What an empty prompt becomes in the text (Qwen-Image 2.1's pipeline writes a space); `nil`, a pipeline that
        /// refuses it. The app refuses an empty prompt before any model (`Request.Failure.emptyPrompt`): this is the
        /// checks', and an empty negative prompt's.
        package let empty: String?
        /// The reference pictures' places; `nil`, a pipeline that takes none.
        package let places: Places?

        /// **The reference pictures' places, ahead of the prompt**: `each` picture's text, `{i}` its number from 1, its
        /// vision block's `repeated` token once, joined by `separator`. The reader checked them to the identifier on
        /// several counts of pictures of different sizes, the text tokenized whole, `repeated` expanded to each
        /// picture's rows: whether the pipeline tokenizes it whole or its pieces apart, the identifiers are these.
        package struct Places: Sendable, Decodable, Equatable {
            package let each: String
            package let separator: String
            package let repeated: String

            package func text(pictures: Int) -> String {
                (0..<pictures).map { each.replacingOccurrences(of: "{i}", with: String($0 + 1)) }.joined(separator: separator)
            }
        }

        /// **The text the tokenizer is handed**: `prefix + places + prompt + suffix`, an empty prompt as the pipeline
        /// writes it; the places of `pictures` reference pictures ahead of the prompt.
        package func text(_ prompt: String, pictures: Int = 0) throws -> String {
            guard let spoken = prompt.isEmpty ? empty : prompt else { throw Request.Failure.emptyPrompt }
            guard pictures == 0 || places != nil else { throw ProgramError("the pipeline takes no reference picture") }
            return prefix + (places?.text(pictures: pictures) ?? "") + spoken + suffix
        }

        /// **What the encoder reads with reference pictures**: the text, its `i`-th `repeated` token expanded to
        /// `rows[i]` rows, then `appended`; `slots`, the rows that are a picture's. Never cut: the caller bounds it.
        package func presented(_ prompt: String, rows: [Int], tokenizer: Tokenizer) throws -> (ids: [Int], slots: [Bool]) {
            guard let places else { throw ProgramError("the pipeline takes no reference picture") }
            let (ids, slots) = try tokenizer.encode(try text(prompt, pictures: rows.count), expanding: places.repeated, rows: rows)
            let tail = tokenizer.encode(appended)
            return (ids + tail, slots + [Bool](repeating: false, count: tail.count))
        }

        /// **What a render's encoder reads**: the whole text, never cut, then `appended`; `prompt`, the prompt's own
        /// tokens (the text's less the template's), **refused past `Request.maximumPromptTokens`**: the product's
        /// bound, which a pipeline's cut never reaches unseen. `longest`, the most identifiers the model's graph reads
        /// (its size's domain): the prompt is refused before the whole passes it, the template's tokens counted.
        /// The tokenizer's own framing (T5's `</s>`) is counted with the template's; an empty `appended` adds nothing.
        package func admitted(_ prompt: String, tokenizer: any TextTokenizer, longest: Int? = nil) throws -> (ids: [Int], prompt: Int) {
            let head = tokenizer.identifiers(try text(prompt)), tail = appended.isEmpty ? [] : tokenizer.identifiers(appended)
            let tokens = head.count - tokenizer.identifiers(prefix + suffix).count
            let template = head.count - tokens + tail.count
            try Request.admitPrompt(tokens: tokens, max: min(Request.maximumPromptTokens, (longest ?? .max) - template))
            return (head + tail, tokens)
        }

        /// **`identifiers` padded as the pipeline pads**, never cut: a text longer than its `maxLength` has no padding.
        package func padded(_ identifiers: [Int]) throws -> [Int] {
            guard padding == "max_length", let maxLength, let pad else { throw ProgramError("the template pads to no length") }
            return identifiers + [Int](repeating: pad, count: max(0, maxLength - identifiers.count))
        }

        /// **The text's own among `identifiers`**, padding after them: a template's text never ends with the padding's
        /// identifier (its suffix closes the turn), so that the trailing ones are the padding.
        package func unpadded(_ identifiers: [Int]) -> Int {
            guard let pad else { return identifiers.count }
            return max(1, (identifiers.lastIndex { $0 != pad } ?? 0) + 1)
        }
    }

    package struct Defaults: Sendable, Decodable, Equatable {
        package let numInferenceSteps: Int?
        package let guidanceScale: Double?
        package let maxSequenceLength: Int?
    }

    private enum Keys: String, CodingKey {
        case repo, revision, streams, given, guidance, template, defaults, latent, sound, keyframes, references
    }
    private enum TemplateKeys: String, CodingKey {
        case prefix, suffix, appended, dropped, maxLength = "max_length", padding, pad, empty, places
    }
    private enum DefaultKeys: String, CodingKey {
        case numInferenceSteps = "num_inference_steps", guidanceScale = "guidance_scale", maxSequenceLength = "max_sequence_length"
    }

    package init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: Keys.self)
        repo = try c.decode(String.self, forKey: .repo)
        revision = try c.decode(String.self, forKey: .revision)
        schedule = try Schedule(from: decoder)  // the main scheduler's keys sit at the top
        streams = try c.decode([String: Schedule].self, forKey: .streams)
        given = try c.decode([String: Given].self, forKey: .given)
        guidance = try c.decode(Guidance.self, forKey: .guidance)
        let t = try c.nestedContainer(keyedBy: TemplateKeys.self, forKey: .template)
        template = Template(prefix: try t.decode(String.self, forKey: .prefix), suffix: try t.decode(String.self, forKey: .suffix),
                            appended: try t.decode(String.self, forKey: .appended), dropped: try t.decode(Int.self, forKey: .dropped),
                            maxLength: try t.decodeIfPresent(Int.self, forKey: .maxLength),
                            padding: try t.decodeIfPresent(String.self, forKey: .padding),
                            pad: try t.decodeIfPresent(Int.self, forKey: .pad), empty: try t.decode(String?.self, forKey: .empty),
                            places: try t.decodeIfPresent(Template.Places.self, forKey: .places))
        let d = try c.nestedContainer(keyedBy: DefaultKeys.self, forKey: .defaults)
        defaults = Defaults(numInferenceSteps: try d.decodeIfPresent(Int.self, forKey: .numInferenceSteps),
                            guidanceScale: try d.decodeIfPresent(Double.self, forKey: .guidanceScale),
                            maxSequenceLength: try d.decodeIfPresent(Int.self, forKey: .maxSequenceLength))
        latent = try c.decodeIfPresent(Latent.self, forKey: .latent)
        sound = try c.decodeIfPresent(Sound.self, forKey: .sound)
        keyframes = try c.decodeIfPresent(Keyframes.self, forKey: .keyframes)
        if let keyframes, !(keyframes.held > 0 && keyframes.held <= 1) {
            throw DecodingError.dataCorruptedError(forKey: .keyframes, in: c, debugDescription: "keyframes held at \(keyframes.held)")
        }
        references = try c.decodeIfPresent(References.self, forKey: .references)
        if let references, !(references.held > 0 && references.held <= 1) {
            throw DecodingError.dataCorruptedError(forKey: .references, in: c, debugDescription: "references held at \(references.held)")
        }
        if let sound, sound.form != .product32 || sound.std.count != sound.mean.count || sound.channels < 1 || sound.rate < 1 {
            throw DecodingError.dataCorruptedError(forKey: .sound, in: c, debugDescription: "\(sound.form.rawValue): no sound's form the app computes, or not its values")
        }
        if let latent {
            let holds = switch latent.form {
            case .inverseStd, .product, .product32: latent.mean != nil && latent.std?.count == latent.mean?.count && latent.scaling == nil && latent.shift == nil
            case .factors: latent.scaling != nil && latent.shift != nil && latent.mean == nil && latent.std == nil
            case .cells: latent.mean != nil && latent.std?.count == latent.mean?.count && latent.patch?.count == 2
                && latent.mean!.count % (latent.patch![0] * latent.patch![1]) == 0 && latent.scaling == nil && latent.shift == nil
            case .batchNorm, .batchNorm16: latent.runningMean != nil && latent.runningVar != nil && latent.eps != nil && latent.patch?.count == 2
                && latent.mean == nil && latent.std == nil && latent.scaling == nil && latent.shift == nil
            }
            guard holds else { throw DecodingError.dataCorruptedError(forKey: .latent, in: c, debugDescription: "\(latent.form.rawValue): not its values") }
            let pixels = latent.pixelMean?.count == 3 && latent.pixelStd?.count == 3
            let scaled = latent.picture?.imageNetScale ?? false
            guard scaled == pixels, scaled || (latent.pixelMean == nil && latent.pixelStd == nil) else {
                throw DecodingError.dataCorruptedError(forKey: .latent, in: c, debugDescription: "\(latent.picture?.rawValue ?? "no picture"): not its tables")
            }
        }
    }

    /// **The inputs of a graph its denoiser is handed once a generation**: those whose role the pipeline hands so; a
    /// graph input of no role, or of a role the pipeline does not say, refused. The step's index (role `step`) is anew
    /// at each step by what it is.
    package func once(_ graph: NeutralGraph) throws -> Set<String> {
        var once = Set<String>()
        for (input, role) in graph.roles where role != "step" {
            // A stream's input (`latent:s`, `time:s`) is given as the render's of its role, where the pipeline has stream s.
            let parts = role.split(separator: ":", maxSplits: 1).map(String.init)
            guard parts.count == 1 || streams[parts[1]] != nil, let g = given[parts[0]] else { throw ProgramError("\(graph.name): \(input)'s role \(role), which \(repo)'s pipeline does not say") }
            if g == .generation { once.insert(input) }
        }
        let inputs = Set(graph.variants.flatMap { $0.inputs.map(\.name) })
        guard inputs.isSubset(of: graph.roles.keys) else { throw ProgramError("\(graph.name): \(inputs.subtracting(graph.roles.keys).sorted()) of no role") }
        return once
    }

    /// **The number asked of the pipeline for a walk of `steps` steps**: the smallest whose walk has `steps` steps. The
    /// pipeline's count may be another (H3's counts the grid's points, the final 0 among them), or answer every number
    /// alike (a schedule of its own); none for a walk it never gives.
    package func asked(steps: Int) -> Int? {
        schedule.steps.filter { $0.value == steps }.keys.min()
    }

    /// **The σ of a walk of `steps` steps** for a picture of `height` × `width` pixels, the main scheduler's or
    /// another's (`streams`), all asked the same number.
    package func sigmas(steps: Int, height: Int, width: Int, stream: String? = nil) -> [Float]? {
        guard let n = asked(steps: steps) else { return nil }
        return scheduler(stream)?.sigmas(asked: n, height: height, width: width)
    }

    /// **The σ of a walk of `steps` steps**, a count without a walk an error: what a caller that has not checked the
    /// count reads (a check against the oracle's schedule).
    package func walk(steps: Int, height: Int, width: Int, stream: String? = nil) throws -> [Float] {
        guard let sigmas = sigmas(steps: steps, height: height, width: width, stream: stream) else { throw ProgramError("\(repo): no walk of \(steps) steps") }
        return sigmas
    }

    /// **The walk of `steps` steps read from the main scheduler's table**, the same at any size: what reads a step's
    /// place in its walk (a graph told the step's index) knows no size. A scheduler that shifts by it is an error.
    package func tabled(steps: Int) throws -> [Float] {
        guard let n = asked(steps: steps), let sigmas = schedule.sigmas[n] else {
            throw ProgramError("\(repo): no walk of \(steps) steps the same at every size")
        }
        return sigmas
    }

    /// **Whether a walk of `steps` steps begins at pure noise**, σ = 1 — at any size: the shift and its terminal stretch
    /// both keep a σ of 1, and no other σ becomes it.
    package func startsAtNoise(steps: Int) -> Bool {
        guard let n = asked(steps: steps) else { return false }
        switch schedule.spacing {
        case .table(let tables): return (tables[n]?.first ?? 0) >= 1
        case .shifted(let inputs, _): return (inputs[n]?.first ?? 0) >= 1
        // Its first σ is the upper bound, a hair under 1: the pipeline hands the denoiser noise alone.
        case .logit: return true
        }
    }

    /// The main scheduler (`nil`), or another by its name.
    package func scheduler(_ stream: String?) -> Schedule? {
        guard let stream else { return schedule }
        return streams[stream]
    }

    /// **The pipeline of a published repository** (`owner/name`), from the app's resources. Read once a process:
    /// 400 KB of JSON for Z-Image, and a render asks for it seven times.
    package static func named(_ repo: String) throws -> PublishedPipeline {
        if let pipeline = kept.withLock({ $0[repo] }) { return pipeline }
        let name = repo.replacingOccurrences(of: "/", with: "--") + ".pipeline"
        guard let url = try resources().url(forResource: name, withExtension: "json", subdirectory: "Pipelines") else {
            throw ProgramError("no pipeline data for \(repo)")
        }
        let pipeline = try JSONDecoder().decode(PublishedPipeline.self, from: Data(contentsOf: url))
        kept.withLock { $0[repo] = pipeline }
        return pipeline
    }
    private static let kept = Mutex<[String: PublishedPipeline]>([:])

    /// **The pipeline a family renders by**: shipped with the app, read once; its absence is a broken build, which
    /// `PublishedPipelineTests` catches for every model of the catalog.
    package static func shipped(_ repo: String) -> PublishedPipeline {
        do { return try named(repo) } catch { fatalError("\(error)") }
    }

    /// **The package's resources**: in the assembled app, the bundle `tools/app.sh` copies into `Contents/Resources`,
    /// found from the app (`Contents/MacOS`) and from its helpers (`Contents/Helpers`, where `Bundle.module` would look
    /// beside the executable); out of an app (`swift build`, `swift test`), `Bundle.module`.
    static func resources() throws -> Bundle {
        let folder = Bundle.main.executableURL?.resolvingSymlinksInPath().deletingLastPathComponent()
        guard let folder, folder.deletingLastPathComponent().lastPathComponent == "Contents",
              folder.deletingLastPathComponent().deletingLastPathComponent().pathExtension == "app" else { return Bundle.module }
        let url = folder.appendingPathComponent("../Resources/Siliconed_SiliconedKit.bundle").standardizedFileURL
        guard let bundle = Bundle(url: url) else { throw ProgramError("the app carries no \(url.lastPathComponent)") }
        return bundle
    }
}
