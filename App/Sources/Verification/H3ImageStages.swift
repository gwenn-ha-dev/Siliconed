import Foundation
import SiliCore
import Siliconed

// **MiniMax-H3-Image, stage by stage** — `siliconed check h3-image <stage>`.
//
//     tokenizer → text → text-long → refiner → refiner-long → tables → dit → dit-lora → trajectory → pace → vae → render
//
// The goldens are written by `tools/oracle/h3-image.py` under `h3-image/` in the goldens folder, in its own environment
// (diffusers 0.43, `tools/oracle/requirements-h3.txt`). The tokenizer is the installed family's
// (`store/composants/h3-image/tokenizer`), never a download folder.

enum H3ImageStages {
    static let all: [Stage] = [tokenizer, text, textLong, refiner, refinerLong, tables, dit, ditLoRA, trajectory, pace, vae, render]

    static let model = "h3-image"

    static let tokenizer = Stage(
        model: model, name: "tokenizer",
        proves: "the prompt alone, no template nor special token, through the Qwen2 tokenizer as a render reads it (MiniMaxH3Text.admitted: the whole prompt, never cut) against MiniMaxH3ImageTextEncoderStep on six prompts: accents, a newline and tab, JSON, digits and punctuation, a long text; the reference's prompt cut at 4096 is not read, a render refusing past 1024",
        oracle: "tools/oracle/h3-image.py tokenizer", weights: ["tokenizer"], rule: "every identifier bit for bit"
    ) { invocation in
        let report = Report(title: "\(model) tokenizer")
        let goldens = try invocation.goldens.open("h3-image/goldens-h3-image-tokenizer.safetensors")
        let manifest = try invocation.goldens.manifest("h3-image/goldens-h3-image-tokenizer")
        guard let cases = manifest["cases"] as? [String: [String: Any]] else { throw Skip("goldens-h3-image-tokenizer.json: no cases") }
        let tokenizer = try Tokenizer(directory: try tokenizerDirectory())
        for name in goldens.entries.keys.sorted() {
            guard let prompt = cases[name]?["prompt"] as? String else { continue }
            // A prompt the reference cut is one no render reads.
            if let tokens = cases[name]?["tokens"] as? Int, let whole = cases[name]?["before_the_cut"] as? Int, tokens < whole { continue }
            let ids = tokenizer.encode(prompt)
            report.add(Judge.integers("\(name) ids (\(ids.count))", ids, goldens.int32(name)))
        }
        return report
    }

    // MARK: - The text

    /// The layers whose output is judged: the first, the middle, and the last, whose output is the conditioning.
    static let taps = [0, 24, 49]

    static let text = Stage(
        model: model, name: "text",
        proves: "Qwen3-VL-32B to layer 50 (the Compact's int8 encoder) gives the reference's outputs of layers 0, 24 and 49, the last one hidden_states[50], on the reference prompt's identifiers",
        oracle: "tools/oracle/h3-image.py text --variant compact; text-w8a8 --variant compact", weights: ["text encoder"],
        rule: "the rule against the float32 run on the dequantized int8 weights, with ComfyUI's W8A8 run beside it"
    ) { invocation in try judged(invocation, long: false) }

    /// The same on a palier of its own: the reference prompt's 11 tokens run on 64 rows, the long prompt's 844 on 1088,
    /// its attention over hundreds of real keys and the palier's 244 past them masked. The encoder is the GPU's alone
    /// (`Layers`): no share of the Neural Engine to judge.
    static let textLong = Stage(
        model: model, name: "text-long",
        proves: "the same encoder on the long prompt (844 tokens on a palier of 1088 rows): an attention over hundreds of keys, the palier's past them masked",
        oracle: "tools/oracle/h3-image.py text --variant compact --long; text-w8a8 --variant compact --long", weights: ["text encoder"],
        rule: "the rule against the float32 run on the dequantized int8 weights, with ComfyUI's W8A8 run beside it"
    ) { invocation in try judged(invocation, long: true) }

    static func judged(_ invocation: Invocation, long: Bool) throws -> Report {
        let stem = "text\(long ? "-long" : "")-compact"
        let report = Report(title: "\(model) \(long ? "text-long" : "text") compact", half: "W8A8")
        let path = try MapCheck.use(Library.processWide.map(Family.h3Image.encoderMap(.compact)), golden: .eightBit)
        let goldens = try invocation.goldens.open("h3-image/goldens-h3-image-\(stem).safetensors")
        let half = try invocation.goldens.int8("h3-image/witness-w8a8-h3-image-\(stem).safetensors",
                                               script: "tools/oracle/h3-image.py text-w8a8 --variant compact\(long ? " --long" : "")")
        guard let ids = goldens.int32("ids") else { throw Skip("\(goldens.path): no ids") }
        let config = Qwen3Encoder.Config.miniMaxH3
        let out = try Qwen3Encoder(config: config, path: path).states(ids.map(Int.init), taps: Set(taps))
        for (name, key) in taps.map({ ("layer\($0)_out", "layer\($0)") }) + [("hidden", "hidden")] {
            guard let expected = goldens.float32(name), let got = out[key]?.floats else { report.add(Judge.missing(name)); continue }
            report.add(Judge.boundary(name, engine: got, oracle: expected, half: half.float32(name).map(Array.init), halfName: "W8A8",
                                      columns: config.width))
        }
        return report
    }

    // MARK: - The refiner

    static let refiner = Stage(
        model: model, name: "refiner",
        proves: "condition_proj and the token refiner (two blocks and their final norm) in bf16 on the GPU, the Compact's own bf16 weights, on the text golden's hidden_states[50]: the projection, block 0 and the refined text",
        oracle: "tools/oracle/h3-image.py refiner; refiner-bf16", weights: ["DiT"],
        rule: "the rule against diffusers in float32 on the same weights, diffusers in bf16 beside it"
    ) { invocation in try refined(invocation, long: false) }

    /// The same on the long prompt: 844 tokens on a palier of 1088, 244 keys masked.
    static let refinerLong = Stage(
        model: model, name: "refiner-long",
        proves: "the same refiner on the long prompt's hidden_states[50] (844 tokens on 1088 rows: the palier's keys masked)",
        oracle: "tools/oracle/h3-image.py refiner --long; refiner-bf16 --long", weights: ["DiT"],
        rule: "the rule against diffusers in float32 on the same weights, diffusers in bf16 beside it"
    ) { invocation in try refined(invocation, long: true) }

    static func refined(_ invocation: Invocation, long: Bool) throws -> Report {
        let suffix = long ? "-long" : ""
        let report = Report(title: "\(model) refiner\(suffix)")
        let file = try ditFile()
        let text = try invocation.goldens.open("h3-image/goldens-h3-image-text\(suffix)-compact.safetensors")
        let goldens = try invocation.goldens.open("h3-image/goldens-h3-image-refiner\(suffix).safetensors")
        let half = try invocation.goldens.half("h3-image/witness-bf16-h3-image-refiner\(suffix).safetensors",
                                               script: "tools/oracle/h3-image.py refiner-bf16\(long ? " --long" : "")")
        guard let entry = text.entries["hidden"], let hidden = text.float32("hidden") else { throw Skip("\(text.path): no hidden") }
        let out = try blocking { try await MiniMaxH3Refiner.refine(HostTensor(entry.shape, floats: Array(hidden)), file: file, taps: true) }
        for (name, got) in [("projected", out.projected), ("block0", out.block0), ("refined", out.rows)] {
            guard let expected = goldens.float32(name) else { report.add(Judge.missing(name)); continue }
            report.add(Judge.boundary(name, engine: got, oracle: expected, half: half.float32(name).map(Array.init),
                                      columns: MiniMaxH3Refiner.width))
        }
        return report
    }

    // MARK: - The tables

    static let tables = Stage(
        model: model, name: "tables",
        proves: "each step's t and its point on the pruned file's curve form (adaln_t_table, rank 8), what a render reads of the time; the rows themselves are the GPU's, judged in dit (block 49's modulation)",
        oracle: "tools/oracle/h3-image.py tables", weights: ["DiT"],
        rule: "t bit for bit; the curve by the rule against ComfyUI's own code in float32"
    ) { invocation in
        let report = Report(title: "\(model) tables")
        let file = try ditFile()
        let goldens = try invocation.goldens.open("h3-image/goldens-h3-image-tables.safetensors")
        guard let t = goldens.float32("t"), let curve = goldens.float32("t_emb") else { throw Skip("\(goldens.path): t or t_emb missing") }
        let sigmas = H3ImageDenoisingModule(map: "").sigmas(steps: 6)
        let times = MiniMaxH3Curve.times(sigmas)
        report.add(Judge.identical("t", times, t))
        let points = try MiniMaxH3Curve.curve(file, times: times)
        report.add(Judge.boundary("curve", engine: points.flatMap { $0 }, oracle: curve, columns: try MiniMaxH3Curve.rank(file)))
        return report
    }

    // MARK: - The DiT

    static let dit = Stage(
        model: model, name: "dit",
        proves: "one evaluation of the Compact's DiT at σ = 1 (step 0, its head), boundary by boundary: the refined text, the image's embedding, block 0 inside out (attention, feed-forward), blocks 0, 1, 25 and 49, block 49's modulation rows, and the velocity per latent plane; at h ≠ w, the orientation counter-test",
        sizes: ["512", "768x512", "1024", "2048"],
        oracle: "tools/oracle/h3-image.py dit --size {size}; dit-w8a8 --size {size}", weights: ["DiT"],
        rule: "the rule against diffusers in float32 on the dequantized int8 weights (the curve form's recipe, ComfyUI's), with the W8A8 run beside it; model_out per latent plane; at h ≠ w, the orientation counter-test"
    ) { invocation in
        let report = Report(title: "\(model) dit compact \(invocation.size)", half: "W8A8")
        let path = try MapCheck.use(Library.processWide.map(Family.h3Image.ditMap(.compact)), golden: .eightBit)
        let goldens = try invocation.goldens.open("h3-image/goldens-h3-image-dit-compact-\(invocation.size).safetensors")
        let half = try invocation.goldens.int8("h3-image/witness-w8a8-h3-image-dit-compact-\(invocation.size).safetensors",
                                               script: "tools/oracle/h3-image.py dit-w8a8 --size \(invocation.size)")
        let text = try invocation.goldens.open("h3-image/goldens-h3-image-text-compact.safetensors")
        guard let latentEntry = goldens.entries["latent_in"], let latent = goldens.float32("latent_in"),
              let hiddenEntry = text.entries["hidden"], let hidden = text.float32("hidden") else {
            throw Skip("\(goldens.path): the evaluation's inputs are missing")
        }
        let (h, w) = (latentEntry.shape[1], latentEntry.shape[2])
        // The boundaries' buffers, made before the DiT is planned, so that its floor counts them (Krea 2's).
        let buffers = H3ImageDenoiser.tapCounts(latentHeight: h, latentWidth: w, text: hiddenEntry.shape[0]).mapValues { n in
            let b = UnsafeMutableBufferPointer<Float>.allocate(capacity: n)
            b.initialize(repeating: .nan)
            return b
        }
        defer { buffers.values.forEach { $0.deallocate() } }
        let (velocity, refined): ([Float], [Float]) = try {
            let denoiser = try H3ImageDenoiser(map: path, hidden: HostTensor(hiddenEntry.shape, floats: Array(hidden)),
                                               latentHeight: h, latentWidth: w, boundaries: true)
            defer { denoiser.close() }
            print("h3-image dit: " + denoiser.described)
            return (try denoiser.velocity(Array(latent), step: 0, taps: buffers), denoiser.text!)
        }()
        var out = Dictionary(uniqueKeysWithValues: buffers.map { ($0.key.rawValue, Array($0.value)) })
        out["text_in"] = refined
        for name in ["text_in"] + H3ImageDiT.Tap.allCases.map(\.rawValue) {
            report.add(goldens, name, out[name], half: half.float32(name).map(Array.init), columns: MiniMaxH3Refiner.width)
        }
        if let expected = goldens.float32("model_out") {
            report.add(goldens, "model_out", velocity, half: half.float32("model_out").map(Array.init), columns: h * w)
            if let m = Judge.orientation(velocity, expected, height: h, width: w) { report.add(m) }
        }
        return report
    }

    // MARK: - The DiT under a LoRA

    static let ditLoRA = Stage(
        model: model, name: "dit-lora",
        proves: "one evaluation of the Compact's DiT at σ = 1 (step 0, its head) under a user's LoRA read in its published file (the golden's: ai-toolkit's names, the blocks' and the refiner's four products, strength 1), the low-rank path beside each product: the refined text and the velocity per latent plane",
        sizes: ["512"],
        options: ["--lora"],
        oracle: "tools/oracle/h3-image.py dit --size {size} (the reference without the LoRA, said beside); under it, dit-lora --lora FILE --size {size} (h3-image/goldens-h3-image-dit-lora-user-{size}, whose manifest names the LoRA's file) and dit-lora-w8a8 --lora FILE --size {size} (its bar)",
        weights: ["DiT", "the LoRA"],
        rule: "the file recognized as this family's, every module applied; text_in and model_out against the float32 reference under the LoRA: no further than the W8A8 run under the same LoRA (int8 products on the published codes, the LoRA beside in bf16) is from it, + 25 % — the dit stage's rule. Decided 28/11: Qwen-Image 2.1's bar (the W8A8 without the LoRA) measured this LoRA's own spread, not the engine (model_out: the engine 8.27e-2, the W8A8 under the LoRA 1.28e-1, without it 3.45e-2)"
    ) { invocation in
        let stem = "h3-image/goldens-h3-image-dit-lora-user-\(invocation.size)"
        let goldens = try invocation.goldens.open(stem + ".safetensors"), info = try invocation.goldens.manifest(stem)
        guard let named = info["user_lora"] as? String else { throw Skip("\(stem): no user_lora in its manifest") }
        guard let file = invocation.extras["--lora"] else { throw Skip("the golden's LoRA is not given: --lora <\(named)>") }
        guard (file as NSString).lastPathComponent == named else { throw UsageError("--lora \(file): the golden's is \(named)") }
        let report = Report(title: "\(model) dit-lora compact \(invocation.size)", half: "W8A8")
        let lora = try LoRAFile(file)
        let unapplied = lora.unapplied(by: LoRAStack.modules(of: .h3Image))
        report.add(Judge.holds("modules applied", unapplied.isEmpty && lora.family() == .h3Image,
                               note: "\(lora.modules.count - unapplied.count) of \(lora.modules.count)" + (unapplied.first.map { ", not \($0)" } ?? "")))
        let stack = try LoRAStack([LoRAEntry(file)], on: .h3Image)

        // The bar: the W8A8 run under the same LoRA. Without it, the float32 reference, to say what the LoRA moves.
        let half = try invocation.goldens.int8("h3-image/witness-w8a8-h3-image-dit-lora-user-\(invocation.size).safetensors",
                                               script: "tools/oracle/h3-image.py dit-lora-w8a8 --lora \(named) --size \(invocation.size)")
        let base = try invocation.goldens.open("h3-image/goldens-h3-image-dit-compact-\(invocation.size).safetensors")
        let text = try invocation.goldens.open("h3-image/goldens-h3-image-text-compact.safetensors")
        guard let latentEntry = goldens.entries["latent_in"], let latent = goldens.float32("latent_in"), let l1 = base.float32("latent_in"),
              Array(latent) == Array(l1), let hiddenEntry = text.entries["hidden"], let hidden = text.float32("hidden") else {
            throw Skip("\(stem): its inputs missing, or not the dit golden's")
        }
        let (h, w) = (latentEntry.shape[1], latentEntry.shape[2])
        let path = try MapCheck.use(Library.processWide.map(Family.h3Image.ditMap(.compact)), golden: .eightBit)
        let (velocity, refined): ([Float], [Float]) = try {
            let denoiser = try H3ImageDenoiser(map: path, hidden: HostTensor(hiddenEntry.shape, floats: Array(hidden)), loras: stack,
                                               latentHeight: h, latentWidth: w, boundaries: true)
            defer { denoiser.close() }
            print("h3-image dit-lora: " + denoiser.described)
            return (try denoiser.velocity(Array(latent), step: 0), denoiser.text!)
        }()
        for (name, engine, columns) in [("text_in", refined, MiniMaxH3Refiner.width), ("model_out", velocity, h * w)] {
            guard let underLoRA = goldens.float32(name), let alone = base.float32(name), let halfUnder = half.float32(name) else {
                report.add(Judge.missing(name)); continue
            }
            let reference = channelError(Array(halfUnder), underLoRA, columns: columns)
            let moved = channelError(Array(alone), underLoRA, columns: columns).worst
            let ours = channelError(engine, underLoRA, columns: columns)
            let threshold = max(Judge.floor, 1.25 * reference.worst)
            report.add(Measure(boundary: name, worst: ours.worst, median: ours.median, channel: ours.channel, atWitness: nil,
                               threshold: threshold, passed: ours.worst <= threshold,
                               note: String(format: "W8A8 under the LoRA %.2e (median %.2e); the LoRA alone %.2e", reference.worst, reference.median, moved)))
        }
        return report
    }

    // MARK: - The six steps

    static let trajectory = Stage(
        model: model, name: "trajectory",
        proves: "the seed's noise bit for bit, the six σ of the published schedule (each through its float32 timestep and back, the pipeline's), then each step's velocity from the reference's own latent at that step, its PDD head",
        sizes: ["512"],
        oracle: "tools/oracle/h3-image.py trajectory --size {size}; trajectory-w8a8 --size {size}", weights: ["DiT"],
        rule: "the noise and σ exact; each step's velocity per latent plane by the rule against diffusers' same step in float32 on the dequantized int8 weights, the W8A8 run beside it"
    ) { invocation in
        let report = Report(title: "\(model) trajectory compact \(invocation.size)", half: "W8A8")
        let path = try MapCheck.use(Library.processWide.map(Family.h3Image.ditMap(.compact)), golden: .eightBit)
        let stem = "h3-image/goldens-h3-image-trajectory-compact-\(invocation.size)"
        let reference = try invocation.goldens.open(stem + ".safetensors")
        let half = try invocation.goldens.int8("h3-image/witness-w8a8-h3-image-trajectory-compact-\(invocation.size).safetensors",
                                               script: "tools/oracle/h3-image.py trajectory-w8a8 --size \(invocation.size)")
        let text = try invocation.goldens.open("h3-image/goldens-h3-image-text-compact.safetensors")
        guard let initEntry = reference.entries["latent_init"], let initial = reference.float32("latent_init"),
              let sigmas = reference.float32("sigmas"), let hiddenEntry = text.entries["hidden"], let hidden = text.float32("hidden"),
              let seed = (try invocation.goldens.manifest(stem))["seed"] as? NSNumber else {
            throw Skip("\(reference.path): the trajectory's inputs are missing")
        }
        let (h, w) = (initEntry.shape[1], initEntry.shape[2])
        // The noise as the pipeline draws it, `(1, 24, 1, H/16, W/16)` in planar order: the DiT's patches come after.
        var noise = [Float](repeating: 0, count: initEntry.shape.reduce(1, *)), generator = TorchNoise(seed: seed.uint64Value)
        noise.withUnsafeMutableBufferPointer { generator.fill($0.baseAddress!, count: $0.count) }
        report.add(Judge.identical("noise (seed \(seed))", noise, initial))
        report.add(Judge.schedule(H3ImageDenoisingModule(map: path).sigmas(steps: 6), sigmas))
        let denoiser = try H3ImageDenoiser(map: path, hidden: HostTensor(hiddenEntry.shape, floats: Array(hidden)),
                                           latentHeight: h, latentWidth: w)
        defer { denoiser.close() }
        print("h3-image trajectory: " + denoiser.described)
        denoiser.expect(evaluations: sigmas.count - 1)
        try report.trajectory(reference, steps: sigmas.count - 1, half: half, columns: h * w, name: { "velocity_\($0)" }) { step, latent in
            try denoiser.velocity(latent, step: step)
        }
        return report
    }

    // MARK: - The DiT's pace

    /// The DiT as a render opens it, alone, at the family's smallest canvas (2048², `min_generation_area`): the refiner
    /// on seeded rows of 48 tokens (a palier of 512), then the evaluations, each the step its index says (`e mod 6`).
    static let pace = Stage(
        model: model, name: "pace", proves: Pace.proves, sizes: ["2048", "512"], options: ["--renders", "--evaluations"],
        oracle: nil, weights: ["DiT"], rule: Pace.rule
    ) { invocation in
        let path = try MapCheck.use(Library.processWide.map(Family.h3Image.ditMap(.compact)), golden: .eightBit)
        let (h, w) = (invocation.height / 16, invocation.width / 16), rows = 48
        let hidden = HostTensor([rows, 5120], floats: Pace.noise(rows * 5120, seed: 1))
        return try Pace.run(invocation, title: "\(model) pace compact \(invocation.size)") {
            let d = try H3ImageDenoiser(map: path, hidden: hidden, latentHeight: h, latentWidth: w)
            print("h3-image pace: " + d.described)
            return d
        } evaluate: { d, e, _ in
            try d.velocity(Pace.noise(24 * h * w, seed: UInt64(e + 2)), step: e % 6)
        }
    }

    // MARK: - The VAE's decoder

    /// The decoder on a latent the DiT made: the 512² trajectory's last, repeated over the grid of a larger size — the
    /// tiles are the same at every size, what changes is how many and how much they overlap (80 and 64 px at 2048, 128
    /// at 512).
    static let vae = Stage(
        model: model, name: "vae",
        proves: "the VAE's ViT decoder tiled as published (tiles of 256 px, overlaps of at least 64 blended linearly, the RoPE relative to the tile) on the 512² trajectory's final latent repeated over the size's grid: the picture in [0, 1] before the 8-bit truncation, plane by plane; at h ≠ w, the orientation counter-test",
        sizes: ["2048", "512", "768x512"],
        oracle: "tools/oracle/h3-image.py vae --size {size}; vae-witness --size {size}; vae-bf16 --size {size}", weights: ["VAE"],
        rule: "per plane, at the fp64 witness: no further from it than diffusers decoding in bf16, + 25 %; at h ≠ w, the transposed picture must deviate"
    ) { invocation in
        let report = Report(title: "\(model) vae \(invocation.size)")
        let goldens = try invocation.goldens.open("h3-image/goldens-h3-image-vae-\(invocation.size).safetensors")
        let witness = try invocation.goldens.open("h3-image/witness-h3-image-vae-f64-\(invocation.size).safetensors")
        let half = try invocation.goldens.half("h3-image/witness-bf16-h3-image-vae-\(invocation.size).safetensors",
                                               script: "tools/oracle/h3-image.py vae-bf16 --size \(invocation.size)")
        guard let entry = goldens.entries["latent"], let latent = goldens.float32("latent"), let expected = goldens.float32("image") else {
            throw Skip("\(goldens.path): latent or image missing")
        }
        let (h, w) = (entry.shape[1], entry.shape[2])
        let path = try vaePath(), values = Array(latent)
        let image = try blocking { () async throws -> [Float] in
            let decoder = try await H3ImageVAEDecoder.open(path: path, latentHeight: h, latentWidth: w, budget: MemoryBudget.machineCeiling())
            defer { decoder.close() }
            print("h3-image vae: " + decoder.described)
            return try await decoder.picture(values)
        }
        report.add(Judge.planes("image RGB", engine: image, oracle: expected, witness: witness.float32("image"),
                                reference: half.float32("image").map(Array.init), planes: 3))
        if let m = Judge.orientation(image, expected, height: 16 * h, width: 16 * w) { report.add(m) }
        return report
    }

    // MARK: - The render

    /// **The app's render against the reference's**: diffusers in float32 on the dequantized int8 weights, end to end on
    /// the render's own prompt (236 tokens: the family refuses one under 150). The bar written on 21/11: the Compact's
    /// picture is said, not judged (its PSNR printed), the Compact being judged at its DiT (`dit`, up to 2048).
    static let render = Stage(
        model: model, name: "render",
        proves: "the app's render (Engine.render: tokenizer, encoder to layer 50, refiner, 6 steps, tiled decoder) from the reference's prompt and seed: a finite picture, its distance to the reference's final picture (truncated to 8 bits as the pipeline truncates it) said",
        sizes: ["2048"], options: ["--png"],
        oracle: "tools/oracle/h3-image.py render --size {size}", weights: ["text encoder", "DiT", "VAE"],
        rule: "the Compact said and judged at its DiT: the picture finite, its PSNR against diffusers in float32 on the dequantized int8 weights printed, not judged"
    ) { invocation in
        let report = Report(title: "\(model) render compact \(invocation.size)")
        let stem = "h3-image/goldens-h3-image-render-\(invocation.size)"
        let goldens = try invocation.goldens.open(stem + ".safetensors")
        let manifest = try invocation.goldens.manifest(stem)
        guard let prompt = manifest["prompt"] as? String, let seed = manifest["seed"] as? NSNumber, let image = goldens.float32("image") else {
            throw Skip("\(goldens.path): the prompt, seed or image is missing")
        }
        // The pipeline's picture: [0, 1] truncated to 8 bits, read in [−1, 1] as the app's.
        let expected = image.map { 2 * (Float(UInt8(min(max($0, 0), 1) * 255)) / 255) - 1 }
        let library = Library.processWide
        let path = try MapCheck.use(library.map(Family.h3Image.ditMap(.compact)), golden: .eightBit)
        let model = try Model.h3Image(in: library, card: .h3Image, dit: path, encoder: library.map(Family.h3Image.encoderMap(.compact)))
        let started = Date()
        let render = try Engine().render(Request(prompt, width: invocation.width, height: invocation.height,
                                                 seed: seed.uint64Value, steps: 6), model: model)
        try report.rendered(render, since: started, invocation)
        expected.withUnsafeBufferPointer { report.judgePicture(render.image.pixels, $0, compact: true) }
        return report
    }

    // MARK: -

    /// The installed family's VAE.
    static func vaePath() throws -> String {
        do { return try Library.processWide.component(.h3Image, "vae.safetensors") } catch {
            throw Skip("VAE missing: siliconed install h3-image")
        }
    }

    /// The installed family's DiT, the Compact's (its map's line printed).
    static func ditFile() throws -> SafeTensors {
        try SafeTensors(shards: [try MapCheck.use(Library.processWide.map(Family.h3Image.ditMap(.compact)), golden: .eightBit)])
    }

    /// The installed family's `tokenizer/` folder.
    static func tokenizerDirectory() throws -> String {
        do { return try Library.processWide.component(.h3Image, "tokenizer") } catch {
            throw Skip("tokenizer missing: siliconed install h3-image")
        }
    }
}
