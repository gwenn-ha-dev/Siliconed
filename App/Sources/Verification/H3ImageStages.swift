import Foundation
import SiliCore
import Siliconed

// **MiniMax-H3-Image, stage by stage** — `siliconed check h3-image <stage>`.
//
//     tokenizer → text → text-long → refiner → refiner-long → tables → dit → dit-lora → trajectory → pace → vae → edit-vae
//     → edit-text → edit-vision → dit-edit → render
//
// The goldens are written by `tools/oracle/h3-image.py` under `h3-image/` in the goldens folder, in its own environment
// (diffusers 0.43, `tools/oracle/requirements-h3.txt`). The tokenizer is the installed family's
// (`store/composants/h3-image/tokenizer`), never a download folder.

enum H3ImageStages {
    static let all: [Stage] = [tokenizer, text, textLong, refiner, refinerLong, tables, dit, ditLoRA, trajectory, pace, vae, editVAE, editText, editVision, ditEdit, render]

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
    ) { invocation in try await judged(invocation, long: false) }

    /// The same on a palier of its own: the reference prompt's 11 tokens run on 64 rows, the long prompt's 844 on 1088,
    /// its attention over hundreds of real keys and the palier's 244 past them masked. The encoder is the GPU's alone
    /// (`Layers`): no share of the Neural Engine to judge.
    static let textLong = Stage(
        model: model, name: "text-long",
        proves: "the same encoder on the long prompt (844 tokens on a palier of 1088 rows): an attention over hundreds of keys, the palier's past them masked",
        oracle: "tools/oracle/h3-image.py text --variant compact --long; text-w8a8 --variant compact --long", weights: ["text encoder"],
        rule: "the rule against the float32 run on the dequantized int8 weights, with ComfyUI's W8A8 run beside it"
    ) { invocation in try await judged(invocation, long: true) }

    static func judged(_ invocation: Invocation, long: Bool) async throws -> Report {
        let stem = "text\(long ? "-long" : "")-compact"
        let report = Report(title: "\(model) \(long ? "text-long" : "text") compact", half: "W8A8")
        let path = try MapCheck.use(Library.processWide.map(Family.h3Image.encoderMap(.compact)), golden: .eightBit)
        let goldens = try invocation.goldens.open("h3-image/goldens-h3-image-\(stem).safetensors")
        let half = try invocation.goldens.int8("h3-image/witness-w8a8-h3-image-\(stem).safetensors",
                                               script: "tools/oracle/h3-image.py text-w8a8 --variant compact\(long ? " --long" : "")")
        guard let ids = goldens.int32("ids") else { throw Skip("\(goldens.path): no ids") }
        let config = Qwen3Encoder.Config.miniMaxH3
        let out = try await Qwen3Encoder(config: config, path: path).states(ids.map(Int.init), taps: Set(taps))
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
    ) { invocation in try await refined(invocation, long: false) }

    /// The same on the long prompt: 844 tokens on a palier of 1088, 244 keys masked.
    static let refinerLong = Stage(
        model: model, name: "refiner-long",
        proves: "the same refiner on the long prompt's hidden_states[50] (844 tokens on 1088 rows: the palier's keys masked)",
        oracle: "tools/oracle/h3-image.py refiner --long; refiner-bf16 --long", weights: ["DiT"],
        rule: "the rule against diffusers in float32 on the same weights, diffusers in bf16 beside it"
    ) { invocation in try await refined(invocation, long: true) }

    static func refined(_ invocation: Invocation, long: Bool) async throws -> Report {
        let suffix = long ? "-long" : ""
        let report = Report(title: "\(model) refiner\(suffix)")
        let file = try ditFile()
        let text = try invocation.goldens.open("h3-image/goldens-h3-image-text\(suffix)-compact.safetensors")
        let goldens = try invocation.goldens.open("h3-image/goldens-h3-image-refiner\(suffix).safetensors")
        let half = try invocation.goldens.half("h3-image/witness-bf16-h3-image-refiner\(suffix).safetensors",
                                               script: "tools/oracle/h3-image.py refiner-bf16\(long ? " --long" : "")")
        guard let entry = text.entries["hidden"], let hidden = text.float32("hidden") else { throw Skip("\(text.path): no hidden") }
        let out = try await MiniMaxH3Refiner.refine(HostTensor(entry.shape, floats: Array(hidden)), file: file, taps: true)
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
        sizes: ["2048", "512", "768x512", "1024"],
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
        let (velocity, refined): ([Float], [Float]) = try await {
            let denoiser = try await H3ImageDenoiser(map: path, hidden: HostTensor(hiddenEntry.shape, floats: Array(hidden)),
                                               latentHeight: h, latentWidth: w, boundaries: true)
            defer { await denoiser.close() }
            print("h3-image dit: " + denoiser.described)
            return await (try denoiser.velocity(Array(latent), step: 0, taps: buffers), denoiser.text!)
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
        sizes: ["2048", "512"],
        options: ["--lora"],
        oracle: "tools/oracle/h3-image.py dit --size {size} (the reference without the LoRA, said beside); under it, dit-lora --lora FILE --size {size} (h3-image/goldens-h3-image-dit-lora-user-{size}, whose manifest names the LoRA's file) and dit-lora-w8a8 --lora FILE --size {size} (its bar)",
        weights: ["DiT", "the LoRA"],
        rule: "the file recognized as this family's, every module applied; text_in and model_out against the float32 reference under the LoRA: no further than the W8A8 run under the same LoRA (int8 products on the published codes, the LoRA beside in bf16) is from it, + 25 % — the dit stage's rule; Qwen-Image 2.1's bar (the W8A8 without the LoRA) measured this LoRA's own spread, not the engine (model_out: the engine 8.27e-2, the W8A8 under the LoRA 1.28e-1, without it 3.45e-2)"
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
        let (velocity, refined): ([Float], [Float]) = try await {
            let denoiser = try await H3ImageDenoiser(map: path, hidden: HostTensor(hiddenEntry.shape, floats: Array(hidden)), loras: stack,
                                               latentHeight: h, latentWidth: w, boundaries: true)
            defer { await denoiser.close() }
            print("h3-image dit-lora: " + denoiser.described)
            return await (try denoiser.velocity(Array(latent), step: 0), denoiser.text!)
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
        sizes: ["2048", "512"],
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
        let denoiser = try await H3ImageDenoiser(map: path, hidden: HostTensor(hiddenEntry.shape, floats: Array(hidden)),
                                           latentHeight: h, latentWidth: w)
        defer { await denoiser.close() }
        print("h3-image trajectory: " + denoiser.described)
        denoiser.expect(evaluations: sigmas.count - 1)
        try await report.trajectory(reference, steps: sigmas.count - 1, half: half, columns: h * w, name: { "velocity_\($0)" }) { step, latent in
            try await denoiser.velocity(latent, step: step)
        }
        return report
    }

    // MARK: - The DiT's pace

    /// The DiT as a render opens it, alone, at the family's smallest canvas (2048², `min_generation_area`): the refiner
    /// on seeded rows of 48 tokens (a palier of 512), then the evaluations, each the step its index says (`e mod 6`).
    static let pace = Stage(
        model: model, name: "pace", proves: Pace.proves, sizes: ["2048", "512"], options: ["--renders", "--evaluations", "--against"],
        oracle: nil, weights: ["DiT"], rule: Pace.rule
    ) { invocation in
        let path = try MapCheck.use(Library.processWide.map(Family.h3Image.ditMap(.compact)), golden: .eightBit)
        let (h, w) = (invocation.height / 16, invocation.width / 16), rows = 48
        let hidden = HostTensor([rows, 5120], floats: Pace.noise(rows * 5120, seed: 1))
        return try await Pace.run(invocation, title: "\(model) pace compact \(invocation.size)") {
            let d = try await H3ImageDenoiser(map: path, hidden: hidden, latentHeight: h, latentWidth: w)
            print("h3-image pace: " + d.described)
            return d
        } evaluate: { d, e, _ in
            try await d.velocity(Pace.noise(24 * h * w, seed: UInt64(e + 2)), step: e % 6)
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
        let image = try await { () async throws -> [Float] in
            let decoder = try await H3ImageVAEDecoder.open(path: path, latentHeight: h, latentWidth: w, budget: MemoryBudget.machineCeiling())
            defer { await decoder.close() }
            print("h3-image vae: " + decoder.described)
            return try await decoder.picture(values)
        }()
        report.add(Judge.planes("image RGB", engine: image, oracle: expected, witness: witness.float32("image"),
                                reference: half.float32("image").map(Array.init), planes: 3))
        if let m = Judge.orientation(image, expected, height: 16 * h, width: 16 * w) { report.add(m) }
        return report
    }

    // MARK: - An edit's reference

    /// **An edit's reference against `MiniMaxH3ImageEditVaeEncoderStep`**: the resize step's copies (a cut kept at its size,
    /// a small one resized up), the VAE's copy cut to cells, the encoder's moments (the video's encoder on one frame, on this
    /// family's f32 file), the latent sampled off the request's generator and cut to patches. 1100 × 1500: neither side a
    /// multiple of 16, 8 × 6 tiles (both blends, h ≠ w), an odd latent row cut.
    static let editVAE = Stage(
        model: model, name: "edit-vae",
        proves: "an edit's reference to its condition latent: the resize step's two copies (a short edge within [1024, 2048] kept as it is, a smaller one resized up by PIL's Lanczos, the vision's at 1024), the VAE's copy cut at the top left to cells of 16, ImageNet's scale, the video VAE's encoder on that one frame (f32 on this family's file) tiled as published, the posterior sampled off the request's generator, rounded to f16, cut to whole patches and normalized",
        oracle: "tools/oracle/h3-image.py edit-vae; edit-vae-witness", weights: ["VAE"],
        rule: "the copies identical to the byte and the scaled pixels to the bit; the moments and the latent per plane, at the fp64 witness: no further from it than diffusers' own float32 (the encoder is f32 in every pipeline), + 25 %"
    ) { invocation in
        let report = Report(title: "\(model) edit-vae")
        let goldens = try invocation.goldens.open("h3-image/goldens-h3-image-edit-vae.safetensors")
        let witness = try invocation.goldens.open("h3-image/witness-h3-image-edit-vae-f64.safetensors")
        let manifest = try invocation.goldens.manifest("h3-image/goldens-h3-image-edit-vae")
        func picture(_ name: String) throws -> Qwen3VLImages.RGB8 {
            guard let e = goldens.entries[name], let p = goldens.pointer(name) else { throw Skip("\(goldens.path): no \(name)") }
            let bytes = Array(UnsafeBufferPointer(start: p.assumingMemoryBound(to: UInt8.self), count: e.shape.reduce(1, *)))
            return Qwen3VLImages.RGB8(bytes: bytes, width: e.shape[1], height: e.shape[0])
        }
        guard let seed = manifest["seed"] as? Int, let moments = goldens.float32("moments"), let latent = goldens.float32("latent") else {
            throw Skip("\(goldens.path): seed, moments or latent missing")
        }
        func same(_ name: String, _ got: Qwen3VLImages.RGB8, _ expected: Qwen3VLImages.RGB8) {
            guard (got.width, got.height) == (expected.width, expected.height) else {
                report.add(Judge.identity("\(name) \(got.width)×\(got.height) for \(expected.width)×\(expected.height)", differing: 1, of: 1, unit: "size"))
                return
            }
            report.add(Judge.identity(name, differing: zip(got.bytes, expected.bytes).filter { $0 != $1 }.count, of: expected.bytes.count, unit: "byte"))
        }
        let reference = try picture("reference"), small = H3ImageReferences.copies(try picture("small"))
        same("kept copy (VAE)", H3ImageReferences.copies(try picture("source")).vae, reference)
        same("resized copy (VAE)", small.vae, try picture("small_vae"))
        same("resized copy (vision)", small.vision, try picture("small_vision"))
        let cut = H3ImageReferences.cells(reference)
        let planes = MiniMaxH3VAEEncoder.planes(rgb: cut.rgb, height: cut.height, width: cut.width)
        report.add(Judge.identical("pixels \(cut.width)×\(cut.height)", planes, goldens.float32("pixels")))
        let path = try vaePath()
        let z = try await { () async throws -> [Float] in
            try await MiniMaxH3VAEEncoder.moments([(planes, cut.height, cut.width)], path: path, budget: MemoryBudget.machineCeiling())[0]
        }()
        report.add(Judge.planes("moments", engine: z, oracle: moments, witness: witness.float32("moments"), planes: MiniMaxH3VAEEncoder.momentChannels))
        var noise = TorchNoise(seed: UInt64(seed))
        let sampled = MiniMaxH3VAEEncoder.sampled(z, noise: &noise)
        let patched = H3ImageReferences.patched(sampled, height: cut.height / 16, width: cut.width / 16)
        report.add(Judge.planes("latent \(patched.width)×\(patched.height)", engine: patched.latent, oracle: latent,
                                witness: witness.float32("latent"), planes: MiniMaxH3ViT.latentChannels))
        return report
    }

    // MARK: - An edit's vision copy off the multiple of 32

    /// **The processor's own resize** (`Qwen3VLImages.fitted`, torch's uint8 bicubic): a vision copy keeps a short edge of
    /// 1024 whatever the long one, and `smart_resize` brings the long one to the multiple of 32 — up on either axis, and
    /// down. Exact: the copies are kept by the resize step, and the pixels are those of the bytes torch resamples.
    static let editVision = Stage(
        model: model, name: "edit-vision",
        proves: "an edit's vision copy whose long side is off the multiple of 32 (1024 × 1500, 1300 × 1024, 1024 × 1037: kept by the resize step), brought there by the processor's own resize, torch's interpolate in uint8, bicubic with antialias, then normalized and cut to patches",
        oracle: "tools/oracle/h3-image.py edit-vision", weights: [],
        rule: "the grids and the pixels identical"
    ) { invocation in
        let report = Report(title: "\(model) edit-vision")
        let goldens = try invocation.goldens.open("h3-image/goldens-h3-image-edit-vision.safetensors")
        for i in 0..<3 {
            guard let e = goldens.entries["cut\(i)"], let p = goldens.pointer("cut\(i)"), let grid = goldens.int32("grid\(i)") else {
                throw Skip("\(goldens.path): no cut\(i) or grid\(i)")
            }
            let bytes = Array(UnsafeBufferPointer(start: p.assumingMemoryBound(to: UInt8.self), count: e.shape.reduce(1, *)))
            let cut = Qwen3VLImages.RGB8(bytes: bytes, width: e.shape[1], height: e.shape[0])
            let pixels = try Qwen3VLImages.pixels(H3ImageReferences.copies(cut).vision)
            let size = "\(cut.width)×\(cut.height)"
            report.add(Judge.identity("grid \(size): \(pixels.gridWidth)×\(pixels.gridHeight)",
                                      differing: [pixels.gridHeight, pixels.gridWidth] == [Int(grid[1]), Int(grid[2])] ? 0 : 1, of: 1, unit: "grid"))
            report.add(Judge.identical("pixel_values \(size)", withExtendedLifetime(pixels) { Array(pixels.values) }, goldens.float32("pixel_values\(i)")))
        }
        return report
    }

    // MARK: - An edit's text

    /// **An edit shown to the encoder** (`MiniMaxH3ImageEditTextEncoderStep`): the two references' vision copies (made here
    /// from `edit-vae`'s cuts) through the processor, `Picture i: ` and a vision block each before the prompt, the 32B's
    /// tower, then the language model to layer 3 — the deepstack additions and the three-axis RoPE are past by then; what
    /// follows is `text`'s encoder. Two pictures of different grids: the order of the blocks and of their positions.
    static let editText = Stage(
        model: model, name: "edit-text",
        proves: "an edit's presentation to Qwen3-VL-32B: two references' vision copies (short edge 1024, both made here from edit-vae's cuts) through Qwen3-VL's processor, `Picture i: ` (no angle brackets) and a vision block each before the prompt, the vision tags; the 32B's tower (bf16, the file's `visual.` tensors) on both, their merged rows at the slots, the deepstack rows added after layers 0, 1, 2, the positions on three axes, to layer 3 (the Compact's int8 layers)",
        oracle: "tools/oracle/h3-image.py edit-text; edit-text-w8a8", weights: ["text encoder"],
        rule: "the copies, the identifiers, the vision tags and the pixels identical; the tower's rows and layers 0 to 3 by the rule against the float32 run (the tower's bf16 weights widened, the int8 layers dequantized), ComfyUI's W8A8 run beside it"
    ) { invocation in
        let report = Report(title: "\(model) edit-text", half: "W8A8")
        let stem = "h3-image/goldens-h3-image-edit-text"
        let goldens = try invocation.goldens.open(stem + ".safetensors")
        let half = try invocation.goldens.int8("h3-image/witness-w8a8-h3-image-edit-text.safetensors", script: "tools/oracle/h3-image.py edit-text-w8a8")
        let cuts = try invocation.goldens.open("h3-image/goldens-h3-image-edit-vae.safetensors")
        func picture(_ file: Safetensors, _ name: String) throws -> Qwen3VLImages.RGB8 {
            guard let e = file.entries[name], let p = file.pointer(name) else { throw Skip("\(file.path): no \(name)") }
            let bytes = Array(UnsafeBufferPointer(start: p.assumingMemoryBound(to: UInt8.self), count: e.shape.reduce(1, *)))
            return Qwen3VLImages.RGB8(bytes: bytes, width: e.shape[1], height: e.shape[0])
        }
        guard let prompt = (try invocation.goldens.manifest(stem))["prompt"] as? String, let ids = goldens.int32("ids"),
              let tags = goldens.int32("tags") else { throw Skip("\(goldens.path): the prompt, ids or tags missing") }
        var visions: [Qwen3VLImages.RGB8] = []
        for (i, cut) in ["source", "small"].enumerated() {
            let made = H3ImageReferences.copies(try picture(cuts, cut)).vision, expected = try picture(goldens, "vision\(i)")
            let differing = (made.width, made.height) == (expected.width, expected.height)
                ? zip(made.bytes, expected.bytes).filter { $0 != $1 }.count : expected.bytes.count
            report.add(Judge.identity("vision copy \(i + 1) \(made.width)×\(made.height)", differing: differing, of: expected.bytes.count, unit: "byte"))
            visions.append(made)
        }
        let pixels = try visions.map { try Qwen3VLImages.pixels($0) }
        report.add(Judge.identical("pixel_values", withExtendedLifetime(pixels) { pixels.flatMap { Array($0.values) } }, goldens.float32("pixel_values")))
        let tokenizer = try Tokenizer(directory: try tokenizerDirectory())
        let p = try MiniMaxH3Text.presented(prompt, grids: pixels.map { ($0.gridHeight, $0.gridWidth) }, label: .bare, tokenizer: tokenizer)
        report.add(Judge.identity("ids (\(p.ids.count))", differing: zip(p.ids, ids).filter { $0 != Int($1) }.count + abs(p.ids.count - ids.count), of: ids.count, unit: "token"))
        let visual = (0..<p.ids.count).map { i in p.blocks.contains { $0.contains(i) } ? Int32(0) : 1 }
        report.add(Judge.identity("tags", differing: zip(visual, tags).filter { $0 != $1 }.count + abs(visual.count - tags.count), of: tags.count, unit: "token"))
        let path = try MapCheck.use(Library.processWide.map(Family.h3Image.encoderMap(.compact)), golden: .eightBit)
        let layers = Array(0..<4)
        let out = try await MiniMaxH3Text.states(p, pictures: pixels, map: path, taps: Set(layers), tower: true)
        let tower = Qwen3VLVision.Config.thirtyTwoB
        for name in ["merged"] + tower.deepstack.indices.map({ "deepstack\($0)" }) + layers.map({ "layer\($0)_out" }) {
            let key = name.hasSuffix("_out") ? String(name.dropLast(4)) : name
            guard let expected = goldens.float32(name), let got = out[key]?.floats else { report.add(Judge.missing(name)); continue }
            report.add(Judge.boundary(name, engine: got, oracle: expected, half: half.float32(name).map(Array.init), halfName: "W8A8",
                                      columns: tower.output))
        }
        return report
    }

    // MARK: - An edit's DiT

    /// **One evaluation of an edit at σ = 1** (`MiniMaxH3ImageEditCoreDenoiseStep`'s inputs, the golden's): the request's
    /// generator drawn in diffusers' order — each reference's posterior, then the image's noise, then each reference's —,
    /// the references noised to 0.999, the rotary positions of `[text | references | image]`, then the DiT with the two
    /// references held (1564 and 1376 rows, grids 46 × 34 and 43 × 32 cells) and the text's vision blocks tagged image.
    static let ditEdit = Stage(
        model: model, name: "dit-edit",
        proves: "an edit's evaluation of the Compact's DiT at σ = 1 (step 0, its head): the request's generator drawn in diffusers' order (each reference's posterior, then the image's noise, then each reference's), the references noised to 0.999 and held as the condition stream (the table's image rows at 0.999), a clock slot and a grid of its own each, the text's vision blocks tagged image; the refined text, the embedding of every image row, block 0 inside out, blocks 0, 1, 25, 49, block 49's modulation rows (the references' too), the generated rows' velocity per latent plane",
        sizes: ["2048", "512"],
        oracle: "tools/oracle/h3-image.py dit-edit --size {size}; dit-edit-w8a8 --size {size}", weights: ["DiT"],
        rule: "the image's and the references' noise and the noised references to the bit (drawn after the posteriors: their order and their generator), the positions to the bit, the posterior samples per value (their exp is torch's); the rest by the rule against diffusers in float32 on the dequantized int8 weights, with the W8A8 run on the same inputs beside it (the dit stage's)"
    ) { invocation in
        let report = Report(title: "\(model) dit-edit compact \(invocation.size)", half: "W8A8")
        let path = try MapCheck.use(Library.processWide.map(Family.h3Image.ditMap(.compact)), golden: .eightBit)
        let stem = "h3-image/goldens-h3-image-dit-edit-compact-\(invocation.size)"
        let goldens = try invocation.goldens.open(stem + ".safetensors"), manifest = try invocation.goldens.manifest(stem)
        let half = try invocation.goldens.int8("h3-image/witness-w8a8-h3-image-dit-edit-compact-\(invocation.size).safetensors",
                                               script: "tools/oracle/h3-image.py dit-edit-w8a8 --size \(invocation.size)")
        guard let seed = manifest["seed"] as? Int, let latentEntry = goldens.entries["latent_in"], let latent = goldens.float32("latent_in"),
              let hiddenEntry = goldens.entries["hidden"], let hidden = goldens.float32("hidden"), let tags = goldens.int32("tags"),
              let positions = goldens.entries["positions"], let pp = goldens.pointer("positions") else {
            throw Skip("\(goldens.path): the evaluation's inputs are missing")
        }
        let (h, w) = (latentEntry.shape[1], latentEntry.shape[2])
        var references: [(height: Int, width: Int)] = [], conditions: [[Float]] = [], k = 0
        var noise = TorchNoise(seed: UInt64(seed))
        // The posteriors first, each the moments' grid whole, then cut to patches.
        while let m = goldens.entries["moments\(k)"], let moments = goldens.float32("moments\(k)"), let clean = goldens.float32("reference\(k)") {
            let (lh, lw) = (m.shape[1], m.shape[2])
            let cut = H3ImageReferences.patched(MiniMaxH3VAEEncoder.sampled(Array(moments), noise: &noise), height: lh, width: lw)
            report.add(Judge.identity("reference \(k + 1) sampled \(cut.width)×\(cut.height)", differing: zip(cut.latent, clean).filter { $0 != $1 }.count
                                      + abs(cut.latent.count - clean.count), of: clean.count, unit: "value"))
            references.append((cut.height, cut.width))
            k += 1
        }
        guard !references.isEmpty else { throw Skip("\(goldens.path): no reference") }
        func drawn(_ count: Int) -> [Float] {
            var v = [Float](repeating: 0, count: count)
            v.withUnsafeMutableBufferPointer { noise.fill($0.baseAddress!, count: $0.count) }
            return v
        }
        report.add(Judge.identical("image noise (after the posteriors)", drawn(24 * h * w), latent))
        for (k, grid) in references.enumerated() {
            let n = drawn(24 * grid.height * grid.width)
            report.add(Judge.identical("reference \(k + 1) noise", n, goldens.float32("reference_noise\(k)")))
            guard let clean = goldens.float32("reference\(k)"), let expected = goldens.float32("condition_in\(k)") else { report.add(Judge.missing("condition_in\(k)")); continue }
            let noised = MiniMaxH3Block.noised(Array(clean), noise: n)
            report.add(Judge.identical("reference \(k + 1) noised to 0.999", noised, expected))
            conditions.append(Array(expected))
        }
        let laid = H3ImageDenoiser.positions(latentHeight: h, latentWidth: w, text: hiddenEntry.shape[0], references: references)
        let golden = UnsafeBufferPointer(start: pp.assumingMemoryBound(to: Double.self), count: positions.shape.reduce(1, *))
        let flat = laid.flatMap { [$0.0, $0.1, $0.2] }
        report.add(Judge.identity("positions (\(laid.count) rows)", differing: zip(flat, golden).filter { $0.bitPattern != $1.bitPattern }.count
                                  + abs(flat.count - golden.count), of: golden.count, unit: "value"))
        // The text's vision blocks: its rows tagged image.
        var pictures: [Range<Int>] = [], start: Int?
        for (i, t) in tags.enumerated() {
            if t == 0, start == nil { start = i }
            if t != 0, let s = start { pictures.append(s..<i); start = nil }
        }
        if let s = start { pictures.append(s..<tags.count) }
        let buffers = H3ImageDenoiser.tapCounts(latentHeight: h, latentWidth: w, text: hiddenEntry.shape[0], references: references).mapValues { n in
            let b = UnsafeMutableBufferPointer<Float>.allocate(capacity: n)
            b.initialize(repeating: .nan)
            return b
        }
        defer { buffers.values.forEach { $0.deallocate() } }
        let (velocity, refined): ([Float], [Float]) = try await {
            let denoiser = try await H3ImageDenoiser(map: path, hidden: HostTensor(hiddenEntry.shape, floats: Array(hidden)), latentHeight: h, latentWidth: w,
                                               references: references, pictures: pictures, boundaries: true)
            defer { await denoiser.close() }
            print("h3-image dit-edit: " + denoiser.described)
            try await denoiser.hold(conditions)
            return await (try denoiser.velocity(Array(latent), step: 0, taps: buffers), denoiser.text!)
        }()
        var out = Dictionary(uniqueKeysWithValues: buffers.map { ($0.key.rawValue, Array($0.value)) })
        out["text_in"] = refined
        for name in ["text_in"] + H3ImageDiT.Tap.allCases.map(\.rawValue) {
            report.add(goldens, name, out[name], half: half.float32(name).map(Array.init), columns: MiniMaxH3Refiner.width)
        }
        if goldens.float32("model_out") != nil {
            report.add(goldens, "model_out", velocity, half: half.float32("model_out").map(Array.init), columns: h * w)
        }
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
        let render = try await Engine().render(Request(prompt, width: invocation.width, height: invocation.height,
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
