import Foundation
import SiliconedKit
import SiliCore
import Synchronization

// **A decoder by bands is the decoder** — `silicheck <model> vae-bands [--size 1024] [--budget GiB] [--trace <file>]`.
//
// A decoder drawn from its graph (`GraphPlanes`) always decodes layer by layer and by
// bands of rows; B only chooses how short (`GraphPlanes.candidates`). Its stage decodes the reference's latent by much shorter bands
// than it prefers and judges it as the `vae` stage judges the decoder, on its own reference; at a size no reference is
// written at, the latent repeated over the grid, the memory alone is judged: what the process held against what the
// stage was judged on under B (`bar`).
//
// Measured on the mini: the footprint's peak is P and Core AI's share to the MiB (Flux's decoder at 1024², bands
// of 2048 positions, 1.77 GiB, P 1.25, the share 0.52; at 2048² under 10 GiB 6.42, 4.35, 2.06), each share within its
// estimate.

enum BandStages {
    static let all: [CheckedStage] = [
        layers("qwen-image-2.1", sizes: ["1024", "2048"], reference: "1024", goldens: "qwen21/goldens-qwen21-vae-{size}", witness: "qwen21/witness-qwen21-vae-f64-{size}",
               half: ("qwen21/witness-bf16-qwen21-vae-{size}", "tools/oracle/qwen-image-2.1.py vae-bf16"), latent: "latent_final",
               vae: .drawn(.qwenImage21, tokens: true), path: { try Library.processWide.map(Family.qwenImage21.judged(.vae, in: .float)) }),
        layers("z-image", sizes: ["1024", "2048"], reference: "1024", goldens: "goldens-vae-{size}", witness: "witness-vae-f64-{size}",
               half: ("witness-bf16-vae-{size}", "tools/oracle/z-image.py vae-bf16 --size {size}"),
               vae: .drawn(.zImage), path: { try Library.processWide.map(Family.zImage.judged(.vae, in: .float)) }),
        layers("moss-image", sizes: ["1024", "2048"], reference: "1024", goldens: "moss/goldens-moss-vae-{size}", witness: "moss/witness-moss-vae-f64-{size}",
               half: nil, vae: .drawn(.mossImage), path: { try Library.processWide.map(Family.mossImage.judged(.vae, in: .float)) }),
        layers("anima", sizes: ["1024", "2048"], reference: "1024", goldens: "anima/goldens-anima-vae-{size}", witness: "anima/witness-anima-vae-f64-{size}",
               half: ("anima/witness-bf16-anima-vae-{size}", "tools/oracle/anima.py vae-bf16 --size {size}"), latent: "latent_final",
               vae: .drawn(.anima), path: { try Library.processWide.map(Family.anima.judged(.vae, in: .float)) }),
        layers("krea2", sizes: ["1024", "2048"], reference: "1024", goldens: "krea2/goldens-krea2-vae-{size}", witness: "krea2/witness-krea2-vae-f64-{size}",
               half: ("krea2/witness-bf16-krea2-vae-{size}", "tools/oracle/krea2.py vae-bf16 --size {size}"), latent: "latent_final",
               vae: .drawn(.krea2), path: { try Library.processWide.map(Family.krea2.judged(.vae, in: .float)) }),
    ]

    /// A decoder by layers and bands: at the reference's size its own latent, decoded by bands of `--elements`
    /// positions (by default the shortest candidate, 8 times shorter than the preferred), or under `--budget`, judged on
    /// the reference by the `vae` stage's rule; at another size the same latent repeated over the grid, under `--budget`
    /// (by default 10 GiB, a Mac of 16 GB's), the memory judged.
    static func layers(_ model: String, sizes: [String], reference size: String, goldens: String, witness: String, half: (file: String, script: String)?,
                       latent key: String = "latent", vae: Layered, path: @escaping @Sendable () throws -> String) -> CheckedStage {
        CheckedStage(
            model: model, name: "vae-bands",
            proves: "the decoder layer by layer and by bands of rows, at bands much shorter than it prefers, on the vae stage's reference: the norms' statistics combined from the bands' parts, the margins masked at the plane's edges; and at a size no reference reaches, what it held against its plan",
            sizes: sizes, options: ["--budget", "--elements", "--trace"], oracle: nil, weights: ["VAE"],
            rule: "at the reference's size, per plane, at the fp64 witness: no further from it than the reference in the decoder's arithmetic, + 25 % (the vae stage's rule); at any size, the footprint's peak no higher than the plan's P and Core AI's share estimated beside it + 64 MiB (that share never read on this Mac: B − 64 MiB)"
        ) { invocation in
            let report = Report(title: "\(model) vae-bands \(invocation.size)")
            let named = { (stem: String) in stem.replacingOccurrences(of: "{size}", with: size) }
            let file = try invocation.goldens.open(named(goldens) + ".safetensors")
            let fp64 = invocation.goldens.optional(named(witness) + ".safetensors")
            let reference = try half.map { try invocation.goldens.half(named($0.file) + ".safetensors", script: named($0.script)) }
            // A latent of tokens `[h·w, C]` (`vae_in` its planes' shape) laid as its planes.
            guard let entry = file.tensors[vae.tokens ? "vae_in" : key], let read = file.float32(key), let expected = file.float32("image") else {
                throw Skip("\(file.path): \(key) or image missing")
            }
            let latent = vae.tokens ? Latent.planes(tokens: Array(read), channels: entry.shape[0]) : Array(read)
            let (h, w) = (invocation.height / vae.factor, invocation.width / vae.factor), judged = [h, w] == Array(entry.shape[1...])
            let (c, h0, w0) = (entry.shape[0], entry.shape[1], entry.shape[2])
            var values = [Float](repeating: 0, count: c * h * w)
            for k in 0..<c { for y in 0..<h { for x in 0..<w { values[(k * h + y) * w + x] = latent[(k * h0 + y % h0) * w0 + x % w0] } } }
            let budget: Int
            if let text = invocation.extras["--budget"] {
                guard let gib = Double(text), gib > 0 else { throw UsageError("--budget \(text): GiB") }
                budget = Int(gib * Double(1 << 30))
            } else { budget = judged ? MemoryBudget.machineCeiling() : 10 << 30 }
            let forced = try invocation.integer("--elements", judged && invocation.extras["--budget"] == nil ? vae.candidates.last! : 0)
            let vaePath = try path()
            let traced = invocation.extras["--trace"].map(Self.trace(to:))
            defer { traced?() }

            let watch = FootprintWatch()
            watch.reset()
            let start = Date()
            let run = try await vae.decode(vaePath, h, w, budget, forced > 0 ? forced : nil, values)
            let seconds = Date().timeIntervalSince(start), peak = watch.peak
            watch.stop()
            let gib = { (bytes: Int) in Double(bytes) / Double(1 << 30) }
            report.add(Judge.holds("the plan cuts", run.positions < vae.candidates[0] || !judged,
                                   note: String(format: "bands of at most %d positions, %d functions, %d calls; B %.2f GiB",
                                                run.positions, run.functions, run.calls, gib(budget))))
            if judged {
                // A reference written RGBA: its RGB, the picture a render hands back.
                let area = h0 * w0 * vae.factor * vae.factor, rgb = { (p: [Float]) in GraphStages.rgb(p, area: area) }
                let witnessed = fp64?.float32("image").map { rgb(Array($0)) }, halved = reference?.float32("image").map { rgb(Array($0)) }
                rgb(Array(expected)).withUnsafeBufferPointer { e in
                    func judge(_ w: UnsafeBufferPointer<Float>?) { report.add(Judge.planes("image RGB", engine: run.image, oracle: e, witness: w, reference: halved, planes: 3)) }
                    if let witnessed { witnessed.withUnsafeBufferPointer { judge($0) } } else { judge(nil) }
                }
            }
            let (p, bar) = (run.p, Self.bar(run.p, run.estimate))
            report.add(Judge.bound("the footprint's peak", gib(peak), gib(bar.bytes), unit: "GiB",
                                   note: String(format: "%@; P %.2f GiB (floor %.2f, arena %.2f) under B %.2f; decoded in %.2f s, the stage opened and closed",
                                                bar.note, gib(p.p), gib(p.floor), gib(p.arena), gib(budget), seconds)))
            return report
        }
    }

    /// **Each function's seconds in a decoding by bands** (`--trace <file>`): the trace switched on for the stages the
    /// check opens (`Stages.tracing`), each run's calls (`Stages.Trace.calls`) written to `file` a function a line — its
    /// calls, its seconds on the GPU, its FLOP —, the run summed on the output. The calls are those of the run untraced,
    /// in the same order, no wait added: a distribution, not a time to note. What it gives back ends the trace.
    static func trace(to file: String) -> @Sendable () -> Void {
        let lines = Mutex(["run\tstage\tfunction\tcalls\tseconds\tflop"]), runs = Atomic(0)
        Stages.tracing = true
        let observation = Stages.observe { event in
            guard case .traced(.calls(let stage, _, let o)) = event else { return }
            let n = runs.add(1, ordering: .relaxed).newValue
            print(String(format: "trace run %d of %@: %.3f s, the GPU busy %.3f s, idle %.3f s, %d calls, %d unread", n, stage, o.seconds, o.gpu,
                         o.gpuIdle.total, o.steps.reduce(0) { $0 + $1.calls }, o.unread))
            let written = lines.withLock { all in
                all += o.steps.sorted { $0.seconds > $1.seconds }.map { "\(n)\t\(stage)\t\($0.name)\t\($0.calls)\t" + String(format: "%.6f", $0.seconds) + "\t\($0.flops)" }
                return all.joined(separator: "\n") + "\n"
            }
            do { try written.write(toFile: file, atomically: true, encoding: .utf8) } catch { print("trace: \(file): \(error)") }
        }
        return { observation.cancel(); Stages.tracing = false }
    }

    /// **A decoder by layers and bands as the `vae-bands` stage runs it**: its pixels' factor over the latent, its candidate
    /// bands (the preferred first), and a decoding at a band forced or under B, with what its plan was.
    struct Layered: Sendable {
        struct Run { let image: [Float]; let positions, functions, calls: Int; let p: SiliCore.Stage.Plan; let estimate: SiliCore.Stage.Estimate }
        let factor: Int
        let candidates: [Int]
        /// Whether the reference's latent is tokens.
        var tokens = false
        let decode: @Sendable (_ path: String, _ h: Int, _ w: Int, _ budget: Int, _ positions: Int?, _ latent: [Float]) async throws -> Run

        /// **A VAE drawn from the manifest of `family`** (`GraphVAE`), the latent normalized as its pipeline does.
        static func drawn(_ family: Family, tokens: Bool = false) -> Layered {
            let manifest = family.traits.manifest
            return Layered(factor: manifest.latentSpace.factor, candidates: GraphPlanes.candidates, tokens: tokens) { path, h, w, budget, positions, latent in
                let vae = GraphVAE.shipped(manifest, pipeline: .shipped(manifest.pipeline))
                let decoder = try await GraphVAEDecoder.open(try vae.decoderCandidates(path: path, latentHeight: h, latentWidth: w, budget: budget, positions: positions))
                defer { await decoder.stage.close() }
                let image = try await decoder.pixels(latent)
                let bands = decoder.bands!
                return Run(image: image, positions: bands.positions, functions: bands.plan.bands.functionCount,
                           calls: bands.plan.bands.callCount, p: decoder.stage.plan, estimate: bands.estimate)
            }
        }
    }

    /// **What a stage of bands was judged on under B** (`Stage.choose`), the bar its footprint's peak is held to: its P
    /// (the floor and the arena) and Core AI's share estimated beside it when it was chosen (`BandStage.estimate`), with
    /// the margin; that share never read on this Mac (its first run, on paper under the fuse), B less the margin.
    static func bar(_ p: SiliCore.Stage.Plan, _ estimate: SiliCore.Stage.Estimate) -> (bytes: Int, note: String) {
        let how: String
        switch estimate {
        case .read: how = "read"
        case .scaled: how = "scaled from its kin"
        case .capped: how = "capped by its kin"
        case .unknown, .fused: return (p.budget - SiliCore.Stage.margin, "Core AI's share never read on this Mac: B − 64 MiB")
        }
        let share = estimate.bytes!
        return (p.p + share + SiliCore.Stage.margin, String(format: "P + Core AI's share %.2f GiB (%@) + 64 MiB", Double(share) / Double(1 << 30), how))
    }
}
