import Foundation
import SiliCore
import SiliconedKit
import Synchronization

// **A restorer against its publisher's pipeline** (`Restorer`, `Restoration`):
//
//     dit      its DiT on a tile's latent of the reference: its stream after four blocks, its answer per latent plane
//     image    a picture of two tiles enlarged: what each tile hands the encoder, then the picture whole
//
// `--map` and `--vae` name the files; without them, those of the library. `--strength`, `--factor` and `--picture` with
// `--png`: a picture of one's own enlarged, its phases timed, nothing judged but that it is finite.
enum RestorerStages {
    static let all: [CheckedStage] = Restorer.all.flatMap { [dit($0), image($0)] }

    private static func files(_ r: Restorer, _ invocation: Invocation) throws -> (dit: String, vae: String, int8: Bool) {
        let int8 = try invocation.int8()
        guard let file = r.file(int8 ? .int8 : .float) else { throw UsageError("\(r.id): no such stack") }
        let dit = invocation.map ?? Library.processWide.map(file.place)
        let vae = try invocation.extras["--vae"] ?? Library.processWide.map(r.family.judged(.vae, in: .float))
        for path in [dit, vae] where !FileManager.default.fileExists(atPath: path) { throw Skip("missing: \(path)") }
        return (dit, vae, int8)
    }

    static func dit(_ r: Restorer) -> CheckedStage {
        CheckedStage(
            model: r.id, name: "dit",
            proves: "one evaluation of the DiT drawn from its graph on a tile's latent of the reference: its stream after blocks 0, 1, 24 and 49, its answer",
            sizes: ["1024"], options: ["--map", "--vae", "--stack"], variants: [[], ["--stack", "int8"]],
            oracle: "tools/oracle/kandinsky-sr.py image; dit; bf16; dit --stack int8; w8a8", weights: ["DiT"],
            rule: "the rule, with the publisher's run in bf16 beside the oracle (the W8A8 run for the int8 stack)"
        ) { invocation in
            let (path, _, int8) = try files(r, invocation), stem = int8 ? "-compact" : ""
            let report = Report(title: "\(r.id) dit\(int8 ? " int8" : "")", half: int8 ? "W8A8" : "bf16")
            let reference = try invocation.goldens.open("goldens-kandinsky-dit\(stem)-1024.safetensors")
            let half = try invocation.goldens.half(int8 ? "witness-w8a8-kandinsky-dit-compact-1024.safetensors" : "witness-bf16-kandinsky-dit-1024.safetensors",
                                                   script: "tools/oracle/kandinsky-sr.py \(int8 ? "w8a8" : "bf16")")
            guard let latent = reference.float32("in_latent") else { throw Skip("\(reference.path): in_latent missing") }
            let plan = try GraphRestorer.Plan(r.recipe.dit, path: path)
            let dit = try await plan.open(try await plan.admit(budget: MemoryBudget.machineCeiling()))
            print(dit.described)
            let names = [0, 1, 24, 49].map { "block_\($0)" }, read = Mutex<[String: [Float]]>([:])
            let time = try r.recipe.time(factor: 4, strength: r.strength)
            let answer = try await dit.evaluate(Array(latent), time: time) { item in
                guard case .group(let g) = item, let i = g.split(separator: ".").last, names.contains("block_\(i)") else { return }
                let rows = dit.drawn.rows, values = await dit.block.values(dit.drawn.stream.name, rows: 0..<rows)
                read.withLock { $0["block_\(i)"] = values }
            }
            await dit.close()
            for name in names {
                guard let values = read.withLock({ $0[name] }) else { report.add(Judge.missing(name)); continue }
                report.add(reference, name, values, half: half.float32(name).map(Array.init), columns: values.count / plan.rows)
            }
            // Planes to tokens: a plane is then a column, which the rule judges one by one.
            let channels = answer.count / (r.side * r.side), columns = { (p: [Float]) in Latent.tokens(planes: p, channels: channels) }
            guard let out = reference.float32("out") else { report.add(Judge.missing("out")); return report }
            report.add(columns(Array(out)).withUnsafeBufferPointer {
                Judge.boundary("out", engine: columns(answer), oracle: $0, half: half.float32("out").map { columns(Array($0)) }, halfName: report.half, columns: channels)
            })
            return report
        }
    }

    static func image(_ r: Restorer) -> CheckedStage {
        CheckedStage(
            model: r.id, name: "image",
            proves: "a picture of two tiles enlarged ×4 as the pipeline does: each tile as the encoder reads it, and the picture",
            sizes: ["1792x1024"], options: ["--map", "--vae", "--stack", "--picture", "--png", "--factor", "--strength"], variants: [[], ["--stack", "int8"]],
            oracle: "tools/oracle/kandinsky-sr.py image", weights: ["DiT", "VAE"],
            rule: "each tile within 1e-5 of the reference's; the picture past 40 dB of the fp32 one (an int8 stack's finite, its PSNR said)"
        ) { invocation in
            let (dit, vae, int8) = try files(r, invocation), report = Report(title: "\(r.id) image\(int8 ? " int8" : "")")
            let restoration = try r.restoration(dit: dit, vae: vae)
            let own = invocation.extras["--picture"], factor = try invocation.integer("--factor", 4), strength = try invocation.integer("--strength", r.strength)
            var reference: SafeTensors?, image: ImageRGB
            if let own { image = try ImageRGB(contentsOf: URL(fileURLWithPath: own)) } else {
                let golden = try invocation.goldens.open("goldens-kandinsky-image-1792x1024.safetensors")
                let shape = golden.tensors["in_image"]!.shape, bytes = try golden.bytes("in_image")
                image = ImageRGB(pixels: bytes.map { Float($0) / 127.5 - 1 }, height: shape[1], width: shape[2])
                reference = golden
                let tiles = RestorationTiles(width: image.width, height: image.height, factor: factor)
                for i in 0..<tiles.count {
                    guard let want = golden.float32("pixels_\(i)") else { report.add(Judge.missing("tile \(i)")); continue }
                    let mine = tiles.tile(i, of: image.pixels), worst = mine.count == want.count ? zip(mine, want).map { abs($0 - (2 * $1 - 1)) }.max()! : .infinity
                    report.add(Judge.bound("tile \(i)", Double(worst), 1e-5, unit: "max |Δ|"))
                }
            }
            let clock = ContinuousClock(), marks = Mutex<[(Restoration.Phase, ContinuousClock.Instant)]>([])
            let start = clock.now
            let result = try await restoration.enlarged(image, factor: factor, strength: strength) { phase, _, _ in marks.withLock { $0.append((phase, clock.now)) } }
            let times = marks.withLock { $0 } + [(.decoding, clock.now)]
            for phase in [Restoration.Phase.encoding, .restoring, .decoding] {
                let at = times.filter { $0.0 == phase }.map(\.1), steps = zip(at, at.dropFirst()).map { ($1 - $0) / .seconds(1) }
                print("  \(phase.rawValue): \(steps.map { String(format: "%.2f", $0) }.joined(separator: " ")) s")
            }
            print("  \(result.width)×\(result.height) in \(String(format: "%.1f", (clock.now - start) / .seconds(1))) s")
            if let png = invocation.extras["--png"] { try result.png().write(to: URL(fileURLWithPath: png)) }
            if let reference, let want = reference.float32("image") {
                want.map { 2 * $0 - 1 }.withUnsafeBufferPointer { report.judgePicture(result.pixels, $0, int8: int8, bar: 40) }
            } else {
                report.add(Judge.holds("finite", result.pixels.allSatisfy(\.isFinite)))
            }
            return report
        }
    }
}
