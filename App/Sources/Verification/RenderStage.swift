import Foundation
import SiliconedKit
import SiliCore

// **A family's whole render against its reference, from its manifest** — `silicheck <family> render`.
//
// The check is data (`ModelManifest.RenderCheck`): the reference's prompt and seed rendered by the app as a user's
// render is (`Engine.render`), in the stack judged (`--stack`), its picture judged against the reference's.

enum RenderStage {
    /// The render check of each family whose manifest writes one.
    static var all: [CheckedStage] { Family.allCases.compactMap(stage) }

    static func stage(_ family: Family) -> CheckedStage? {
        guard let check = family.traits.manifest.checks?.render else { return nil }
        let bar = check.bf16 == nil
            ? String(format: "PSNR past %g dB against the fp32 reference (a bound written before the run)", check.bar ?? 25)
            : "PSNR against diffusers in fp32 no more than 3 dB under diffusers' own bf16 render's (a free loop in bf16 is as far from the fp32 picture as it is)"
        let float = check.stacks.contains("float")
        return CheckedStage(
            model: family.rawValue, name: "render",
            proves: "the app's render (Engine.render: the text, \(check.steps) steps, the decoder) from the reference prompt and seed, against the reference's " + (check.sound == nil ? "picture" : "frames, the movie read back from its file with its sound")
                + (check.lora.map { " under its LoRA (--lora <\($0)>)" } ?? "")
                + (check.edit == nil ? "" : "; with --edit N, an edit of the reference's N pictures read from their files (the vision tower and the VAE's encoder)"),
            sizes: check.sizes, options: Set(["--stack", "--map", "--png", "--lora"] + (check.sound == nil ? [] : ["--movie"]) + (check.edit == nil ? [] : ["--edit"])),
            variants: [[]] + (check.edit?.counts.map { ["--edit", "\($0)"] } ?? []),
            oracle: check.oracle + (check.edit.map { "; " + $0.oracle } ?? ""), weights: ["text encoder", "DiT", "VAE"] + (check.lora == nil ? [] : ["LoRA"]),
            rule: (float ? "the same picture: " + bar + "; with --stack int8, " : "the int8 stack's: ")
                + (check.sound == nil ? "a finite picture" : "a finite movie, every frame at its size and rate and its whole sound in its file") + ", its PSNR said and not judged: the int8 stack is judged at the DiT"
        ) { invocation in
            try await run(family, check, invocation)
        }
    }

    static func run(_ family: Family, _ check: ModelManifest.RenderCheck, _ invocation: Invocation) async throws -> Report {
        let int8 = try invocation.int8() || !check.stacks.contains("float")
        let stack: Stack = int8 ? .int8 : .float
        guard check.stacks.contains(stack.rawValue) else { throw UsageError("\(family.rawValue) render: no \(stack.rawValue) reference") }
        // An edit's picture, bf16 render, prompt and seed stand for the generation's.
        let edit = try invocation.edit.map { n -> (n: Int, written: ModelManifest.RenderCheck.Edit) in
            guard let e = check.edit, e.counts.contains(n) else { throw UsageError("\(family.rawValue) render: no reference for --edit \(n)") }
            return (n, e)
        }
        let report = Report(title: "\(family.rawValue) render\(edit.map { " edit \($0.n)" } ?? "")\(int8 ? " int8" : "") \(invocation.size)")
        func sized(_ file: String) -> String {
            file.replacingOccurrences(of: "{size}", with: invocation.size).replacingOccurrences(of: "{edit}", with: edit.map { "\($0.n)" } ?? "")
        }
        func picture(_ p: ModelManifest.RenderCheck.Picture, _ file: SafeTensors) throws -> [Float] {
            guard let values = file.float32(p.tensor) else { throw Skip("\(file.path): no \(p.tensor)") }
            let kept = p.planes.map { Array(values.prefix(values.count / 4 * $0)) } ?? Array(values)
            // The publisher's 8-bit picture in [0, 1], in the app's [−1, 1].
            return p.unit == true ? kept.map { 2 * (Float(UInt8(min(max($0, 0), 1) * 255)) / 255) - 1 } : kept
        }
        func value(_ v: ModelManifest.RenderCheck.Value) throws -> Any {
            guard let found = try invocation.goldens.manifest(sized(v.file))[v.key] else { throw Skip("\(sized(v.file)).json: no \(v.key)") }
            return found
        }
        let expected = try picture(edit?.written.picture ?? check.picture, try invocation.goldens.open(sized((edit?.written.picture ?? check.picture).file)))
        // The bf16 render is the float stack's bar; an int8 stack's render has none.
        let half = try int8 ? nil : (edit.map { $0.written.bf16 } ?? check.bf16).map {
            try picture($0, try invocation.goldens.half(sized($0.file), script: sized($0.oracle ?? check.oracle)))
        }
        guard let prompt = try value(edit?.written.prompt ?? check.prompt) as? String, let seed = try value(edit?.written.seed ?? check.seed) as? NSNumber else {
            throw Skip("the reference's prompt or seed is not one")
        }
        let path = try invocation.ditMap(of: family, int8: int8)
        let model = try family.judged(stack, dit: path)
        var (width, height, references) = (invocation.width, invocation.height, [ImageRGB]())
        if let (n, e) = edit {
            // The output takes the last picture's ratio: its size is the reference's.
            let size = try invocation.goldens.manifest(sized(e.size))
            guard let w = size["width"] as? Int, let h = size["height"] as? Int, let names = try value(e.pictures) as? [String] else {
                throw Skip("\(sized(e.size)).json: the edit's size or pictures missing")
            }
            guard names.count == n else { throw Skip("\(sized(e.pictures.file)).json names \(names.count) pictures for --edit \(n)") }
            (width, height) = (w, h)
            references = try names.map { try ImageRGB(contentsOf: try invocation.goldens.input($0)) }
        }
        var request = Request(prompt, width: width, height: height, seed: seed.uint64Value, steps: check.steps)
        request.references = references
        if let lora = check.lora {
            guard let file = invocation.extras["--lora"] else { throw Skip("the reference's LoRA is not given: --lora <\(lora)>") }
            request.loras = [LoRAEntry(file)]
        }
        if let guidance = check.guidance { request.guidance = guidance }
        let started = Date()
        let render = try await Engine().render(request, model: model)
        try report.rendered(render, since: started, invocation, references: edit != nil)
        if let sound = check.sound {
            guard int8 else { throw ProgramError("\(family.rawValue) render: a movie is judged in its int8 stack") }
            if let path = invocation.extras["--movie"], let movie = render.movie { try movie.data.write(to: URL(fileURLWithPath: path)) }
            guard let heard = try invocation.goldens.open(sized(check.picture.file)).tensors[sound] else { throw Skip("\(sized(check.picture.file)): no \(sound)") }
            try await FilmReading.judge(render.movie, expected, width: width, height: height, sound: heard.shape, report)
            return report
        }
        expected.withUnsafeBufferPointer {
            report.judgePicture(render.image.pixels, $0, int8: int8, bar: check.bar ?? 25, half: half)
        }
        return report
    }
}
