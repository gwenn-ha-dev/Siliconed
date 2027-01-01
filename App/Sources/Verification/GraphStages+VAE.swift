import Foundation
import SiliCore
import SiliconedKit

extension GraphStages {
    static func vae(_ family: Family) -> CheckedStage? {
        guard let check = family.traits.manifest.checks?.vae else { return nil }
        let film = family.traits.manifest.vae?.clips != nil
        return CheckedStage(
            model: family.rawValue, name: "vae",
            proves: "the VAE's decoder drawn from its graph, normalized as its pipeline does, on the reference's "
                + (film ? "video latent, cut in clips cross-faded and in tiles as published: every frame before the 8-bit rounding, plane by plane"
                        : "final latent at its own size, plane by plane"),
            sizes: check.sizes, oracle: check.oracle, weights: ["VAE"],
            rule: "per plane, at the fp64 witness: no further from it than the publisher decoding in bf16 (a VAE run in f32: than the reference), + 25 %; on a rectangle, the transposed image must deviate"
        ) { invocation in
            let report = Report(title: "\(family.rawValue) vae \(invocation.size)")
            let reference = try invocation.goldens.open(sized(check.reference, invocation) + ".safetensors")
            let witness = check.witness.flatMap { invocation.goldens.optional(sized($0, invocation)) }
            let half = try check.half.map { try half($0, invocation) }
            guard let entry = reference.tensors[check.tokens ?? check.latent], let read = reference.float32(check.latent), let picture = reference.tensors[check.image],
                  let written = reference.float32(check.image) else {
                throw Skip("\(reference.path): \(check.tokens ?? check.latent), \(check.latent) or \(check.image) missing")
            }
            let (h, w) = (entry.shape[entry.shape.count - 2], entry.shape.last!)
            let latent = check.tokens == nil ? Array(read) : Latent.planes(tokens: Array(read), channels: entry.shape[entry.shape.count - 3])
            let (vae, path) = try decoder(family, invocation)
            // A video's planes are its frames'.
            let frames = film ? picture.shape[picture.shape.count - 3] : 1
            // A latent laid on the VAE's grid, finer than the render's (`GraphVAE.grid`); a decoder that gives ImageNet's scale
            // judged on its picture in [0, 1], before the 8-bit truncation, as its reference writes it.
            let image = film ? try await graphFrames(latent, count: entry.shape[entry.shape.count - 3], height: h, width: w, vae: vae, path: path)
                : vae.latent.picture == .imageNet
                ? try await graphUnit(latent, height: h / vae.grid, width: w / vae.grid, vae: vae, path: path)
                : try await graphDecoded(latent, height: h / vae.grid, width: w / vae.grid, vae: vae, path: path)
            let area = frames * picture.shape[picture.shape.count - 2] * picture.shape.last!
            let expected = rgb(Array(written), area: area)
            let witnessed = witness?.float32(check.image).map { rgb(Array($0), area: area) }
            let halved = half?.float32(check.image).map { rgb(Array($0), area: area) }
            expected.withUnsafeBufferPointer { e in
                func judge(_ w: UnsafeBufferPointer<Float>?) { report.add(Judge.planes(film ? "video RGB" : "image RGB", engine: image, oracle: e, witness: w, reference: halved, planes: 3)) }
                if let witnessed { witnessed.withUnsafeBufferPointer { judge($0) } } else { judge(nil) }
                if let m = Judge.orientation(image, e, height: picture.shape[picture.shape.count - 2], width: picture.shape.last!) { report.add(m) }
            }
            return report
        }
    }

    /// **A reference's picture as a render hands it back**: its RGB, a picture written RGBA its alpha dropped.
    static func rgb(_ planes: [Float], area: Int) -> [Float] { planes.count == 4 * area ? Array(planes.prefix(3 * area)) : planes }

    static func vaeEncode(_ family: Family) -> CheckedStage? {
        guard let check = family.traits.manifest.checks?.vae?.encoder else { return nil }
        return CheckedStage(
            model: family.rawValue, name: "vae-encode",
            proves: "the VAE's encoder drawn from its graph on the reference's pictures, each as the encoder reads it: its output, then the latent normalized as its pipeline hands it to the DiT",
            sizes: check.sizes, oracle: check.oracle, weights: ["VAE"],
            rule: "per latent plane: the rule against the publisher encoding in bf16"
        ) { invocation in
            let report = Report(title: "\(family.rawValue) vae-encode \(invocation.size)")
            let reference = try invocation.goldens.open(sized(check.reference, invocation) + ".safetensors")
            let half = try half(check.half, invocation)
            let chain = try model(family, invocation, int8: false).chain
            guard let encoding = chain.encoding as? any FileModule else { throw ProgramError("\(family.rawValue): an encoder not read from one file") }
            let vae = try GraphVAE(family.traits.manifest, pipeline: chain.denoising.pipeline), channels = vae.space.channels
            let tensors = try GraphVAE.tensors(vae.latent, channels: channels, path: encoding.path)
            for i in 0..<check.count {
                let named = { (name: String) in name.replacingOccurrences(of: "{i}", with: "\(i)") }
                guard let entry = reference.tensors[named(check.pictures)], let image = reference.float32(named(check.pictures)) else {
                    throw Skip("\(reference.path): \(named(check.pictures)) missing")
                }
                let (height, width) = (entry.shape[entry.shape.count - 2], entry.shape.last!)
                let raw = try await vae.encoded(Array(image), height: height, width: width, path: encoding.path)
                let latent = vae.latent.beside(WeightFormat.read(at: encoding.path)).encoded(raw, width: width * vae.latent.cell.columns / vae.space.factor, tensors: tensors)
                for (name, values) in [(named(check.raw), raw), (named(check.latent), latent)] {
                    guard let oracle = reference.float32(name) else { report.add(Judge.missing(name)); continue }
                    // Planes to tokens: a plane is then a column, which `Judge.boundary` judges one by one.
                    let columns = { (planes: [Float]) in Latent.tokens(planes: planes, channels: channels) }
                    report.add(columns(Array(oracle)).withUnsafeBufferPointer {
                        Judge.boundary(name, engine: columns(values), oracle: $0, half: half.float32(name).map { columns(Array($0)) }, columns: channels)
                    })
                }
            }
            return report
        }
    }

    /// The VAE drawn from the manifest of `family`, and the file its model decodes with.
    static func decoder(_ family: Family, _ invocation: Invocation) throws -> (GraphVAE, String) {
        let chain = try model(family, invocation, int8: try int8(family, invocation)).chain
        guard let decoding = chain.decoding as? any FileModule else { throw ProgramError("\(family.rawValue): a decoder not read from one file") }
        return (try GraphVAE(family.traits.manifest, pipeline: chain.denoising.pipeline), decoding.path)
    }

    // MARK: - An image to start from

    static func img2img(_ family: Family) -> CheckedStage? {
        guard let check = family.traits.manifest.checks?.img2img else { return nil }
        return CheckedStage(
            model: family.rawValue, name: "img2img",
            proves: "an image to start from: the VAE's encoder drawn from its graph on the reference's picture (normalized as its pipeline does), the first step run at its strength and its σ, the starting latent σ·ε + (1 − σ)·z₀ from the reference's own z₀ and noise, then the app's render from the picture",
            sizes: check.sizes, options: ["--stack", "--png", "--lora"], oracle: check.oracle, weights: ["text encoder", "DiT", "VAE"] + (check.lora == nil ? [] : ["LoRA"]),
            rule: "z₀ per latent plane by the rule against the publisher encoding in bf16 (an encoder in f32, per plane against the reference); the first step and σ exact; the starting latent bit for bit; the render finite, its PSNR against the reference's final latent decoded here said and not judged (a free loop in bf16); with --stack int8, the int8 stack's DiT and text, the same pieces judged"
        ) { invocation in
            let report = Report(title: try StartImageReference.title(family.rawValue, invocation))
            let chain = try model(family, invocation, int8: try int8(family, invocation)).chain
            guard let encoding = chain.encoding as? any FileModule else { throw ProgramError("\(family.rawValue): an encoder not read from one file") }
            let (vae, decoderPath) = try decoder(family, invocation)
            let reference = try await StartImageReference(
                report, invocation, stem: sized(check.reference, invocation), witness: check.half.map { (stem(sized($0.file, invocation)), sized($0.oracle, invocation)) },
                space: chain.denoising.space, pipeline: chain.denoising.pipeline, encode: { try await vae.latent(of: $0, path: encoding.path) })
            guard let prompt = try value(check.prompt, invocation) as? String else { throw Skip("\(check.prompt.file).json: no prompt") }
            let render = try await reference.render(family, invocation, prompt: prompt) { request in
                var request = request
                if let lora = check.lora {
                    guard let file = invocation.extras["--lora"] else { throw Skip("the reference's LoRA is not given: --lora <\(lora)>") }
                    request.loras = [LoRAEntry(file)]
                }
                if let guidance = check.guidance { request.guidance = guidance }
                return request
            }
            await reference.judge(report, render, decoded: try graphDecoded(reference.final, height: reference.latentHeight, width: reference.latentWidth, vae: vae, path: decoderPath))
            return report
        }
    }
}
