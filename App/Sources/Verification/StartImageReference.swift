import Foundation
import SiliconedKit

// What every family that starts from an image is judged on, the same way (`<family> img2img`):
//
//     picture ─ the VAE's encoder ─ z₀          by the rule against diffusers encoding in bf16; an f32 encoder per plane, at the floor
//     strength ─ the first step run, σ          exact
//     σ_s · ε + (1 − σ_s) · z₀                  bit for bit, from the reference's own z₀ and noise
//     the app's render from the picture         finite, the count of evaluations; its PSNR said, not judged
//
// With `--stack int8` the render runs the int8 stack's DiT and text maps; the picture, z₀ and the exact pieces stay
// the float stack reference's (neither the encoder nor the schedule depends on the stack) and its PSNR is said against
// the fp32 reference's final latent, as an int8 stack's render is (`Judge.int8Render`: the int8 stack is judged at the DiT).

/// The reference's img2img, read, and its exact pieces judged.
struct StartImageReference {
    let picture: ImageRGB
    let strength: Double
    let steps: Int
    /// The first step run.
    let step: Int
    let seed: UInt64
    let latentHeight, latentWidth: Int
    /// The reference's final latent, in the family's latent planes.
    let final: [Float]

    /// Reads `stem`'s golden, encodes its picture with `encode` and judges z₀ (against `witness`, diffusers in bf16; an
    /// encoder in f32 has none and is judged per plane against the reference itself), the schedule, the first step and
    /// the starting latent.
    init(_ report: Report, _ invocation: Invocation, stem: String, witness: (file: String, script: String)?, space: LatentSpace,
         pipeline: PublishedPipeline, encode: (ImageRGB) async throws -> [Float]) async throws {
        let reference = try invocation.goldens.open("\(stem).safetensors")
        let half = try witness.map { try invocation.goldens.half("\($0.file).safetensors", script: $0.script) }
        let manifest = try invocation.goldens.manifest(stem)
        guard let entry = reference.tensors["image"], let planes = reference.tensors["z0"]?.shape[0], let image = reference.float32("image"), let z0 = reference.float32("z0"),
              let eps = reference.float32("eps"), let start = reference.float32("x_s"), let sigmas = reference.float32("sigmas"),
              let first = reference.float32("t_start")?.first, let final = reference.float32("latent_final"),
              let strength = manifest["strength"] as? NSNumber, let seed = manifest["seed"] as? NSNumber else {
            throw Skip("\(reference.path): img2img's inputs are missing")
        }
        let (height, width) = (entry.shape[1], entry.shape[2])
        picture = ImageRGB(pixels: Array(image), height: height, width: width)
        (latentHeight, latentWidth) = (height / space.factor, width / space.factor)
        steps = sigmas.count - 1
        let own = try pipeline.walk(steps: steps, height: height, width: width)
        report.add(Judge.schedule(own, sigmas))
        self.strength = strength.doubleValue
        step = Strength.startStep(steps: steps, strength: strength.doubleValue)
        report.add(Judge.holds("first step at strength \(strength)", step == Int(first), note: "\(step), the reference's \(Int(first))"))
        let mixed = Latent.start(image: Latent(space: space, height: latentHeight, width: latentWidth, values: Array(z0)),
                                 noise: Latent(space: space, height: latentHeight, width: latentWidth, values: Array(eps)), sigma: own[step])
        report.add(Judge.identical("starting latent", mixed.values, start))
        // The encoder last: the exact pieces above are judged whatever it computes on.
        if let half {
            await report.add(reference, "z0", try encode(picture), half: half.float32("z0").map(Array.init), columns: latentHeight * latentWidth)
        } else {
            await report.add(Judge.planes("z0", engine: try encode(picture), oracle: z0, planes: planes))
        }
        self.seed = seed.uint64Value
        self.final = Array(final)
    }

    /// The request the app would render: the reference's picture, strength, seed and steps.
    func request(_ prompt: String) -> Request {
        Request(prompt, width: picture.width, height: picture.height, seed: seed, steps: steps, image: picture, strength: strength)
    }

    /// The app's render of `request(prompt)` (through `adapt`) by `family` in the stack judged (`--stack`), written
    /// by `--png`.
    func render(_ family: Family, _ invocation: Invocation, prompt: String,
                adapt: (Request) throws -> Request = { $0 }) async throws -> Engine.Render {
        let stack: Stack = try invocation.int8() ? .int8 : .float
        let path = try invocation.ditMap(of: family, int8: stack == .int8)
        let model = try family.judged(stack, dit: path)
        let render = try await Engine().render(try adapt(request(prompt)), model: model)
        if let png = invocation.extras["--png"] { try render.png().write(to: URL(fileURLWithPath: png)) }
        return render
    }

    /// The report's title: `<model> img2img[ int8] <size>`.
    static func title(_ model: String, _ invocation: Invocation) throws -> String {
        "\(model) img2img\(try invocation.int8() ? " int8" : "") \(invocation.size)"
    }

    /// The app's render from the picture against `decoded`, the reference's final latent decoded by the engine.
    func judge(_ report: Report, _ render: Engine.Render, decoded: [Float]) {
        let (psnr, _, _, notFinite) = decoded.withUnsafeBufferPointer { imageError(render.image.pixels, $0) }
        report.add(Judge.holds("render from the picture", notFinite == 0 && render.evaluations == steps - step,
                               note: String(format: "\(render.evaluations) evaluations, finite; %.2f dB from the reference's final latent decoded here, said and not judged", psnr)))
    }
}

/// The reference's final latent through a VAE drawn from its manifest (`GraphVAE`), as the render decodes: normalized
/// as its pipeline does, judged under the machine's B.
func graphDecoded(_ final: [Float], height h: Int, width w: Int, vae: GraphVAE, path: String) async throws -> [Float] {
    let admitted = try vae.admitDecoder(path: path, latentHeight: h, latentWidth: w, budget: MemoryBudget.machineCeiling())
    return try await DecoderSession<GraphVAEDecoder>(admitted).decoded(final).pixels
}

/// **The picture before the pipeline's 8-bit truncation**, in [0, 1], of a decoder that gives ImageNet's scale
/// (`GraphVAEDecoder.unit`): what its reference writes.
func graphUnit(_ final: [Float], height h: Int, width w: Int, vae: GraphVAE, path: String) async throws -> [Float] {
    let decoder = try await GraphVAEDecoder.open(try vae.admitDecoder(path: path, latentHeight: h, latentWidth: w, budget: MemoryBudget.machineCeiling()))
    defer { await decoder.stage.close() }
    return try await decoder.unit(final)
}
