import Foundation
import SiliCore
import SiliconedKit

extension GraphStages {
    static func vision(_ family: Family) -> CheckedStage? {
        guard let check = family.traits.manifest.checks?.vision else { return nil }
        return CheckedStage(
            model: family.rawValue, name: "vision",
            proves: "the text's vision tower on the reference's \(check.count) pictures, each alone, from their patches: " + check.outputs.keys.sorted().joined(separator: ", "),
            oracle: check.oracle, weights: ["text encoder"],
            rule: "the rule against the publisher's run in bf16"
        ) { invocation in
            let report = Report(title: "\(family.rawValue) vision")
            let reference = try invocation.goldens.open(check.reference + ".safetensors")
            let half = try half(check.half, invocation)
            let module = try textModule(family, invocation, int8: false)
            guard module.text.vision != nil else { throw ProgramError("\(family.rawValue): no tower in its manifest") }
            // `layer<i>`: the i-th block's output.
            let taps = Set(check.outputs.keys.compactMap { $0.hasPrefix("layer") ? Int($0.dropFirst(5)) : nil })
            for i in 0..<check.count {
                let named = { (name: String) in name.replacingOccurrences(of: "{i}", with: "\(i)") }
                guard let grid = reference.int32(named(check.grids)), grid.count == 3, let pixels = reference.float32(named(check.pixels)) else {
                    throw Skip("\(reference.path): picture \(i) missing")
                }
                let picture = Qwen3VLImages.Pixels(values: Array(pixels), gridHeight: Int(grid[1]), gridWidth: Int(grid[2]))
                let out = try await module.rows([picture], taps: taps)
                for (ours, theirs) in check.outputs.sorted(by: { $0.value < $1.value }) {
                    let name = named(theirs)
                    report.add(reference, name, out[ours], half: half.float32(name).map(Array.init), columns: reference.tensors[name]?.shape.last ?? 1)
                }
            }
            return report
        }
    }

    // MARK: - A reference picture

    static func references(_ family: Family) -> CheckedStage? {
        guard let check = family.traits.manifest.checks?.references else { return nil }
        return CheckedStage(
            model: family.rawValue, name: "references",
            proves: "a reference picture as the model reads it, from its file: its size, its resampling, the planes the VAE's encoder reads and the patches the vision tower reads — the reference's pictures, and one alone, with transparency",
            sizes: check.sizes, oracle: check.oracle, weights: [],
            rule: "bit for bit"
        ) { invocation in
            guard invocation.width == invocation.height else { throw UsageError("--size \(invocation.size): a reference's size is one side, its area its square") }
            let report = Report(title: "\(family.rawValue) references \(invocation.width)")
            let manifest = family.traits.manifest
            let module = ManifestDenoisingModule(manifest, pipeline: PublishedPipeline.shipped(manifest.pipeline), map: "", side: invocation.width)
            func judge(_ label: String, _ picture: ImageRGB, image: UnsafeBufferPointer<Float>?, patches: UnsafeBufferPointer<Float>?) throws {
                let prepared = try module.preparedReferences([picture])[0]
                report.add(Judge.identical("\(label) RGBA", prepared.planes(4), image))
                // The values live in the `Pixels`' own pages: it is kept until they are copied.
                let pixels = try Qwen3VLImages.pixels(prepared.rgb8)
                report.add(Judge.identical("\(label) patches", withExtendedLifetime(pixels) { Array(pixels.values) }, patches))
            }
            func picture(_ name: String) throws -> ImageRGB { try ImageRGB(contentsOf: try invocation.goldens.input(name)) }
            let encoded = try invocation.goldens.open(sized(check.encoded, invocation))
            let read = try invocation.goldens.open(sized(check.patches.file, invocation))
            guard let names = try value(check.pictures, invocation) as? [String], let all = read.float32(check.patches.tensor) else {
                throw Skip("\(read.path): the pictures or \(check.patches.tensor) missing")
            }
            var at = 0
            for (i, name) in names.enumerated() {
                let source = try picture(name)
                let prepared = try module.preparedReferences([source])[0]
                let count = prepared.height / 16 * (prepared.width / 16) * Qwen3VLImages.Pixels.patchValues
                guard at + count <= all.count else { throw Skip("\(read.path): \(check.patches.tensor) is short") }
                try judge("picture \(i)", source, image: encoded.float32(check.image.replacingOccurrences(of: "{i}", with: "\(i)")),
                          patches: UnsafeBufferPointer(rebasing: all[at..<(at + count)]))
                at += count
            }
            let alone = try invocation.goldens.open(sized(check.alone.reference, invocation) + ".safetensors")
            guard let name = try invocation.goldens.manifest(sized(check.alone.reference, invocation))[check.alone.picture] as? String else {
                throw Skip("\(alone.path): \(check.alone.picture) missing")
            }
            try judge("alone", try picture(name), image: alone.float32(check.alone.image), patches: alone.float32(check.alone.patches))
            return report
        }
    }

    // MARK: - An edit's references as their posterior's samples

    static func copies(_ family: Family) -> CheckedStage? {
        guard let check = family.traits.manifest.checks?.copies else { return nil }
        return CheckedStage(
            model: family.rawValue, name: "references",
            proves: "an edit's reference as the model reads it: the resize step's copies (a picture kept at its size, a smaller one resized up, the vision's), the VAE's copy cut to cells and its planes, the VAE's encoder on it (its moments), the posterior sampled off the reference's seed, rounded and cut to whole patches; then vision copies whose long side is off the multiple, brought there by the processor's resize, their grids and patches",
            oracle: check.oracle, weights: ["VAE"],
            rule: "the copies identical to the byte, the planes, the grids and the patches to the bit; the moments and the latent per plane, at the fp64 witness: no further from it than the reference, + 25 %"
        ) { invocation in
            let report = Report(title: "\(family.rawValue) references")
            let manifest = family.traits.manifest, pipeline = PublishedPipeline.shipped(manifest.pipeline)
            let reference = try invocation.goldens.open(check.reference + ".safetensors")
            let witness = try invocation.goldens.open(check.witness + ".safetensors")
            guard let seed = try invocation.goldens.manifest(check.reference)[check.seed] as? Int, let moments = reference.tensors[check.moments],
                  let latent = reference.tensors[check.latent], let posterior = manifest.interface.references?.posterior, let patch = manifest.dit?.frames?.patch else {
                throw Skip("\(reference.path): the seed, \(check.moments) or \(check.latent) missing, or no posterior on frames in its manifest")
            }
            func picture(_ file: SafeTensors, _ name: String) throws -> Qwen3VLImages.RGB8 {
                guard let e = file.tensors[name], let bytes = try file.mapped(name) else { throw Skip("\(file.path): no \(name)") }
                return Qwen3VLImages.RGB8(bytes: Array(bytes),
                                          width: e.shape[1], height: e.shape[0])
            }
            let module = ManifestDenoisingModule(manifest, pipeline: pipeline, map: "")
            func copies(_ picture: Qwen3VLImages.RGB8) throws -> (vae: Qwen3VLImages.RGB8, vision: Qwen3VLImages.RGB8) {
                let made = try module.copies([ManifestDenoisingModule.image(picture)])[0]
                return (made.vae.rgb8, made.vision)
            }
            func same(_ name: String, _ got: Qwen3VLImages.RGB8, _ expected: Qwen3VLImages.RGB8) {
                guard (got.width, got.height) == (expected.width, expected.height) else {
                    report.add(Judge.identity("\(name) \(got.width)×\(got.height) for \(expected.width)×\(expected.height)", differing: 1, of: 1, unit: "size"))
                    return
                }
                report.add(Judge.identity(name, differing: zip(got.bytes, expected.bytes).filter { $0 != $1 }.count, of: expected.bytes.count, unit: "byte"))
            }
            let kept = try picture(reference, check.kept.vae), small = try copies(try picture(reference, check.small.source))
            same("kept copy (VAE)", try copies(try picture(reference, check.kept.source)).vae, kept)
            same("resized copy (VAE)", small.vae, try picture(reference, check.small.vae))
            same("resized copy (vision)", small.vision, try picture(reference, check.small.vision))
            let vae = try GraphVAE(manifest, pipeline: pipeline)
            let cut = vae.cells(ManifestDenoisingModule.image(kept)), planes = vae.planes(of: cut)
            report.add(Judge.identical("pixels \(cut.width)×\(cut.height)", planes, reference.float32(check.pixels)))
            guard let encoding = try model(family, invocation, int8: try int8(family, invocation)).chain.encoding as? any FileModule else {
                throw ProgramError("\(family.rawValue): an encoder not read from one file")
            }
            let z = try await vae.encoded(planes, height: cut.height, width: cut.width, path: encoding.path)
            report.add(Judge.planes("moments", engine: z, oracle: reference.float32(check.moments)!, witness: witness.float32(check.moments), planes: moments.shape[0]))
            var noise = TorchNoise(seed: UInt64(seed))
            let (lh, lw) = (cut.height / vae.cell, cut.width / vae.cell)
            let sample = vae.sampled(z, width: lw, rounded: posterior.rounded, noise: &noise)
            let patched = GraphDiT.Frames.cut(sample, height: lh, width: lw, patch: patch)
            report.add(Judge.planes("latent \(patched.grid.width)×\(patched.grid.height)", engine: patched.latent, oracle: reference.float32(check.latent)!,
                                    witness: witness.float32(check.latent), planes: latent.shape[0]))
            // The vision's copies off the multiple, brought there by the processor's own resize.
            let vision = try invocation.goldens.open(check.vision.reference + ".safetensors")
            let named = { (name: String, i: Int) in name.replacingOccurrences(of: "{i}", with: "\(i)") }
            for i in 0..<check.vision.count {
                guard let grid = vision.int32(named(check.vision.grids, i)) else { throw Skip("\(vision.path): no \(named(check.vision.grids, i))") }
                let source = try picture(vision, named(check.vision.cuts, i))
                let pixels = try Qwen3VLImages.pixels(try copies(source).vision)
                let size = "\(source.width)×\(source.height)"
                report.add(Judge.identity("vision grid \(size): \(pixels.gridWidth)×\(pixels.gridHeight)",
                                          differing: [pixels.gridHeight, pixels.gridWidth] == [Int(grid[1]), Int(grid[2])] ? 0 : 1, of: 1, unit: "grid"))
                report.add(Judge.identical("vision patches \(size)", withExtendedLifetime(pixels) { Array(pixels.values) }, vision.float32(named(check.vision.pixels, i))))
            }
            return report
        }
    }

    // MARK: - A video's keyframe

    static func keyframe(_ family: Family) -> CheckedStage? {
        guard let check = family.traits.manifest.checks?.keyframe else { return nil }
        return CheckedStage(
            model: family.rawValue, name: "keyframe",
            proves: "a video's keyframe to its condition latent: the reference's picture put on the canvas by Pillow's Lanczos (stretched), its planes as the pipeline hands them to the VAE's encoder, the encoder on that one frame tiled as published, its posterior sampled under the pipeline's seed, rounded and normalized as the manifest's keyframes say; the canvas's patches as the vision tower reads them",
            sizes: check.sizes, oracle: check.oracle, weights: ["VAE"],
            rule: "the canvas identical to the byte, the planes and the patches to the bit; the moments and the latent per plane, at the fp64 witness: no further from it than the reference, + 25 %"
        ) { invocation in
            let report = Report(title: "\(family.rawValue) keyframe \(invocation.size)")
            let manifest = family.traits.manifest, pipeline = PublishedPipeline.shipped(manifest.pipeline)
            let named = { (file: String) in sized(file, invocation) }
            let reference = try invocation.goldens.open(named(check.reference) + ".safetensors")
            let witness = try invocation.goldens.open(named(check.witness) + ".safetensors")
            guard let keyframes = manifest.interface.keyframes, let traced = pipeline.keyframes else {
                throw ProgramError("\(family.rawValue) keyframe: no keyframes in its manifest or its pipeline")
            }
            guard let moments = reference.tensors[check.moments], let latent = reference.tensors[check.latent] else {
                throw Skip("\(reference.path): \(check.moments) or \(check.latent) missing")
            }
            func picture(_ file: SafeTensors, _ name: String) throws -> Qwen3VLImages.RGB8 {
                guard let e = file.tensors[name], let bytes = try file.mapped(name) else { throw Skip("\(file.path): no \(name)") }
                return Qwen3VLImages.RGB8(bytes: Array(bytes),
                                          width: e.shape[1], height: e.shape[0])
            }
            let expected = try picture(reference, check.canvas)
            guard (expected.width, expected.height) == (invocation.width, invocation.height) else {
                throw Skip("\(reference.path): a canvas of \(expected.width)×\(expected.height) for --size \(invocation.size)")
            }
            let canvas = PillowResample.lanczos(try picture(reference, check.source), width: invocation.width, height: invocation.height)
            report.add(Judge.identity("canvas", differing: zip(canvas.bytes, expected.bytes).filter { $0 != $1 }.count, of: expected.bytes.count, unit: "byte"))
            let vae = try GraphVAE(manifest, pipeline: pipeline)
            let planes = vae.planes(of: ManifestDenoisingModule.image(expected))
            report.add(Judge.identical("pixels", planes, reference.float32(check.pixels)))
            let text = try invocation.goldens.open(named(check.text.pictures?.reference ?? "") + ".safetensors")
            if let p = check.text.pictures {
                let pixels = try Qwen3VLImages.pixels(expected)
                report.add(Judge.identical("patches", withExtendedLifetime(pixels) { Array(pixels.values) }, text.float32(p.pixels)))
            }
            let path = try Library.processWide.map(family.judged(.vae, in: family.stacks[0]))
            print(try MapSummary(path: path).line)
            let z = try await vae.encoded(planes, height: expected.height, width: expected.width, path: path)
            report.add(Judge.planes("moments", engine: z, oracle: reference.float32(check.moments)!, witness: witness.float32(check.moments), planes: moments.shape[0]))
            var noise = TorchNoise(seed: traced.seed)
            let sample = vae.sampled(z, width: expected.width / vae.cell, rounded: keyframes.rounded, noise: &noise)
            report.add(Judge.planes("latent", engine: sample, oracle: reference.float32(check.latent)!, witness: witness.float32(check.latent), planes: latent.shape[0]))
            return report
        }
    }

    static func keyframeText(_ family: Family) -> CheckedStage? {
        guard let check = family.traits.manifest.checks?.keyframe, let pictures = check.text.pictures else { return nil }
        return CheckedStage(
            model: family.rawValue, name: "keyframe-text",
            proves: "a video's keyframe read with the prompt: its label and vision block before the prompt (the pipeline's places), the vision tags; the tower on the reference's patches, its merged rows at the slots, the deepstack rows, the positions on three axes, the text's first layers",
            sizes: check.sizes, oracle: pictures.oracle, weights: ["text encoder"],
            rule: "the identifiers and the vision tags identical; the tower's rows and the first layers by the rule against the float32 run, the publisher's run beside it (W8A8 for an int8 stack)"
        ) { invocation in
            try await runTextPictures(family, check.text, pictures, n: pictures.counts[0], invocation, stage: "keyframe-text")
        }
    }
}
