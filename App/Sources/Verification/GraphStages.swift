import Foundation
import SiliCore
import SiliconedKit

// **A model's stages from its manifest and its graphs** — `silicheck <family> references|vision|text|keyframe|keyframe-text|dit|dit-keyframe|dit-guided|dit-lora|vae|vae-encode|audio|movie|img2img`.
//
// Each check is data (`ModelManifest.Checks`): the reference's files, and each name of a graph tied to the oracle's
// name for the same value. Nothing here names a model: the text is the manifest's (`GraphText`), the DiT its graph's
// (`GraphDenoiser`), the VAE its pipeline's (`GraphVAE`), opened from the files of the model the family builds.
//
//     references a reference picture as the model reads it from its file, bit for bit; where an edit's references
//                are their posterior's samples, its copies, the encoder's moments and the sample
//     vision     the text's vision tower on the reference's pictures, each alone
//     text       each tokenizer's identifiers bit for bit; each graph from the reference's own inputs, its output by the rule;
//                with --edit N, the text read with N pictures
//     keyframe   a video's keyframe on its canvas, the VAE's encoder on it, its posterior's sample; keyframe-text, the
//                text read with it
//     dit        one evaluation from the reference's latent, text and time, boundary by boundary, the output per plane;
//                over a prefix, in both passes (with --edit N, an edit's)
//     dit-keyframe the same with a video's keyframes, their conditions drawn and held as the pipeline does
//     dit-guided the same evaluation guided: the unconditional side on the reference's negative text, both outputs and their combination
//     dit-lora   the same under a user's LoRA, the file recognized and every module applied
//     vae        the decoder on the reference's final latent, per plane at the fp64 witness; a video's in clips
//     audio, movie  a video's sound, and the movie its render writes (`FilmStages.swift`)
//     img2img    the encoder, the first step, σ and the starting latent, then the render from the picture

enum GraphStages {
    /// The stages of `family` its manifest writes, in the order a reader meets them: its text to its image.
    static func all(_ family: Family) -> [CheckedStage] {
        ([references(family) ?? copies(family), vision(family), text(family)] + textLengths(family) + [keyframe(family), keyframeText(family), dit(family), ditKeyframe(family), ditGuided(family), ditLoRA(family), TrajectoryStage.stage(family), vae(family),
                                                 vaeEncode(family), audio(family), movie(family), img2img(family), RenderStage.stage(family), WriterStage.stage(family)]).compactMap { $0 }
    }

    /// The arguments `check list` runs a stage with for each stack that has its reference: the float stack as it stands.
    static func stackArguments(_ stacks: some Collection<String>) -> [[String]] {
        let names = Set(stacks)
        return (names.contains("float") ? [[]] : []) + names.subtracting(["float"]).sorted().map { ["--stack", $0] }
    }

    /// **Whether the stack judged is the int8 stack**: asked for or read in the file given (`Invocation.int8`), or a family
    /// that has no float one.
    static func int8(_ family: Family, _ invocation: Invocation) throws -> Bool {
        try invocation.int8() || !family.stacks.contains(.float)
    }

    /// The model `family` builds on the stack judged: its DiT's map (`--map`, the installed one), its encoder's.
    static func model(_ family: Family, _ invocation: Invocation, int8: Bool) throws -> Model {
        return try model(family, int8: int8, path: try invocation.ditMap(of: family, int8: int8))
    }

    /// The model `family` builds on the DiT's map at `path`, the stack's encoder.
    static func model(_ family: Family, int8: Bool, path: String) throws -> Model {
        try family.judged(int8 ? .int8 : .float, dit: path)
    }

    /// Its text drawn from its manifest, on `model`'s files.
    static func textModule(_ family: Family, _ model: Model) throws -> GraphTextModule {
        guard let module = model.chain.text as? GraphTextModule else { throw ProgramError("\(family.rawValue): a text not drawn from its manifest") }
        return module
    }

    /// **Its text drawn from its manifest on the stack judged**, without the rest of its model: the stack's text
    /// encoder, its format read, and its DiT's map (`--map`, the installed one) only where a graph of the text reads the DiT's file — a
    /// stack whose DiT has not entered yet has its text checked. `encoderAlone`: the check runs no such graph.
    static func textModule(_ family: Family, _ invocation: Invocation, int8: Bool, encoderAlone: Bool = false) throws -> GraphTextModule {
        let stack: Stack = int8 ? .int8 : .float, manifest = family.traits.manifest
        let encoder = try MapCheck.use(Library.processWide.map(family.judged(.text, in: stack)), golden: stack)
        let denoiser = !encoderAlone && manifest.text?.graphs.contains { $0.file == "denoiser" } == true
            ? try invocation.ditMap(of: family, int8: int8) : ""
        return try GraphTextModule(manifest, in: Library.processWide, encoder: encoder, denoiser: denoiser)
    }

    /// **A reference's tensor**, in f32 (an integer one widened), its values where `masks` gives it a mask not zero (a
    /// reference padded in the middle); a tensor of one axis a batch of one.
    static func tensor(_ name: String, of reference: SafeTensors, masks: [String: String]?) throws -> FloatTensor {
        guard let entry = reference.tensors[name] else { throw Skip("\(reference.path): no \(name)") }
        guard var values = reference.float32(name).map(Array.init) ?? reference.int32(name).map({ $0.map(Float.init) }) else {
            throw Skip("\(reference.path): \(name) neither f32 nor i32")
        }
        var shape = entry.shape.count == 1 ? [1, entry.shape[0]] : entry.shape
        if let maskName = masks?[name] {
            guard let mask = reference.int32(maskName), mask.count == values.count, entry.shape.dropLast().allSatisfy({ $0 == 1 }) else {
                throw Skip("\(reference.path): \(maskName), not a mask of \(name)")
            }
            values = zip(values, mask).filter { $0.1 != 0 }.map(\.0)
            shape = [1, values.count]
        }
        return FloatTensor(shape, floats: values)
    }

    static func sized(_ file: String, _ invocation: Invocation) -> String { file.replacingOccurrences(of: "{size}", with: invocation.size) }

    static func half(_ h: ModelManifest.TrajectoryCheck.Half, _ invocation: Invocation, edit: Int? = nil, keyframes: String? = nil) throws -> SafeTensors {
        let (file, script) = (sized(h.file, invocation, edit: edit, keyframes: keyframes), sized(h.oracle, invocation, edit: edit, keyframes: keyframes))
        return h.int8 == true ? try invocation.goldens.int8(file, script: script) : try invocation.goldens.half(file, script: script)
    }

    /// A file's name without its extension (what `StartImageReference` is given).
    static func stem(_ file: String) -> String { (file as NSString).deletingPathExtension }

    static func value(_ v: ModelManifest.RenderCheck.Value, _ invocation: Invocation) throws -> Any {
        guard let found = try invocation.goldens.manifest(sized(v.file, invocation))[v.key] else { throw Skip("\(sized(v.file, invocation)).json: no \(v.key)") }
        return found
    }
}
