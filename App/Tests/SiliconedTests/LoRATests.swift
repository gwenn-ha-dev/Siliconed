import Foundation
import SiliCore
import XCTest
@testable import SiliconedKit

/// **A LoRA's file read as its trainer wrote it, and refused where it is not a plain LoRA.** The files are written here,
/// small: the names and shapes are the published ones, the values zeros. What each family's DiT adapts is its graphs'
/// (`FamilyTraits.loraModules`).
final class LoRATests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-lora-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: root) }

    /// A safetensors of f32 tensors — zeros, or the one value given for a scalar — with its metadata.
    private func file(_ name: String, _ tensors: [(String, [Int], Float)], metadata: [String: String] = [:]) throws -> String {
        var header: [String: Any] = [:], data = Data()
        for (key, shape, value) in tensors {
            let count = shape.reduce(1, *)
            header[key] = ["dtype": "F32", "shape": shape, "data_offsets": [data.count, data.count + 4 * count]]
            data.append(contentsOf: [Float](repeating: value, count: count).withUnsafeBytes { Array($0) })
        }
        if !metadata.isEmpty { header["__metadata__"] = metadata }
        let json = try JSONSerialization.data(withJSONObject: header, options: .sortedKeys)
        let path = root.appendingPathComponent(name).path
        try (withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json + data).write(to: URL(fileURLWithPath: path))
        return path
    }

    private func peft(_ module: String, rank: Int, inn: Int, out: Int, prefix: String = "diffusion_model.") -> [(String, [Int], Float)] {
        [("\(prefix)\(module).lora_A.weight", [rank, inn], 0), ("\(prefix)\(module).lora_B.weight", [out, rank], 0)]
    }

    private func kohya(_ stem: String, rank: Int, inn: Int, out: Int, alpha: Float) -> [(String, [Int], Float)] {
        [("\(stem).lora_down.weight", [rank, inn], 0), ("\(stem).lora_up.weight", [out, rank], 0), ("\(stem).alpha", [], alpha)]
    }

    // MARK: - the formats

    func testPEFTNamesAreReadUnderEveryPrefixAndScaleOneWithoutAlpha() throws {
        for prefix in ["diffusion_model.", "transformer.", "model.diffusion_model.", ""] {
            let lora = try LoRAFile(try file("p.safetensors", peft("layers.0.attention.to_q", rank: 4, inn: 3840, out: 3840, prefix: prefix)))
            XCTAssertFalse(lora.flat)
            XCTAssertEqual(lora.modules.keys.sorted(), ["layers.0.attention.to_q"], prefix)
            XCTAssertEqual(lora.module("layers.0.attention.to_q")?.scale, 1)
            XCTAssertEqual(lora.module("layers.0.attention.to_q")?.rank, 4)
        }
    }

    /// **A LoRA's file is read whole or refused**: a weight's difference, a bias of a module
    /// it does not adapt or of another width, a factor's bias, an alpha of no module, a
    /// module under two names, factors in an element no stage reads.
    func testAFileIsReadWholeOrRefused() throws {
        let plain = kohya("diffusion_model.m", rank: 4, inn: 8, out: 8, alpha: 4)
        XCTAssertNoThrow(try LoRAFile(try file("whole.safetensors", plain)))
        for (name, more) in [("diff", ("diffusion_model.n.diff", [8, 8], Float(0))), ("diff_b", ("diffusion_model.n.diff_b", [8], 0)), ("short", ("diffusion_model.m.diff_b", [4], 0)),
                             ("bias", ("diffusion_model.m.lora_B.bias", [8], 0)), ("alpha", ("diffusion_model.n.alpha", [], 4))] {
            XCTAssertThrowsError(try LoRAFile(try file("\(name).safetensors", plain + [more])), name)
        }
        XCTAssertThrowsError(try LoRAFile(try file("twice.safetensors", plain + kohya("transformer.m", rank: 4, inn: 8, out: 8, alpha: 4))))
        let path = try file("integers.safetensors", plain)
        var other = try Data(contentsOf: URL(fileURLWithPath: path))
        while let r = other.range(of: Data("F32".utf8)) { other.replaceSubrange(r, with: Data("I32".utf8)) }
        try other.write(to: URL(fileURLWithPath: path))
        XCTAssertThrowsError(try LoRAFile(path), "factors in integers")
    }

    /// **A difference of bias is the DiT's bias read with it** (`LoRAStack.biased`), at the file's strength, no alpha; a file
    /// giving one to a product without a bias is no family's.
    func testADifferenceOfBiasIsAddedToTheProductsBias() throws {
        let edge = "final_layer.adaln_proj.linear", said = ["ss_base_model_version": "minimax_h3"]
        let factors = kohya("diffusion_model.\(edge)", rank: 2, inn: 8, out: 10752, alpha: 8)
        let path = try file("biased.safetensors", factors + [("diffusion_model.\(edge).diff_b", [10752], 0.5)], metadata: said)
        XCTAssertEqual(try LoRAFile(path).family(), .h3)
        let dit = try SafeTensors(try file("dit.safetensors", [("\(edge).bias", [10752], 1), ("\(edge).weight", [10752, 8], 1)]))
        let stack = try LoRAStack([LoRAEntry(path, strength: 0.5), LoRAEntry(path, strength: -2)], on: .h3), read = try stack.biased(dit, on: .h3)
        XCTAssertEqual(try read.floats("\(edge).bias"), [Float](repeating: 1 + 0.25 - 1, count: 10752))
        XCTAssertEqual(try read.floats("\(edge).weight"), try dit.floats("\(edge).weight"), "the factors go beside")
        let plain = try LoRAStack([LoRAEntry(try file("plain.safetensors", factors, metadata: said))], on: .h3)
        XCTAssert(try plain.biased(dit, on: .h3) === dit)

        let (name, shape) = try XCTUnwrap(LoRAStack.modules(of: .h3).first { $0.key == "blocks.0.mlp.fc2" })
        XCTAssertFalse(shape.bias)
        let none = try LoRAFile(try file("none.safetensors", peft(name, rank: 2, inn: shape.inn, out: shape.out) + [("diffusion_model.\(name).diff_b", [shape.out], 1)], metadata: said))
        XCTAssertEqual(none.unapplied(by: LoRAStack.modules(of: .h3)), [name])
        XCTAssertNil(none.family())
    }

    /// **Two files of one name are both kept** (`ModelImport.place`), the same one again adds nothing; and one imported under an
    /// extension in capitals is listed.
    func testTwoLoRAsOfOneNameAreBothKept() throws {
        let (name, shape) = try XCTUnwrap(LoRAStack.modules(of: .zImage).min { $0.key < $1.key })
        let library = Library(root: root.appendingPathComponent("library"))
        func brought(_ folder: String, _ value: Float, _ file: String = "pytorch_lora_weights.safetensors") throws -> String {
            try FileManager.default.createDirectory(at: root.appendingPathComponent(folder), withIntermediateDirectories: true)
            return try self.file("\(folder)/\(file)", LoRAStack.modules(of: .zImage).flatMap { m, s in
                [("diffusion_model.\(m).lora_A.weight", [1, s.inn], value), ("diffusion_model.\(m).lora_B.weight", [s.out, 1], value)]
            }.sorted { $0.0 < $1.0 })
        }
        XCTAssertGreaterThan(shape.inn, 0, name)
        let first = try library.importLoRA(try brought("a", 0)), second = try library.importLoRA(try brought("b", 1))
        XCTAssertNotEqual(first.path, second.path)
        XCTAssertEqual(try library.importLoRA(try brought("c", 1)).path, second.path)
        XCTAssertEqual(library.loras().map(\.rawName).sorted(), ["pytorch_lora_weights", "pytorch_lora_weights 2"])
        _ = try library.importLoRA(try brought("d", 2, "style.SAFETENSORS"))
        XCTAssertEqual(library.loras().count, 3)
    }

    func testTheAdaptersNameInsideAKeyIsRead() throws {
        let lora = try LoRAFile(try file("d.safetensors", [("m.lora_A.default.weight", [2, 8], 0), ("m.lora_B.default.weight", [8, 2], 0)]))
        XCTAssertEqual(lora.module("m")?.rank, 2)
    }

    func testTheScaleIsAlphaOverRank() throws {
        let lora = try LoRAFile(try file("k.safetensors", kohya("diffusion_model.m", rank: 4, inn: 8, out: 8, alpha: 16)))
        XCTAssertEqual(lora.module("m")?.scale, 4)
    }

    func testTheAdaptersMetadataGivesTheAlpha() throws {
        let said = ["lora_adapter_metadata": #"{"transformer.lora_alpha": 8, "transformer.r": 4, "transformer.rank_pattern": {}}"#]
        let lora = try LoRAFile(try file("m.safetensors", peft("m", rank: 4, inn: 8, out: 8), metadata: said))
        XCTAssertEqual(lora.module("m")?.scale, 2)
    }

    func testAFlatNameResolvesAgainstTheGraphsDottedOne() throws {
        let lora = try LoRAFile(try file("f.safetensors", kohya("lora_unet_blocks_3_self_attn_q_proj", rank: 2, inn: 2048, out: 2048, alpha: 2)))
        XCTAssert(lora.flat)
        XCTAssertNotNil(lora.module("blocks.3.self_attn.q_proj"))
    }

    // MARK: - the trigger words

    func testTheTriggerWordsAreWhatTheFileStates() {
        XCTAssertEqual(LoRAFile.triggers(["modelspec.trigger_phrase": "flat color,  no lineart ,"]), ["flat color", "no lineart"])
        XCTAssertEqual(LoRAFile.triggers(["trigger_word": "sks dog"]), ["sks dog"])
        // kohya: the tags every image of the dataset carries, three at most, the shortest first; a chance tag is not one.
        let kohya = ["ss_dataset_dirs": #"{"Incase v2": {"n_repeats": 8, "img_count": 47}}"#,
                     "ss_tag_frequency": #"{"Incase v2": {"incase style": 47, "breasts": 37, "1girl": 37, "solo": 29}}"#]
        XCTAssertEqual(LoRAFile.triggers(kohya), ["incase style"])
        XCTAssertEqual(LoRAFile.triggers(kohya.merging(["modelspec.trigger_phrase": "Incase Style"]) { a, _ in a }), ["Incase Style"])
        // Without the dataset's count, a single image, an empty tag, or nothing said: no word.
        XCTAssertEqual(LoRAFile.triggers(["ss_tag_frequency": #"{"d": {"x": 4}}"#]), [])
        XCTAssertEqual(LoRAFile.triggers(["ss_dataset_dirs": #"{"1_": {"img_count": 1}}"#, "ss_tag_frequency": #"{"1_": {"": 1}}"#]), [])
        XCTAssertEqual(LoRAFile.triggers(["ss_dataset_dirs": "not json", "ss_tag_frequency": "{"]), [])
        XCTAssertEqual(LoRAFile.triggers(["software": "ai-toolkit", "name": "V5"]), [])
    }

    // MARK: - what is refused

    /// A file of a LoRA folder the app no longer takes is out of the lists, said with the import's refusal, and removed
    /// as any LoRA is.
    func testAnUnreadableLoRAOfTheLibraryIsListedWithItsReasonAndRemoved() throws {
        let library = Library(root: root.appendingPathComponent("library"))
        let folder = library.loraFolder(.zImage)
        try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
        let extra = peft("layers.0.attention.to_q", rank: 4, inn: 8, out: 8) + [("diffusion_model.layers.0.attention.to_q.diff", [8, 8], 1)]
        try FileManager.default.copyItem(atPath: try file("extra.safetensors", extra), toPath: folder + "/extra.safetensors")
        try Data("not weights".utf8).write(to: URL(fileURLWithPath: folder + "/broken.safetensors"))

        XCTAssertTrue(library.loras().isEmpty)
        let unreadable = library.unreadableLoRAs()
        XCTAssertEqual(unreadable.map(\.card.rawName), ["broken", "extra"])
        XCTAssertEqual(unreadable.map(\.card.target), ["z-image", "z-image"])
        guard case .importRefused = unreadable[0].reason else { return XCTFail("\(unreadable[0].reason)") }
        XCTAssertEqual(unreadable[1].reason, .unsupportedLoRA(file: "extra.safetensors", reason: .unsupportedKind))
        XCTAssertEqual(library.occupancy().unreadableLoRAs, unreadable)

        for l in unreadable { try library.removeLoRA(l.card) }
        XCTAssertTrue(library.unreadableLoRAs().isEmpty)
    }

    private func refusal(_ path: String) -> EngineError.LoRARefusal? {
        do { _ = try LoRAFile(path) } catch EngineError.unsupportedLoRA(_, let reason) { return reason } catch {}
        return nil
    }

    func testWhatIsNotAPlainLoRAIsRefusedByName() throws {
        XCTAssertEqual(refusal(try file("w.safetensors", [("layers.0.weight", [4, 4], 0)])), .notALoRA)
        XCTAssertEqual(refusal(try file("lokr.safetensors", peft("m", rank: 2, inn: 4, out: 4) + [("m.lokr_w1", [2, 2], 0)])), .unsupportedKind)
        XCTAssertEqual(refusal(try file("te.safetensors", peft("m", rank: 2, inn: 4, out: 4) + [("lora_te_x.alpha", [], 1)])), .unsupportedKind)
        XCTAssertEqual(refusal(try file("half.safetensors", [("m.lora_A.weight", [2, 4], 0)])), .inconsistent)
        XCTAssertEqual(refusal(try file("ranks.safetensors", [("m.lora_A.weight", [2, 4], 0), ("m.lora_B.weight", [4, 3], 0)])), .inconsistent)
        let patterned = ["lora_adapter_metadata": #"{"transformer.lora_alpha": 8, "transformer.rank_pattern": {"m": 2}}"#]
        XCTAssertEqual(refusal(try file("pattern.safetensors", peft("m", rank: 2, inn: 4, out: 4), metadata: patterned)), .unsupportedKind)
        let dora = ["lora_adapter_metadata": #"{"transformer.lora_alpha": 8, "transformer.use_dora": true}"#]
        XCTAssertEqual(refusal(try file("dora.safetensors", peft("m", rank: 2, inn: 4, out: 4), metadata: dora)), .unsupportedKind)
    }

    /// A file is recognized by the family whose DiT has its modules (Z-Image's `to_q`, `[3840, 3840]`), and refused by
    /// its own name where no module of it is one.
    func testAFileIsRecognizedByTheFamilyItAdapts() throws {
        let z = try file("z.safetensors", peft("layers.0.attention.to_q", rank: 2, inn: 3840, out: 3840))
        XCTAssertEqual(try LoRAFile(z).family(), .zImage)
        let none = try file("none.safetensors", peft("nowhere.to_q", rank: 2, inn: 3840, out: 3840))
        XCTAssertNil(try LoRAFile(none).family())
        XCTAssertThrowsError(try LoRAStack([LoRAEntry(none)], on: .zImage)) { error in
            guard case EngineError.unsupportedLoRA(_, .noTarget) = error else { return XCTFail("\(error)") }
        }
    }

    /// **At import, an adapter the app does not apply is refused as one**, its reason said: a LoKr, a file whose base is no family's.
    func testAnAdapterThatIsNotAppliedIsRefusedAsOneAtImport() async throws {
        // A LoKr alone (no `lora_down` in the file) was said to be neither a LoRA nor a model.
        let kron = try file("kron.safetensors", [("diffusion_model.layers.0.proj.o.lokr_w1", [4, 4], 0), ("diffusion_model.layers.0.proj.o.lokr_w2", [4, 4], 0)])
        let ref = try file("ref2va.safetensors", peft("blocks.0.mlp.fc1", rank: 2, inn: 5376, out: 28672), metadata: ["ss_base_model_version": "minimax_h3_ref2va"])
        for (path, reason) in [(kron, EngineError.LoRARefusal.unsupportedKind), (ref, .unknownBase)] {
            do { _ = try await ModelImport.recognize(path); XCTFail("\(path) recognized") } catch {
                XCTAssertEqual(error, .unsupportedLoRA(file: (path as NSString).lastPathComponent, reason: reason))
            }
        }
    }

    /// **MiniMax-H3's products under ai-toolkit's and musubi-tuner's names** (three LoRAs): the blocks' fused
    /// `qkv_proj` and `fc1` whole, the refiner's too; a block's `adaln_proj` on the pruned file's curve (`[18 · d, 8]`).
    /// **H3-Image's and H3's DiTs share every module**: the file's base tells them apart (`ss_base_model_version`, else
    /// `modelspec.architecture`); a video's file or a Ref2VA file's is refused by name on H3-Image, a Ref2VA file's is no
    /// family's, and a silent one's neither: both fit it.
    func testAnH3FileIsTheFamilyItsBaseNames() throws {
        let (d, inner, hidden) = (5376, 7168, 14336)
        let tensors = peft("blocks.0.attn.qkv_proj", rank: 16, inn: d, out: 3 * inner) + peft("blocks.49.mlp.fc1", rank: 16, inn: d, out: 2 * hidden)
            + peft("token_refiner.blocks.1.attn.out_proj", rank: 16, inn: inner, out: d)
        let image = try LoRAFile(try file("image.safetensors", tensors, metadata: ["ss_base_model_version": "minimax_h3_image"]))
        XCTAssertEqual(image.base, "minimaxh3image")
        XCTAssertEqual(image.family(), .h3Image)
        let spec = try LoRAFile(try file("spec.safetensors", tensors, metadata: ["modelspec.architecture": "MiniMax-H3/lora"]))
        XCTAssertEqual(spec.base, "minimaxh3")
        for (name, said, family) in [("video.safetensors", ["ss_base_model_version": "minimax_h3"], Family.h3), ("spec.safetensors", ["modelspec.architecture": "MiniMax-H3/lora"], .h3),
                                     ("ref.safetensors", ["ss_base_model_version": "minimax_h3_ref2va"], nil)] {
            let path = try file(name, tensors, metadata: said)
            XCTAssertEqual(try LoRAFile(path).family(), family, name)
            XCTAssertThrowsError(try LoRAStack([LoRAEntry(path)], on: .h3Image)) { error in
                switch error {
                case EngineError.loraForOtherModel(_, let target, _): XCTAssertEqual(target, family?.rawValue, name)
                case EngineError.unsupportedLoRA(_, .unknownBase): XCTAssertNil(family, name)
                default: XCTFail("\(name): \(error)")
                }
            }
        }
        // Silent, it is the shown model's when that model has its modules, and applies on it; another's, no one's.
        let silent = try file("silent.safetensors", tensors)
        XCTAssertNil(try LoRAFile(silent).family())
        for (chosen, family) in [(Family.h3, Family.h3), (.h3Image, .h3Image), (.zImage, nil)] {
            XCTAssertEqual(try LoRAFile(silent).family(chosen: chosen), family)
        }
        XCTAssertNoThrow(try LoRAStack([LoRAEntry(silent)], on: .h3))
        XCTAssertNoThrow(try LoRAStack([LoRAEntry(silent)], on: .h3Image))
        // The base a file names is never overruled by what is shown.
        XCTAssertEqual(image.family(chosen: .h3), .h3Image)
        // The base named by its own file (`base_model`, drbaph's turbo LoRAs): that file's name decides, never the
        // repository's, which holds both DiTs.
        for (name, said, family) in [("fl2va", "Comfy-Org/MiniMax-H3 minimax_h3_fl2va_bf16.safetensors", Family.h3),
                                     ("pruned", "Comfy-Org/MiniMax-H3/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", .h3),
                                     ("ref2va", "Comfy-Org/MiniMax-H3 minimax_h3_ref2va_bf16.safetensors", nil),
                                     ("repository", "Comfy-Org/MiniMax-H3", nil)] {
            XCTAssertEqual(try LoRAFile(try file("base-\(name).safetensors", tensors, metadata: ["base_model": said])).family(), family, name)
        }
        let ada = try file("ada.safetensors", peft("blocks.0.adaln_proj.linear", rank: 16, inn: 8, out: 18 * d))
        XCTAssertEqual(try LoRAFile(ada).fitting, [.h3Image, .h3])
    }

    /// The name the window shows is the card's, read from the path alone: a grid of one model's LoRA, shown while the rack
    /// holds another model whose list does not have it, names it as its own model's list does.
    func testALoRAsNameIsItsCardsWithoutTheCard() throws {
        let path = try file("incase_style_v2.safetensors", peft("layers.0.attention.to_q", rank: 2, inn: 3840, out: 3840))
        let card = LoRACard(file: try LoRAFile(path), family: .zImage)
        XCTAssertEqual(card.name, "incase style v2")
        XCTAssertEqual(LoRACard.name(path: path), card.name)
        XCTAssertEqual(LoRACard.name(path: "/Lender/loras/anima/Niji_semi-realism.lora.safetensors"), "Niji semi realism")
    }

    func testAStrengthOfZeroAdaptsNothing() throws {
        let path = try file("z.safetensors", peft("layers.0.attention.to_q", rank: 2, inn: 3840, out: 3840))
        XCTAssert(try LoRAStack([LoRAEntry(path, strength: 0)], on: .zImage).isEmpty)
    }

    /// **A strength typed is taken past the slider's range**, finite, below 0 only with negative strengths: the window and
    /// `silicontrol` judge it by the same rule, and a bracket goes past the range as well.
    func testAStrengthTypedPassesTheSlidersRangeByOneRule() {
        XCTAssertEqual(LoRAStrength.slider(negative: false), 0...1.5)
        XCTAssertEqual(LoRAStrength.slider(negative: true), -1.5...1.5)
        XCTAssertTrue(LoRAStrength.accepts(4, negative: false))
        XCTAssertTrue(LoRAStrength.accepts(6, negative: true))
        XCTAssertTrue(LoRAStrength.accepts(0, negative: false))
        XCTAssertFalse(LoRAStrength.accepts(-0.5, negative: false))
        XCTAssertTrue(LoRAStrength.accepts(-2, negative: true))
        XCTAssertFalse(LoRAStrength.accepts(.nan, negative: true))
        XCTAssertFalse(LoRAStrength.accepts(.infinity, negative: true))
        XCTAssertEqual(Bracketing.around(1.4, step: 0.2, count: 3, in: LoRAStrength.taken(negative: false)), [1.2, 1.4, 1.6])
        XCTAssertEqual(Bracketing.around(0.2, step: 0.2, count: 3, in: LoRAStrength.taken(negative: false)), [0, 0.2, 0.4])
        XCTAssertEqual(Bracketing.around(-0.2, step: 0.2, count: 3, in: LoRAStrength.taken(negative: true)), [-0.4, -0.2, 0])
    }
}
