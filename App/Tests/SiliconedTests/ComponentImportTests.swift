import XCTest
import SiliCore
@testable import SiliconedKit

/// **A text encoder or a VAE brought by the user** (`ComponentImport`): recognized by the tensors its family's graphs read,
/// kept once whatever the families it serves, beside the published files and beside another format of its own name. The
/// files are written here with names and shapes and a hole for data.
final class ComponentImportTests: XCTestCase {
    private var root: URL!
    private var library: Library { Library(root: root.appendingPathComponent("library")) }

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("siliconed-component-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: root) }

    /// `tensors` in `dtype`; those of `halved` as ComfyUI writes 4-bit codes: I8, half as wide, `format` said in the metadata, with
    /// what `asym_w4a8_int8` keeps beside them.
    private func file(_ folder: String, _ name: String, _ tensors: [String: [Int]], _ dtype: String, halved: Set<String> = [],
                      format: String = "convrot_w4a4", turned: Int? = nil) throws -> String {
        var header: [String: Any] = [:], offset = 0
        for (key, whole) in tensors.sorted(by: { $0.key < $1.key }) {
            let half = halved.contains(key), shape = half ? whole.dropLast() + [whole.last! / 2] : whole
            let bytes = shape.reduce(1, *) * (half ? 1 : ["F32": 4, "BF16": 2][dtype]!)
            header[key] = ["dtype": half ? "I8" : dtype, "shape": shape, "data_offsets": [offset, offset + bytes]]
            offset += bytes
            guard half, format == "asym_w4a8_int8" else { continue }
            for (beside, dtype, shape, width) in [("_s_rel", "F8_E4M3", [shape[0], whole[1] / 16], 1), ("_s_channel", "F32", [shape[0]], 4), ("_codebook", "F32", [16], 4)] {
                let bytes = shape.reduce(1, *) * width
                header[key + beside] = ["dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes]]
                offset += bytes
            }
        }
        if !halved.isEmpty {
            let layers = Dictionary(uniqueKeysWithValues: halved.map { (String($0.dropLast(".weight".count)), ["format": format].merging(turned.map { ["convrot": true, "convrot_groupsize": $0] } ?? [:]) { a, _ in a }) })
            let said = try JSONSerialization.data(withJSONObject: ["format_version": "1.0", "layers": layers])
            header["__metadata__"] = ["_quantization_metadata": String(decoding: said, as: UTF8.self)]
        }
        let json = try JSONSerialization.data(withJSONObject: header, options: .sortedKeys)
        let path = root.appendingPathComponent(folder).appendingPathComponent(name).path
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        try (withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json).write(to: URL(fileURLWithPath: path))
        XCTAssertEqual(truncate(path, off_t(8 + json.count + offset)), 0)
        return path
    }

    /// The products of `tensors`: what a 4-bit file holds in codes.
    private func products(_ tensors: [String: [Int]]) -> Set<String> {
        Set(tensors.filter { $0.key.hasSuffix("_proj.weight") && $0.value.count == 2 && $0.value[1] % 2 == 0 }.keys)
    }

    /// What `f` reads of `c`, and a tower where its encoder's file has one it does not read.
    private func whole(_ f: Family, _ c: Component) -> [String: [Int]] {
        let tower = c == .text && f.traits.manifest.text?.unreadTower == true
        return ModelImport.tensors(of: f, c).merging(tower ? ["visual.patch_embed.proj.bias": [8]] : [:]) { a, _ in a }
    }

    /// **Qwen3-4B and Qwen3-VL-4B are told apart by the tower**: the same names, the same shapes. And a file that keeps the
    /// traced module's names (`model.language_model.…`, Krea 2's own bf16) is read as one that keeps the published ones.
    func testAVisionTowerTellsTwoEncodersOfOneShape() throws {
        let text = ModelImport.tensors(of: .krea2, .text), tower = ["model.visual.patch_embed.proj.bias": [8]]
        func families(_ name: String, _ tensors: [String: [Int]]) throws -> [Family] {
            ModelImport.families(.text, of: try MapWeights(try file("told", name, tensors, "BF16")))
        }
        XCTAssertEqual(try families("tower.safetensors", text.merging(tower) { a, _ in a }), [.krea2])
        XCTAssertFalse(try families("none.safetensors", text).contains(.krea2))
        XCTAssertEqual(try families("qwen3.safetensors", ModelImport.tensors(of: .zImage, .text)), [.zImage, .flux2Klein4B])
        let traced = Dictionary(uniqueKeysWithValues: text.map { (key: $0.key.replacingOccurrences(of: "model.", with: "model.language_model."), value: $0.value) })
        XCTAssertNotEqual(Set(traced.keys), Set(text.keys))
        XCTAssertEqual(try families("traced.safetensors", traced.merging(tower) { a, _ in a }), [.krea2])
    }

    /// Every family's text encoder and VAE are recognized from what their graphs read, and as nothing else.
    func testEachFamilysComponentsAreRecognized() async throws {
        for f in Family.allCases {
            for (c, kind) in [(Component.text, ModelImport.Kind.text), (.vae, .vae)] {
                let tensors = whole(f, c)
                XCTAssertGreaterThan(tensors.count, 1, "\(f.rawValue) \(c.rawValue)")
                let (known, owner) = try await ModelImport.recognize(try file("whole", "\(f.rawValue)-\(c.rawValue).safetensors", tensors, "BF16"))
                XCTAssertEqual(known, kind, f.rawValue)
                let families = ModelImport.families(c, of: try MapWeights(root.appendingPathComponent("whole/\(f.rawValue)-\(c.rawValue).safetensors").path))
                XCTAssertTrue(families.contains(f), "\(f.rawValue) \(c.rawValue)")
                XCTAssertEqual(families.first, owner)
            }
        }
    }

    /// One VAE, two families: one file in the library, read by both, by none other.
    func testAVAETwoFamiliesReadIsKeptOnce() async throws {
        let vae = try file("in", "my_vae.safetensors", ModelImport.tensors(of: .krea2, .vae), "F32")
        let outcome = try await ModelImport.importFile(vae, in: library)
        XCTAssertEqual(outcome.families, [.anima, .krea2])
        let listed = library.importedWeights()
        XCTAssertEqual(listed.map(\.id), ["anima/vae/my_vae"])
        XCTAssertEqual(listed.first?.format, .fp32)
        XCTAssertEqual(library.map(listed[0].place), outcome.path)
        for f in Family.allCases {
            XCTAssertEqual(library.present(.of(f), .vae).map(\.place), [.anima, .krea2].contains(f) ? [listed[0].place] : [], f.rawValue)
        }
        XCTAssertEqual(library.weights(.krea2, .vae), listed[0].place, "the only one there")
        XCTAssertEqual(library.occupancy().weights, listed)
        XCTAssertEqual(library.occupancy().total, listed[0].bytes)
        XCTAssertTrue(library.legacyFiles().isEmpty)
        XCTAssertTrue(library.importedCards().isEmpty)
        try ModelImport.remove(listed[0], in: library)
        XCTAssertTrue(library.importedWeights().isEmpty)
        XCTAssertTrue(library.present(.krea2, .vae).isEmpty)
    }

    /// **The Qwen-Image VAE under ComfyUI's names** is one of Anima's and Krea 2's, as under diffusers', and the banded
    /// pass finds every weight it reads in either: the graphs' `names` alone let such a file in and lost it at the render.
    func testAVAEUnderAnotherToolsNamesIsReadAsItsOwn() async throws {
        let other = ModelImport.tensors(of: .anima, .vae)
        let table = try PublishedGraph.otherNames("qwenimage.vae_decode").merging(PublishedGraph.otherNames("qwenimage.vae_encode")) { a, _ in a }
        let diffusers = Dictionary(uniqueKeysWithValues: other.map { (key: table[$0.key] ?? $0.key, value: $0.value) })
        XCTAssertNotNil(other["decoder.middle.0.residual.2.weight"])
        XCTAssertNotNil(diffusers["decoder.mid_block.resnets.0.conv1.weight"])
        for (name, tensors) in [("theirs", other), ("own", diffusers)] {
            let path = try file("in", "\(name).safetensors", tensors, "BF16")
            let (kind, _) = try await ModelImport.recognize(path)
            XCTAssertEqual(kind, .vae, name)
            XCTAssertEqual(ModelImport.families(.vae, of: try MapWeights(path)), [.anima, .krea2], name)
            for (program, sizes) in [("qwenimage.vae_decode", ["height": 64, "width": 48]), ("qwenimage.vae_encode", ["height": 512, "width": 384])] {
                XCTAssertNoThrow(try GraphPlanes(program: program, name: "vae").candidates(path: path, sizes: sizes, budget: 8 << 30), "\(name) \(program)")
            }
        }
    }

    /// **A VAE under names the app does not read** is refused by what it is, and no more is accepted for it.
    func testAVAEUnderUnreadNamesIsRefusedByWhatItIs() async throws {
        for f in [Family.zImage, .qwenImage21] {
            let told = try XCTUnwrap(f.traits.manifest.vae?.unreadNames)
            let path = try file("unread", "\(f.rawValue).safetensors", told, "BF16")
            do {
                _ = try await ModelImport.recognize(path)
                XCTFail("\(f.rawValue) accepted")
            } catch {
                XCTAssertEqual(error, .importUnreadNames(file: "\(f.rawValue).safetensors", model: ModelCard.of(f).id))
            }
        }
    }

    /// **An import changes no render**: what was read by default is read by name once a file comes beside it, even one the
    /// default would have taken, first by its name.
    func testAnImportChangesNoRender() async throws {
        let tensors = ModelImport.tensors(of: .krea2, .vae)
        let first = try await ModelImport.importFile(try file("a", "z.safetensors", tensors, "BF16"), in: library)
        let read = library.weights(.krea2, .vae)
        XCTAssertEqual(read, first.weights?.place)
        let second = try await ModelImport.importFile(try file("b", "a.safetensors", tensors, "F32"), in: library)
        XCTAssertEqual(library.weights(.krea2, .vae), read)
        XCTAssertEqual(library.weights(.anima, .vae), read)
        try library.choose(.krea2, [.vae: XCTUnwrap(second.weights?.place)])
        XCTAssertEqual(library.map(library.weights(.krea2, .vae)), second.path)
        XCTAssertEqual(library.weights(.anima, .vae), read, "the other family keeps its own")
    }

    /// Two files of one name in two formats stand side by side; the same bytes again add nothing.
    func testTwoFormatsOfOneNameStandTogether() async throws {
        let tensors = ModelImport.tensors(of: .krea2, .vae)
        for (folder, dtype) in [("a", "BF16"), ("b", "F32"), ("c", "F32"), ("d", "BF16")] {
            _ = try await ModelImport.importFile(try file(folder, "vae.safetensors", tensors, dtype), in: library)
        }
        XCTAssertEqual(Set(library.importedWeights().map(\.stem)), ["vae", "vae-fp32"])
        XCTAssertEqual(Set(library.importedWeights().compactMap(\.format)), [.bf16, .fp32])
        // A model likewise: its identifier is its file's name.
        let folder = library.importedFolder(.anima), dit = ModelImport.tensors(of: .anima)
        try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: true)
        try FileManager.default.copyItem(atPath: try file("a", "tuned.safetensors", dit, "BF16"), toPath: folder + "/tuned.safetensors")
        XCTAssertEqual(ModelImport.place("tuned", of: try file("b", "tuned.safetensors", dit, "F32"), in: folder).stem, "tuned-fp32")
        XCTAssertEqual(ModelImport.place("tuned", of: try file("c", "tuned.safetensors", dit, "BF16"), in: folder).stem, "tuned")
        XCTAssertTrue(ModelImport.place("tuned", of: try file("c", "tuned.safetensors", dit, "BF16"), in: folder).held)
    }

    /// **The same encoder in int4 and in bf16, side by side**: each named, the one read kept when the other comes, and the
    /// int4 one rendered — but for one ConvRot turns by other groups than 256, refused by its name.
    func testAnInt4EncoderIsInstalledNamedAndRendered() async throws {
        let f = Family.krea2, tensors = whole(f, .text), codes = products(tensors)
        XCTAssertFalse(codes.isEmpty)
        _ = try await ModelImport.importFile(try file("a", "qwen.safetensors", tensors, "BF16", halved: codes), in: library)
        let int4 = try XCTUnwrap(library.present(.of(f), .text).first?.place)
        XCTAssertEqual(WeightFormat.read(at: library.map(int4)), .int4)
        _ = try await ModelImport.importFile(try file("b", "qwen.safetensors", tensors, "BF16"), in: library)
        XCTAssertEqual(Set(library.importedWeights().compactMap(\.format)), [.bf16, .int4])
        XCTAssertEqual(library.weights(.of(f), .text), int4)

        var model = Model(card: .of(f), library: library, chain: try Chain(
            text: f.drawnText, denoising: f.drawnDenoiser, decoding: GraphDecodingModule(f.traits.manifest, path: ""),
            encoding: GraphEncodingModule(f.traits.manifest, path: "")))
        model.formats = WeightFormats(dit: .int8, text: WeightFormat.read(at: library.map(int4)), vae: .bf16)
        model.places = library.places(.of(f))
        XCTAssertNoThrow(try model.admitFormats())
        let by64 = try file("c", "by64.safetensors", tensors, "BF16", halved: codes, turned: 64)
        model.places[.text] = by64
        XCTAssertThrowsError(try model.admitFormats()) { XCTAssertEqual($0 as? EngineError, .formatNotComputed(file: by64, format: "int4 ConvRot by another group than 256")) }
        // Not where the family reads none of those: MOSS-Image's encoder keeps a vision tower turned by 64, beside what it reads.
        let unread = "tower.blocks.0.attn.proj.weight"
        XCTAssertNil(tensors[unread])
        model.places[.text] = try file("d", "tower.safetensors", tensors.merging([unread: [64, 64]]) { a, _ in a }, "BF16", halved: [unread], turned: 64)
        XCTAssertNoThrow(try model.admitFormats())
    }

    /// **A DiT and a text encoder in int4 at a scale a row are read as int8**: each matrix whole, typed I8, under a checkpoint's
    /// prefix too; and a DiT whose codes are not turned by ConvRot's groups of 256, which its products turn their input by,
    /// is refused by its name.
    func testInt4AtAScaleARowIsReadAsInt8() throws {
        let f = Family.krea2, dit = ModelImport.tensors(of: f), marker = try XCTUnwrap(f.traits.manifest.dit?.codes)
        let codes = Set(dit.filter { $0.key.hasPrefix("blocks.") && $0.key.hasSuffix(".weight") && $0.value.count == 2 }.keys)
        XCTAssertTrue(codes.contains(marker))
        func admit(_ path: String) throws {
            var model = Model(card: .of(f), library: library, chain: try Chain(
                text: f.drawnText, denoising: f.drawnDenoiser, decoding: GraphDecodingModule(f.traits.manifest, path: ""),
                encoding: GraphEncodingModule(f.traits.manifest, path: "")))
            (model.formats, model.places) = (WeightFormats(dit: WeightFormat.read(at: path), text: .int8, vae: .bf16), [.dit: path])
            try model.admitFormats()
        }
        let turned = try file("in", "turned.safetensors", dit, "BF16", halved: codes, format: "int4_tensorwise", turned: 256)
        XCTAssertEqual(WeightFormat.read(at: turned), .int4)
        XCTAssertNoThrow(try admit(turned))
        let read = try MapWeights.dit(turned, marker: marker)
        for key in codes { XCTAssertEqual(try read.tensor(key, "I8", dit[key]).shape, dit[key], key) }
        XCTAssertTrue(Arithmetic.codes(read, marker: marker))
        XCTAssertTrue(try read.convrot(String(marker.dropLast(".weight".count))))
        // ComfyUI's W4A4: the same codes, turned by its name alone.
        let w4a4 = try file("in", "w4a4.safetensors", dit, "BF16", halved: codes)
        XCTAssertEqual(WeightFormat.read(at: w4a4), .int4)
        XCTAssertNoThrow(try admit(w4a4))
        XCTAssertTrue(try MapWeights.dit(w4a4, marker: marker).convrot(String(marker.dropLast(".weight".count))))
        // Its W4A8: codes at a scale a group, imported, named int4, computed as the int8 codes they stand for.
        let grouped = try file("in", "w4a8.safetensors", dit, "BF16", halved: codes, format: "asym_w4a8_int8")
        XCTAssertEqual(WeightFormat.read(at: grouped), .int4)
        XCTAssertEqual(ModelImport.family(shape: try MapWeights(dit: grouped).shape), f)
        XCTAssertNoThrow(try admit(grouped))
        let whole8 = try MapWeights.dit(grouped, marker: marker)
        for key in codes {
            XCTAssertEqual(try whole8.tensor(key, "I8", dit[key]).shape, dit[key], key)
            XCTAssertEqual(try whole8.tensor(key + "_scale", "F32", nil).shape, [dit[key]![0]], key)
        }
        XCTAssertTrue(Arithmetic.codes(whole8, marker: marker))
        XCTAssertTrue(try whole8.convrot(String(marker.dropLast(".weight".count))))
        for (name, group) in [("plain", nil), ("by64", 64)] as [(String, Int?)] {
            let path = try file("in", "\(name).safetensors", dit, "BF16", halved: codes, format: "int4_tensorwise", turned: group)
            XCTAssertThrowsError(try admit(path)) { XCTAssertEqual($0 as? EngineError, .formatNotComputed(file: path, format: "int4 without ConvRot by 256")) }
        }
        let prefix = "model.diffusion_model."
        let under = try file("in", "under.safetensors", Dictionary(uniqueKeysWithValues: dit.map { (prefix + $0.key, $0.value) }), "BF16",
                             halved: Set(codes.map { prefix + $0 }), format: "int4_tensorwise", turned: 256)
        let bare = try MapWeights.dit(under, marker: marker)
        XCTAssertEqual(try bare.tensor(marker, "I8", nil).shape, dit[marker])
        XCTAssertTrue(try bare.convrot(String(marker.dropLast(".weight".count))))

        let text = whole(f, .text), products = products(text), key = try XCTUnwrap(products.sorted().first)
        let encoder = try SafeTensors.coded(try file("in", "text.safetensors", text, "BF16", halved: products, format: "int4_tensorwise", turned: 256))
        XCTAssertEqual(try encoder.tensor(key, "I8", nil).shape, text[key])
    }

    /// **A DiT that keeps q, k and v apart is its family's** where the published file fuses them: recognized, and each fused
    /// matrix read whole, codes and floats, at the root and under a checkpoint's prefix. A part missing: no family's.
    func testADiTInPartsIsReadWhole() throws {
        for f in Family.allCases {
            let parts = try f.traits.partNames(.dit)
            // A family that takes no imported DiT (H3-Image) reads none here.
            guard !parts.isEmpty, !ModelImport.tensors(of: f).isEmpty else { continue }
            let dit = ModelImport.tensors(of: f), marker = try XCTUnwrap(f.traits.manifest.dit?.codes)
            var apart = dit
            for (whole, names) in parts {
                guard let shape = apart.removeValue(forKey: whole) else { continue }
                for n in names { apart[n] = [shape[0] / names.count] + shape.dropFirst() }
            }
            XCTAssertNotEqual(apart, dit)
            for prefix in ["", "model.diffusion_model."] {
                let path = try file("in", "\(f.rawValue)-apart\(prefix.count).safetensors", Dictionary(uniqueKeysWithValues: apart.map { (prefix + $0.key, $0.value) }), "BF16")
                XCTAssertEqual(ModelImport.family(shape: try MapWeights(dit: path).shape), f, prefix)
                let read = try MapWeights.dit(path, marker: marker, parts: parts)
                for whole in parts.keys where dit[whole] != nil { XCTAssertEqual(try read.real(whole).shape, dit[whole], whole) }
            }
            // Parts without a dimension — a damaged file — have no rows to join: refused, never a crash.
            var scalars = apart
            for n in parts.values.flatMap({ $0 }) where scalars[n] != nil { scalars[n] = [] }
            XCTAssertNil(ModelImport.family { scalars[$0] })
            apart[try XCTUnwrap(parts.values.first?.last)] = nil
            XCTAssertNil(ModelImport.family(shape: try MapWeights(dit: try file("in", "\(f.rawValue)-torn.safetensors", apart, "BF16")).shape))
        }
    }

    /// **A DiT under its module's names** (a diffusers repository's) **is its family's**: recognized, and every matrix a block asks
    /// read by the published name, in floats and in codes with their scales.
    func testADiTUnderItsModulesNamesIsRead() throws {
        for f in Family.allCases {
            let dit = ModelImport.tensors(of: f)
            guard !dit.isEmpty, let manifest = f.traits.manifest.dit else { continue }
            let other = try PublishedGraph.otherNames(manifest.graph), parts = try PublishedGraph.partNames(manifest.graph)
            var file = [String: [Int]]()
            for (name, shape) in dit {
                if let apart = parts[name] { for n in apart { file[n] = [shape[0] / apart.count] + shape.dropFirst() } } else { file[other[name] ?? name] = shape }
            }
            guard file != dit else { continue }
            let path = try self.file("in", "\(f.rawValue)-module.safetensors", file, "BF16")
            XCTAssertEqual(ModelImport.family(shape: try MapWeights(dit: path).shape), f)
            let read = try MapWeights.dit(path, marker: manifest.codes, of: manifest.graph)
            for (name, shape) in dit { XCTAssertEqual(try read.real(name).shape.reduce(1, *), shape.reduce(1, *), "\(f.rawValue) \(name)") }
        }
    }

    /// **The arithmetic of a VAE is its file's**: f32 for one in fp32; for every other the guard's f16, or bf16 where this
    /// Mac computes it faster — never for fp16, whose values bf16 would round.
    func testAVAEsArithmeticIsItsFiles() {
        for f in WeightFormat.allCases {
            let guarded = f == .fp32 ? Aicode.Flow.Emission.plain(.f32) : .guarded(neural: false)
            XCTAssertEqual(GraphPlanes.emission(for: f), guarded, f.label)
            XCTAssertEqual(GraphPlanes.emission(for: f, in: .f16), guarded, f.label)
            XCTAssertEqual(GraphPlanes.emission(for: f, in: .file), [.fp32, .fp16].contains(f) ? guarded : .plain(.bf16), f.label)
        }
        XCTAssertEqual(GraphPlanes.emission(for: nil, in: .file), .guarded(neural: false))
        // The latent's normalization beside it likewise: rounded in bf16, or not at all.
        let latent = Family.zImage.drawnPipeline.latent!, z: [Float] = [0.123_456_7, -1.987_654_3], (s, t) = (latent.scaling!, latent.shift!)
        XCTAssertEqual(latent.beside(.fp32).decoded(z, width: 1), z.map { $0 / s + t })
        XCTAssertEqual(latent.beside(.fp32).encoded(z, width: 1), z.map { ($0 - t) * s })
        for f in WeightFormat.allCases where f != .fp32 { XCTAssertEqual(latent.beside(f).decoded(z, width: 1), latent.decoded(z, width: 1)) }
        XCTAssertNotEqual(latent.decoded(z, width: 1), latent.beside(.fp32).decoded(z, width: 1))
    }

    /// **A VAE in codes renders**: int4 as int8, read as the f32s its codes stand for, whole matrices of them — and one
    /// whose codes ConvRot turned is refused by its name.
    func testAVAEInCodesIsRenderedAndATurnedOneRefused() async throws {
        let f = Family.zImage
        let tensors = ModelImport.tensors(of: f, .vae)
        let matrices = tensors.filter { $0.value.count == 2 }.keys.sorted()
        XCTAssertFalse(matrices.isEmpty)
        func vae(_ name: String, _ format: String, turned: Bool) throws -> String {
            var header: [String: Any] = [:], offset = 0
            func add(_ key: String, _ dtype: String, _ shape: [Int], _ width: Int) {
                let bytes = shape.reduce(1, *) * width
                header[key] = ["dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes]]
                offset += bytes
            }
            for (key, whole) in tensors.sorted(by: { $0.key < $1.key }) {
                guard matrices.contains(key) else { add(key, "BF16", whole, 2); continue }
                add(key, "I8", format == "int8_tensorwise" ? whole : [whole[0], whole[1] / 2], 1)
                add(key + "_scale", "F32", [whole[0], 1], 4)
            }
            let layers = Dictionary(uniqueKeysWithValues: matrices.map { (String($0.dropLast(".weight".count)), ["format": format, "convrot": turned] as [String: Any]) })
            header["__metadata__"] = ["_quantization_metadata": String(decoding: try JSONSerialization.data(withJSONObject: ["layers": layers]), as: UTF8.self)]
            let json = try JSONSerialization.data(withJSONObject: header), path = root.appendingPathComponent(name).path
            try (withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json).write(to: URL(fileURLWithPath: path))
            XCTAssertEqual(truncate(path, off_t(8 + json.count + offset)), 0)
            return path
        }
        func admit(_ path: String, _ format: WeightFormat) throws {
            var model = Model(card: .of(f), library: library, chain: try Chain(
                text: f.drawnText, denoising: f.drawnDenoiser, decoding: GraphDecodingModule(f.traits.manifest, path: path),
                encoding: GraphEncodingModule(f.traits.manifest, path: path)))
            (model.formats, model.places) = (WeightFormats(dit: .int8, text: .int8, vae: format), [.vae: path])
            try model.admitFormats()
        }
        for (format, label) in [("int4_tensorwise", WeightFormat.int4), ("int8_tensorwise", .int8)] {
            let path = try vae("\(format).safetensors", format, turned: false)
            XCTAssertTrue(ModelImport.families(.vae, of: try MapWeights(path)).contains(f), format)
            XCTAssertNoThrow(try admit(path, label), format)
            let file = try SafeTensors.vae(path)
            for key in matrices { XCTAssertEqual(try file.real(key).shape, tensors[key], "\(format) \(key)") }
            let turned = try vae("\(format)-turned.safetensors", format, turned: true)
            XCTAssertThrowsError(try admit(turned, label)) { XCTAssertEqual($0 as? EngineError, .formatNotComputed(file: turned, format: "\(label.label) ConvRot")) }
        }
        let w4a4 = try vae("w4a4.safetensors", "convrot_w4a4", turned: false)
        XCTAssertThrowsError(try admit(w4a4, .int4)) { XCTAssertEqual($0 as? EngineError, .formatNotComputed(file: w4a4, format: "int4 ConvRot")) }
        XCTAssertEqual(WeightFormat.read(at: root.appendingPathComponent("int4_tensorwise.safetensors").path), .int4)
    }

    /// A 4-bit file is told by either of ComfyUI's notes, one module of it enough.
    func testA4BitFileIsToldByItsNotes() throws {
        let said = CodeNotes(header: ["__metadata__": ["_quantization_metadata":
            #"{"layers": {"a": {"format": "convrot_w4a4"}, "b": {"format": "int8_tensorwise"}, "c": {"format": "int4_tensorwise"}}}"#]])
        XCTAssertEqual([said.halved, said.turned, said.unturned], [["a", "c"], ["a"], ["b", "c"]])
        let note = Data(#"{"format": "int4_tensorwise", "convrot": true, "convrot_groupsize": 256}"#.utf8)
        let header = Data(#"{"a.weight":{"dtype":"I8","shape":[4,8],"data_offsets":[0,32]},"a.comfy_quant":{"dtype":"U8","shape":[\#(note.count)],"data_offsets":[32,\#(32 + note.count)]}}"#.utf8)
        let path = root.appendingPathComponent("noted.safetensors").path
        try (withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) } + header + Data(count: 32) + note).write(to: URL(fileURLWithPath: path))
        XCTAssertEqual(WeightFormat.read(at: path), .int4)
        XCTAssertEqual(try MapWeights(path).shape("a.weight"), [4, 16])
    }
}
