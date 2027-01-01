import Foundation
import XCTest
@testable import SiliconedKit

/// **A library 0.35 installed is read as it is**: `installed`, every file each of its versions downloaded (family, version,
/// place, bytes, digest — printed by 0.35's own code), laid as it left them. Nothing of it is downloaded again, nothing it
/// still reads is offered for removal, and what no model reads any more is.
final class UpdateFrom035Tests: XCTestCase {
    private struct Row { let family: Family, version, place: String, bytes: Int, digest: String }

    private var rows: [Row] {
        get throws {
            try Self.installed.split(separator: "\n").map { line in
                let w = line.split(separator: " ").map(String.init)
                return Row(family: try XCTUnwrap(Family(rawValue: w[0])), version: w[1], place: w[2], bytes: try XCTUnwrap(Int(w[3])), digest: w[4])
            }
        }
    }

    /// The files of 0.35 nothing reads any more: MOSS-Image's DMD LoRA, H3's first DiT.
    private static let dropped: [Family: Set<String>] = [
        .mossImage: ["composants/moss-image/MOSS-Image-SFT-8-steps-dmd/lora.safetensors"], .h3: ["wuli_h3_turbo_8step_v1_comfyui_int8_convrot.safetensors"],
    ]

    func testEveryVersionIsReadWithoutADownload() throws {
        let fm = FileManager.default, all = try rows
        for (key, files) in Dictionary(grouping: all, by: { "\($0.family.rawValue) \($0.version)" }).sorted(by: { $0.key < $1.key }) {
            let root = fm.temporaryDirectory.appendingPathComponent("siliconed-035-\(UUID())")
            defer { try? fm.removeItem(at: root) }
            let library = Library(root: root), installer = Installer(library: library), f = files[0].family, card = ModelCard.of(f)
            for file in files {
                let path = library.map(file.place)
                try fm.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
                let fd = open(path, O_RDWR | O_CREAT, 0o644)
                XCTAssertTrue(fd >= 0 && ftruncate(fd, off_t(file.bytes)) == 0, path)
                close(fd)
            }
            let writer = files[0].version.hasPrefix("writer-"), version = files[0].version.replacingOccurrences(of: "writer-", with: "")
            try Data(version.utf8).write(to: URL(fileURLWithPath: library.components(f) + (writer ? "/writer" : "/variant")))
            let stack: Stack = version == "compact" ? .int8 : .float, dropped = Self.dropped[f] ?? []

            let published = Dictionary(f.allFiles.map { ($0.place, $0) }) { a, _ in a }
            for file in files where !dropped.contains(file.place) {
                let now = try XCTUnwrap(published[file.place], "\(key): \(file.place) no longer published")
                XCTAssertEqual(now.bytes, file.bytes, "\(key): \(file.place)")
                XCTAssertEqual(now.digest.text, file.digest, "\(key): \(file.place)")
            }
            if writer {
                XCTAssertEqual(installer.writer(f), card.places(stack)[.text], key)
            } else if f == .h3 {
                // Its DiT is another one since: that file alone is downloaded.
                XCTAssertEqual(installer.missing(card, stack).map(\.place), [try XCTUnwrap(card.places(stack)[.dit])], key)
            } else {
                XCTAssertEqual(installer.missing(card, stack).map(\.place), [], key)
                XCTAssertTrue(library.isReady(card), key)
                XCTAssertEqual(library.places(card), card.places(stack), key)
            }
            XCTAssertEqual(Set(library.legacyFiles().map(\.path)), Set(dropped.map(library.map)), key)
        }
    }

    private static let installed = """
        z-image standard composants/z-image/tokenizer/tokenizer.json 11422654 sha256:aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4
        z-image standard composants/z-image/vae.safetensors 167666902 sha256:f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3
        z-image standard z_image_turbo_bf16.safetensors 12309866400 sha256:2407613050b809ffdff18a4ac99af83ea6b95443ecebdf80e064a79c825574a6
        z-image standard composants/z-image/text_encoder/model.safetensors.index.json 32819 git:95c0a0059df040d75dc6c396b174382cf61d2f91
        z-image standard composants/z-image/text_encoder/model-00001-of-00003.safetensors 3957900840 sha256:328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223
        z-image standard composants/z-image/text_encoder/model-00002-of-00003.safetensors 3987450520 sha256:6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5
        z-image standard composants/z-image/text_encoder/model-00003-of-00003.safetensors 99630640 sha256:7ca841ee75b9c61267c0c6148fd8d096d3d21b6d3e161256a9b878154f91fc52
        z-image compact composants/z-image/tokenizer/tokenizer.json 11422654 sha256:aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4
        z-image compact composants/z-image/vae.safetensors 167666902 sha256:f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3
        z-image compact z_image_turbo_int8_convrot.safetensors 6201001296 sha256:be517ebd47c912a5626a588e1aeea43e6be4a43c0cdcd2b48a2a780d9f358635
        z-image compact composants/z-image/text_encoder-sdnq-int8/model.safetensors 4413905040 sha256:21a5e09e4d05ddb2900dc5c51db5e2bc7bc8b3fa08ba10b372798fba3c594677
        anima standard composants/anima/tokenizer/tokenizer.json 11422924 sha256:476870a1f2fb6f6a2759a6ede2383bf9d5d738f17844563b65c91965b722ae09
        anima standard composants/anima/t5_tokenizer/tokenizer.json 2424069 git:7093f0b3e6e8c7cc8a69b6b72d1cf2824803ae88
        anima standard composants/anima/vae.safetensors 253806966 sha256:0c8bc8b758c649abef9ea407b95408389a3b2f610d0d10fcb054fe171d0a8344
        anima standard qwen_3_06b_base.safetensors 1192135096 sha256:cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba
        anima standard anima-turbo-v1.1.safetensors 4182230656 sha256:fba11953276b57edf59d1dc4f1857ac05aa079c56f982b4d7c20298d57d3f7eb
        anima compact composants/anima/tokenizer/tokenizer.json 11422924 sha256:476870a1f2fb6f6a2759a6ede2383bf9d5d738f17844563b65c91965b722ae09
        anima compact composants/anima/t5_tokenizer/tokenizer.json 2424069 git:7093f0b3e6e8c7cc8a69b6b72d1cf2824803ae88
        anima compact composants/anima/vae.safetensors 253806966 sha256:0c8bc8b758c649abef9ea407b95408389a3b2f610d0d10fcb054fe171d0a8344
        anima compact qwen_3_06b_base.safetensors 1192135096 sha256:cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba
        anima compact anima-turbo-v1.1-int8convrot.safetensors 2649848838 sha256:c462bea054de87ea03000e83f2b60e6d58fbcb6b925d9f607f8a470eeaad52b4
        krea2 standard composants/krea2/tokenizer/tokenizer.json 11422650 sha256:be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506
        krea2 standard composants/krea2/vae.safetensors 253806966 sha256:0c8bc8b758c649abef9ea407b95408389a3b2f610d0d10fcb054fe171d0a8344
        krea2 standard krea2_turbo_bf16.safetensors 26283332608 sha256:78bbf8f4165eda19cea3cb06c78089221932a39e2eed8af9da741f942c47ffb3
        krea2 standard qwen3vl_4b_bf16.safetensors 8875719384 sha256:36f3ff447ef59201722e8f9ce6020c9819fdcfba6aa2608c4e09b1c0ce114e34
        krea2 compact composants/krea2/tokenizer/tokenizer.json 11422650 sha256:be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506
        krea2 compact composants/krea2/vae.safetensors 253806966 sha256:0c8bc8b758c649abef9ea407b95408389a3b2f610d0d10fcb054fe171d0a8344
        krea2 compact krea2_turbo_int8_convrot.safetensors 13492686496 sha256:8e4eeda70dd5037ab1ba2bef6b417f9f901e26093117cf397f741fc1fdaaf3f1
        krea2 compact qwen3vl_4b_int8_convrot.safetensors 4858559240 sha256:32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c
        moss-image standard composants/moss-image/tokenizer/tokenizer.json 19989325 sha256:06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523
        moss-image standard composants/moss-image/vae.safetensors 249521372 sha256:c3bdf94dc67ec69b30ea9fe1fa8340085679cae64d019f7c7e4a9921f1a7f17a
        moss-image standard composants/moss-image/MOSS-Image-SFT-8-steps-dmd/lora.safetensors 1189176800 sha256:4abb14e39c1a59018907581e609f43616ec6810126144ec2b1d2e6f8969628fe
        moss-image standard moss_image_sft_bf16.safetensors 10164655808 sha256:f96738d8116d78b7316b57c663d8c98591ddafab7488f48e3099b7655e34ab6f
        moss-image standard qwen3.5_9b_bf16.safetensors 19306312328 sha256:7e6e9f08d598f829cb940e60ac0c698e1f1c27a47daffd7e598cd78c78b4cc53
        moss-image compact composants/moss-image/tokenizer/tokenizer.json 19989325 sha256:06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523
        moss-image compact composants/moss-image/vae.safetensors 249521372 sha256:c3bdf94dc67ec69b30ea9fe1fa8340085679cae64d019f7c7e4a9921f1a7f17a
        moss-image compact composants/moss-image/MOSS-Image-SFT-8-steps-dmd/lora.safetensors 1189176800 sha256:4abb14e39c1a59018907581e609f43616ec6810126144ec2b1d2e6f8969628fe
        moss-image compact moss_image_sft_int8_convrot.safetensors 5413698958 sha256:b4d1475bc7eeffd7b809e82ea13a1fba1fb85c4e18365af3813722faa5c0fe4f
        moss-image compact qwen3.5_9b_int8_convrot.safetensors 9748121532 sha256:32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a
        qwen-image-2.1 standard composants/qwen-image-2.1/tokenizer/tokenizer.json 11422650 sha256:be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506
        qwen-image-2.1 standard qwen3vl_8b_bf16.safetensors 17534334616 sha256:68bdc82bc1b66851162ae656225e7e2068166b603db19bd5d5a3b90eb12669a9
        qwen-image-2.1 standard composants/qwen-image-2.1/vae.safetensors 675508656 sha256:71879ffd5321e6d10c3c87513e2b474b1252efa7f3dec2969214a9bf06a6dd5c
        qwen-image-2.1 standard qwen_image_2.1_turbo_bf16.safetensors 14230280616 sha256:8b74237a7f505773e2c66726fa696444b4c704585c93a347cff9044937f7914a
        qwen-image-2.1 writer-standard composants/qwen-image-2.1/tokenizer/tokenizer.json 11422650 sha256:be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506
        qwen-image-2.1 writer-standard qwen3vl_8b_bf16.safetensors 17534334616 sha256:68bdc82bc1b66851162ae656225e7e2068166b603db19bd5d5a3b90eb12669a9
        qwen-image-2.1 compact composants/qwen-image-2.1/tokenizer/tokenizer.json 11422650 sha256:be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506
        qwen-image-2.1 compact qwen3vl_8b_int8_convrot.safetensors 9350798360 sha256:8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f
        qwen-image-2.1 compact composants/qwen-image-2.1/vae.safetensors 675508656 sha256:71879ffd5321e6d10c3c87513e2b474b1252efa7f3dec2969214a9bf06a6dd5c
        qwen-image-2.1 compact qwen_image_2.1_turbo_int8_convrot.safetensors 7256787829 sha256:8144a0182964aa8403ad6dbc011db837304167d235161b9aabaa8532e967314c
        qwen-image-2.1 writer-compact composants/qwen-image-2.1/tokenizer/tokenizer.json 11422650 sha256:be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506
        qwen-image-2.1 writer-compact qwen3vl_8b_int8_convrot.safetensors 9350798360 sha256:8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f
        h3-image compact composants/h3-image/tokenizer/tokenizer.json 7032403 git:c6cc1014128b19d1fc46b1d30a23e3b1d35db421
        h3-image compact composants/h3-image/vae.safetensors 2336964672 sha256:a7c8bb1e181865e7cf87c29d3d6bc728d944ce4862b92d0e1cbdcc36b3b180b2
        h3-image compact minimax_h3_image_pruned_int8_convrot.safetensors 20979314802 sha256:83eb140f1ff95c068f8a6886e6d3f3d0d4ab2e07bb2fe6d2ef992a51146ee622
        h3-image compact qwen3vl_32b_minimax_h3_int8_convrot.safetensors 27141342152 sha256:bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923
        h3 compact composants/h3/tokenizer/tokenizer.json 7032403 git:c6cc1014128b19d1fc46b1d30a23e3b1d35db421
        h3 compact composants/h3/video-vae.safetensors 5207808496 sha256:7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522
        h3 compact composants/h3/audio-vae.safetensors 605254808 sha256:8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48
        h3 compact wuli_h3_turbo_8step_v1_comfyui_int8_convrot.safetensors 21387480044 sha256:6d81c5d4975b47de69e6854cb2c9664ac875beed25ce2ebe0f65b7081d0c737b
        h3 compact qwen3vl_32b_minimax_h3_int8_convrot.safetensors 27141342152 sha256:bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923
        """
}
