@testable import SiliconedKit
import XCTest

/// What a distilled file's name states of its steps: names their authors published, and the counts that are a training's.
final class StatedRecipeTests: XCTestCase {
    func testPublishedNamesStateTheirSteps() {
        let published: [(String, Int, Double)] = [
            ("opd-priming-8-steps-dmd-lora_cfg-static_46000", 8, 1),
            ("minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_resized_avg_rank_64_bf16", 4, 1),
            ("Qwen-Image-2.1-viggle-turbo-v0.2-5step-lora-r128", 5, 1),
            ("moss_sft_4step_rank_64_lora_chk00015000", 4, 1),
            ("Z-Image-Fun-Lora-Distill-8-Steps-2602_UDCAI_ComfyUI", 8, 1),
            ("12_step_turbo_moss_1024_distill_v8_r64_weightsx2", 12, 1),
            ("HaDeS-Anima-Turbo-DMD-8steps-v0.1.safetensors", 8, 1),
            ("MOSS-Image-16step-cfg1-BF16", 16, 1),
            ("MOSS Image 16step cfg1 BF16", 16, 1),
            ("style-8steps-cfg3.5", 8, 3.5),
        ]
        for (name, steps, guidance) in published {
            XCTAssertEqual(StatedRecipe(name: name), StatedRecipe(steps: steps, guidance: guidance), name)
        }
    }

    func testATrainingsCountStatesNothing() {
        for name in ["turbo8_lora_step2500", "Qwen-Image-2.1-Object-Remover-Bbox-turbo-4000", "artofjaguar-zimage_000004000",
                     "style_10_step_500", "lora-1500steps", "style_30_steps", "moss_4step_to_8step", "krea2_turbo_distill_r64",
                     "footsteps", "V1", "", "0step"] {
            XCTAssertNil(StatedRecipe(name: name), name)
        }
    }

    /// The model's own steps stand where its pipeline has no walk of those stated.
    func testStatedStepsAreOnesTheFamilyWalks() {
        for family in Family.allCases {
            let own = ModelCard.of(family).defaultSteps
            XCTAssertNotNil(StatedRecipe(steps: own).walked(by: family), family.rawValue)
        }
        XCTAssertNil(StatedRecipe(steps: 4).walked(by: .qwenImage21))
    }

    func testAnImportedModelTakesTheStepsOfItsName() {
        func steps(_ name: String) -> Int { ModelCard.imported(id: "moss-image/x", name: name, family: .mossImage, map: "").defaultSteps }
        XCTAssertEqual(steps("MOSS Image 16step cfg1 BF16"), 16)
        XCTAssertEqual(steps("Realism V2"), ModelCard.of(.mossImage).defaultSteps)
    }

    func testACardSaysItsLoRAsSteps() {
        let card = LoRACard(path: "/l/moss_sft_4step.safetensors", rawName: "moss_sft_4step", target: Family.mossImage.rawValue, rank: 64, smallestRank: 64)
        XCTAssertEqual(card.stated, StatedRecipe(steps: 4))
    }
}
