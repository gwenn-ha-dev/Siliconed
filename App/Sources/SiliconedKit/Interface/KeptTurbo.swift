import Foundation

extension KeptSettings {
    /// **A model's kept settings once its turbo LoRA is there**, for a model the rack does not hold: the LoRA on at strength
    /// 1, any other distilled one off, its steps and its guidance — each only where the settings hold the model's own, a
    /// number the user chose staying. `previous` `nil`: the model's own settings. `guidance`: the model's own scale.
    package static func taking(_ turbo: TurboLoRA, over previous: KeptSettings?, on card: ModelCard, guidance: Double?) -> KeptSettings {
        let first = ModelCard.firstFormat(of: card)
        var k = previous ?? KeptSettings(RackSettings(loras: [], steps: card.defaultSteps, guidance: guidance, solver: .euler,
                                                      width: first.width, height: first.height), keeping: nil, negativeStrengths: false)
        let file = (turbo.file.place as NSString).lastPathComponent
        let before = k.loras.first { $0.on && StatedRecipe(name: LoRACard.rawName(path: $0.file)) != nil }
            .flatMap { StatedRecipe(name: LoRACard.rawName(path: $0.file)) }
        k.loras.removeAll { $0.file == file }
        for i in k.loras.indices where StatedRecipe(name: LoRACard.rawName(path: k.loras[i].file)) != nil { k.loras[i].on = false }
        k.loras.append(LoRA(file: file, strength: 1, on: true))
        if k.steps == before?.steps ?? card.defaultSteps { k.steps = turbo.recipe.steps }
        if let guidance, k.guidance ?? guidance == before?.guidance ?? guidance { k.guidance = turbo.recipe.guidance }
        return k
    }
}
