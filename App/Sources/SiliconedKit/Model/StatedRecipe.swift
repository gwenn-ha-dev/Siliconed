import Foundation

/// **The steps a distilled file is made for, as its name states them**: `…-8-steps-dmd`, `…_turbo_4step_v1.2_768p`,
/// `…-16step-cfg1-BF16`. No key of a header holds them (a turbo LoRA's says at most its rank and its alpha) and a
/// page's prose mixes them with the training's and the base model's: the name is where their authors write them.
///
/// Read, never guessed: one number of one or two digits right before `step`; a name that gives two different ones, or a
/// training's (`step2500`, `checkpoint_10_step_500`), states nothing.
package struct StatedRecipe: Hashable, Sendable {
    package let steps: Int
    /// The scale it guides at on a model that guides: the one after `cfg`, else 1 — a file distilled to few steps
    /// has its guidance distilled with them, unless its author says otherwise (`…-8steps-cfg3.5`).
    package let guidance: Double

    package init(steps: Int, guidance: Double = 1) { self.steps = steps; self.guidance = guidance }

    /// The most steps read as a distilled file's: past it, a count is a training's or a full schedule's.
    static let most = 20

    /// `name`: a file's, with or without its extension.
    package init?(name: String) {
        let counts = Self.numbers(#"(?<![0-9.])([0-9]{1,2})(?:[-_ ]?steps(?![a-z0-9])|[-_ ]?step(?![a-z0-9]|[-_ ][0-9]))"#, in: name)
        guard Set(counts).count == 1, let steps = counts.first.map({ Int($0) }), (1...Self.most).contains(steps) else { return nil }
        let scales = Self.numbers(#"(?<![a-z])cfg[-_ ]?([0-9](?:\.[0-9])?)(?![0-9])"#, in: name).filter { $0 >= 1 }
        self.init(steps: steps, guidance: Set(scales).count == 1 ? scales[0] : 1)
    }

    private static func numbers(_ pattern: String, in name: String) -> [Double] {
        guard let r = try? NSRegularExpression(pattern: pattern, options: .caseInsensitive) else { return [] }
        return r.matches(in: name, range: NSRange(name.startIndex..., in: name)).compactMap { m in
            Range(m.range(at: 1), in: name).flatMap { Double(name[$0]) }
        }
    }

    /// `self` when the family's published pipeline has a walk of its steps, `nil` otherwise (Qwen-Image-2.1-Turbo's
    /// schedule is of 8 steps alone).
    package func walked(by family: Family) -> StatedRecipe? {
        PublishedPipeline.shipped(family.traits.manifest.pipeline).asked(steps: steps) == nil ? nil : self
    }
}

extension LoRACard {
    /// What its file's name states of the steps it is distilled for, on its family's pipeline.
    package var stated: StatedRecipe? { Family(rawValue: target).flatMap { StatedRecipe(name: rawName)?.walked(by: $0) } }
}

extension ModelCard {
    /// **An imported model's**: its family's first model's license, steps and formats, under its file's name; the steps
    /// its name states, when it does.
    package static func imported(id: String, name: String, family: Family, map: String) -> ModelCard {
        let base = ModelCard.of(family)
        return ModelCard(id: id, name: name, family: family, map: map, license: base.license,
                         defaultSteps: StatedRecipe(name: name)?.walked(by: family)?.steps ?? base.defaultSteps,
                         space: base.space, formats: base.formats)
    }
}
