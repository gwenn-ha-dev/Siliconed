import Foundation

/// **A model's turbo LoRA, offered by the app** (`ModelManifest.Published.turbo`): the published LoRA that renders the model
/// in fewer steps. Downloaded as the model's own files are (`Installer.installTurbo`), it lands among the family's LoRAs and
/// is then one of them: its file's name brings its steps, its guidance and its strength (`StatedRecipe`), and it is
/// switched off, taken out of the stack or removed like any other. The model without it is unchanged.
package struct TurboLoRA: Sendable, Hashable {
    package let file: PublishedFile
    package let recipe: StatedRecipe
    /// Who made it: names, the same in every language.
    package let authors: String
    /// Where its license and its use are read, at the revision downloaded. The last is the card of the repository it comes from.
    package let pages: [URL]

    /// `MOSS-Image-SFT-8-steps-dmd`: what one types after `--lora`.
    package var name: String { LoRACard.rawName(path: file.place) }

    /// Itself among a library's LoRAs, this Mac's or a lender's, by its place.
    package func among(_ loras: [LoRACard]) -> LoRACard? { loras.first { isAt($0.path) } }
    /// Whether a library's file at `path`, this Mac's or a lender's, is the one downloaded.
    package func isAt(_ path: String) -> Bool { path.hasSuffix("/store/" + file.place) }
}

extension ModelCard {
    /// The turbo LoRA offered for the model; an imported one's, its family's first model's.
    package var turbo: TurboLoRA? { published.traits.manifest.turbo }
}
