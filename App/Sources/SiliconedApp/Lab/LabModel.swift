// **The Prompt Lab: where the inputs of a render are prepared** — the text and the source images of the window's
// line (`LineView.swift`).
//
//     ┌ Text ───────────────────────────────────────── for <model> ┐
//     │ put (▣ alice) on the platform of image 1, fine rain, neon… │   the rack's prompt
//     └────────────────────────────────────────────────────────────┘
//     ┌ Images ───────────────────────────────────────────── 3/3 ● ┐
//     │ ▣ 1 · Image to Edit   ▣ 2 · Reference   ▣ 3 · @alice   +   │   the rack's images
//     └────────────────────────────────────────────────────────────┘
//
// - **One text, one set of images, nothing to carry.** The Lab edits the rack's own prompt (`AppState.prompt`) and images
//   (`AppState.inputs`): the rack shows what will go, the render translates the `@names` when it is queued
//   (`AppState.namedJob`). The rules are `LabInputs` (`Sources/SiliconedKit`), pure and tested.
// - **The starting image of an img2img** (a model that reads no image but starts from one, `startIsImg2Img`) is a role
//   too, chosen by a gesture — « Start From This Image », or the role menu — never by default: a picture dropped must not
//   turn the next render into an img2img. Its tile then carries the rack's strength (0 to 100 %, `StartImage`).
// - **Incognito**: the text, the images, the subjects live in memory; no file, no default, no history.
// - **Following another Mac** (`Carrier.mirror`): the text, images, roles and subjects are the rack's that is shown, which
//   sends its references to the Mac that renders.

import AppKit
import SiliconedKit
import SwiftUI

// MARK: - The state

@MainActor @Observable
final class LabModel {
    static let shared = LabModel()

    /// **The text is the rack's prompt**: one text, typed here or in the rack.
    var text: String {
        get { rack.prompt }
        set { rack.prompt = newValue }
    }
    /// **The images are the rack's** (`AppState.inputs`), each with its role.
    var pictures: [InputImage] { rack.inputs }
    /// What the lab could not take in, in one sentence: an image unreadable.
    var failure: String?

    /// The sheet that names or edits a subject, while it is open — and the image it names.
    var draft: SubjectDraft?
    @ObservationIgnored var naming: (picture: InputImage.ID, known: Int)?

    /// The images read off the main thread come in **in the order they were given** — several files dropped at once keep their
    /// order, and with it their roles —, each after the one before; one unreadable is said, the others still come.
    @ObservationIgnored var arriving: Task<Void, Never>?

    /// **« Send to the Prompt Lab »**: a history image comes in with the role a newcomer takes, and the line shows it.
    func send(_ entry: Entry) {
        rack.bringLine()
        arrive {
            guard let image = await self.rack.decodedFromHistory(entry) else { return false }
            self.rack.addInput(image, bytes: entry.png)
            LineModel.shared.show(self.rack)
            return true
        }
    }
}
