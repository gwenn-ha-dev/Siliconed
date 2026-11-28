// What the interface says of MiniMax H3: English sentences, the keys of the app's catalog (`tools/translations.sh` reads them here).

import Foundation

extension FamilyPresentation {
    package static let h3 = FamilyPresentation(
        symbol: "film",
        blurb: "Short videos with their sound from a detailed description. Made for the Macs with the most memory.",
        details: [.compact: "8-bit weights: Wuli’s 8-step turbo converted by sandpies, the text encoder by Comfy-Org (int8 convrot). Tokenizer from the publisher, VAEs from Comfy-Org."],
        // III.1 and V.5: a copy of the Agreement to whoever receives the model, and safeguards for whoever makes
        // generation available to others; the app filters nothing.
        licenseNotes: ["The license is granted outside the European Union, the United Kingdom, the Republic of Korea and the United States (I.3), and asks whoever makes the model available to others for safeguards against its prohibited uses (V.5). Siliconed applies no filter: by installing the model and accepting its license, you take on that responsibility."],
        licenseName: "MiniMax H3 Community (commercial under $20M, territorial exclusions)")
}
