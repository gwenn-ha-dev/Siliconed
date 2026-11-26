// What the interface says of MiniMax-H3-Image: English sentences, the keys of the app's catalog (`tools/translations.sh` reads them here).

import Foundation

extension FamilyPresentation {
    package static let h3Image = FamilyPresentation(
        symbol: "photo.artframe",
        // Its home is 4 to 20 Mpx; 2048² is the smallest canvas it renders.
        blurb: "Large, detailed images from a long description, 2048 pixels and up. Made for the Macs with the most memory.",
        details: [.compact: "8-bit weights published by Comfy-Org: the image model and the text encoder (int8 convrot). The tokenizer from the publisher’s repository."],
        // III.1 and IV.5: a copy of the Agreement to whoever receives the model, and safeguards for whoever makes
        // generation available to others; the app filters nothing.
        licenseNotes: ["The license is granted outside the European Union, the United Kingdom, the Republic of Korea and the United States (I.3), and asks whoever makes the model available to others for safeguards against its prohibited uses (IV.5). Siliconed applies no filter: by installing the model and accepting its license, you take on that responsibility."],
        licenseName: "MiniMax-H3-Image Community (commercial under $1M, territorial exclusions)")
}
