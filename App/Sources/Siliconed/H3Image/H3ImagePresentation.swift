// What the interface says of MiniMax-H3-Image: English sentences, the keys of the app's catalog (`tools/translations.sh` reads them here).

import Foundation

extension FamilyPresentation {
    package static let h3Image = FamilyPresentation(
        symbol: "photo.artframe",
        // Its home is 4 to 20 Mpx; 2048² is the smallest canvas it renders, and the published model's skin is grainy there
        // (`FamilyTraits.Workaround.h3Image`).
        blurb: "Large, detailed images from a long description, best at 4096 pixels; at 2048, a workaround renders them cleaner. Made for the Macs with the most memory.",
        details: [.compact: "8-bit weights published by Comfy-Org: the image model and the text encoder (int8 convrot). Tokenizer and VAE are the publisher’s."],
        // III.1 and V.5: a copy of the Agreement to whoever receives the model, and safeguards for whoever makes
        // generation available to others; the app filters nothing.
        licenseNotes: ["The license is granted outside the European Union, the United Kingdom, the Republic of Korea and the United States (I.3), and asks whoever makes the model available to others for safeguards against its prohibited uses (V.5). Siliconed applies no filter: by installing the model and accepting its license, you take on that responsibility."],
        licenseName: "MiniMax-H3-Image Community (commercial under $1M, territorial exclusions)")
}

extension FamilyTraits.Workaround {
    /// **An edit of a black picture** (`H3ImageReferences.black`), the community's answer to the grainy skin the published
    /// model renders at 2048² (issue 20): proposed, never run unasked — it leaves the publisher's recipe.
    static let h3Image = FamilyTraits.Workaround(
        // Photos' « Enhance »: what the gesture buys, not how — a black square read as « stop ».
        symbol: "wand.and.stars",
        label: "On Black",
        note: "Workaround: an edit of a black image, cleaner at 2048², nearly twice as slow.",
        help: "MiniMax-H3-Image renders a grainy skin at 2048²: an edit of a black image comes out cleaner. Not the publisher’s recipe.")
}
