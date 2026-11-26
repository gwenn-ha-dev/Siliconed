// What the interface says of MiniMax-H3-Image: English sentences, the keys of the app's catalog (`tools/translations.sh` reads them here).

import Foundation

extension FamilyPresentation {
    package static let h3Image = FamilyPresentation(
        symbol: "photo.artframe",
        // Its home is 4 to 20 Mpx; 2048² is the smallest canvas it renders.
        blurb: "Large, detailed images from a long description, 2048 pixels and up. Made for the Macs with the most memory.",
        details: [.compact: "8-bit weights published by Comfy-Org: the image model and the text encoder (int8 convrot). Tokenizer and VAE are the publisher’s."],
        // III.1 and IV.5: a copy of the Agreement to whoever receives the model, and safeguards for whoever makes
        // generation available to others; the app filters nothing.
        licenseNotes: ["The license is granted outside the European Union, the United Kingdom, the Republic of Korea and the United States (I.3), and asks whoever makes the model available to others for safeguards against its prohibited uses (IV.5). Siliconed applies no filter: by installing the model and accepting its license, you take on that responsibility."],
        licenseName: "MiniMax-H3-Image Community (commercial under $1M, territorial exclusions)")
}

// Written by the fitting script (a private maintainer command) — do not edit by hand: rerun the script.
extension PreviewProjection {
    /// **The H3 VAE's 24 channels to RGB** (`PreviewProjection`), over the VAE's own grid (`cell` 2: one pixel per 16 px,
    /// the step's grid is 32), the latent normalized as the DiT sees it. No golden covers enough images: seventeen natural
    /// images (Siliconed's own renders of five models, photographs of a dog and a surfer, three H3 renders) through the
    /// publisher's VAE encoder in float32, the posterior's mean, against each 16×16 block's mean. Each held out in turn:
    /// **23.1 to 30.5 dB** (a collage the lowest); judged on a pair the DiT made, the oracle's 2048 trajectory against its
    /// decoded picture: **28.9 dB**. ComfyUI publishes nothing for this space.
    static let h3Image = PreviewProjection(weights: [
        0.022934, -0.101125, -0.120839,
        -0.043092, 0.039161, -0.046541,
        0.475158, 0.369048, 0.180922,
        0.128587, -0.017462, -0.358673,
        0.028570, 0.124131, -0.165752,
        0.067436, 0.052141, -0.110647,
        0.014306, -0.013924, -0.002366,
        0.010395, 0.012906, -0.033085,
        -0.008975, -0.005053, 0.006546,
        0.232230, 0.124094, 0.150198,
        -0.004635, -0.000406, 0.067514,
        -0.052622, -0.023837, 0.025577,
        0.014024, 0.001650, 0.037690,
        -0.022073, -0.000009, -0.011832,
        -0.017141, -0.001296, 0.027447,
        0.014992, 0.005419, -0.030312,
        -0.008851, -0.001590, -0.028689,
        -0.004765, 0.004305, 0.022079,
        -0.014509, 0.001959, 0.005243,
        0.023834, 0.014150, 0.025193,
        -0.005420, 0.009131, 0.005603,
        -0.008526, -0.014675, -0.022457,
        -0.013432, 0.006279, 0.019966,
        -0.006718, -0.003909, -0.003468,
    ], bias: [0.153752, 0.123174, 0.048208], cell: 2)
}
