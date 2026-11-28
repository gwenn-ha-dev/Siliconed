import Foundation

// Written by the fitting script (a private maintainer command) — do not edit by hand: rerun the script.
extension PreviewProjection {
    /// **The H3 VAE's 24 channels to RGB** (`PreviewProjection`), over the VAE's own grid (`cell` 2: one pixel per 16 px,
    /// the step's grid is 32), the latent normalized as the DiT sees it. **H3-Image's and H3's alike**: the video's VAE has
    /// the image's encoder (the same 118 tensors) and the same `latents_mean` and `latents_std` (both configs, read
    /// 28/11), so a video's first latent frame — one frame through the causal encoder — is in this very space; its later
    /// frames, four frames each, are not what it was fitted on. No golden covers enough images: seventeen natural
    /// images (Siliconed's own renders of five models, photographs of a dog and a surfer, three H3 renders) through the
    /// publisher's VAE encoder in float32, the posterior's mean, against each 16×16 block's mean. Each held out in turn:
    /// **23.1 to 30.5 dB** (a collage the lowest); judged on a pair the DiT made, the oracle's 2048 trajectory against its
    /// decoded picture: **28.9 dB**. ComfyUI publishes nothing for this space.
    static let miniMaxH3 = PreviewProjection(weights: [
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
