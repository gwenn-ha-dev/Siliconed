// **`AppState`: the starting image** (img2img) — carried from the Prompt Lab or by `silicontrol start-image`, shown in the
// rack's Images box with its strength, read by the render. The rules are the library's (`StartImage`, `Strength`); the state
// itself is in `AppState.swift`.
//
//     Prompt Lab ── a picture made « Starting image » (its role), its strength
//                                                                        │ startImage, startStrength
//                                                                        │ Size ← the recommended format nearest its proportions
//     rack:  [ Images ▣ 75 % ━━●━━ ] ── right rail ──▶ Image encoder ── latent ──▶ DiT    (Request.image, Request.strength)
//
// - **Only where the chain starts from an image** (`startsFromImage`: an image encoder and a denoiser that accepts a start).
//   A model that reads images edits by reference instead: its image 1 stays the rack's references, untouched here. A chain
//   with no image encoder has neither the role nor the box: they appear by themselves once its chain offers the entry.
// - **The image is read as the file is** (`ReferenceImage.Source.bytes` for a picture of the lab or of the history, `.file` for a
//   path): the bytes ImageIO decodes, whichever way it came: the same pixels, seed and strength give the same image.
// - **Incognito**: the image lives in memory, as the references do; nothing is written.

import AppKit
import SiliconedKit
import SwiftUI

extension AppState {
    /// **The strength a starting image comes with**: the rack's family's (`StartImage.defaultStrength`).
    var defaultStartStrength: Double { StartImage.defaultStrength(for: card?.family) }

    /// Whether the rack's model starts from an image: its chain takes one (`Chain.acceptsStartImage`) — in a mirror, as the other
    /// Mac published it (`RemoteTraits.startsFromImage`), the image then sent with the job (`RemoteJob.start`).
    var startsFromImage: Bool {
        if mirror != nil { return traits?.startsFromImage ?? false }
        return chain?.acceptsStartImage ?? false
    }

    /// Whether that image is a frame the model holds — a video's first frame (`DenoisingModule.holdsStartImage`) —: no
    /// strength, no step left out.
    var holdsStart: Bool {
        if mirror != nil { return traits?.holdsStartImage ?? false }
        return chain?.denoising.holdsStartImage ?? false
    }

    /// The starting image the next render reads: the one carried, where the model starts from one.
    var usedStart: ReferenceImage? { startsFromImage ? startImage : nil }

    /// The last image the next render ends on: the one carried, where the model holds its frames (`holdsStart`).
    var usedEnd: ReferenceImage? { startsFromImage && holdsStart ? endImage : nil }

    /// The images the next render encodes: the edit's references, or the starting image and a video's last.
    var sentImages: Int { references.count + (usedStart == nil ? 0 : 1) + (usedEnd == nil ? 0 : 1) }

    /// **The steps the strength leaves to the render**, of all those of the schedule — the plain words under the slider.
    /// `nil` without a starting image, or before the model is read.
    var startRedraws: (redrawn: Int, of: Int)? {
        guard usedStart != nil, !holdsStart, let denoising = chain?.denoising else { return nil }
        return Self.redraws(denoising, steps: steps, strength: startStrength)
    }

    static func redraws(_ denoising: any DenoisingModule, steps: Int, strength: Double) -> (redrawn: Int, of: Int)? {
        guard steps >= 1 else { return nil }
        let start = Strength.startStep(steps: steps, strength: strength)
        let all = denoising.plan(height: 64, width: 64, steps: steps, start: 0).evaluations
        let left = start < steps ? denoising.plan(height: 64, width: 64, steps: steps, start: start).evaluations : 0
        return (max(0, left), all)
    }

    /// Why « Generate » waits on the starting image: a strength that leaves no step — the image would come back as it is. The
    /// rule `silicontrol add` judges by, read without the chain: a mirror has none here.
    var startBlocker: String? {
        guard usedStart != nil, !holdsStart, steps >= 1, Strength.startStep(steps: steps, strength: startStrength) >= steps else { return nil }
        return String(localized: "At this strength the image would come back unchanged: raise it.")
    }

    /// **Whether the strength ignores the image**: it redraws the whole schedule, from σ = 1 — pure noise, the image weighs
    /// nothing (at 8 steps, above 7/8). Rendered all the same, as diffusers does; said under the slider.
    var startIgnored: Bool {
        guard usedStart != nil, !holdsStart, steps >= 1, let denoising = chain?.denoising,
              Strength.startStep(steps: steps, strength: startStrength) == 0 else { return false }
        return denoising.pipeline.startsAtNoise(steps: steps)
    }

    /// What the rack says under the slider: why « Generate » waits, that the image is ignored, or what a start does.
    var startCaption: String {
        if holdsStart { return String(localized: "The video starts from this image: its first frame, held at every step. The size can differ: the centre is kept.") }
        if let blocker = startBlocker { return blocker }
        if startIgnored {
            return String(localized: "At this strength the image is ignored: the render starts from noise alone. Lower it to keep its composition.")
        }
        return String(localized: "The render starts from this image and keeps its composition. The size can differ: the centre is kept.")
    }

    // MARK: Carrying, retouching, removing

    /// **A starting image comes into the rack** — from the Prompt Lab or the remote control: with its strength (the rack's when
    /// `nil`), and the size set to the model's recommended format nearest its proportions (`StartImage.recommendedFormat`), at
    /// the scale the rack had. The size stays free afterwards: the engine crops the centre.
    func carryStart(_ image: ReferenceImage, strength: Double? = nil) {
        guard startsFromImage else { return }
        setStart(image)
        if let strength { startStrength = StartImage.snapped(strength) }
        if let f = recommendedFormat(width: image.width, height: image.height), f != format { useFormat(f) }
    }

    /// The format a starting image of this size recommends, among the model's sizes.
    func recommendedFormat(width: Int, height: Int) -> RecommendedFormat? {
        StartImage.recommendedFormat(width: width, height: height, among: formats, current: format)
    }

    func removeStart() { setStart(nil) }

    /// The strength, as the slider and the remote control set it: in hundredths.
    func setStartStrength(_ s: Double) { startStrength = StartImage.snapped(s) }

    // MARK: Where a starting image comes from

    /// Why an image cannot be the line's starting image, said under the greyed item; `nil` when it can.
    var startRefusal: String? {
        startsFromImage ? nil : String(localized: "\(card?.name ?? lineModelName) doesn’t start from an image")
    }

    /// **« Start From This Image »** on an image of the session: a new image begins, from it.
    func startFrom(_ entry: Entry) {
        guard startRefusal == nil else { return }
        open(entry)
        carryStart(startImage(from: entry))
        LineModel.shared.show(self)
    }

    /// **An image of the history as a starting image**: its PNG's bytes.
    func startImage(from entry: Entry) -> ReferenceImage {
        ReferenceImage(source: .bytes(entry.png), vignette: NSImage(cgImage: entry.vignette, size: .zero),
                       name: String(localized: "image from the gallery (seed \(String(entry.seed)))"),
                       width: entry.width, height: entry.height, ordinal: entry.isHereAlone ? nil : entry.ordinal)
    }
}

/// **The starting image in words**: its strength as a percentage, and what it means.
enum StartWords {
    /// `65 %` — the strength as the slider shows it.
    static func percent(_ s: Double) -> String { Figures.percent(Int((s * 100).rounded())) }

    /// The history caption's « from an image, 65 % ».
    static func legend(_ s: Double) -> String { String(localized: "from an image, \(percent(s))") }

    /// The slider's tooltip: the strength, then what it does here — the steps it leaves.
    static func explanation(_ redraws: (redrawn: Int, of: Int)?) -> String {
        let base = String(localized: "How far the render moves away from the starting image: low keeps its composition and colours, \(percent(1)) ignores it.")
        guard let r = redraws else { return base }
        return base + "\n" + String(localized: "Here, steps redrawn: \(r.redrawn) of \(r.of).")
    }
}
