// `LabModel`: what the Lab prepares for — the rack shown, its model, its images.

import AppKit
import SiliconedKit
import SwiftUI

extension LabModel {
    // MARK: Where it prepares for

    /// The rack the lab fills: the one the window shows — this Mac's, or the other Mac's mirror.
    var rack: AppState { MainWindow.shared.app }
    var subjects: SubjectLibrary { MainWindow.shared.local.subjects }

    /// **Whether the rack's model reads images** — from its denoiser here, from the traits the other Mac published in a
    /// mirror.
    var readsImages: Bool { rack.readsImages }

    /// **Whether the rack's model starts from an image** (img2img) — in a mirror, as the other Mac's traits say it.
    var startsFromImage: Bool { rack.startsFromImage }

    /// The model's start is an img2img's.
    var startIsImg2Img: Bool { !readsImages && startsFromImage }

    var offeredRoles: [LabInputs.Role] { LabInputs.roles(reads: readsImages, startsFromImage: startsFromImage, endsOnImage: rack.holdsStart) }

    /// An image's bytes as it came — or, for pixels without bytes (a crop, a history image taken whole), a PNG of them.
    static func bytes(of picture: InputImage) -> Data? {
        if let bytes = picture.bytes { return bytes }
        switch picture.shown.source {
        case .file(let url): return try? Data(contentsOf: url)
        case .bytes(let data): return data
        case .image(let cg): return try? PNG.data(cg)
        case .subject(let cg, _): return cg.flatMap { try? PNG.data($0) }
        case .remote, .lost: return nil
        }
    }
}
