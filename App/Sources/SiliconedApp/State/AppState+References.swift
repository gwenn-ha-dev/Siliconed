// **`AppState`: how an image becomes one of the render's** — a file, a history image, ⌘V, « Edit with … ». They all land
// in the Prompt Lab (`AppState.inputs`, `AppState+Inputs.swift`), read off the main thread when the render runs.

import AppKit
import ImageIO
import SiliconedKit
import SwiftUI
import UniformTypeIdentifiers

extension AppState {
    // MARK: Reference (editing)

    // **Editing by reference** (a model that reads images, `DenoisingModule.maxReferences`) lives here. The re-noised
    // starting image (img2img, SDEdit) of a model that starts from one is another input, chosen in the Prompt Lab:
    // `AppState+Start.swift`.

    /// A file as the render reads it (`ReferenceImage.file`), read off the main thread; an unreadable one is said.
    func read(_ url: URL) async -> ReferenceImage? {
        guard let image = await Task.detached(priority: .userInitiated, operation: { ReferenceImage.file(url) }).value else {
            problem = Problem(EngineError.imageUnreadable(file: url.path))
            return nil
        }
        return image
    }

    /// A history image as a reference: its pixels are decoded only when drawn or rendered (ImageIO decodes lazily) — 0.05 ms
    /// for a 2048² PNG on an M5 Pro, which the main thread can take where a remote caller decides at once.
    func fromHistory(_ entry: Entry) -> ReferenceImage? { entry.image().map { reference(entry, $0) } }

    /// **A history image as a reference, its pixels decoded off the main thread** (`Entry.decoded`): what the window's
    /// gestures take — « Send to the Prompt Lab », « Edit This Image » —, so that the first drawing of it in the lab or the
    /// crop does not decode a PNG on the main thread.
    func decodedFromHistory(_ entry: Entry) async -> ReferenceImage? {
        await Entry.decoded(entry.png).image.map { reference(entry, $0) }
    }

    private func reference(_ entry: Entry, _ cg: CGImage) -> ReferenceImage {
        ReferenceImage(source: .image(cg), vignette: NSImage(cgImage: entry.vignette, size: .zero),
                       name: String(localized: "image from the gallery (seed \(String(entry.seed)))"),
                       width: entry.width, height: entry.height, ordinal: entry.isHereAlone ? nil : entry.ordinal)
    }

    /// A file chosen to take the place of the image `id` of the Prompt Lab, with its role.
    func replaceReference(_ id: ReferenceImage.ID) {
        guard inputIndex(shown: id) != nil else { return }
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.image]
        panel.prompt = String(localized: "Choose")
        guard panel.runModal() == .OK, let url = panel.url else { return }
        Task {
            guard let image = await read(url), let i = inputIndex(shown: id) else { return }
            replaceInput(inputs[i].id, with: image)
        }
    }

    /// "Edit this image": a history image becomes **image 1** — the one edited, whose format the
    /// output takes. It replaces the previous image 1 (editing a result again is the usual next
    /// gesture); the other references stay.
    ///
    /// The line held the prompt that described the image, which the model would read as the instruction: it is emptied for it, the
    /// keyboard in the text. ⌘Z there brings the prompt back — its own step, so that a text written since is not lost —, and « Back
    /// to Its Recipe » everything.
    @discardableResult
    func placeReference(_ entry: Entry) -> Task<Void, Never>? {
        guard editingPossible else { return nil }
        open(entry)
        let spot = lineSpot
        return Task {
            guard editingPossible, let image = await decodedFromHistory(entry) else { return }
            // Another image looked at meanwhile keeps its own recipe.
            guard change(lineOf: spot, {
                if let edited = inputs.firstIndex(where: { $0.role == .edited }) {
                    replaceInput(inputs[edited].id, with: image, bytes: entry.png)
                } else {
                    addInput(image, bytes: entry.png, role: .edited)
                }
                prompt = ""
            }), desk.place == spot.place else { return }
            LineModel.shared.write(self)
            flash(String(localized: "Image 1 set: say what changes"))
        }
    }

    /// « Edit with <model> »: the rack takes that model, which reads images, and the image becomes its image 1.
    func edit(_ entry: Entry, with model: String) {
        open(entry)
        if identifier != model { identifier = model }
        placeReference(entry)
    }

    /// **⌘V outside a text field**: an image copied in Procreate, Photoshop, Preview or the Finder goes to the Prompt Lab,
    /// as a drop on the canvas would, and the bar unfolds on it. `false` when the pasteboard holds no image, so the key goes
    /// on to the menu.
    func pasteImage() -> Bool {
        let pasteboard = NSPasteboard.general
        let files = (pasteboard.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL] ?? [])
            .filter { UTType(filenameExtension: $0.pathExtension)?.conforms(to: .image) == true }
        // Pixels without a file: their bytes alone are read here, a 4K picture's decoding held the window.
        let kinds: [NSPasteboard.PasteboardType] = [.png, .tiff] + NSImage.imageTypes.map { NSPasteboard.PasteboardType($0) }
        let kind = files.isEmpty ? pasteboard.availableType(from: kinds) : nil
        let bytes = kind.flatMap { pasteboard.data(forType: $0) }
        guard !files.isEmpty || bytes != nil else { return false }
        // The line in sight first: it may leave the gallery for another image.
        LineModel.shared.show(self)
        let lab = LabModel.shared, spot = lineSpot
        func arrive(_ read: @escaping @MainActor () async -> (image: ReferenceImage, bytes: Data?)?) {
            lab.arrive { [self] in
                guard let (image, bytes) = await read() else { return false }
                if !change(lineOf: spot, { addInput(image, bytes: bytes) }) {
                    flash(String(localized: "The line has changed since: paste the image again."))
                }
                return true
            }
        }
        if let bytes {
            arrive { [self] in await pasted(bytes, isPNG: kind == .png) }
        } else {
            for url in files { arrive { [self] in await read(url).map { ($0, nil) } } }
        }
        return true
    }

    /// **A picture pasted, as an input**: re-encoded as a PNG once, whatever came (TIFF from most apps); an image of the history is that image.
    func pasted(_ data: Data, isPNG: Bool) async -> (image: ReferenceImage, bytes: Data?)? {
        let png: Data? = if isPNG { data } else {
            await Task.detached(priority: .userInitiated) { () -> Data? in
                NSImage(data: data)?.cgImage(forProposedRect: nil, context: nil, hints: nil).flatMap { try? PNG.data($0) }
            }.value
        }
        guard let png else { return nil }
        if let entry = history.first(where: { $0.png.count == png.count && $0.png == png }) {
            return await decodedFromHistory(entry).map { ($0, entry.png) }
        }
        guard let image = await Entry.decoded(png).image else { return nil }
        let vignette = await Task.detached(priority: .userInitiated) { Decoded(FinishedImage.reduce(image, side: FinishedImage.tile)) }.value.image
        return (ReferenceImage(source: .image(image), vignette: NSImage(cgImage: vignette ?? image, size: .zero),
                               name: String(localized: "pasted image"), width: image.width, height: image.height), png)
    }
}
