// **What the top band does with the image looked at**: the way back to the gallery, then six icons — how it was made, the image alone,
// a star, retouch, export, remove —, and the app's two windows, each with its name and its shortcut on hover and for VoiceOver.

import AppKit
import SiliconedKit
import SwiftUI

/// **‹, the gallery's grid, how many images it holds**: where one is, and the way out; over the gallery, the way back to the image. While a render goes on out of sight, how far it is and how many wait after it.
struct BackButton: View {
    let app: AppState

    var body: some View {
        let unseen = app.inProgress && !app.followsRender
        Button { if app.galleryOpen { app.galleryOpen = false } else { app.zoom(.gallery) } } label: {
            HStack(spacing: 6) {
                Image(systemName: "chevron.left").fontWeight(.semibold)
                Image(systemName: "square.grid.2x2")
                if app.history.isEmpty {
                    Text("Gallery")
                } else {
                    Text(verbatim: "\(app.history.count)").monospacedDigit()
                }
                if unseen {
                    ProgressView(value: app.fraction).progressViewStyle(.circular).controlSize(.small).tint(Palette.live)
                    Text(verbatim: Figures.percent(Int(app.fraction * 100)) + (app.file.isEmpty ? "" : " · +\(app.file.count)")).monospacedDigit()
                }
            }
            .fixedSize().padding(.horizontal, 4)
        }
        .help(app.galleryOpen ? "Back to the Image" : "Gallery: every image of the session (Esc, pinch, ⌥⌘G)")
        .accessibilityLabel(app.galleryOpen ? Text("Back to the Image") : Text("Gallery"))
        .accessibilityValue(Text(verbatim: value(unseen)))
    }

    /// What VoiceOver says after the name: how many images, and how far the render out of sight is.
    private func value(_ unseen: Bool) -> String {
        let n = app.history.count
        let images = n == 0 ? nil : n == 1 ? String(localized: "1 image") : String(localized: "\(n) images")
        return [images, unseen ? Figures.percent(Int(app.fraction * 100)) : nil].compactMap { $0 }.joined(separator: ", ")
    }
}

/// **« Stop », in words**: the render looked at stops; what waits in the queue goes on.
struct StopButton: View {
    let app: AppState

    var body: some View {
        Button("Stop", role: .destructive) { app.cancel() }
            .help("Stop this image (⌘.)")
    }
}

/// **What is done with the image looked at, or with those chosen in the gallery**: icons, each with its name and its shortcut on hover.
/// Menus in words weighed more than the image. An image made again is the line's « Generate Another »; the same seed is ⌘R and the image's menu.
struct ImageTools: View {
    let app: AppState
    /// The image looked at, or chosen in the gallery; `nil`, nothing is.
    let entry: Entry?
    let inGallery: Bool

    /// **The same buttons whatever is chosen**, greyed when they have nothing to act on: a toolbar whose items come and go is laid out
    /// again by AppKit, dearer as the session goes (a click held the window 100 ms, then up to 900), and buttons that jump are not found again.
    var body: some View {
        let group = app.targets
        let one = group.count > 1 ? nil : entry
        // Under a render followed, the gallery shows no choice (`chosenUnseen`).
        let seen = app.seenTargets
        InformationButton(app: app, entry: one)
        Button { withAnimation(MainView.away) { app.componentsAway = true } } label: {
            Label("Image Alone", systemImage: "arrow.up.left.and.arrow.down.right")
        }
        .disabled(inGallery)
        .help("Image alone: hides everything else (Space)")
        StarButton(app: app, entries: seen)
            .help(!seen.isEmpty && seen.allSatisfy(app.isStarred) ? "Remove Star ( . )" : "Star: kept when the gallery is cleared, and shown alone in it on demand ( . )")
        Menu {
            if let one {
                EditButtons(app: app, entry: one)
                VariationsMenu(app: app, entry: one)
                refusable("Start From This Image", app.startRefusal) { app.startFrom(one) }
                // A video is neither enlarged nor cropped (`enlargeRefusal`, `cropRefusal`).
                if one.movie == nil {
                    EnlargeMenu(app: app, entry: one)
                    refusable("Crop…", app.cropRefusal(one)) { app.beginCrop(one) }.disabled(app.chosenUnseen)
                }
                if app.offersOriginal(of: one) { OriginalToggle(app: app) }
            }
        } label: { Label("Retouch", systemImage: "pencil") }
        .menuIndicator(.hidden)
        .disabled(one == nil)
        .help("Retouch: edit it, vary it, start from it, enlarge it, crop it (the C key)")
        Menu {
            if group.count > 1 {
                Button("Export \(group.count) Images…") { Task { await app.export(group) } }
                Button("Copy \(group.count) Images") { app.copyImages(group) }
            } else if let entry {
                Button("Export…") { Task { await app.save(entry) } }
                if entry.movie?.sound != nil { Button("Export Sound…") { Task { await app.saveSound(entry) } } }
                Button("Copy Image") { app.copyImage(entry) }
            }
            ShareLink("Share…", items: group.map(app.transferable), preview: { SharePreview($0.name) })
        } label: { Label("Export", systemImage: "square.and.arrow.up") }
        .menuIndicator(.hidden)
        .disabled(seen.isEmpty)
        .help(EveryImage.shared.folder != nil ? (group.count > 1 ? "Export (⇧⌘E)" : "Export (⌘S)")
              : group.count > 1 ? "Export: until then, nothing is written (⇧⌘E)" : "Export: until then, nothing is written (⌘S)")
        Button { app.delete(seen) } label: { Label("Remove from Gallery", systemImage: "trash") }
            .disabled(seen.isEmpty)
            .help("Remove from Gallery (⌫, undo with ⌘Z)")
    }

}

/// **The two windows of the app, always in the band**: the models, and what the Mac does. In the menus alone, they were not found.
struct AppTools: View {
    let app: AppState

    var body: some View {
        Button { app.managementOpen = true } label: { Label("Models", systemImage: "shippingbox") }
            .help("Models: install, import, remove (⇧⌘M)")
        Button { MainWindow.shared.toggleMachine() } label: { Label("Machine", systemImage: "gauge.with.dots.needle.50percent") }
            .help("Machine: what the Mac is doing (⌥⌘U)")
    }
}

/// A menu's item greyed, its reason under its name: a disabled item shows no help.
@MainActor func refusable(_ title: LocalizedStringKey, _ reason: String?, _ act: @escaping () -> Void) -> some View {
    Button(action: act) {
        Text(title)
        if let reason { Text(verbatim: reason) }
    }
    .disabled(reason != nil)
}
