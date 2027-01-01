// An image's actions, shared by the band (`ImageTools`) and its context menu.

import AppKit
import SiliconedKit
import SwiftUI
import UniformTypeIdentifiers

/// **The image looked at against the one it was made from** — an edit's image 1, an enlargement's source.
struct OriginalToggle: View {
    let app: AppState

    var body: some View {
        Toggle("Compare with Original", isOn: Binding(get: { app.comparesOriginal }, set: { app.comparesOriginal = $0 }))
    }
}

/// **Sending an image to be edited**: by the line's model when it edits; otherwise by an installed model
/// that does — chosen in the line on the way. The model is said under the name.
struct EditButtons: View {
    let app: AppState
    let entry: Entry

    var body: some View {
        if app.editingPossible {
            // The image goes straight to image 1.
            by(app.card?.name ?? "") { app.placeReference(entry) }
        } else if app.editors.count == 1, let model = app.editors.first {
            by(model.name) { app.edit(entry, with: model.id) }
        } else if app.editors.isEmpty {
            by(String(localized: "No installed model edits images")) {}.disabled(true)
        } else {
            Menu("Edit by an Instruction") {
                ForEach(app.editors, id: \.id) { model in
                    Button(model.name) { app.edit(entry, with: model.id) }
                }
            }
        }
    }

    private func by(_ model: String, _ act: @escaping () -> Void) -> some View {
        Button(action: act) {
            Text("Edit by an Instruction…")
            Text(verbatim: model)
        }
    }
}

/// **« Variations »**: the image again, its starting noise turned a little or more, rendered at once — as many as the line's « N images ».
/// Greyed, its reason under its name.
struct VariationsMenu: View {
    let app: AppState
    let entry: Entry

    var body: some View {
        let reason = app.varyRefusal(entry)
        Menu {
            Button("Close to This One") { vary(.subtle) }
            Button("A Little Further") { vary(.strong) }
        } label: {
            Text("Variations")
            if let reason { Text(verbatim: reason) }
        }
        .disabled(reason != nil)
    }

    private func vary(_ amount: Variation.Amount) {
        Task { do { try await app.vary(entry, amount) } catch { app.say(error) } }
    }
}

/// **« Describe »**: the prompt that would make this image, written in the line. Only where a writer is installed; greyed, its reason
/// under its name.
struct DescribeButton: View {
    let app: AppState
    let act: () throws -> Void

    var body: some View {
        if app.hasWriter {
            let reason = WriterGesture.shared.refusal(app)?.problem.title
            Button {
                do { try act() } catch { app.problem = WriterRefusal(error).problem }
            } label: {
                Text("Describe")
                if let reason { Text(verbatim: reason) }
            }
            .disabled(reason != nil)
        }
    }
}

/// An image's context menu (the displayed image like the thumbnails). On one of several marked images,
/// what concerns files acts on all of them, as in the Finder.
struct MenuEntry: View {
    let app: AppState
    let entry: Entry

    var body: some View {
        let group = app.marked.count > 1 && app.marked.contains(entry.id) ? app.targets : [entry]
        if group.count > 1 {
            Button("Export \(group.count) Images…") { Task { await app.export(group) } }
            Button("Copy \(group.count) Images") { app.copyImages(group) }
            ShareLink("Share…", items: group.map(app.transferable), preview: { SharePreview($0.name) })
            Divider()
            StarButton(app: app, entries: group)
            Button("Remove \(group.count) Images from Gallery", role: .destructive) { app.delete(group) }
        } else {
            Button("Export…") { Task { await app.save(entry) } }
            if entry.movie?.sound != nil {
                Button("Export Sound…") { Task { await app.saveSound(entry) } }
            }
            Button("Copy Image") { app.copyImage(entry) }
            ShareLink("Share…", item: app.transferable(entry), preview: SharePreview(app.exportName(entry)))
            Divider()
            if entry.movie == nil {
                EnlargeMenu(app: app, entry: entry)
                refusable("Crop…", app.cropRefusal(entry)) { app.beginCrop(entry) }
            }
            EditButtons(app: app, entry: entry)
            VariationsMenu(app: app, entry: entry)
            refusable("Start From This Image", app.startRefusal) { app.startFrom(entry) }
            Button("Add to the Line") { LabModel.shared.send(entry) }
            if entry.movie == nil { DescribeButton(app: app) { try app.describe(entry) } }
            if app.offersOriginal(of: entry) { OriginalToggle(app: app) }
            Divider()
            StarButton(app: app, entries: [entry])
            Button("Remove from Gallery", role: .destructive) { app.delete(entry) }
        }
    }
}
