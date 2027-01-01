import SiliconedKit
import SwiftUI

/// **A restorer in the Models sheet**: what it is on this disk, its installation offered with its license, its removal.
struct RestorerLine: View {
    let app: AppState
    let restorer: Restorer
    @State private var removing = false

    private var part: Library.Occupancy.RestorerPart? { app.occupancy?.restorers.first { $0.id == restorer.id } }

    var body: some View {
        row.id(restorer.id)
        if app.restorerOffer?.id == restorer.id { panel }
    }

    private var row: some View {
        let stack = part?.stack, bytes = part?.bytes ?? 0
        return HStack(alignment: .center, spacing: 12) {
            Image(systemName: stack != nil ? "checkmark.circle.fill" : "arrow.down.circle")
                .foregroundStyle(stack != nil ? Color.green : Palette.secondary).frame(width: 18)
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(verbatim: restorer.name).fontWeight(.medium)
                    if let stack {
                        Text(verbatim: StackChoice.name(stack)).font(.caption).foregroundStyle(Palette.secondary)
                            .padding(.horizontal, 5).padding(.vertical, 1)
                            .overlay(Capsule().strokeBorder(Palette.hairline))
                    }
                }
                Text(stack != nil ? String(localized: "Enlarges an image ×1, ×2 or ×4, adding detail · \(restorer.license.text)")
                                  : String(localized: "≈ \(Figures.disk(restorer.size(restorer.preselectedStack))) once installed · \(restorer.license.text)"))
                    .font(.caption).foregroundStyle(Palette.secondary)
            }
            Spacer()
            if bytes > 0 { Text(Figures.disk(bytes)).monospacedDigit().foregroundStyle(Palette.secondary) }
            if stack == nil {
                Button("Install…") { app.offerInstall(restorer) }
                    .help(String(localized: "Shows the license and the space it takes; nothing is downloaded before you accept"))
                    .unavailable(app.libraryRefusal
                                 ?? (app.restorerOffer?.id == restorer.id ? String(localized: "Its license and the space it takes are shown below.") : nil))
            } else {
                Menu {
                    ForEach(restorer.stacks.filter { $0 != stack }, id: \.self) { other in
                        Button("Switch to \(StackChoice.name(other))…") { app.offerInstall(restorer, stack: other) }
                    }
                    Button("Remove…", role: .destructive) { removing = true }
                } label: { Image(systemName: "ellipsis") }
                    .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
                    .help("More Actions")
                    .accessibilityLabel(Text("More Actions"))
                    .unavailable(app.libraryRefusal)
            }
        }
        .padding(.vertical, 2)
        .confirmationDialog(String(localized: "Uninstall \(restorer.name)?"), isPresented: $removing) {
            Button("Remove", role: .destructive) { app.uninstall(.restorer(restorer.id)) }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Its files are deleted, but those an installed model reads; installing it again downloads them again.")
        }
    }

    /// Before the first byte: the version, the license, the place on disk, then the user's answer.
    private var panel: some View {
        let chosen = app.restorerOffer?.stack ?? restorer.preselectedStack
        let plan = app.toolPlan(.restorer(restorer.id), stack: chosen)
        let short = plan?.fits ?? true ? nil : String(localized: "Not enough free space on this disk to install it.")
        return VStack(alignment: .leading, spacing: 12) {
            Picker("Version", selection: Binding(get: { chosen }, set: { app.restorerOffer?.stack = $0 })) {
                ForEach(restorer.stacks, id: \.self) { v in
                    let disk = Figures.disk(restorer.size(v))
                    Group {
                        if v == restorer.preselectedStack { Text("\(StackChoice.name(v)) · \(disk) on disk · recommended") }
                        else { Text("\(StackChoice.name(v)) · \(disk) on disk") }
                    }.tag(v)
                }
            }
            .pickerStyle(.radioGroup).tint(Palette.control).labelsHidden()
            Divider()
            VStack(alignment: .leading, spacing: 4) {
                Label { Text(verbatim: restorer.license.text).font(.headline) } icon: {
                    Image(systemName: "checkmark.seal.fill").foregroundStyle(.green)
                }
                Group {
                    Text("Commercial use is allowed, under the license’s terms.")
                    Text("Siliconed ships no weights: the model is downloaded from its publisher, under the publisher’s license.")
                }
                .font(.callout).foregroundStyle(Palette.secondary).fixedSize(horizontal: false, vertical: true)
                ForEach(restorer.licensePages, id: \.self) { url in
                    Button("Read the License: \(LicenseTerms.repository(url))") { NSWorkspace.shared.open(url) }
                        .buttonStyle(.chartLink).help(url.absoluteString)
                }
            }
            Divider()
            Label {
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(Figures.disk(plan?.toDownload ?? restorer.size(chosen))) to download")
                    if let free = app.occupancy?.free {
                        Text("\(Figures.disk(free)) free on this disk").font(.caption)
                            .foregroundStyle(short != nil ? Palette.failure : Palette.secondary)
                    }
                }
            } icon: { Image(systemName: "internaldrive") }
                .font(.callout)
            HStack {
                if let short { Text(verbatim: short).font(.caption).foregroundStyle(Palette.failure) }
                Spacer()
                Button("Cancel") { app.restorerOffer = nil }
                Button("Accept and Install") { app.acceptAndInstall(.restorer(restorer.id), stack: chosen) }
                    .buttonStyle(.prominent)
                    .unavailable(app.libraryRefusal ?? short)
            }
        }
        .padding(12)
        .background(RoundedRectangle(cornerRadius: Corner.tile).fill(Palette.live.opacity(0.07)))
    }
}
