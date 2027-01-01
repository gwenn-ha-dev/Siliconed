// **A model's turbo LoRA, offered** (`TurboLoRA`): the card the line's LoRAs and the Models sheet share, and what the
// installation panel says of it.

import AppKit
import SiliconedKit
import SwiftUI

/// What it changes, then what it is — its size, its license, who made it, a link to its page — and « Download ». Shown until
/// the library holds it: it is then a LoRA of the model like another.
struct TurboOffer: View {
    let app: AppState
    let model: ModelCard
    let turbo: TurboLoRA

    var body: some View {
        HStack(alignment: .center, spacing: 8) {
            VStack(alignment: .leading, spacing: 2) {
                TurboWords(model: model, turbo: turbo).font(.callout.weight(.medium))
                TurboSource(model: model, turbo: turbo)
            }
            .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 4)
            Button("Download") { app.takeTurbo(model) }
                .controlSize(.small)
                .help("Downloads it and puts it in the stack with its steps. It is taken out like any other LoRA; the model itself doesn’t change.")
                .unavailable(app.libraryRefusal)
        }
        .padding(.horizontal, 8).padding(.vertical, 6)
        .background(RoundedRectangle(cornerRadius: Corner.control, style: .continuous).fill(Palette.well))
    }
}

/// « Turbo LoRA: 8 steps instead of 50 ».
struct TurboWords: View {
    let model: ModelCard
    let turbo: TurboLoRA
    var body: some View {
        let steps = String(turbo.recipe.steps), own = String(model.published.defaultSteps)
        Text("Turbo LoRA: \(steps) steps instead of \(own)")
    }
}

/// Its size, who made it, its license, and the pages where both are read.
struct TurboSource: View {
    let model: ModelCard
    let turbo: TurboLoRA
    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(verbatim: "\(Figures.disk(turbo.file.bytes)) · \(turbo.authors) · \(model.published.licenseName)")
                .foregroundStyle(Palette.secondary)
            ForEach(turbo.pages, id: \.self) { page in
                Button { NSWorkspace.shared.open(page) } label: { Text(verbatim: LicenseTerms.repository(page)) }
                    .buttonStyle(.chartLink).help(page.absoluteString)
            }
        }
        .font(.caption)
    }
}
