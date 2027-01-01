// The foot of a comparison, in the line's place: what changes, and which one to go on with.

import SiliconedKit
import SwiftUI

/// **Two images compared: what changes from one recipe to the other, and « Continue with This One » on each side** — the image alone
/// again, the line its recipe. Of three or four, the image itself is clicked.
struct ComparisonBar: View {
    let app: AppState

    var body: some View {
        let shown = app.targets
        HStack(spacing: 12) {
            if shown.count == 2 {
                keep(shown[0])
                said(RecipeChange.sentence(RecipeChange.between(shown[0], shown[1], loraName: app.loraName)))
                keep(shown[1])
            } else {
                said(String(localized: "Click the image to continue with."))
            }
        }
        .frame(maxWidth: .infinity)
    }

    private func said(_ words: String) -> some View {
        Text(verbatim: words).lineLimit(3).multilineTextAlignment(.center).textSelection(.enabled)
            .padding(.horizontal, 18).padding(.vertical, 10)
            .lineGlass(RoundedRectangle(cornerRadius: Corner.glass, style: .continuous))
            .frame(maxWidth: 560)
            .frame(maxWidth: .infinity)
    }

    private func keep(_ entry: Entry) -> some View {
        Button("Continue with This One") { app.show(entry.id) }
            .buttonStyle(.plain)
            .padding(.horizontal, 16).padding(.vertical, 10)
            .contentShape(Capsule())
            .lineGlass(Capsule())
            .fixedSize()
            .help("This image alone, its recipe in the line (Esc goes back to one image too)")
            .accessibilityHint(Text(verbatim: entry.settings.prompt))
    }
}
