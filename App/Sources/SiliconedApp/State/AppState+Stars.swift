// **`AppState`: the stars** (issue 24) — the images of the session worth keeping an eye on, and the gallery showing them alone.
//
// - **In memory, as the images are**: a star says nothing outside the session, and is written in no file.
// - **What empties the gallery spares them** (« Clear Gallery… »); an image removed by name goes, starred or not, and has its star
//   again when ⌘Z brings it back: the star is held by the image's id.
// - **The filter is the gallery's**: the arrows, Select All and the lasso act on what it shows, never on an image out of sight. It ends
//   with the last star.

import SiliconedKit
import SwiftUI

extension AppState {
    func isStarred(_ entry: Entry) -> Bool { starred.contains(entry.id) }
    var hasStars: Bool { history.contains(where: isStarred) }
    /// The gallery shows the starred images alone.
    var filtersStars: Bool { starsOnly && hasStars }
    /// What « Clear Gallery… » takes out.
    var unstarred: [Entry] { history.filter { !isStarred($0) } }
    /// Whether an image is in the gallery as it is filtered.
    func isInSight(_ entry: Entry) -> Bool { !filtersStars || isStarred(entry) }

    /// **A star on all of `entries`**, or off them all when they all have one.
    func toggleStar(_ entries: [Entry]) { star(entries, on: !entries.allSatisfy(isStarred)) }

    func star(_ entries: [Entry], on: Bool) {
        let ids = entries.map(\.id)
        if on { starred.formUnion(ids) } else { starred.subtract(ids) }
        leaveOutOfSight()
    }

    func filterStars(_ on: Bool) {
        starsOnly = on && hasStars
        leaveOutOfSight()
    }

    /// Nothing out of sight stays chosen in the gallery: ⌫ would remove an image no one sees.
    private func leaveOutOfSight() {
        if !hasStars { starsOnly = false }
        guard filtersStars, galleryOpen else { return }
        let seen = marked.filter { id in history.contains { $0.id == id && isInSight($0) } }
        if seen != marked { marked = seen.count > 1 ? seen : [] }
        if !nothingChosen, let e = selectedEntry, !isInSight(e) { deselect() }
    }
}

/// **« Star »**, of one image or of several: the band's, the menus'.
struct StarButton: View {
    let app: AppState
    let entries: [Entry]

    var body: some View {
        let on = !entries.isEmpty && entries.allSatisfy(app.isStarred)
        Button { app.toggleStar(entries) } label: { Label(on ? "Remove Star" : "Star", systemImage: on ? "star.fill" : "star") }
            .disabled(entries.isEmpty)
    }
}
