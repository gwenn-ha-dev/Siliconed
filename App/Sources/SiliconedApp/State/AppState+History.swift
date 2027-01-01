// **`AppState`: the history and what leaves the app** — the chosen and marked images, their decodings,
// saving, exporting, copying, removing. The state itself is in `AppState.swift`.

import AppKit
import ImageIO
import SiliconedKit
import SwiftUI
import UniformTypeIdentifiers

extension AppState {
    // MARK: History and outputs

    var selectedEntry: Entry? {
        history.first { $0.id == selection } ?? history.first
    }

    /// What a command acts on: the image looked at, or the one chosen in the gallery — none, if none is, nor over a series' grid,
    /// which hides the image `selection` still names.
    /// Nor one the gallery's filter leaves out: ⌫ would remove an image no one sees.
    var chosenEntry: Entry? {
        guard galleryOpen else { return shownSeries != nil || blank ? nil : selectedEntry }
        return nothingChosen ? nil : selectedEntry.flatMap { isInSight($0) ? $0 : nil }
    }
    /// **What is chosen is out of sight**: the canvas follows a render, and `selection` still names the image under it; in the gallery
    /// no tile wears its edge — unless several are marked there. Nothing removes, stars, crops, exports,
    /// copies nor renders again an image that is not seen.
    var chosenUnseen: Bool { inProgress && followsRender && !(galleryOpen && marked.count > 1) }
    /// The `targets` that are seen: what Remove, the star, Copy and Export act on.
    var seenTargets: [Entry] { chosenUnseen ? [] : targets }
    /// **A new image enters the history** — rendered, enlarged, cropped, or come from the other Mac: inserted at `index`
    /// (newest first), saved when the setting asks (`saveIfAsked`), and shown when `shows` says so — chosen, nothing marked.
    /// Each caller says when its image takes the canvas: a render while the canvas follows the renders, an enlargement or a
    /// crop always (the gesture asked for it; never another Mac's gesture), the other Mac's newest while the canvas follows.
    /// Several images marked in the gallery are being chosen: one that comes changes nothing of it.
    func admit(_ entry: Entry, image: CGImage, at index: Int = 0, shows: Bool) {
        // What was begun from its render is begun from it.
        if entry.enlarged == nil, entry.cropped == nil { desk.rename(.render(entry.job), .image(entry.id)) }
        byItself {
            history.insert(entry, at: index)
            saveIfAsked(entry)
            guard shows, !(galleryOpen && !marked.isEmpty) else { return }
            selectedImage = (entry.id, image)
            blank = false
            selection = entry.id
            marked = []; anchor = entry.id
        }
    }

    /// **Images back in the history, each where its number belongs** — not where it was: others came or left since.
    /// One already there is not put twice.
    func putBack(_ entries: [Entry]) {
        for e in entries where !history.contains(where: { $0.id == e.id }) { history.insert(e, at: place(of: e.ordinal)) }
    }

    /// Where the image `ordinal` belongs: the history is newest first.
    func place(of ordinal: Int) -> Int { history.firstIndex { $0.ordinal < ordinal } ?? history.count }

    func loadCompared() {
        comparedLoad?.cancel()
        // Under the gallery nobody sees them: read as it closes, not at each image a lasso covers.
        guard !galleryOpen else { if !compared.isEmpty { compared = [] }; return }
        let entries = marked.count > 1 && marked.count <= Self.maxCompared ? targets : []
        guard !entries.isEmpty else { compared = []; return }
        let kept = Dictionary(compared.map { ($0.entry.id, $0.image) }, uniquingKeysWith: { a, _ in a })
        let marking = marked
        comparedLoad = Task { [weak self] in
            var loaded: [(entry: Entry, image: CGImage)] = []
            for e in entries {
                let image: CGImage? = if let k = kept[e.id] { k } else { await Entry.decoded(e.png).image }
                if let image { loaded.append((e, image)) }
            }
            guard let self, !Task.isCancelled, self.marked == marking else { return }
            self.compared = loaded
        }
    }

    /// The full-size image of the chosen entry, decoded once per choice.
    func loadSelectedImage() {
        defer { loadOriginal() }
        selectedLoad?.cancel()
        guard let e = selectedEntry else { selectedImage = nil; return }
        guard selectedImage?.id != e.id else { return }
        let id = e.id, png = e.png
        selectedLoad = Task { [weak self] in
            let image = await Entry.decoded(png).image
            guard let self, !Task.isCancelled, self.selectedEntry?.id == id else { return }
            self.selectedImage = image.map { (id, $0) }
        }
    }

    /// The chosen edit's image 1, decoded only while its curtain is asked for — up to 3072 px read.
    func loadOriginal() {
        originalLoad?.cancel()
        guard comparesOriginal, let e = selectedEntry, canCompareOriginal(e) else { original = nil; return }
        guard original?.id != e.id else { return }
        let id = e.id, reference = e.references.first, source = e.enlargedFrom, width = e.width, height = e.height
        originalLoad = Task { [weak self] in
            let image = await Task.detached(priority: .userInitiated) {
                Decoded(source.flatMap { SuperResolution.stretched($0, width: width, height: height) }
                        ?? reference?.displayed(width: width, height: height))
            }.value.image
            guard let self, !Task.isCancelled, self.selectedEntry?.id == id, self.comparesOriginal else { return }
            self.original = image.map { (id, $0) }
        }
    }

    /// A history image chosen by the user: during a render, the canvas leaves the render for it.
    func show(_ id: Entry.ID) {
        nothingChosen = false
        blank = false
        selection = id
        // The image already chosen, a series over it: `selection` does not change, the canvas leaves the grid all the same.
        shownSeries = nil
        marked = []
        anchor = id
        if inProgress { followsRender = false }
    }

    /// **A click on a thumbnail**, read with its modifiers as the Finder reads them: alone, it shows
    /// the image; with ⌘, it adds it to the marked ones or takes it out; with ⇧, it marks the run
    /// from the last plain click.
    func click(_ id: Entry.ID, modifiers: NSEvent.ModifierFlags) {
        if modifiers.contains(.shift), let a = anchor ?? selection {
            markRun(from: a, to: id)
        } else if modifiers.contains(.command) {
            var m = Set(targets.map(\.id))
            if m == [id] {
                deselect()
                return
            } else if m.contains(id) {
                m.remove(id)
                if selection == id, let other = history.first(where: { m.contains($0.id) }) { reveal(other.id) }
                // ⇧ then goes from an image still chosen: from the one just taken out, the run left out the one that wears the edge.
                anchor = selection
            } else {
                m.insert(id)
                reveal(id)
                anchor = id
            }
            marked = m.count > 1 ? m : []
        } else {
            show(id)
        }
    }

    /// Shows an image without touching what is marked.
    private func reveal(_ id: Entry.ID) {
        nothingChosen = false
        blank = false
        selection = id
        if inProgress { followsRender = false }
    }

    /// The run between two images, in the gallery's order.
    private func markRun(from a: Entry.ID, to b: Entry.ID) {
        guard let i = history.firstIndex(where: { $0.id == a }), let j = history.firstIndex(where: { $0.id == b }) else { return }
        let run = Set(history[min(i, j)...max(i, j)].filter(isInSight).map(\.id))
        marked = run.count > 1 ? run : []
        reveal(b)
    }

    /// ⌘A: every image, in the gallery — where several are chosen. Not over an image being cropped, which keeps the gallery closed.
    func markAll() {
        guard cropping == nil else { return }
        let seen = history.filter(isInSight)
        guard seen.count > 1 else { return }
        zoom(.gallery)
        nothingChosen = false
        marked = Set(seen.map(\.id))
        if !seen.contains(where: { $0.id == selection }) { selection = seen[0].id }
    }

    /// **A lasso drawn over the gallery**: what it covers is marked — added to what was (`kept`, ⌘ or ⇧ held as it
    /// began) —, the first of them in the gallery's order shown. Covering one image alone shows it.
    func lasso(_ covered: Set<Entry.ID>, kept: Set<Entry.ID>) {
        let all = covered.union(kept)
        guard let first = history.last(where: { all.contains($0.id) })?.id else { return }
        let m = all.count > 1 ? all : []
        if marked != m { marked = m }
        if selection != first || nothingChosen { reveal(first) }
        anchor = first
    }

    /// Why the marked images cannot be compared; `nil` when they can.
    var compareRefusal: String? {
        marked.count > 1 && marked.count <= Self.maxCompared ? nil : String(localized: "Select two to four images to compare them.")
    }
    /// Several images are on the canvas, and no recipe of one: the line leaves its place to what is said of them (`ComparisonBar`).
    var compares: Bool { marked.count > 1 && !galleryOpen && shownSeries == nil && renderShown == nil && !blank }
    /// **« Compare »**: the marked images beside each other on the canvas, or under the curtain.
    func compareMarked() {
        guard compareRefusal == nil else { return }
        shownSeries = nil
        blank = false
        if inProgress { followsRender = false }
        if galleryOpen { comparing = true; galleryOpen = false } else { loadCompared() }
    }

    /// Esc: back to the one image shown.
    func unmark() { marked = [] }
    /// The gallery: nothing chosen.
    func deselect() { marked = []; nothingChosen = true }

    /// **What the image commands act on**: the marked images, in the gallery's order — or the one shown.
    var targets: [Entry] {
        marked.count > 1 ? history.reversed().filter { marked.contains($0.id) } : chosenEntry.map { [$0] } ?? []
    }

    /// **The neighbouring image in the gallery**, open or not: −1 the one before, +1 the one after, in the order of time, as the arrow keys
    /// move; an image of a series is one like the others. Watching a render, it starts from the most recent image; over a series' grid, from
    /// its first or its last; with none chosen in the gallery, from the last chosen. With `extending` (⇧), the run from the anchor is marked.
    func chooseAdjacent(_ offset: Int, extending: Bool = false) {
        if let run = shownRun, !galleryOpen {
            let cells = cells(of: run).sorted { $0.key < $1.key }.map(\.value)
            if let e = offset > 0 ? cells.first : cells.last { show(e.id) }
            return
        }
        guard let e = selectedEntry, let i = history.firstIndex(where: { $0.id == e.id }) else { return }
        if inProgress, followsRender, !galleryOpen { show(history[0].id); return }
        if galleryOpen, nothingChosen { show(e.id); return }
        // The history is newest first. At the end of what is in sight, the arrow stays.
        let ahead = offset > 0 ? history[..<i].last(where: isInSight) : history[(i + 1)...].first(where: isInSight)
        let next = (ahead ?? e).id
        // A run is marked in the gallery only: over the canvas, nothing would show it.
        if extending, galleryOpen, let a = anchor { markRun(from: a, to: next) } else { show(next) }
    }

    /// Home, End: the oldest image, the most recent.
    func chooseEnd(oldest: Bool) {
        if let e = oldest ? history.last(where: isInSight) : history.first(where: isInSight) { show(e.id) }
    }

    /// **Images leave the history**, and the marks; the image shown, if it is one of them, passes to the nearest one left.
    /// Not a gesture of this window by itself: nothing to undo (`delete`).
    func takeOut(_ ids: Set<Entry.ID>) {
        guard let first = history.firstIndex(where: { ids.contains($0.id) }) else { return }
        let comparing = compares
        history.removeAll { ids.contains($0.id) }
        marked.subtract(ids)
        if let s = selection, ids.contains(s) {
            let near = history[first...].first(where: isInSight) ?? history[..<first].last(where: isInSight)
            selection = (near ?? (history.isEmpty ? nil : history[min(first, history.count - 1)]))?.id
        }
        // A comparison goes on between those left; of one left alone, that one is shown.
        if comparing, let first = history.last(where: { marked.contains($0.id) })?.id {
            if selection.map(marked.contains) != true { selection = first }
            if marked.count == 1 { marked = [] }
        }
        if let a = anchor, ids.contains(a) { anchor = selection }
        // The filter ends with the last star: kept, the next star given would hide all the rest.
        if !hasStars { starsOnly = false }
        // With none chosen, the newest is shown: it may be another now.
        loadSelectedImage()
    }

    func delete(_ entry: Entry) { delete([entry]) }

    /// **Removes images from the history** — undone by ⌘Z, each back at its place. The image shown
    /// passes to the nearest one left.
    func delete(_ entries: [Entry]) {
        // In a mirror the other Mac's history is the one: it removes, and says so (`removed`); ⌘Z asks the images back (`removeRemotely`).
        // An image it no longer has is this window's alone, removed here.
        var ids = Set(entries.map(\.id))
        if mirror != nil {
            let mine = history.filter { ids.contains($0.id) }
            removeRemotely(mine.filter { !$0.isHereAlone }.map(\.ordinal))
            ids = Set(mine.filter(\.isHereAlone).map(\.id))
        }
        let removed = history.filter { ids.contains($0.id) }
        guard !removed.isEmpty else { return }
        let comparing = compares
        takeOut(ids)
        if !comparing { marked = [] }
        anchor = selection
        guard let undoManager else { return }
        let removal = Removal(removed, from: self)
        removals.append(removal)
        undoManager.registerUndo(withTarget: removal) { $0.app?.undo($0) }
        undoManager.setActionName(removed.count == 1 ? String(localized: "Remove Image")
                                                      : String(localized: "Remove \(removed.count) Images"))
        var held = removals.reduce(0) { $0 + $1.bytes }
        while held > Self.mostRemovedBytes, removals.count > 1 {
            let oldest = removals.removeFirst()
            held -= oldest.bytes
            undoManager.removeAllActions(withTarget: oldest)
        }
    }

    /// **What ⌘Z keeps of the images removed**, about a hundred of 1024² with their thumbnails: past it the oldest removals are no longer
    /// undone, their images gone. The last one always is, whatever it weighs.
    static let mostRemovedBytes = 256 << 20

    private func undo(_ removal: Removal) {
        let removed = removal.entries
        removals.removeAll { $0 === removal }
        putBack(removed)
        // What comes back is seen, and marked: not behind the filter.
        if !removed.allSatisfy(isInSight) { starsOnly = false }
        show(removed[0].id)
        marked = removed.count > 1 && galleryOpen ? Set(removed.map(\.id)) : []
        undoManager?.registerUndo(withTarget: self) { $0.delete(removed) }
    }

    /// No removal is undone any more: the window leaves this state, or their Mac was started again.
    func forgetRemovals() {
        for removal in removals { undoManager?.removeAllActions(withTarget: removal) }
        removals = []
    }

    /// Everything without a star, after a confirmation that says how many were never saved.
    func clearHistory() {
        let gone = unstarred
        guard !gone.isEmpty else { return }
        let n = gone.filter { !saved.contains($0.id) }.count
        // Everything saved, and ⌘Z brings it back: nothing to confirm.
        if n == 0 { delete(gone); return }
        let alert = NSAlert()
        alert.messageText = String(localized: "Clear the gallery?")
        alert.informativeText = String(localized: "\(n) of these images were never saved. You can undo this with ⌘Z until many more images are removed.")
            + (hasStars ? " " + String(localized: "The starred images stay.") : "")
        alert.addButton(withTitle: String(localized: "Clear Gallery"))
        alert.addButton(withTitle: String(localized: "Cancel"))
        alert.buttons[0].hasDestructiveAction = true
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        delete(gone)
    }

    /// **A video's sound alone**: a WAV of the render's float samples (`Movie.Sound.wav`), or an M4A made from it. `true` once written.
    @discardableResult
    func saveSound(_ entry: Entry) async -> Bool {
        guard entry.movie?.sound != nil else { return false }
        let panel = NSSavePanel()
        let (accessory, kind) = Self.formatAccessory(["WAV", "M4A"], selected: 0,
            says: String(localized: "WAV keeps the sound as the render made it. M4A, the MP4 of a sound alone, is far smaller."))
        FormatFollower.attach(panel, to: kind, kinds: [(.wav, "wav"), (.mpeg4Audio, "m4a")])
        panel.nameFieldStringValue = exportName(entry) + ".wav"
        panel.canCreateDirectories = true
        panel.accessoryView = accessory
        guard await panel.asked(), let url = panel.url else { return false }
        do { try await writeSound(entry, to: url) } catch { problem = Problem(error); return false }
        flash(String(localized: "Saved: \(url.lastPathComponent)"))
        return true
    }

    /// Save: in the format last used (PNG the first time — it carries the prompt, the seed, the model),
    /// JPEG or HEIC from the panel's pop-up. JPEG and HEIC carry no metadata: they are plain pictures. `true` once written.
    @discardableResult
    func save(_ entry: Entry) async -> Bool {
        let panel = NSSavePanel()
        let base = exportName(entry)
        // A video: in the format it was rendered in, copied as it is, or in another made from it (`Movie.File.converted`).
        if let movie = entry.movie {
            let formats = Movie.Format.allCases
            let (accessory, kind) = Self.formatAccessory(formats.map(\.label), selected: formats.firstIndex(of: movie.format) ?? 0,
                says: String(localized: "Rendered in \(movie.format.label): that one is copied as it is, the others are made from it."))
            FormatFollower.attach(panel, to: kind, kinds: formats.map { ($0.type, $0.fileExtension) })
            panel.nameFieldStringValue = base + "." + entry.fileExtension
            panel.canCreateDirectories = true
            panel.accessoryView = accessory
            guard await panel.asked(), let url = panel.url else { return false }
            let format = formats[max(kind.indexOfSelectedItem, 0)]
            if format != movie.format { flash(String(localized: "Converting to \(format.label)…"), long: true) }
            do { try await write(entry, to: url, movie: format) } catch { problem = Problem(error); return false }
            flash(String(localized: "Saved: \(url.lastPathComponent)"))
            return true
        }
        panel.nameFieldStringValue = base + "." + exportFormat.fileExtension
        panel.canCreateDirectories = true
        let (accessory, kind) = Self.formatAccessory(selected: exportFormat)
        FormatFollower.attach(panel, to: kind, kinds: ExportFormat.allCases.map { ($0.type, $0.fileExtension) })
        panel.accessoryView = accessory
        guard await panel.asked(), let url = panel.url else { return false }
        exportFormat = ExportFormat(extension: url.pathExtension) ?? exportFormat
        if let failed = await written([entry], as: ExportFormat(extension: url.pathExtension) ?? .png, at: { _, _ in url }) {
            problem = Problem(failed)
            return false
        }
        flash(String(localized: "Saved: \(url.lastPathComponent)"))
        return true
    }

    /// The panel's « Format: » pop-up, set on `selected`, and the line that says what each keeps.
    static func formatAccessory(selected: ExportFormat) -> (NSView, NSPopUpButton) {
        formatAccessory(ExportFormat.allCases.map(\.label), selected: ExportFormat.allCases.firstIndex(of: selected) ?? 0,
                        says: String(localized: "PNG keeps the prompt, seed and model. JPEG and HEIC are plain pictures, with no metadata."))
    }

    private static func formatAccessory(_ titles: [String], selected: Int, says: String) -> (NSView, NSPopUpButton) {
        let kind = NSPopUpButton(frame: .zero, pullsDown: false)
        kind.addItems(withTitles: titles)
        kind.selectItem(at: selected)
        let label = NSTextField(labelWithString: String(localized: "Format:"))
        let row = NSStackView(views: [label, kind])
        let caption = NSTextField(wrappingLabelWithString: says)
        caption.font = .systemFont(ofSize: NSFont.smallSystemFontSize)
        caption.textColor = Palette.secondaryInk
        caption.preferredMaxLayoutWidth = 300
        let column = NSStackView(views: [row, caption])
        column.orientation = .vertical
        column.alignment = .leading
        column.spacing = 6
        column.edgeInsets = NSEdgeInsets(top: 10, left: 16, bottom: 10, right: 16)
        column.setAccessibilityLabel(String(localized: "Format:"))
        return (column, kind)
    }

    /// **Export**: one image is « Save As »; several go into a chosen folder, each under its own name
    /// (`exportName`), as PNG, JPEG or HEIC — `true` once written.
    @discardableResult
    func export(_ entries: [Entry]) async -> Bool {
        guard !entries.isEmpty else { return false }
        if entries.count == 1 { return await save(entries[0]) }
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.prompt = String(localized: "Export")
        panel.message = String(localized: "Export \(entries.count) images to a folder.")
        let (accessory, kind) = Self.formatAccessory(selected: exportFormat)
        panel.accessoryView = accessory
        panel.isAccessoryViewDisclosed = true
        guard await panel.asked(), let folder = panel.url else { return false }
        exportFormat = ExportFormat.allCases[max(kind.indexOfSelectedItem, 0)]
        let ext = exportFormat.fileExtension
        if let failed = await written(entries, as: exportFormat, at: { Self.freeURL(in: folder, base: $0, ext: $1 ?? ext) }) {
            problem = Problem(failed)
            return false
        }
        flash(String(localized: "\(entries.count) images exported to \(folder.lastPathComponent)"))
        return true
    }

    /// **An image's file name**: the model, its LoRAs, the steps and the guidance if they are not the model's, the
    /// format, the seed — two different settings never share a name (`silicontrol save` writes the same). Bounded under
    /// the file system's 255 bytes (`FileName`): the LoRAs that do not fit are summed up.
    func exportName(_ e: Entry) -> String {
        let r = e.settings
        let modelSteps = cards.first { $0.id == r.identifier }?.defaultSteps
        let modelGuidance = model(r.identifier)?.chain.denoising.defaultGuidance
        return FileName.stem(
            model: r.identifier.replacingOccurrences(of: "/", with: "-"),
            loras: r.loras.map { "lora-" + RemoteControl.shortName($0.path) + ($0.strength == 1 ? "" : String(format: "@%.2f", $0.strength)) },
            tail: (r.steps != modelSteps ? ["p\(r.steps)"] : [])
                + (r.guidance != modelGuidance ? r.guidance.map { ["g" + String(format: "%g", $0)] } ?? [] : [])
                + (r.editing ? ["edit"] : [])
                + ["\(e.width)x\(e.height)", "\(e.seed)"]
                // A variation is another image of the same seed: `v<seed>x<strength in hundredths>`, in
                // order — the CLI's name for it.
                + r.variations.map { "v\($0.seed)x\(Int(($0.strength * 100).rounded()))" })
    }

    /// `base.png` in the folder, or `base-2.png`, `base-3.png`… never over an existing file.
    nonisolated static func freeURL(in folder: URL, base: String, ext: String) -> URL {
        var url = folder.appendingPathComponent("\(base).\(ext)")
        var k = 2
        while FileManager.default.fileExists(atPath: url.path) {
            url = folder.appendingPathComponent("\(base)-\(k).\(ext)")
            k += 1
        }
        return url
    }

    /// **A video in `movie`'s format**, converted off the main thread when it is not its own; an image as `write(_:to:)` does.
    @discardableResult
    func write(_ entry: Entry, to url: URL, movie format: Movie.Format) async throws -> URL {
        guard let movie = entry.movie, movie.format != format else { return try write(entry, to: url) }
        var other = entry
        other.movie = try await Task.detached(priority: .userInitiated) { try await movie.converted(to: format) }.value
        return try write(other, to: url)
    }

    /// A video's sound to a `.wav`, or to an `.m4a` made from it.
    func writeSound(_ entry: Entry, to url: URL) async throws {
        guard url.pathExtension.lowercased() == "m4a" else { try write(entry, to: url); return }
        guard let wav = entry.movie?.sound else { throw EngineError.videoWriteFailed(file: url.path) }
        try await Task.detached(priority: .userInitiated) { [writeFile] in
            // Not known until it is made, from a file of its own.
            var bytes: Int?
            do {
                guard let sound = Movie.Sound(wav: wav) else { throw EngineError.videoWriteFailed(file: url.path) }
                let file = try sound.m4a()
                bytes = file.count
                try writeFile(file, url, .atomic)
            } catch { throw EngineError.unwritten(error, bytes: bytes, else: .videoWriteFailed(file: url.path)) }
        }.value
    }

    /// Writes an image as its extension says (`ExportFormat.file`), and counts it as saved — one image, for the remote control
    /// and the panel. The file written: a video leaves as its movie, `url` with its codec's extension (`Entry.fileExtension`)
    /// whatever it was given, or as its sound alone to a `.wav` (`Movie.File.sound`).
    @discardableResult
    func write(_ entry: Entry, to url: URL) throws -> URL {
        if let movie = entry.movie {
            if url.pathExtension.lowercased() == "wav" {
                guard let sound = movie.sound else { throw EngineError.videoWriteFailed(file: url.path) }
                do { try writeFile(sound, url, .atomic) } catch { throw EngineError.unwritten(error, bytes: sound.count, else: .videoWriteFailed(file: url.path)) }
                return url
            }
            let ext = entry.fileExtension
            let url = url.pathExtension == ext ? url : url.deletingPathExtension().appendingPathExtension(ext)
            do { try writeFile(movie.data, url, .atomic) } catch { throw EngineError.unwritten(error, bytes: movie.data.count, else: .videoWriteFailed(file: url.path)) }
            saved.insert(entry.id)
            return url
        }
        guard let data = (ExportFormat(extension: url.pathExtension) ?? .png).file(entry.png) else {
            throw EngineError.imageWriteFailed(file: url.path)
        }
        try PNG.write(data, to: url.path, by: writeFile)
        saved.insert(entry.id)
        return url
    }

    /// **Images written off the main thread**: JPEG and HEIC decode and encode each one again, seconds for a lot. Each file
    /// takes its place as it is written (`place`, given the export name and a video's extension, `mp4` or `mov`, sees those written
    /// before it); the images written count as saved. Why the writing stopped, if it did — the files before are written.
    func written(_ entries: [Entry], as format: ExportFormat,
                 at place: @escaping @Sendable (String, String?) -> URL) async -> EngineError? {
        let items = entries.map { (id: $0.id, png: $0.png, movie: $0.movie?.data, ext: $0.fileExtension, base: exportName($0)) }
        let (done, failed) = await Task.detached(priority: .userInitiated) { [writeFile] () -> ([Entry.ID], EngineError?) in
            var done: [Entry.ID] = []
            for item in items {
                if let movie = item.movie {
                    // A video of the lot leaves as its movie, beside the images.
                    let url = place(item.base, item.ext)
                    do { try writeFile(movie, url, .withoutOverwriting) } catch {
                        return (done, .unwritten(error, bytes: movie.count, else: .videoWriteFailed(file: url.path)))
                    }
                    done.append(item.id)
                    continue
                }
                let url = place(item.base, nil)
                guard let data = format.file(item.png) else { return (done, .imageWriteFailed(file: url.path)) }
                do throws(EngineError) { try PNG.write(data, to: url.path, by: writeFile) } catch { return (done, error) }
                done.append(item.id)
            }
            return (done, nil)
        }.value
        saved.formUnion(done)
        return failed
    }

    func copyImage(_ entry: Entry) { copyImages([entry]) }

    /// One pasteboard item per image (PNG): pasted into Finder, Photos or a message, each arrives.
    func copyImages(_ entries: [Entry]) {
        guard !entries.isEmpty else { return }
        let pasteboard = NSPasteboard.general
        // On this Mac only: the shared clipboard would hand them to every device of the account.
        pasteboard.prepareForNewContents(with: .currentHostOnly)
        pasteboard.writeObjects(entries.map { e in
            let item = NSPasteboardItem()
            if let movie = e.movie { item.setData(movie.data, forType: NSPasteboard.PasteboardType(e.fileType.identifier)) }
            else { item.setData(e.png, forType: .png) }
            return item
        })
        flash(entries.count == 1 ? String(localized: "Image copied") : String(localized: "\(entries.count) images copied"))
    }

    /// What a drag out of the gallery or the canvas carries, and what Share sends: the PNG, under its
    /// export name. Nothing is written before the drop: the receiver writes it.
    func transferable(_ e: Entry) -> PNGImage {
        PNGImage(data: e.file, name: exportName(e) + "." + e.fileExtension, type: e.fileType)
    }

    /// The `silicontrol` command that redoes what « Generate » would — the equivalent of Draw Things Headless's "Copy as
    /// curl", for the `silicontrol` command shipped in the bundle: `add`, or `grid` when something varies (the series' two
    /// axes as `--x` and `--y`). The LoRAs switched on go by the name `Library.lora` matches; the edit's images as `--ref` and
    /// the starting image as `--image`, by their file or their `i` name while they are in the history. What has no command
    /// form (an image that is neither, the variations, a third thing varying) is said in a comment, never left out silently.
    func command() -> String {
        func quotes(_ s: String) -> String { "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'" }
        func word(_ image: ReferenceImage) -> String? {
            if case .file(let url) = image.source { return quotes(url.path) }
            if let o = image.ordinal, history.contains(where: { $0.ordinal == o }) { return "i\(o)" }
            return nil
        }
        let layout = seriesLayout
        let stack = activeLoRAs
        let names = stack.map { RemoteControl.shortName($0.path) }
        var notes: [String] = []
        func axis(_ k: SeriesKey) -> String? { gridAxis(k).map { GridWords.command($0, loras: names) } }
        let axes = layout.axes.compactMap(axis)
        var pieces = ["silicontrol", axes.isEmpty ? "add" : "grid"]
        for (flag, a) in zip(["--x", "--y"], axes) { pieces += [flag, quotes(a)] }
        for a in layout.excess.compactMap(axis) { notes.append(String(localized: "\(a) varies too: a grid takes two axes")) }
        pieces += ["--model", identifier]
        for (l, name) in zip(stack, names) { pieces += ["--lora", quotes("\(name):\(String(format: "%.2f", l.strength))")] }
        if steps != recipeSteps { pieces += ["--steps", "\(steps)"] }
        if let g = guidance, g != recipeGuidance { pieces += ["--guidance", String(format: "%g", g)] }
        if effectiveVideoFormat != .hevc { pieces += ["--video-format", effectiveVideoFormat.rawValue] }
        if let l = effectiveVideoLength { pieces += ["--seconds", "\(l.seconds)"] }
        if effectiveSolver != .euler { pieces += ["--solver", effectiveSolver.rawValue] }
        for (n, reference) in renderReferences.enumerated() {
            if let w = word(reference) { pieces += ["--ref", w] } else {
                notes.append(String(localized: "image \(n + 1) has no file: save it, then --ref FILE"))
            }
        }
        if usedStart != nil, let start = inputs.first(where: { $0.role == .start })?.shown {
            if let w = word(start) { pieces += ["--image", w] } else {
                notes.append(String(localized: "the starting image has no file: save it, then --image FILE"))
            }
            if !holdsStart { pieces += ["--strength", String(format: "%.2f", startStrength)] }
        }
        if usedEnd != nil, let end = inputs.first(where: { $0.role == .end })?.shown {
            if let w = word(end) { pieces += ["--last-image", w] } else {
                notes.append(String(localized: "the last image has no file: save it, then --last-image FILE"))
            }
        }
        if seedChoice == .same, !variations.isEmpty {
            notes.append(String(localized: "the variations have no option: save the image, then silicontrol again FILE.png"))
        }
        pieces.append(previews ? "--preview" : "--no-preview")
        let format = outputFormat
        pieces += [quotes(prompt), "\(format.width)x\(format.height)",
                     "\(seedChoice != .random ? seed : (selectedEntry?.seed ?? seed))"]
        // The app's own library needs no mention; another one is the app's environment.
        let root = library.local.path == Library.standard.root.path ? ""
            : "SILICONED_ROOT=" + quotes(library.local.path) + " "
        return root + pieces.joined(separator: " ") + notes.map { "\n# \($0)" }.joined()
    }

    func copyCommand() {
        // It holds the prompt: on this Mac only, and not for a clipboard manager to keep (nspasteboard.org).
        let item = NSPasteboardItem()
        item.setString(command(), forType: .string)
        item.setData(Data(), forType: NSPasteboard.PasteboardType("org.nspasteboard.ConcealedType"))
        NSPasteboard.general.prepareForNewContents(with: .currentHostOnly)
        NSPasteboard.general.writeObjects([item])
        flash(String(localized: "Command copied"))
    }

    /// Read out by VoiceOver.
    func announce(_ message: String) {
        guard let element = NSApp?.mainWindow ?? NSApp?.keyWindow else { return }
        NSAccessibility.post(element: element, notification: .announcementRequested,
                             userInfo: [.announcement: message, .priority: NSAccessibilityPriorityLevel.high.rawValue])
    }

    /// A transient confirmation ("Image copied") that clears by itself.
    /// `offering`: a button beside it; it then stays long enough to be read and reached.
    /// `long`: a message of several sentences stays as long.
    func flash(_ message: String, offering offer: ToastOffer? = nil, long: Bool = false) {
        toast = message
        toastOffer = offer
        // A toast lasts two seconds and is not in the focus order.
        announce(message)
        toastTask?.cancel()
        toastTask = Task {
            try? await Task.sleep(for: .seconds(offer == nil && !long ? 2 : 10))
            guard !Task.isCancelled else { return }
            toast = nil
            toastOffer = nil
        }
    }
}

/// **Images removed that ⌘Z brings back**: the window's undo manager calls it, so that its step leaves the stack alone with it. The undo
/// manager does not hold its targets: `AppState.removals` does.
@MainActor final class Removal {
    weak var app: AppState?
    let entries: [Entry], bytes: Int
    init(_ entries: [Entry], from app: AppState) {
        (self.entries, self.app) = (entries, app)
        bytes = entries.reduce(0) { $0 + $1.weight }
    }
}

/// What a toast's « Use » does, and its help.
struct ToastOffer {
    let help: String
    let act: @MainActor () -> Void
}

/// **The three files an image leaves as.** PNG carries the generation metadata (`PNG.data`); JPEG and
/// HEIC are written without any, on purpose: a picture to post or to send says nothing of how it was made.
enum ExportFormat: String, CaseIterable {
    case png, jpeg, heic

    var label: String { self == .jpeg ? "JPEG" : rawValue.uppercased() }
    var fileExtension: String { self == .jpeg ? "jpg" : rawValue }
    var type: UTType { self == .png ? .png : self == .jpeg ? .jpeg : .heic }

    init?(extension ext: String) {
        switch ext.lowercased() {
        case "png": self = .png
        case "jpg", "jpeg": self = .jpeg
        case "heic", "heif": self = .heic
        default: return nil
        }
    }

    /// **The file an image leaves as**: the PNG itself, its metadata kept; JPEG at 0.9 and HEIC at 0.85, decoded and encoded
    /// again, plain pictures. `nil` when it cannot be encoded.
    func file(_ png: Data) -> Data? {
        if self == .png { return png }
        guard let cg = Entry.decode(png) else { return nil }
        return self == .jpeg ? NSBitmapImageRep(cgImage: cg).representation(using: .jpeg, properties: [.compressionFactor: 0.9])
            : Self.heic(cg, quality: 0.85)
    }

    /// The image as HEIC, tagged sRGB, with no metadata — `nil` if this Mac cannot encode it.
    private static func heic(_ image: CGImage, quality: Double) -> Data? {
        let output = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(output as CFMutableData, UTType.heic.identifier as CFString, 1, nil) else {
            return nil
        }
        CGImageDestinationAddImage(destination, image, [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        return CGImageDestinationFinalize(destination) ? output as Data : nil
    }
}

/// **Keeps a save panel's file name and type with its « Format: » pop-up**: choosing HEIC renames
/// `name.png` to `name.heic` and lets the panel accept only that.
@MainActor
final class FormatFollower: NSObject {
    private weak var panel: NSSavePanel?
    /// Each item's type and extension, in the pop-up's order.
    private var kinds: [(type: UTType, ext: String)] = []

    /// The pop-up holds its follower: both live as long as the panel's accessory. The panel takes the chosen item's type at once.
    static func attach(_ panel: NSSavePanel, to popup: NSPopUpButton, kinds: [(type: UTType, ext: String)]) {
        let follower = FormatFollower()
        follower.panel = panel
        follower.kinds = kinds
        panel.allowedContentTypes = [kinds[max(popup.indexOfSelectedItem, 0)].type]
        popup.target = follower
        popup.action = #selector(changed(_:))
        objc_setAssociatedObject(popup, &key, follower, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
    }

    private static nonisolated(unsafe) var key = 0

    @objc private func changed(_ popup: NSPopUpButton) {
        guard let panel else { return }
        let kind = kinds[max(popup.indexOfSelectedItem, 0)]
        panel.allowedContentTypes = [kind.type]
        panel.nameFieldStringValue = (panel.nameFieldStringValue as NSString).deletingPathExtension + "." + kind.ext
    }
}
