// **The window's other gestures, from the terminal** — the history's (`remove`, `undo`, `again`, `reuse`, `crop`), the series'
// (`sheet`, `remove g2`, `reuse g2`) and the models' (`uninstall`, `install stop`). Each calls the function the button or the menu
// item calls (`AppState.delete`, the window's `UndoManager`, `redo`, `restoreSettings(fromPNG:)`, `writeSheet`, `removeSeries`, `uninstall`,
// `remove`, `releaseLegacy`, `cancelLibraryJob`), with the guard the window puts on it: a gesture that is greyed out in the window is a refusal here, with the same
// sentence. The arguments are read in the library (`GestureOrder`), where the tests read them. Compute On and the library are in
// `RemoteControl+Place.swift`.
//
// What destroys something (`uninstall`, the files of version 0.21 included) acts only with `--yes`; without it, the answer says what would go and the room it frees.

import AppKit
import Foundation
import ScreenCaptureKit
import SiliconedKit

extension RemoteControl {
    /// The order, read — or the usage refusal the library's failure becomes.
    func order(_ command: String, _ arguments: [String]) throws -> GestureOrder {
        switch GestureOrder.parse(command, arguments) {
        case .success(let order): return order
        case .failure(.usage(let line)): throw Refusal("usage", line, help: "silicontrol help \(command)")
        case .failure(.unknownFlag(let flag)):
            // `lab text` takes a text, which may begin with `--`.
            let text = command == "lab" && arguments.first == "text"
            throw Self.unknownFlag(flag, text: text)
        case .failure(.flagWithoutValue(let flag)): throw Refusal("usage", String(localized: "\(flag) expects a value"))
        case .failure(.badValue(let what, let value)):
            switch what {
            case "grid": throw Refusal("usage", String(localized: "grid expected (g2), not \"\(value)\""), help: "silicontrol help contract")
            case "--strength":
                throw Refusal("usage", String(localized: "--strength expects a number above 0 and at most 1 (0.65 or 65%), not \"\(value)\""),
                              help: "silicontrol help start-image")
            case "image":
                throw Refusal("usage", String(localized: "an image of the line is its number (1, 2…), not \"\(value)\""),
                              help: "silicontrol lab")
            case "--box":
                throw Refusal("usage", String(localized: "--box expects x,y,width,height in pixels, not \"\(value)\""), help: "silicontrol help crop")
            case "--ratio":
                throw Refusal("usage", String(localized: "--ratio expects width:height, like 3:4, not \"\(value)\""), help: "silicontrol help crop")
            default:
                let words = GestureOrder.accepted(what).joined(separator: ", ")
                throw Refusal("usage", String(localized: "\"\(value)\" isn’t one of: \(words)"), help: "silicontrol help \(command)")
            }
        }
    }

    /// **Routes an order to the gesture it names.**
    func gesture(_ order: GestureOrder, cwd: String, _ c: Connection) async throws {
        switch order {
        case .remove(let names): finish(c, try removeImages(names))
        case .star(let names, let on):
            let entries = try images(names)
            app.star(entries, on: on)
            finish(c, ["ok": true, "starred": on, "images": entries.map(\.name)])
        case .filterStars(let only):
            guard !only || app.hasStars else { throw Refusal("refused", String(localized: "No image has a star.")) }
            app.filterStars(only)
            app.zoom(.gallery)
            finish(c, ["ok": true, "only_starred": app.filtersStars, "images": app.history.filter(app.isInSight).map(\.name)])
        case .removeSeries(let grid): finish(c, try removeSeries(grid))
        case .reuseSeries(let grid): finish(c, try reuseSeries(grid))
        case .undo(let redo): finish(c, try undo(redo: redo))
        case .again(let word): try await again(word, cwd: cwd, c)
        case .reuse(let word): finish(c, try reuse(word, cwd: cwd))
        case .crop(let image, let spec): try crop(image, spec, c)
        case .sheet(let grid, let path): try sheet(grid: grid, to: absolute(path, cwd), c)
        case .uninstall(let what, let confirmed): finish(c, try uninstall(what, confirmed: confirmed))
        case .macs(let action): finish(c, try macs(action))
        case .compute(let target): try compute(target, c)
        case .library(let action, let confirmed): try library(action, confirmed: confirmed, cwd: cwd, c)
        case .startImage(let action): finish(c, try startImage(action, cwd: cwd))
        case .lab(let action): try await lab(action, cwd: cwd, c)
        case .settings(let action): finish(c, try settings(action))
        case .bracket(let action): finish(c, try bracket(action))
        case .line(let part): finish(c, try line(part))
        case .zoom(let step): finish(c, zoom(step))
        case .preset(let action): finish(c, try preset(action, cwd: cwd))
        case .information(let shown): finish(c, try information(shown))
        case .compare(let names): finish(c, try compare(names))
        case .hand(let gesture, let held, let window): try hand(gesture, held: held, window: window, c)
        case .snapshot(let file, let window, let appearance): try snapshot(file, window: window, appearance: appearance, cwd: cwd, c)
        }
    }

    // MARK: - A knob's bubble, the rack's scroll

    /// **`bracket KNOB`**: a click on that knob's ± (or right-click › « Bracket… »), its bubble open beside it — refused where the
    /// window draws no ± that would open (no starting image, « Compare LoRAs » with nothing to
    /// compare, a LoRA not in the stack or switched off). **`bracket close`**: the bubble closed, its values left as they are.
    func bracket(_ action: GestureOrder.BracketAction) throws -> [String: Any] {
        let knob: GestureOrder.BracketKnob
        switch action {
        case .open(let k): knob = k
        case .values(let k, let values): return try bracket(k, values: values)
        case .close:
            app.bracketing = nil
            return ["ok": true, "bracketing": NSNull()]
        }
        let (key, name) = try seriesKey(knob)
        guard app.applies(key), app.canBracket(key) else { throw noBracket() }
        app.showLine()
        app.bracketing = key
        return ["ok": true, "bracketing": name]
    }

    /// **`line fold|unfold|<word>`**: the line's « All Settings » button and its words (`LineModel`): the panel of every setting
    /// shown, a word's bubble (its group in the panel, when shown), or both closed. **`line new`**: Image › New Image; **`line resume`**: the tile of the one begun; **`line back`**:
    /// « Back to Its Recipe ».
    func line(_ part: GestureOrder.LinePart) throws -> [String: Any] {
        let line = LineModel.shared
        app.showLine()
        switch part {
        case .fold: line.close(); line.detached = false
        case .unfold: line.detached = true
        case .write: line.write(app)
        case .new: app.newImage(); line.write(app)
        case .resume: app.resumeImage(); line.write(app)
        case .back:
            guard app.desk.showsBegun else { throw Refusal("refused", String(localized: "no new image is begun in the line")) }
            app.backToRecipe()
        case .word(let word): line.choose(word)
        }
        return ["ok": true, "line": lineJSON()]
    }

    /// **What the line holds and whose it is**: the recipe of what is shown, or the new image begun (`from`: what it was begun from).
    func lineJSON() -> [String: Any] {
        let line = LineModel.shared, state = app.lineState
        func name(_ place: CanvasPlace) -> Any {
            switch place {
            case .nothing: NSNull()
            case .image(let id): app.history.first { $0.id == id }?.name as Any? ?? NSNull()
            case .render(let job): "t\(job)"
            case .series(let grid): "g\(grid)"
            }
        }
        return ["shown": !line.isOut(app) && !app.componentsAway && !app.galleryOpen && !app.compares, "unfolded": line.detached,
                "open": (line.open ?? line.pointed)?.rawValue as Any? ?? NSNull(),
                "recipe_of": state.begunFrom == nil ? name(state.place) : NSNull(), "new_image": state.begunFrom != nil,
                "from": state.begunFrom.map(name) ?? NSNull(), "waiting": state.waits,
                "updates": app.amended?.name as Any? ?? NSNull()]
    }

    /// **`zoom in|out|fit|gallery`**: View › Zoom In, Zoom Out, Zoom to Fit, Window › Gallery (`AppState.zoom`). Where the menu item is greyed, nothing
    /// changes and the answer says what is shown, as it stands.
    func zoom(_ step: GestureOrder.ZoomStep) -> [String: Any] {
        app.zoom(step)
        if app.galleryOpen { return ["ok": true, "gallery": app.history.count] }
        if let g = app.shownSeries {
            return ["ok": true, "grid": "g\(g)", "cell": Response.number(Double(app.exploreCellSide)), "fits": !app.canZoomToFit]
        }
        return ["ok": true, "image": app.selectedEntry.map { "i\($0.ordinal)" } ?? NSNull(), "zoom": Response.number(Double(app.zoom)),
                "fits": app.zoom == 1]
    }

    /// **`preset …`**: the presets, chosen in the model's menu and managed at the head of the settings' panel (`AppState+Presets`).
    func preset(_ action: GestureOrder.PresetAction, cwd: String) throws -> [String: Any] {
        if let reason = app.presetRefusal { throw Refusal("refused", reason) }
        func named(_ word: String) throws -> Preset {
            guard let p = app.presets.named(word) else {
                throw Refusal("preset", String(localized: "no preset named \"\(word)\""), help: "silicontrol preset")
            }
            return p
        }
        func written() -> Refusal { Refusal("refused", app.toast ?? String(localized: "The presets couldn’t be written.")) }
        func said(_ p: Preset) -> [String: Any] {
            ["name": p.name, "model": p.model, "ready": app.readySet.contains(p.model), "steps": p.settings.steps, "solver": p.settings.solver.rawValue,
             "guidance": p.settings.guidance.map { Response.number($0, 2) } ?? NSNull(), "width": p.settings.width, "height": p.settings.height,
             "loras": p.settings.loras.map { ["file": $0.file, "strength": Response.number($0.strength, 2), "on": $0.on] as [String: Any] }]
        }
        switch action {
        case .list: break
        case .save(let name):
            guard Preset.name(name) != nil else { throw Refusal("usage", GestureOrder.usage("preset"), help: "silicontrol help preset") }
            guard app.savePreset(name) != nil else { throw written() }
        case .use(let name):
            let p = try named(name)
            guard app.use(p) else { throw Refusal("refused", String(localized: "\(app.modelName(p.model)) isn’t installed")) }
        case .remove(let name): guard app.remove(try named(name)) else { throw written() }
        case .rename(let name, let new):
            let p = try named(name)
            if let there = Preset.name(new).flatMap(app.presets.named), there != p { throw Refusal("refused", String(localized: "Another preset has this name.")) }
            guard app.rename(p, to: new) else { throw written() }
        case .export(let name, let path):
            let p = try named(name), file = absolute(path, cwd)
            do { try p.file().write(to: URL(fileURLWithPath: file), options: .atomic) } catch { throw Refusal("write", error.localizedDescription) }
            return ["ok": true, "file": file]
        case .take(let path):
            guard let p = app.importPreset(URL(fileURLWithPath: absolute(path, cwd))) else { throw Refusal("preset", String(localized: "Not a Siliconed preset.")) }
            return ["ok": true, "imported": said(p)]
        }
        return ["ok": true, "presets": app.presets.presets.map(said), "preset": app.preset?.name ?? NSNull(), "retouched": app.presetRetouched]
    }

    /// **`information on|off`**: Window › Information (`InformationPanel`).
    func information(_ shown: Bool) throws -> [String: Any] {
        guard app.hasInformation else { throw Refusal("refused", String(localized: "No image is shown.")) }
        app.show(information: shown)
        return ["ok": true, "information": app.showsInformation, "image": app.selectedEntry.map { "i\($0.ordinal)" } ?? NSNull()]
    }

    /// **`compare i7 i8 [i9 i10]`**: the gallery's « Compare » on these images (`compareMarked`); `off`, back to one, as Esc.
    func compare(_ names: [String]?) throws -> [String: Any] {
        guard let names else {
            app.unmark()
            return ["ok": true, "compared": [String](), "image": app.selectedEntry?.name ?? NSNull()]
        }
        let entries = try names.map { name in
            guard let e = image(name) else {
                throw Refusal("unknown_image", String(localized: "no image \"\(name)\" in the history"), help: "silicontrol history")
            }
            return e
        }
        app.lasso(Set(entries.map(\.id)), kept: [])
        if let reason = app.compareRefusal { throw Refusal("refused", reason) }
        app.componentsAway = false
        app.compareMarked()
        var o: [String: Any] = ["ok": true, "compared": app.targets.map(\.name)]
        if app.targets.count == 2 { o["changes"] = RecipeChange.between(app.targets[0], app.targets[1], loraName: app.loraName).map(json) }
        return o
    }

    /// What changes from one image to the other: the words of the bar under them (`ComparisonBar`), in English keys.
    private func json(_ change: RecipeChange) -> [String: Any] {
        func said(_ s: String) -> Any { s.isEmpty ? NSNull() : s }
        return ["what": change.what.rawValue, "from": said(change.from), "to": said(change.to)]
    }

    // MARK: - A window, as a picture

    private var shownWindows: [NSWindow] { NSApp.windows.filter { $0.isVisible && $0.contentView != nil } }

    /// The window a word of its title or its number among those shown names; the main one without a word.
    func shownWindow(_ word: String?) throws -> NSWindow {
        let shown = shownWindows
        let target = if let word {
            if let n = Int(word) { shown.indices.contains(n - 1) ? shown[n - 1] : nil }
            else { shown.first { $0.title.localizedCaseInsensitiveContains(word) } }
        } else { shown.first { $0.delegate === MainWindow.shared } }
        guard let target else {
            let names = shown.enumerated().map { "\($0 + 1): \($1.title.isEmpty ? "—" : $1.title)" }.joined(separator: ", ")
            throw Refusal("window", word.map { String(localized: "no window \"\($0)\" is shown") } ?? String(localized: "the main window is not shown"),
                          help: names.isEmpty ? nil : names)
        }
        return target
    }

    /// **`snapshot FILE.png`**: one of the app's windows into a PNG — its frame, title bar and toolbar included —, at the screen's
    /// scale: as the window server composes it when Siliconed may record the screen (`windowServerPicture`), else drawn by the
    /// app itself, which asks no permission and works from a session that has no display (ssh) — refused when that drawing
    /// comes out empty, as SwiftUI's own layers leave the main window. The main
    /// window unless `--window` names another by a word of its title or by its number in `windows`, the list every answer
    /// carries (a sheet, a popover and a bubble are windows too, untitled: by number). `--appearance light|dark` draws it in
    /// that appearance, whatever the system's, and puts the window's own back. In the app's drawing, glass and materials come
    /// as their plain fill. Each listed window carries its `id`, the window server's number, which `screencapture -l` takes.
    func snapshot(_ file: String, window word: String?, appearance: GestureOrder.SnapshotAppearance?, cwd: String, _ c: Connection) throws {
        let shown = shownWindows
        let main = shown.first { $0.delegate === MainWindow.shared }
        let listed: [[String: Any]] = shown.enumerated().map { n, w in
            ["n": n + 1, "title": w.title, "width": Int(w.frame.width), "height": Int(w.frame.height), "main": w === main,
             "id": w.windowNumber]
        }
        let target = try shownWindow(word)
        guard let view = target.contentView?.superview ?? target.contentView else { return }
        var path = absolute(file, cwd)
        if !path.lowercased().hasSuffix(".png") { path += ".png" }
        let own = target.appearance
        if let appearance { target.appearance = NSAppearance(named: appearance == .dark ? .darkAqua : .aqua) }
        Task {
            // The views take the appearance at their next drawing: SwiftUI's, a turn of the run loop later.
            if appearance != nil { try? await Task.sleep(for: .milliseconds(400)) }
            defer { if appearance != nil { target.appearance = own } }
            view.layoutSubtreeIfNeeded()
            let bitmap: NSBitmapImageRep, source: String
            if let shot = await Self.windowServerPicture(target) {
                (bitmap, source) = (shot, "window_server")
            } else {
                guard let drawn = view.bitmapImageRepForCachingDisplay(in: view.bounds) else {
                    finish(c, Response.failure("snapshot", String(localized: "the window could not be drawn")))
                    return
                }
                view.cacheDisplay(in: view.bounds, to: drawn)
                // SwiftUI draws the main window in layers of its own, which no view draws: the app's drawing then holds
                // the title bar's buttons over nothing. Refused, never answered `ok` with an empty picture.
                guard !Self.blank(drawn, below: target.frame.height - target.contentLayoutRect.height, of: view.bounds.height) else {
                    // With the windows and their numbers, what a capture by the window server takes.
                    let refusal = Response.failure("snapshot", String(localized: "this window draws in layers the app can’t read back"),
                                                   help: String(localized: "give Siliconed Screen Recording (System Settings › Privacy & Security), or: screencapture -l \(String(target.windowNumber)) FILE.png"))
                    finish(c, refusal.merging(["window": target.title, "windows": listed]) { a, _ in a })
                    return
                }
                (bitmap, source) = (drawn, "app")
            }
            guard let png = bitmap.representation(using: .png, properties: [:]) else {
                finish(c, Response.failure("snapshot", String(localized: "the window could not be drawn")))
                return
            }
            do {
                try png.write(to: URL(fileURLWithPath: path), options: .atomic)
            } catch {
                finish(c, Response.failure("write", Self.said(error)))
                return
            }
            finish(c, ["ok": true, "path": path, "window": target.title, "pixels": [bitmap.pixelsWide, bitmap.pixelsHigh],
                       "appearance": appearance?.rawValue ?? NSNull(), "source": source, "windows": listed])
        }
    }

    /// **The window as the window server composes it** — glass, materials and all, even behind another window —, when this
    /// Mac lets Siliconed record the screen; `nil` otherwise. Never asked for: the permission is the user's to give.
    private static func windowServerPicture(_ window: NSWindow) async -> NSBitmapImageRep? {
        guard CGPreflightScreenCaptureAccess(),
              let content = try? await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false),
              let shown = content.windows.first(where: { $0.windowID == CGWindowID(window.windowNumber) }) else { return nil }
        let filter = SCContentFilter(desktopIndependentWindow: shown)
        let configuration = SCStreamConfiguration()
        configuration.width = Int(filter.contentRect.width * CGFloat(filter.pointPixelScale))
        configuration.height = Int(filter.contentRect.height * CGFloat(filter.pointPixelScale))
        configuration.showsCursor = false
        configuration.ignoreShadowsSingleWindow = true
        guard let image = try? await SCScreenshotManager.captureImage(contentFilter: filter, configuration: configuration) else { return nil }
        return NSBitmapImageRep(cgImage: image)
    }

    /// **Nothing drawn under the title bar**: every pixel of a grid over the window's content transparent. `bar` and `height`
    /// in points, the title bar's and the window's.
    private static func blank(_ bitmap: NSBitmapImageRep, below bar: CGFloat, of height: CGFloat) -> Bool {
        let top = Int(CGFloat(bitmap.pixelsHigh) * min(1, bar / max(1, height)))
        let steps = 48
        for j in 0..<steps {
            let y = top + (bitmap.pixelsHigh - top - 1) * j / (steps - 1)
            for i in 0..<steps {
                let x = (bitmap.pixelsWide - 1) * i / (steps - 1)
                if let color = bitmap.colorAt(x: x, y: y), color.alphaComponent > 0 { return false }
            }
        }
        return true
    }

    // MARK: - The history

    /// **`remove i7 [i8 …]`**: « Remove from History » — undone by `undo`, as ⌘Z undoes it.
    func removeImages(_ names: [String]) throws -> [String: Any] {
        let entries = try images(names)
        // The images only this window still holds are removed here, link or not.
        if !entries.allSatisfy(\.isHereAlone) { try requireLink() }
        app.delete(entries)
        return ["ok": true, "removed": entries.map(\.name), "history_images": app.history.count, "undo": undoState()]
    }

    /// The images named, each once.
    private func images(_ names: [String]) throws -> [Entry] {
        var entries: [Entry] = []
        for name in names {
            guard let e = image(name) else {
                throw Refusal("unknown_image", String(localized: "no image \"\(name)\" in the history"), help: "silicontrol history")
            }
            if !entries.contains(where: { $0.id == e.id }) { entries.append(e) }
        }
        return entries
    }

    /// The stack ⌘Z reaches: the field's rule while the cursor is in it (`PromptTextView.stack`); otherwise the window's — removals,
    /// crops, images replaced — and the text's own once the window's holds nothing.
    private func undoer(redo: Bool) -> UndoManager? {
        guard let prompt = PromptTextView.current else { return app.undoManager }
        if prompt.window?.firstResponder !== prompt, let m = app.undoManager, redo ? m.canRedo : m.canUndo { return m }
        return prompt.stack(redo: redo)
    }

    /// What ⌘Z and ⇧⌘Z would do now (`undoer`).
    func undoState() -> [String: Any] {
        let u = undoer(redo: false), r = undoer(redo: true)
        return ["can_undo": u?.canUndo ?? false, "action": u?.canUndo == true ? u?.undoActionName ?? "" : "",
                "can_redo": r?.canRedo ?? false, "redo_action": r?.canRedo == true ? r?.redoActionName ?? "" : ""]
    }

    /// **`undo [--redo]`**: Edit › Undo (⌘Z) or Redo (⇧⌘Z) — whatever the window would undo, nothing more.
    func undo(redo: Bool) throws -> [String: Any] {
        guard let m = undoer(redo: redo), redo ? m.canRedo : m.canUndo else {
            throw Refusal("nothing_to_undo", redo ? String(localized: "nothing to redo") : String(localized: "nothing to undo"),
                          help: "silicontrol help undo")
        }
        let name = redo ? m.redoActionName : m.undoActionName
        // The other Mac's step waits for the link; one of this Mac's does not need it.
        if (redo ? m.redoActionUserInfoValue(forKey: .otherMac) : m.undoActionUserInfoValue(forKey: .otherMac)) != nil { try requireLink() }
        if redo { m.redo() } else { m.undo() }
        return ["ok": true, "done": redo ? "redo" : "undo", "action": name, "history_images": app.history.count, "undo": undoState()]
    }

    /// An image of the history, or a Siliconed PNG on disk (`again` and `reuse` take both, as the window does: the image's menu, or a PNG dropped).
    private enum Source { case entry(Entry), file(URL) }

    private func source(_ word: String, cwd: String) throws -> Source {
        if word.first == "i", Int(word.dropFirst()) != nil {
            guard let e = image(word) else {
                throw Refusal("unknown_image", String(localized: "no image \"\(word)\" in the history"), help: "silicontrol history")
            }
            return .entry(e)
        }
        return .file(URL(fileURLWithPath: absolute(word, cwd)))
    }

    /// **`reuse i7`**: the image shown, and a new one begun after it with its recipe, nothing changed yet. **`reuse file.png`**: « Take
    /// This File’s Recipe » — what could not come back is said in `notes`.
    func reuse(_ word: String, cwd: String) throws -> [String: Any] {
        var notes: String?
        // `t3`: a render that waits, changed where it waits.
        if let n = Self.ordinal(word, prefix: "t") {
            guard let job = app.file.first(where: { $0.ordinal == n }) else {
                throw Refusal("unknown_job", String(localized: "t\(n) isn’t waiting in the queue"), help: "silicontrol status")
            }
            if let reason = app.amendRefusal(job) { throw Refusal("refused", reason) }
            app.amend(job)
            var o: [String: Any] = ["ok": true, "rack": rackSettings(), "line": lineJSON()]
            if let note = app.lineNote { o["notes"] = note }
            return o
        }
        switch try source(word, cwd: cwd) {
        case .entry(let e):
            app.galleryOpen = false
            app.show(e.id)
            app.beginAfterShown()
            notes = app.lineNote
        case .file(let url): notes = try restore(fromPNG: url)
        }
        var o: [String: Any] = ["ok": true, "rack": rackSettings(), "line": lineJSON()]
        if let notes { o["notes"] = notes }
        return o
    }

    /// The PNG dropped: `restoreSettings(fromPNG:)`, and the notes it leaves in the window's alert.
    private func restore(fromPNG url: URL) throws -> String? {
        let before = app.problem?.title
        guard app.restoreSettings(fromPNG: url) else {
            let path = url.path
            throw Refusal("ref", String(localized: "not a PNG that Siliconed wrote, or unreadable: \(path)"))
        }
        guard let p = app.problem, p.title != before else { return nil }
        return p.suggestion
    }

    /// What the rack holds after a gesture that fills it.
    func rackSettings() -> [String: Any] {
        ["model": app.identifier, "prompt": app.prompt, "steps": app.steps,
         "guidance": app.guidance.map { Response.number($0) } ?? NSNull(),
         "width": app.format.width, "height": app.format.height,
         "seed": seedJSON,
         "loras": app.loras.filter { !$0.path.isEmpty }.map { ["lora": Self.shortName($0.path), "strength": Response.number($0.strength), "on": $0.on] },
         "start_image": startJSON() ?? NSNull(), "series": seriesJSON()]
    }

    /// **The rack's series** — what « Generate » varies: each axis as `grid` reads it, and what is beyond two.
    func seriesJSON() -> [String: Any] {
        let layout = app.seriesLayout
        let names = app.activeLoRAs.map { Self.shortName($0.path) }
        func axis(_ k: SeriesKey) -> String? { app.gridAxis(k).map { GridWords.command($0, loras: names) } }
        return ["x": layout.columns.flatMap(axis) ?? NSNull(), "y": layout.rows.flatMap(axis) ?? NSNull(),
                "excess": layout.excess.compactMap(axis), "renders": app.seriesRenders]
    }

    /// **`again <i7|file.png>`**: « Render Again (Same Seed) » (⌘R) — `redo` for an image of the history, its own request queued
    /// again; for a PNG Siliconed wrote, the file's recipe the way a drop reads it, then « Generate ». An image
    /// made another day comes out the same, bit for bit, if the model and the LoRAs are the ones it was made with, the Neural Engine
    /// is off (on, the engine may move work to it between renders) and macOS has not changed.
    func again(_ word: String, cwd: String, _ c: Connection) async throws {
        let gesture: () -> Task<Void, Never>?
        switch try source(word, cwd: cwd) {
        case .entry(let e):
            gesture = { self.app.redo(e) }
        case .file(let url):
            _ = try restore(fromPNG: url)
            gesture = { self.app.render().map { asked in Task { _ = await asked.value } } }
        }
        await queueing(c, gesture)
    }

    /// **A gesture that queues jobs, answered with them**: those the function queued, or why not — what the queue's door said
    /// (`AppState.admit`, shown in the window as `problem`) under its code, as `add` answers it, else the refusal the window would
    /// have shown greyed out. On a mirror each job is answered by the other Mac (`RemoteAnswer`), as `vary` does.
    func queueing(_ c: Connection, _ gesture: () -> Task<Void, Never>?) async {
        let shown = app.problem
        app.problem = nil
        func refused() -> [String: Any] {
            guard let p = app.problem else { app.problem = shown; return renderRefusal() }
            return Response.failure(p.code ?? "refused", p.title, help: p.suggestion, detail: p.detail)
        }
        if let mirror = app.mirror {
            let first = mirror.nextRequest
            await gesture()?.value
            let count = mirror.nextRequest - first
            guard count > 0 else { finish(c, refused()); return }
            if app.problem == nil { app.problem = shown }
            answerQueued(mirror, from: first, count: count, c)
        } else {
            let before = app.lastJob
            await gesture()?.value
            let jobs = ([app.currentJob].compactMap { $0 } + app.file).filter { $0.ordinal > before }
            guard !jobs.isEmpty else { finish(c, refused()); return }
            if app.problem == nil { app.problem = shown }
            finish(c, ["ok": true, "jobs": jobs.map { json($0) }])
        }
    }

    /// Why nothing was queued: what greys « Generate » out, with the code the same reason has in `add`.
    private func renderRefusal() -> [String: Any] {
        let text = app.blocker ?? String(localized: "nothing was queued")
        let code = app.linkBlocker != nil ? "link" : app.libraryBlocker != nil ? "library_absent" : app.installBlocker != nil ? "busy"
            : app.missing != nil ? "model" : app.queued >= AppState.maxQueueLength ? "queue_full" : "refused"
        return Response.failure(code, text, help: code == "refused" ? "silicontrol help again" : nil)
    }

    /// **`crop <i7> --box X,Y,W,H | --ratio P:Q`**: « Crop… », Return: the frame's pixels become a new image at the head of the history, the
    /// original stays (`undo` removes the crop). The frame obeys the editor's rules (`Crop.Frame`): never under `Format.minimumSide` a side,
    /// never the whole image, and not a grid's sheet.
    func crop(_ image: String, _ spec: CropSpec, _ c: Connection) throws {
        guard let e = self.image(image) else {
            throw Refusal("unknown_image", String(localized: "no image \"\(image)\" in the history"), help: "silicontrol history")
        }
        if let why = app.cropRefusal(e) { throw Refusal("crop", why) }
        try requireLink()
        if app.cropping != nil { throw Refusal("busy", String(localized: "the crop editor is open in the window"), help: String(localized: "finish or cancel the crop there")) }
        let box: Crop.Box
        switch spec.resolve(width: e.width, height: e.height) {
        case .success(let b): box = b
        case .failure(.whole):
            throw Refusal("crop", String(localized: "the whole image is not a crop"))
        case .failure(.outside):
            let w = String(e.width), h = String(e.height)
            throw Refusal("crop", String(localized: "the frame leaves the image (\(w) × \(h))"))
        case .failure(.belowFloor(let side)):
            let px = String(side)
            throw Refusal("crop", String(localized: "a side of the frame is under \(px) px"))
        case .failure(.cannotCrop(let side)):
            let px = String(side)
            throw Refusal("crop", String(localized: "this image cannot be cropped: both sides must be \(px) px or more, and one above"))
        case .failure(.unsupportedRatio):
            let px = String(Format.minimumSide)
            throw Refusal("crop", String(localized: "this image cannot hold that proportion at \(px) px or more"))
        }
        let app = self.app
        let before = app.lastImage
        Task {
            await app.commitCrop(e, box: box)
            @MainActor func made() -> Entry? { app.history.first { $0.cropped != nil && $0.ordinal > before } }
            @MainActor func refused() -> String? { app.mirror?.cropRefused.flatMap { $0.ordinal == e.ordinal ? $0.text : nil } }
            // Here the crop is in the history once `commitCrop` returns; the other Mac cuts its own pixels, and its
            // image comes through the history's sync.
            if app.mirror != nil {
                let deadline = Date().addingTimeInterval(60)
                while made() == nil, refused() == nil, Date() < deadline, !c.broken { try? await Task.sleep(for: .milliseconds(100)) }
            }
            guard let made = made() else {
                finish(c, Response.failure("crop", refused() ?? AppRefusal.cropFailed.sentence))
                return
            }
            var o = json(made)
            o["crop"] = ["x": box.x, "y": box.y, "width": box.width, "height": box.height]
            finish(c, ["ok": true, "image": o, "undo": undoState()])
        }
    }

    // MARK: - The series

    /// **`sheet g2 <file.png|folder>`**: « Export Sheet… » — the series' images side by side, labelled, written there (in a
    /// folder, under the sheet's name). Any series of the session, ended or not: a cell not rendered yet is drawn empty.
    func sheet(grid: Int, to path: String, _ c: Connection) throws {
        let run = try run(grid)
        // The window greys the button while no cell has an image.
        if app.cells(of: run).isEmpty { throw Refusal("cell", String(localized: "no cell has a picture yet, so there is no sheet to draw")) }
        Task {
            do {
                guard let written = try await app.writeSheet(run, to: path) else {
                    finish(c, Response.failure("cell", String(localized: "no cell has a picture yet, so there is no sheet to draw")))
                    return
                }
                finish(c, ["ok": true, "grid": run.name, "path": written])
            } catch {
                finish(c, Response.failure("write", Problem(EngineError(error)).text))
            }
        }
    }

    /// A series of the session, by its number — the refusal `sheet` gives too.
    private func run(_ grid: Int) throws -> GridRun {
        guard let run = app.series[grid] else {
            throw Refusal("unknown_job", String(localized: "no grid \("g\(grid)") in this session"), help: "silicontrol status")
        }
        return run
    }

    /// **`remove g2`**: the series' yellow line › « Remove Series from Gallery » (`removeSeries`) — its cells leave the history, which `undo`
    /// brings back as ⌘Z does, and its cells still waiting leave the queue; one running stops.
    func removeSeries(_ grid: Int) throws -> [String: Any] {
        let run = try run(grid)
        try requireLink()
        let removed = app.cells(of: run).values.map(\.name)
        app.removeSeries(run)
        return ["ok": true, "grid": run.name, "removed": removed.sorted(), "history_images": app.history.count, "undo": undoState()]
    }

    /// **`reuse g2`**: the series shown, and a new one begun after it: what its cells share and its axes, the prompt as typed. What the
    /// window cannot bracket (the grid's models, steps or edit images) is left out, and said.
    func reuseSeries(_ grid: Int) throws -> [String: Any] {
        let run = try run(grid)
        app.galleryOpen = false
        app.shownSeries = run.ordinal
        app.beginAfterShown()
        var o: [String: Any] = ["ok": true, "grid": run.name, "rack": rackSettings(), "line": lineJSON()]
        if [run.grid.x, run.grid.y].compactMap({ $0 }).contains(where: { !AppState.brackets($0) }) {
            o["notes"] = String(localized: "The window can’t vary models, steps or edit images: those axes were left out.")
        }
        return o
    }

    // MARK: - The models

    /// **`uninstall ID [--stack V]|downloads|legacy [--yes]`**: the Models sheet's « Uninstall… » (a family whole), « Remove the … Version… »
    /// (one of its versions: what the other installed one reads stays), « Remove » (an imported model: its file alone), « Discard » for the
    /// interrupted downloads, and « Free… » for the files no longer read (`releaseLegacy`) — each after the
    /// window's confirmation, which here is `--yes`. Without it nothing happens: the answer says what would go and the room it would free.
    /// Refused as the sheet greys it out: a render or an installation running (`busy`), the library's disk absent (`library_absent`).
    /// **On a Mac followed** the other Mac is asked, as the sheet asks it, and its user clicks there (`uninstallThere`).
    func uninstall(_ what: GestureOrder.Removal, confirmed: Bool) throws -> [String: Any] {
        if let mirror = app.mirror { return try uninstallThere(what, confirmed: confirmed, mirror.macName) }
        if let reason = app.libraryBlocker { throw Refusal("library_absent", reason, help: String(localized: "connect the disk, then retry")) }
        guard app.managementPossible else {
            throw Refusal("busy", String(localized: "a render or an installation is running"), help: "silicontrol wait, then retry")
        }
        // What each target needs, read on the disk now — not the whole walk of `occupancy()`.
        let l = app.library
        var answer: [String: Any]
        var act: () -> Void
        switch what {
        case .downloads:
            let left = l.downloadsLeft()
            guard left > 0 else { throw Refusal("model", String(localized: "no interrupted download to discard"), help: "silicontrol models") }
            answer = ["target": "downloads", "kind": "downloads", "frees_bytes": left]
            act = { self.app.emptyDownloads() }
        case .legacy:
            // The sheet shows the row only when there is something: none, no « Free… ».
            let files = l.legacyFiles()
            guard !files.isEmpty else { throw Refusal("model", String(localized: "nothing left to free"), help: "silicontrol models") }
            answer = ["target": "legacy", "kind": "legacy", "files": files.count, "frees_bytes": files.reduce(0) { $0 + $1.bytes }]
            act = { self.app.releaseLegacy() }
        case .model(let id, let named):
            if named == nil, let tool = Self.tool(id) {
                guard app.toolStack(tool) != nil else {
                    throw Refusal("model", String(localized: "nothing of \(tool.name) is installed"), help: "silicontrol models")
                }
                let bytes = if case .writer(let f) = tool { l.writerPart(f).bytes } else { tool.restorer.map { l.part($0).bytes } ?? 0 }
                answer = ["target": id, "kind": "tool", "frees_bytes": bytes]
                act = { self.app.uninstall(tool) }
                break
            }
            // A text encoder or a VAE the user imported: its file alone.
            if named == nil, let weights = l.importedWeights().first(where: { $0.id == id }) {
                answer = ["target": weights.id, "kind": "weights", "frees_bytes": weights.bytes]
                act = { self.app.remove(weights) }
                break
            }
            let cards = app.cards
            guard let card = cards.first(where: { $0.id == id }) else {
                throw Refusal("model", String(localized: "unknown model: \"\(id)\""), help: "silicontrol models")
            }
            // An imported model is its file alone (the sheet's « Remove »): its family, which other models read, stays.
            if card.isImported {
                guard named == nil else {
                    throw Refusal("model", String(localized: "\(card.name) is an imported model: it has no versions"), help: "silicontrol uninstall \(card.id)")
                }
                answer = ["target": card.id, "kind": "imported", "frees_bytes": card.map.flatMap { Library.fileSize(l.map($0)) } ?? 0]
                act = { self.app.remove(card) }
                break
            }
            let part = l.part(card)
            guard part.present else {
                let name = card.name
                throw Refusal("model", String(localized: "nothing of \(name) is installed"), help: "silicontrol models")
            }
            guard let named else {
                answer = ["target": card.id, "kind": "family", "frees_bytes": Installer(library: l).frees(card)]
                let staying = Installer(library: l).staying(card), stranded = Installer(library: l).stranded(card).map(\.id)
                if !staying.isEmpty { answer["staying"] = staying }
                if !stranded.isEmpty { answer["stranded"] = stranded }
                act = { self.app.uninstall(card) }
                break
            }
            guard let stack = Stack(rawValue: named.lowercased()), part.installed.contains(stack) else {
                let installed = part.installed.map(\.rawValue).joined(separator: ", ")
                throw Refusal("model", String(localized: "\(card.name) has no \(named) version installed"),
                              help: installed.isEmpty ? "silicontrol models" : String(localized: "installed: \(installed)"))
            }
            // What another installed stack reads stays, of this model or another: the room freed is this one's own files.
            answer = ["target": card.id, "kind": "stack", "stack": stack.rawValue,
                      "frees_bytes": Installer(library: l).frees(card, stack: stack)]
            let staying = Installer(library: l).staying(card, stack: stack), stranded = Installer(library: l).stranded(card, stack: stack).map(\.id)
            if !staying.isEmpty { answer["staying"] = staying }
            if !stranded.isEmpty { answer["stranded"] = stranded }
            act = { self.app.uninstall(card, stack: stack) }
        }
        answer["ok"] = true
        guard confirmed else {
            answer["dry_run"] = true
            answer["message"] = String(localized: "nothing was removed: add --yes to remove it")
            return answer
        }
        app.problem = nil
        act()
        if let p = app.problem { throw Refusal(p.code ?? "write", p.text) }
        answer["removed"] = true
        return answer
    }

    /// `writer` and a restorer's id, as `install` takes them.
    static func tool(_ id: String) -> LibraryTool? {
        id == "writer" ? Family.writers.first.map(LibraryTool.writer) : Restorer.all.first { $0.id == id }.map { .restorer($0.id) }
    }

    /// **The same on the Mac followed**, from what it published of its library: nothing goes before its user's click, which this
    /// answer does not wait for.
    private func uninstallThere(_ what: GestureOrder.Removal, confirmed: Bool, _ mac: String) throws -> [String: Any] {
        if let down = app.linkBlocker { throw Refusal("link", down) }
        if let refusal = app.libraryRefusal { throw Refusal("busy", refusal, help: "silicontrol wait, then retry") }
        let o = app.occupancy
        var answer: [String: Any]
        let ask: RemoteLibraryRequest
        switch what {
        case .downloads:
            guard let left = o?.downloads, left > 0 else {
                throw Refusal("model", String(localized: "no interrupted download to discard"), help: "silicontrol models")
            }
            (answer, ask) = (["target": "downloads", "kind": "downloads", "frees_bytes": left], .discard)
        case .legacy:
            throw Refusal("remote", String(localized: "Only “\(mac)” frees the files its library no longer reads."))
        case .model(let id, let named):
            if named == nil, let tool = Self.tool(id) {
                guard let held = app.remoteLibrary?.tool(tool), held.stack != nil else {
                    throw Refusal("model", String(localized: "nothing of \(tool.name) is installed"), help: "silicontrol models")
                }
                (answer, ask) = (["target": id, "kind": "tool", "frees_bytes": held.bytes], .uninstallTool(tool))
            } else if named == nil, let weights = o?.weights.first(where: { $0.id == id }) {
                (answer, ask) = (["target": weights.id, "kind": "weights", "frees_bytes": weights.bytes], .removeWeights(id))
            } else if let part = o?.imported.first(where: { $0.id == id }) {
                guard named == nil else {
                    throw Refusal("model", String(localized: "\(part.card.name) is an imported model: it has no versions"), help: "silicontrol uninstall \(id)")
                }
                (answer, ask) = (["target": id, "kind": "imported", "frees_bytes": part.bytes], .removeModel(id))
            } else if let part = o?.models.first(where: { $0.card.id == id }) {
                guard part.present else {
                    throw Refusal("model", String(localized: "nothing of \(part.card.name) is installed"), help: "silicontrol models")
                }
                if let named {
                    guard let stack = Stack(rawValue: named.lowercased()), part.installed.contains(stack) else {
                        throw Refusal("model", String(localized: "\(part.card.name) has no \(named) version installed"), help: "silicontrol models")
                    }
                    // What it frees depends on what else is read there: that Mac's to know.
                    (answer, ask) = (["target": id, "kind": "stack", "stack": stack.rawValue], .uninstall(id, stack))
                } else {
                    (answer, ask) = (["target": id, "kind": "family", "frees_bytes": part.bytes], .uninstall(id, nil))
                }
            } else {
                throw Refusal("model", String(localized: "unknown model: \"\(id)\""), help: "silicontrol models")
            }
        }
        answer["ok"] = true
        guard confirmed else {
            answer["dry_run"] = true
            answer["message"] = String(localized: "nothing was removed: add --yes to remove it")
            return answer
        }
        app.askLibrary(ask)
        answer["removed"] = false
        answer["asked_of"] = mac
        answer["message"] = String(localized: "removing from “\(mac)” waits for a click on that Mac")
        return answer
    }

    /// **`install stop`**: « Stop » in the Models sheet and the sidebar — the installation in progress stops, what was downloaded is
    /// kept. On a Mac followed it stops this Mac's own upload, or the lender's installation, as the button does.
    func stopInstallation() -> [String: Any] {
        // In a mirror `libraryJob` is this Mac's own upload too (`MirrorUpload.swift`).
        let running = app.libraryJob != nil || app.remoteLibraryJob != nil
        if running { app.cancelLibraryJob() }
        return ["ok": true, "stopped": running]
    }

    /// **`settings [PANE]`**: Siliconed › Settings… (⌘,), on that pane (`SettingsWindow.show`, the tabs' `select`); without one,
    /// on the pane last shown. The window is this Mac's: allowed while the window follows another one.
    func settings(_ action: GestureOrder.SettingsAction) throws -> [String: Any] {
        let window = SettingsWindow.shared
        switch action {
        case .show(let pane): window.show(pane)
        }
        return ["ok": true, "settings": ["pane": window.shown.rawValue]]
    }
}
