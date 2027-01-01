// **What the assistant does to the app** (`Assistant.Call`): each skill is a command of `silicontrol`, run by the app itself, and what is said
// of it is what the command answered — never what the writer announced.
//
// - **The images are found here**, not by the writer: one that is not there is said, and nothing is done.
// - **One image refused does not stop the others**: how many were done, and why the rest were not.

import Foundation
import SiliconedKit

@MainActor
struct AssistantHand {
    let app: AppState
    let remote: RemoteControl

    init(_ app: AppState) { (self.app, remote) = (app, RemoteControl(app: app)) }

    /// What a call came to.
    struct Done {
        var said = ""
        /// Why some of it, or all of it, was not done.
        var refused: [String] = []
        /// What it gave, for the call after it.
        var images: [Entry] = []
        /// Its renders, still to come.
        var jobs: Set<Int> = []
        var failed: Bool { said.isEmpty }
    }

    struct Missing: Error { let words: String }

    // MARK: The images

    /// What is answered when no skill does what is asked, and where it is done.
    static var elsewhere: String {
        String(localized: "The assistant doesn’t do that. Settings and presets are in All Settings… (⌥⌘R), comparing and Starred Images Only in the gallery (⌥⌘G), models and LoRAs in Models… (⇧⌘M), how the app works in Siliconed Help.")
    }

    /// What is answered to « star the cat ».
    static var unseen: String { String(localized: "I can’t find an image by what it shows. Open it, then ask again.") }

    func images(_ target: Assistant.Target?, asked: AskedOn, result: [Entry]) throws(Missing) -> [Entry] {
        let found: [Entry]
        switch target {
        case nil: return []
        case .shown?: found = asked.targets.filter { kept in app.history.contains { $0.id == kept.id } }
            if found.isEmpty { throw Missing(words: String(localized: "No image is shown.")) }
        case .images(let numbers)?: found = app.history.reversed().filter { numbers.contains($0.ordinal) }
            if let n = numbers.first(where: { n in !found.contains { $0.ordinal == n } }) {
                let name = "i\(n)"
                throw Missing(words: String(localized: "No image “\(name)” in the gallery.")) }
        case .named?: throw Missing(words: Self.unseen)
        case .last(let n)?: found = app.history.prefix(n).reversed()
        case .all?: found = app.history.reversed()
        case .starred?: found = app.history.reversed().filter(app.isStarred)
            if found.isEmpty { throw Missing(words: String(localized: "No image has a star.")) }
        case .unstarred?: found = app.unstarred.reversed()
        case .made(let model)?:
            let word = model.lowercased()
            found = app.history.reversed().filter { $0.settings.identifier.lowercased() == word || $0.settings.modelName.lowercased() == word }
        case .result?: found = result
        }
        if found.isEmpty { throw Missing(words: String(localized: "There is no image to do this on.")) }
        return found
    }

    /// `i7`, or how many past three.
    static func named(_ entries: [Entry]) -> String {
        entries.count > 3 ? String(localized: "\(entries.count) images") : entries.map(\.name).joined(separator: ", ")
    }

    // MARK: A word first

    /// **What is asked before it is done**: what leaves the gallery, and several renders at once. `nil`: nothing.
    func question(_ call: Assistant.Call, _ entries: [Entry]) -> String? {
        if call.skill == .remove { return String(localized: "Return removes \(Self.named(entries)) from the gallery. ⌘Z brings them back.") }
        if call.renders, entries.count > 1 { return String(localized: "Return starts this on \(Self.named(entries)).") }
        return nil
    }

    // MARK: Done

    func run(_ call: Assistant.Call, on entries: [Entry]) async -> Done {
        if call.skill == .again, !call.same { return await others(entries, call.count ?? 1) }
        let folder = call.skill == .save ? Self.folder(call.folder) : nil
        var done = Done(), touched: [Entry] = [], answers: [[String: Any]] = []
        let commands = Assistant.commands(call, images: entries.map(\.ordinal), folder: folder?.path ?? "")
        if commands.isEmpty { done.refused = [String(localized: "There is no image to do this on.")] }
        for (i, command) in commands.enumerated() {
            if Task.isCancelled { break }
            let answer = await remote.run(command)
            guard answer["ok"] as? Bool == true else {
                Self.refused(answer, into: &done)
                continue
            }
            answers.append(answer)
            // One command an image, or one for them all.
            touched += commands.count == entries.count ? [entries[i]] : entries
            if let made = (answer["image"] as? [String: Any])?["image"] as? String, let entry = remote.image(made) { done.images.append(entry) }
            let jobs = (answer["jobs"] as? [[String: Any]] ?? []) + [answer["job"] as? [String: Any]].compactMap { $0 }
            done.jobs.formUnion(jobs.compactMap { ($0["job"] as? String).flatMap { RemoteControl.ordinal($0, prefix: "t") } })
        }
        guard let last = answers.last else { return done }
        // What leaves the images as they are gives them back.
        if done.images.isEmpty, done.jobs.isEmpty, call.skill != .remove { done.images = touched }
        done.said = said(call, touched, done, last, folder)
        return done
    }

    /// Others like them, each with its own seed: no command draws one.
    private func others(_ entries: [Entry], _ count: Int) async -> Done {
        let before = app.lastJob, shown = app.problem
        app.problem = nil
        for entry in entries { await app.redo(entry, others: count)?.value }
        let jobs = ([app.currentJob].compactMap { $0 } + app.file + app.awaitingLicense).map(\.ordinal).filter { $0 > before }
        let refused = [app.problem?.title].compactMap { $0 }
        if refused.isEmpty { app.problem = shown }
        return Done(said: jobs.isEmpty ? "" : String(localized: "Another like \(Self.named(entries)) is on its way."), refused: refused, jobs: Set(jobs))
    }

    /// **The settings said beside an image**, on the line it was just set in, each as `silicontrol set` takes it.
    func set(_ settings: [[String]]) async -> Done {
        var done = Done(), taken: [String] = []
        for setting in settings {
            let answer = await remote.run(["set"] + setting)
            if answer["ok"] as? Bool == true { taken.append(Self.named(setting: setting)) } else { Self.refused(answer, into: &done) }
        }
        done.said = taken.joined(separator: " · ")
        return done
    }

    private static func refused(_ answer: [String: Any], into done: inout Done) {
        let why = [answer["message"] as? String, (answer["error"] as? String) == "download_required" ? answer["hint"] as? String : nil]
            .compactMap { $0 }.joined(separator: " ")
        if !done.refused.contains(why) { done.refused.append(why) }
    }

    /// A setting taken, by the name the window gives it.
    private static func named(setting: [String]) -> String {
        let value = setting[1]
        switch setting[0] {
        case "steps": return String(localized: "Steps") + " " + value
        case "guidance": return String(localized: "Guidance") + " " + value
        case "seed": return value == "random" ? String(localized: "A new seed for each image") : value == "same" ? String(localized: "Seed kept") : String(localized: "Seed") + " " + value
        case "size": return String(localized: "Size") + " " + value.replacing("x", with: " × ")
        case "solver": return String(localized: "Solver") + " " + value
        default: return "LoRA " + value + (setting[2] == "on" ? "" : " " + setting[2])
        }
    }

    private static func folder(_ word: String?) -> URL {
        let files = FileManager.default
        let place: FileManager.SearchPathDirectory? = switch word {
        case "desktop": .desktopDirectory
        case "downloads": .downloadsDirectory
        case "pictures": .picturesDirectory
        default: nil
        }
        if place == nil, let chosen = EveryImage.shared.folder { return chosen }
        return files.urls(for: place ?? .picturesDirectory, in: .userDomainMask)[0]
    }

    private func said(_ call: Assistant.Call, _ on: [Entry], _ done: Done, _ answer: [String: Any], _ folder: URL?) -> String {
        let named = Self.named(on), made = Self.named(done.images)
        switch call.skill {
        case .make, .change: return ""
        case .crop: return String(localized: "Cropped to \(call.ratio ?? ""): \(made).")
        case .enlarge: return done.jobs.isEmpty ? String(localized: "Enlarged: \(made).") : String(localized: "Being enlarged: \(named).")
        case .vary: return String(localized: "Variations of \(named) are on their way.")
        case .again: return String(localized: "Rendering again: \(named).")
        case .star: return call.off ? String(localized: "Star taken off: \(named).") : String(localized: "Starred: \(named).")
        case .save: return String(localized: "Saved in “\(FileManager.default.displayName(atPath: folder?.path ?? ""))”: \(named).")
        case .remove: return String(localized: "Removed from the gallery: \(named). ⌘Z brings them back.")
        case .undo:
            let action = answer["action"] as? String ?? ""
            return action.isEmpty ? String(localized: "Undone.") : String(localized: "Undone: \(action).")
        case .stop:
            if answer["stopped"] is String || (answer["removed"] as? [String])?.isEmpty == false { return String(localized: "Stopped.") }
            return String(localized: "Nothing is rendering. ⌘. stops a render at once.")
        }
    }
}
