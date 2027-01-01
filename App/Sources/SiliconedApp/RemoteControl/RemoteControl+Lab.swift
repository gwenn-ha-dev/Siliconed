// **`lab`: the Prompt Lab's text and images, from the terminal** — what they hold, an image in, a role, an image out. Each
// calls what the bar calls (`LabModel`, `AppState+Inputs.swift`), on the rack the window shows; the rules are `LabInputs`'.
//
// - **An image comes in as a drop brings it**: a file as the file, an image of the history as « Send to the Prompt Lab » does,
//   with the role a newcomer takes (`LabInputs.defaultRole`). All are read before any comes in: one unreadable file refuses the
//   command whole.
// - **A role the rack's model lacks is refused**, as the bar's menu does not offer it; the images keep theirs across a change of
//   model, without effect where the model lacks them (`"used": false`).

import AppKit
import Foundation
import SiliconedKit

extension RemoteControl {
    func lab(_ action: GestureOrder.LabAction, cwd: String, _ c: Connection) async throws {
        let lab = LabModel.shared
        let rack = lab.rack
        func picture(_ n: Int) throws -> InputImage {
            guard rack.inputs.indices.contains(n - 1) else {
                throw Refusal("image", String(localized: "no image \(String(n)) in the line"), help: "silicontrol lab")
            }
            return rack.inputs[n - 1]
        }
        switch action {
        case .status:
            break
        case .text(let text):
            lab.text = text
        case .generate(let launch):
            // The button's own guard: greyed, it says why beside it.
            if let blocker = rack.blocker { throw Refusal("refused", blocker) }
            LineModel.shared.close()
            // Answered once it is in the queue, or refused: a `wait` typed next finds it.
            if let refusal = await rack.render(launch)?.value { throw refusal }
        case .rewrite(.write):
            // Answered once it is written, as `rewrite` is.
            try writeLine(.rewrite, c) { app, heard throws(WriterRefusal) in try app.rewritePrompt(heard: heard) }
            return
        case .describe(let word):
            if let n = Int(word) {
                let p = try picture(n)
                try writeLine(.describe, c) { app, heard throws(WriterRefusal) in try app.describe(p, heard: heard) }
            } else {
                guard let entry = image(word) else {
                    throw Refusal("unknown_image", String(localized: "no image \"\(word)\" in the history"), help: "silicontrol history")
                }
                guard entry.movie == nil else { throw Refusal("ref", String(localized: "image unreadable or missing: \(word)")) }
                try writeLine(.describe, c) { app, heard throws(WriterRefusal) in try app.describe(entry, heard: heard) }
            }
            return
        case .rewrite(.stop):
            guard rack.rewriting != nil else { throw Refusal("nothing_written", String(localized: "The writer is not writing in the line."), help: "silicontrol lab") }
            rack.stopRewriting()
        case .rewrite(.back):
            guard rack.promptRewritten else {
                throw Refusal("nothing_written", String(localized: "The line’s prompt is not the writer’s: there is none of yours to go back to."), help: "silicontrol lab")
            }
            rack.backToMine()
        case .add(let words):
            // The files are read off the main thread, the history's images where they are; the answer waits for them all.
            let named = words.map { word in (word, image(word), URL(fileURLWithPath: absolute(word, cwd))) }
            Task {
                var images: [(ReferenceImage, Data?)] = []
                for (word, entry, url) in named {
                    if let entry {
                        guard let r = rack.fromHistory(entry) else {
                            finish(c, Response.failure("ref", String(localized: "image unreadable or missing: \(word)"))); return
                        }
                        images.append((r, entry.png))
                    } else {
                        guard let r = await Task.detached(priority: .userInitiated, operation: { ReferenceImage.file(url) }).value else {
                            let path = url.path
                            finish(c, Response.failure("ref", String(localized: "image unreadable or missing: \(path)"))); return
                        }
                        images.append((r, nil))
                    }
                }
                for (image, bytes) in images { rack.addInput(image, bytes: bytes) }
                finish(c, ["ok": true, "lab": labJSON()])
            }
            return
        case .role(let n, let role):
            let p = try picture(n)
            guard LabInputs.roles(reads: rack.readsImages, startsFromImage: rack.startsFromImage, endsOnImage: rack.holdsStart).contains(role) else {
                let name = rack.card?.name ?? rack.identifier
                throw Refusal("role", String(localized: "\(name) has no role “\(role.label)”"), help: "silicontrol lab")
            }
            rack.setRole(role, of: p.id)
        case .remove(let n):
            lab.remove(try picture(n))
        }
        finish(c, ["ok": true, "lab": labJSON()])
    }

    /// What the bar holds, as the answers say it.
    func labJSON() -> [String: Any] {
        let lab = LabModel.shared, rack = lab.rack
        let images = rack.inputs.enumerated().map { i, p -> [String: Any] in
            ["n": i + 1, "name": p.shown.name, "width": p.shown.width, "height": p.shown.height,
             "role": GestureOrder.LabAction.name(p.role), "used": rack.isEffective(p)]
        }
        return ["model": rack.identifier, "text": rack.prompt, "images": images,
                "rewriting": rack.rewriting != nil, "rewritten": rack.promptRewritten, "unused": rack.unusedInputs]
    }
}
