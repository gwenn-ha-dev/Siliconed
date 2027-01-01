// **« Rewrite », beside the prompt**: the writer develops the line's prompt in the style of its model (`WriterGesture`).
//
// - **The text is seen as it comes, and replaces the prompt once whole**: one change of the line, begun like another, that ⌘Z and « Back
//   to Mine » undo. Until then the prompt is still the one typed: stopped or failed, nothing has changed.
// - **It writes this prompt for this model**: either changed meanwhile — another image opened (`canvasMoved`), a model chosen —, it stops.
// - **« Describe » is the same gesture on a picture** (one of the line's, or an image of the gallery, opened first): the prompt that would
//   make it takes the line's place. A picture of the line loses its role with it, or the render would read it beside its own description;
//   the role comes back with the prompt that was there.
// - **No image is launched meanwhile**: which of the two texts it would render could not be told (`blocker`).
// - **The writer is the one of the Mac that renders**, this one or the one the window follows: nothing is offered without one.

import SiliconedKit
import SwiftUI

/// The writing under way.
struct Rewriting {
    let mine: String, model: String
    /// Everything written so far; `nil` while the weights are read.
    var text: String?
    /// Another program renders: the writer begins once it is done.
    var waits = false
    let task: Task<WriterGesture.Written, Error>

    mutating func follow(_ event: PromptWriter.Event) {
        let waiting = event == .waiting
        if waits != waiting { waits = waiting }
    }
}

/// The last text the writer gave the line, and the one it took the place of.
struct Rewritten: Equatable {
    let mine: String, written: String
    /// « Describe »: written from a picture, not from `mine`.
    var describes = false
    var aside: Aside?

    /// The picture of the line described, and the role it had.
    struct Aside: Equatable { let id: InputImage.ID, role: LabInputs.Role }
}

extension AppState {
    /// **Why « Rewrite » cannot be clicked now**; `nil` when it can.
    var rewriteRefusal: WriterRefusal? {
        if let refusal = describeRefusal { return refusal }
        return prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? .init("usage", Self.writeAPrompt, help: "silicontrol lab text") : nil
    }

    /// The same for « Describe », which needs no prompt.
    var describeRefusal: WriterRefusal? {
        if mirror != nil, let down = linkBlocker { return .link(down) }
        guard hasWriter else { return .absent(on: mirror?.macName) }
        guard card != nil else { return .init("model_absent", String(localized: "\(lineModelName) isn’t in the library."), help: "silicontrol models") }
        return WriterGesture.shared.refusal(self)
    }

    /// **« Rewrite »**: `heard` has the events too (`silicontrol lab rewrite`).
    @discardableResult
    func rewritePrompt(heard: @escaping @MainActor (PromptWriter.Event) -> Void = { _ in }) throws(WriterRefusal) -> Task<WriterGesture.Written, Error> {
        if let refusal = rewriteRefusal { throw refusal }
        guard let family = card?.family else { throw .absent }
        return write(.init(family: family, text: prompt.trimmingCharacters(in: .whitespacesAndNewlines), editing: editInputs,
                           starting: writtenFrom, library: library, length: effectiveVideoLength), heard: heard)
    }

    /// **« Describe »** on a picture of the line.
    @discardableResult
    func describe(_ picture: InputImage, heard: @escaping @MainActor (PromptWriter.Event) -> Void = { _ in }) throws(WriterRefusal) -> Task<WriterGesture.Written, Error> {
        try describe(picture.shown, aside: .init(id: picture.id, role: picture.role), heard: heard)
    }

    /// **« Describe »** on an image of the gallery: it is opened, and its own recipe is what the description replaces the prompt of.
    @discardableResult
    func describe(_ entry: Entry, heard: @escaping @MainActor (PromptWriter.Event) -> Void = { _ in }) throws(WriterRefusal) -> Task<WriterGesture.Written, Error> {
        // Nothing moves when the writer cannot write.
        if let refusal = describeRefusal { throw refusal }
        open(entry)
        return try describe(ReferenceImage(source: .bytes(entry.png), vignette: NSImage(cgImage: entry.vignette, size: .zero), name: entry.name,
                                           width: entry.width, height: entry.height, ordinal: entry.isHereAlone ? nil : entry.ordinal), aside: nil, heard: heard)
    }

    private func describe(_ picture: ReferenceImage, aside: Rewritten.Aside?,
                          heard: @escaping @MainActor (PromptWriter.Event) -> Void) throws(WriterRefusal) -> Task<WriterGesture.Written, Error> {
        if let refusal = describeRefusal { throw refusal }
        guard let family = card?.family else { throw .absent }
        // The keyboard in the text: ⌘Z is then its own.
        LineModel.shared.write(self)
        return write(.init(gesture: .describe, family: family, picture: picture, library: library), aside: aside, heard: heard)
    }

    /// The writer's text for the line, as it comes. What failed is said in the line, and thrown by the task.
    private func write(_ order: WriterGesture.Order, aside: Rewritten.Aside? = nil,
                       heard: @escaping @MainActor (PromptWriter.Event) -> Void) -> Task<WriterGesture.Written, Error> {
        problem = nil
        let mine = prompt
        var order = order
        order.link = mirror
        let writing = WriterGesture.shared.begin(order) { [weak self] event in
            self?.rewriting?.follow(event)
            if case .text(let text) = event { self?.rewriting?.text = text }
            heard(event)
        }
        rewriting = Rewriting(mine: mine, model: identifier, task: writing)
        return Task {
            defer { renderInstalled() }
            do {
                let written = try await writing.value
                // Stopped as it ended: the prompt is another's already.
                guard rewriting?.task == writing else { throw WriterRefusal.cancelled }
                rewriting = nil
                rewritten = Rewritten(mine: mine, written: written.text, describes: order.gesture == .describe, aside: aside)
                prompt = written.text
                return written
            } catch {
                let refusal = WriterRefusal(error)
                if rewriting?.task == writing {
                    rewriting = nil
                    if refusal.code != "cancelled" { problem = refusal.problem }
                }
                throw refusal
            }
        }
    }

    /// **« Stop »**: the prompt is as it was typed.
    func stopRewriting() {
        rewriting?.task.cancel()
        rewriting = nil
    }

    /// The prompt or the model changed: what is being written is no longer for the line.
    func rewritingFollows() {
        if let r = rewriting, r.mine != prompt || r.model != identifier { stopRewriting() }
    }

    /// The prompt is the description, or again the one it replaced (« Back to Mine », ⌘Z): the picture's role goes and comes back with it.
    func describedFollows() {
        guard !putting, let r = rewritten, let aside = r.aside, aside.role != .neutral, let i = inputs.firstIndex(where: { $0.id == aside.id }) else { return }
        if prompt == r.written {
            if inputs[i].role == aside.role { inputs[i].role = .neutral }
        } else if prompt == r.mine, inputs[i].role == .neutral, aside.role == .reference || !inputs.contains(where: { $0.role == aside.role }) {
            inputs[i].role = aside.role
        }
    }

    /// The new image's prompt is the writer's, as it gave it.
    var promptRewritten: Bool { lineState.begunFrom != nil && rewritten.map { $0.written == prompt && $0.mine != prompt } ?? false }

    /// **« Back to Mine »**: the prompt as it was before the writer. ⌘Z brings the written one back.
    func backToMine() {
        guard promptRewritten, let mine = rewritten?.mine else { return }
        prompt = mine
    }
}
