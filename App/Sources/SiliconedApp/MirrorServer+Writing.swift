// `MirrorServer`: the Prompt Lab's writer, lent to a Mac that follows this one (`Writing.swift`).
//
// - **The lab's writer, the lab's rules.** The write holds the writer as a command's gesture does (`LabModel.writeForRemote`): this
//   Mac's window and its commands wait while it writes, and a second write is refused (`writer_busy`).
// - **This Mac's render has priority**, whoever asked for it: one that starts stops the write (`stoppedByRender`).
// - The text comes with its `@names` already put aside, and goes back as written: the borrower puts them back.
// - **An image to describe comes as a blob**, before or after its message: the write waits for it (`waitingWrites`), then
//   takes it out of the Mac's uploads — judged or refused, the bytes do not stay.

import Foundation
import Siliconed

extension MirrorServer {
    func write(_ w: RemoteWrite, from identity: Data) {
        if let blob = w.blob, uploads[identity]?[blob] == nil {
            waitingWrites[identity] = w
            return
        }
        start(w, from: identity)
    }

    /// A blob came from `identity`: the Describe that waited for it starts.
    func imageCame(from identity: Data) {
        guard let w = waitingWrites[identity], let blob = w.blob, uploads[identity]?[blob] != nil else { return }
        waitingWrites[identity] = nil
        start(w, from: identity)
    }

    private func start(_ w: RemoteWrite, from identity: Data) {
        let input: LabInput
        switch w.input {
        case .text(let text): input = .text(text)
        case .image(let blob):
            guard let data = uploads[identity]?.removeValue(forKey: blob) else { return }
            input = .image(data)
        }
        let lab = LabModel.shared
        lab.watchRender()
        lab.refresh()
        let say: @MainActor (RemoteWriting) -> Void = { [host] answer in host.send(.writing(w.id, answer), to: identity) }
        // The queue is read here, as `silicontrol rewrite` reads it: a job queued a moment ago counts.
        if let refusal = RemoteWrite.refusal(rendering: app.busy, installed: lab.installed, writing: lab.isWriting) {
            let sentence = switch refusal {
            case .paused(let pause): LabModel.presentation(pause).sentence
            case .writerBusy: String(localized: "Another Rewrite or Describe is under way.")
            }
            say(.failed(code: refusal.code, message: sentence))
            return
        }
        writing = (identity, w.id)
        lab.writeForRemote(lab.writer.write(input, instruction: w.instruction), there: false, guarded: nil, progress: { event in
            switch event {
            case .loading(let fraction): say(.loading(fraction ?? 0))
            case .text(let text): say(.text(text))
            }
        }, finish: { [weak self] outcome in
            if self?.writing?.identity == identity, self?.writing?.id == w.id { self?.writing = nil }
            switch outcome {
            case .written(let written): say(.finished(text: written.text, tokens: written.tokens))
            case .failed(let code, let message): say(.failed(code: code, message: message))
            case .stoppedByRender: say(.stoppedByRender)
            }
        })
    }

    /// The Mac stopped its write (`id`), or left (`nil`): the run ends at its next token, unanswered.
    func stopWriting(of identity: Data, _ id: Int? = nil) {
        if let w = waitingWrites[identity], id.map({ $0 == w.id }) ?? true {
            waitingWrites[identity] = nil
            if let blob = w.blob { uploads[identity]?[blob] = nil }
        }
        guard let writing, writing.identity == identity, id.map({ $0 == writing.id }) ?? true else { return }
        self.writing = nil
        LabModel.shared.cancelRemote()
    }
}
