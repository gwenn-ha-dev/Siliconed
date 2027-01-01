// `MirrorServer`: this Mac's writer, lent to the Macs that follow it (`Writing.swift`).

import AppKit
import Foundation
import SiliconedKit

extension MirrorServer {
    /// A write under way or waiting for its pictures: one a Mac, a new one ends the one before.
    struct Write {
        let asked: RemoteWrite
        var task: Task<Void, Never>?
    }

    func write(_ w: RemoteWrite, from identity: Data) {
        stopWriting(of: identity)
        writes[identity] = Write(asked: w)
        beginWriting(for: identity)
    }

    /// Begun once its pictures are here, which leave the Mac's blobs whatever becomes of it.
    func beginWriting(for identity: Data) {
        guard let w = writes[identity], w.task == nil else { return }
        let blobs = w.asked.pictures.compactMap(\.blob), sent = uploads[identity] ?? [:]
        guard blobs.allSatisfy({ sent[$0] != nil }) else { return }
        for b in blobs { uploads[identity]?[b] = nil }
        writes[identity]?.task = Task { [self] in
            let end = await written(w.asked, images: sent, for: identity)
            // Stopped, and another write begun since: this end is nobody's.
            guard !Task.isCancelled, writes[identity]?.asked.id == w.asked.id else { return }
            writes[identity] = nil
            host.send(.writing(w.asked.id, end), to: identity)
        }
    }

    func stopWriting(of identity: Data, id: Int? = nil) {
        guard let w = writes[identity], id == nil || w.asked.id == id else { return }
        for b in w.asked.pictures.compactMap(\.blob) { uploads[identity]?[b] = nil }
        w.task?.cancel()
        writes[identity] = nil
    }

    func written(_ w: RemoteWrite, images: [UInt32: Data], for identity: Data) async -> RemoteWriting {
        guard app.hasWriter else { return .failed(.absent) }
        if WriterGesture.shared.running { return .failed(.writerBusy) }
        if WriterGesture.shared.refusal(app) != nil { return .failed(.busy) }
        do {
            let pictures = try w.pictures.map { try reference($0, images: images, from: identity) }
            var order = WriterGesture.Order(family: w.family, library: app.library)
            switch w.input {
            case .rewrite(let text), .edit(let text, _): order.text = text
            case .describe: (order.gesture, order.picture) = (.describe, pictures[0])
            }
            return .event(try await WriterGesture.shared.lend(order, pictures: order.picture == nil ? pictures : [], instruction: w.instruction) { [self] in
                host.send(.writing(w.id, .event($0)), to: identity)
            })
        } catch let e as Refused { return .failed(.refused(e.refusal))
        } catch let e as PromptWriter.Failure { return .failed(.writer(e))
        } catch { return .failed(.engine(EngineError(error))) }
    }
}
