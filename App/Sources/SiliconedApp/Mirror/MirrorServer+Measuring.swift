// `MirrorServer`: this Mac's timings of a client's last render (`Measuring.swift`), and its word on a short prompt.

import Foundation
import SiliconedKit

extension MirrorServer {
    /// The measures of its last render, this Mac's window's own when it is the latest.
    func measures(of identity: Data) -> Measures {
        if app.measurements.job?.owner == identity { measured[identity] = app.measurements }
        return measured[identity] ?? Measures()
    }

    /// One a Mac: a new one ends the one before.
    func measure(_ id: Int, _ kind: RemoteMeasure, from identity: Data) {
        stopMeasuring(of: identity)
        let m = measures(of: identity)
        func say(_ o: [String: Any]) {
            guard measuring[identity]?.id == id else { return }
            for p in RemoteMeasured.pieces(Response.rowLine(o)) { host.send(.measured(id, p), to: identity) }
        }
        let task = Task { [self] in
            var end = RemoteMeasured.ended
            do throws(RemoteMeasured.Failure) {
                switch kind {
                case .trace: say(RenderTimings.trace(m, app))
                case .ceilings: say(try await RenderTimings.ceilings(m, app, say: say))
                case .witness:
                    let (read, answer) = try await RenderTimings.witness(m, app)
                    if measured[identity]?.job?.id == m.job?.id { measured[identity]?.witness = read }
                    say(answer)
                }
            } catch { end = .failed(error) }
            guard measuring[identity]?.id == id else { return }
            measuring[identity] = nil
            host.send(.measured(id, end), to: identity)
        }
        measuring[identity] = (id, task)
    }

    func stopMeasuring(of identity: Data, id: Int? = nil) {
        guard let m = measuring[identity], id == nil || m.id == id else { return }
        measuring[identity] = nil
        m.task.cancel()
    }

    func answer(_ s: RemoteShortPrompt, to identity: Data) {
        guard s.prompt.utf8.count <= RemoteShortPrompt.longest, app.readySet.contains(s.model),
              app.shortPromptInstruction(s.model, editing: s.editing) != nil, let model = app.model(s.model) else {
            host.send(.writesOut(s.id, false), to: identity)
            return
        }
        Task { [self] in
            let writes = await Task.detached(priority: .utility) { Admission.writesOut(s.prompt, model: model) }.value
            host.send(.writesOut(s.id, writes), to: identity)
        }
    }
}
