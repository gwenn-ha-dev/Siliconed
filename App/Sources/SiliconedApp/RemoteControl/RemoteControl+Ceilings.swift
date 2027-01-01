// `ceilings`: the operations the last render executed, each timed alone on this Mac, by the engine's process.
//
// - **Under Debug Live, the shares' too**: each operation of the DiT at every share the Neural Engine could take, timed while
//   the other unit computes its own (`Engine.Floor.Shared`).
// - **Asked, never by itself**: no render, no launch and no wait starts it.
// - **The render goes first**: refused while an image renders or waits; a render or a writer's gesture asked meanwhile
//   stops it at its next operation, and the client that hangs up does too. What was timed is kept.
//
// `witness`: one of them timed again after the render, against what was kept: has the Mac slowed?

import Foundation
import Measurement
import SiliconedKit
import SilicontrolHelp

extension RenderTimings {
    /// What an operation takes to compile and to time, before this run says its own: 0.1 s on the M5 Pro, a decoder's whole
    /// attention apart; twice that, for the Macs that compute less.
    static let secondsAnOperation = 0.2

    /// Whether a measure is under way: one at a time.
    private(set) static var running = false

    private static func begin(_ app: AppState) throws(RemoteMeasured.Failure) {
        guard !app.busy, !WriterGesture.shared.running, !running else { throw .busy }
        running = true
    }

    /// `say`: the lines before the answer.
    static func ceilings(_ m: Measures, _ app: AppState, say: ([String: Any]) -> Void) async throws(RemoteMeasured.Failure) -> [String: Any] {
        let all = Engine.asked(m.held)
        guard let model = m.job?.settings.identifier, !all.isEmpty else { throw .nothingRendered }
        try begin(app)
        defer { running = false }
        let asked = Dictionary(uniqueKeysWithValues: all.map { ($0.operation.key, $0) })
        var seconds: [String: Double] = [:], refused: [String: String] = [:], missing = 0, done = 0
        var start = Date()
        do {
            for try await event in EngineWorker.shared.ceilings(all.map(\.operation), library: app.library) {
                switch event {
                case .known(let known, let n):
                    (seconds, missing, start) = (known, n, Date())
                    say(["type": "started", "model": model, "operations": all.count, "to_time": n,
                         "about_seconds": Response.number(Double(n) * secondsAnOperation, 0)])
                case .timed(let o, let outcome):
                    done += 1
                    var line = asked[o.key].map(RemoteControl.operationJSON) ?? [:]
                    (line["type"], line["at"], line["of"]) = ("timed", done, missing)
                    switch outcome {
                    case .seconds(let s): seconds[o.key] = s; line["seconds"] = Response.number(s, 8)
                    case .refused(let why): refused[o.key] = why; line["refused"] = why
                    }
                    line["about_seconds_left"] = Response.number(Date().timeIntervalSince(start) / Double(done) * Double(missing - done), 0)
                    say(line)
                }
            }
        } catch { throw .engine(EngineError(error)) }
        return RemoteControl.ceilingsJSON(all, seconds: seconds, refused: refused).merging(["model": model, "stopped": done < missing]) { a, _ in a }
    }

    /// **`witness`: the render's heaviest operation timed again** (`Engine.Witness`), against its kept seconds, which stay.
    /// The render's `trace` carries it until the next begins.
    static func witness(_ m: Measures, _ app: AppState) async throws(RemoteMeasured.Failure) -> (WitnessReading, [String: Any]) {
        guard let job = m.job, m.held.contains(where: { $0.operations?.isEmpty == false }) else { throw .nothingRendered }
        guard let o = Engine.Witness.choice(m.held, alone: CoreAI.ceilings(app.library)) else { throw .untimed }
        try begin(app)
        defer { running = false }
        let after = m.heardAt.map { Date().timeIntervalSince($0) } ?? 0, thermal = Probes.thermal(), power = Probes.powerSource()
        let timed: Engine.Witness?
        do { timed = try await EngineWorker.shared.witness(o, library: app.library) } catch { throw .engine(EngineError(error)) }
        // Stopped before it began: a render or the writer went first.
        guard let timed else { throw .busy }
        let read = WitnessReading(witness: timed, after: after, thermal: thermal, power: power)
        // A render asked meanwhile has begun its own measures: this witness is not its.
        if app.measurements.job?.id == job.id { app.measurements.witness = read }
        return (read, RemoteControl.witnessJSON(read).merging(["ok": true, "model": job.settings.identifier]) { a, _ in a })
    }
}

extension RemoteControl {
    func ceilings(_ arguments: [String], _ c: Connection) throws {
        guard arguments.isEmpty else {
            throw Refusal("usage", String(localized: "ceilings expects nothing: it times the last render's operations"), help: "silicontrol help ceilings")
        }
        try timings(.ceilings, c)
    }

    func witness(_ arguments: [String], _ c: Connection) throws {
        guard arguments.isEmpty else {
            throw Refusal("usage", String(localized: "witness expects nothing: it times an operation of the last render again"), help: "silicontrol help witness")
        }
        try timings(.witness, c)
    }

    /// **The Mac that rendered answers**: this one, or the one the window follows, whose lines pass as they come.
    func timings(_ kind: RemoteMeasure, _ c: Connection) throws {
        if let mirror = app.mirror {
            if let down = app.linkBlocker { throw Refusal("link", down) }
            let id = mirror.measure(kind) { [self] said, lost in
                switch said {
                case .piece(let bytes): c.send(bytes)
                case .ended: c.shutDown()
                case .failed(let why): finish(c, Self.failure(why, kind, on: mirror.macName))
                case nil: finish(c, Response.failure("link", lost ?? ""))
                }
            }
            c.whenGone { Task { @MainActor in mirror.stopMeasuring(id) } }
            return
        }
        let m = app.measurements
        let task = Task { @MainActor [self] in
            do throws(RemoteMeasured.Failure) {
                switch kind {
                case .trace: finish(c, RenderTimings.trace(m, app))
                case .ceilings: finish(c, try await RenderTimings.ceilings(m, app) { emit(c, $0) })
                case .witness: finish(c, try await RenderTimings.witness(m, app).1)
                }
            } catch { finish(c, Self.failure(error, kind, on: nil)) }
        }
        c.whenGone { task.cancel() }
    }

    static func failure(_ why: RemoteMeasured.Failure, _ kind: RemoteMeasure, on mac: String?) -> [String: Any] {
        switch why {
        case .busy:
            Response.failure("busy", mac.map { String(localized: "“\($0)” is computing: an operation is timed alone.") }
                ?? String(localized: "This Mac is computing: an operation is timed alone."), help: "silicontrol wait, then retry")
        case .nothingRendered:
            Response.failure("nothing_rendered", String(localized: "No render to read the operations of: render an image first."),
                             help: "silicontrol help \(kind.rawValue)")
        case .untimed:
            Response.failure("untimed", String(localized: "None of this render's operations was timed on this Mac: there is nothing to compare with."),
                             help: "silicontrol ceilings, then render again")
        case .engine(let e): Response.failure(e.code, said(e))
        }
    }

    static func witnessJSON(_ r: WitnessReading) -> [String: Any] {
        ["operation": r.witness.operation.key, "kept_seconds": Response.number(r.witness.kept, 8), "seconds": Response.number(r.witness.seconds, 8),
         "slowdown": Response.number(r.witness.slowdown, 3), "after_seconds": Response.number(r.after, 1), "thermal": r.thermal, "power": r.power]
    }

    /// The answer: each operation, its runs in the render, its seconds alone and the rate they give — null under what a
    /// call costs (0 s), or where it was not timed, with why where it was refused.
    static func ceilingsJSON(_ all: [Engine.Executed], seconds: [String: Double], refused: [String: String]) -> [String: Any] {
        ["ok": true, "untimed": all.filter { seconds[$0.operation.key] == nil }.count,
         "operations": all.map { e -> [String: Any] in
             var o = operationJSON(e)
             let s = seconds[e.operation.key]
             o["seconds"] = s.map { Response.number($0, 8) } ?? NSNull()
             o["tflops"] = s.flatMap { $0 > 0 ? Response.number(Double(e.operation.flops) / $0 / 1e12, 3) : nil } ?? NSNull()
             if let why = refused[e.operation.key] { o["refused"] = why }
             return o
         }]
    }
}
