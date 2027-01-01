// **`silicontrol measure`'s procedure**, the one our own series follow: the app's queue must be idle;
// a first render carries the load; a witness opens the series and another closes it (the machine
// drifts by 4 to 13 % from one hour to the next, and a time without its witness is not a time);
// each render is `add --wait` on the app's socket, timed from the request to the PNG, while a
// thread samples the `phys_footprint` of the app and its engine's process every 100 ms. The transport is injected: the tests drive
// the procedure with a fake app, `silicontrol` with the socket.

import Darwin
import Foundation

package struct Failure: Error { package let code: String, message: String }

package enum Runner {
    /// One command sent to the app: calls `onLine` for each JSON line, returns the last and the app's pid.
    package typealias Send = (_ argv: [String], _ onLine: ([String: Any]) -> Void) -> (last: [String: Any]?, peer: pid_t?)

    private static func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

    /// B in GiB for a person, `-` when the app did not say.
    private static func gib(_ bytes: Int?) -> String { bytes.map { String(format: "%.1f", Double($0) / 1_073_741_824) } ?? "-" }

    /// **One render of the series, as `add` reads it**: the series' flags, then the passthrough's, then a lone `--` and the
    /// prompt, the size and the seed — a prompt given to `--prompt` may begin with `--` (`--ar 16:9 a cat`), and before the
    /// `--` `add` would take it for a flag and refuse it.
    package static func addLine(prompt: String, size: String, seed: Int, model: String, references: [String] = [], extra: [String], out: String) -> [String] {
        ["add", "--wait", "--out", out, "--model", model] + references.flatMap { ["--ref", $0] } + extra + ["--", prompt, size, String(seed)]
    }

    package static func run(_ o: MeasureOptions, send: Send, log: (String) -> Void,
                            emit: ([String: Any]) -> Void, append: (String) -> Void) throws -> [String: Any] {
        // The queue must be idle: a render queued by someone else shares the machine with ours.
        // And its Neural Engine switch: only off are the same seed's pixels bound to be the same (`Summary.gpuAlone`); with B,
        // what a time is read with, said on every row.
        func idle() throws -> (pid: pid_t, neuralEngine: Bool?, budget: Int?) {
            let (status, peer) = send(["status"]) { _ in }
            guard let status, status["ok"] as? Bool == true, let peer else {
                throw Failure(code: "app_not_running", message: "the app does not answer")
            }
            if status["running"] is [String: Any] || !((status["queue"] as? [Any]) ?? []).isEmpty
                || status["installing"] is [String: Any] {
                throw Failure(code: "busy", message: "the app is rendering or installing: a series measured beside another job measures both")
            }
            return (peer, status["neural_engine"] as? Bool,
                    ((status["memory"] as? [String: Any])?["budget_bytes"] as? NSNumber)?.intValue)
        }
        let first = try idle()
        var pid = first.pid, gpuAlone = first.neuralEngine == false
        let (models, _) = send(["models"]) { _ in }
        // No --model: the app's default, the one `add` takes.
        let list = models?["models"] as? [[String: Any]] ?? []
        guard let entry = list.first(where: { e in o.model.map { e["id"] as? String == $0 } ?? (e["default"] as? Bool == true) }),
              let model = entry["id"] as? String else {
            throw Failure(code: "model", message: "\(o.model ?? "the default model") is not a model the app shows (silicontrol models)")
        }
        guard entry["ready"] as? Bool == true else {
            throw Failure(code: "model", message: "\(model) is not installed (silicontrol install \(model))")
        }
        let stack = entry["stack"] as? String ?? "-"
        let host = Probes.Host.read()
        let bundle = Probes.bundle(of: pid)
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd'T'HH:mm:ssZZZZZ"
        formatter.locale = Locale(identifier: "en_US_POSIX")
        let context = Context(date: formatter.string(from: Date()), tag: o.tag, app: bundle?.version ?? "?",
                              chip: host.chip, memoryGiB: host.memoryGiB, macOS: host.macOS)
        log("measure: \(model) (\(stack)) \(o.size), seed \(o.seed), \(o.renders) renders + load + 2 witnesses, "
            + "app \(context.app), \(host.chip) \(host.memoryGiB) GiB, \(Probes.powerSource()), "
            + "Neural Engine \(TSV.switchText(first.neuralEngine)), B \(gib(first.budget)) GiB")
        if Probes.powerSource() == "battery" { log("measure: on the battery — plug the adapter in for a time comparable to ours") }

        append(TSV.header.joined(separator: "\t"))
        let outDirectory: URL
        if let out = o.out { outDirectory = URL(fileURLWithPath: out, isDirectory: true) }
        else { outDirectory = Scratch.folder.appendingPathComponent("measure", isDirectory: true) }
        try? FileManager.default.createDirectory(at: outDirectory, withIntermediateDirectories: true)
        defer { if o.out == nil { try? FileManager.default.removeItem(at: outDirectory) } }

        if o.settle > 0 {
            sync()
            log("measure: settling \(o.settle) s")
            Thread.sleep(forTimeInterval: Double(o.settle))
        }

        // The witness is always the default prompt at seed 42: the same picture asked of every series.
        let plan: [(Role, String, Int)] =
            [(.load, MeasureOptions.defaultPrompt, 42), (.witnessHead, MeasureOptions.defaultPrompt, 42)]
            + (1...o.renders).map { (.render, o.prompt(forRender: $0), o.seed) }
            + [(.witnessTail, MeasureOptions.defaultPrompt, 42)]

        var rows: [Row] = [], powers = Set<String>()
        for (n, step) in plan.enumerated() {
            let (role, prompt, seed) = step
            let state = try idle()
            pid = state.pid
            gpuAlone = gpuAlone && state.neuralEngine == false
            let before = Probes.usageWithChildren(of: pid)
            let sampler = Probes.PeakSampler(pid: pid)
            let swap0 = Probes.swapouts()
            var imageAt: Double?, engine: Double?, steps: Int?, path: String?, waited = false
            let t0 = now()
            let (last, _) = send(Self.addLine(prompt: prompt, size: o.size, seed: seed, model: model, references: o.references, extra: o.extra,
                                              out: outDirectory.path)) { line in
                if line["type"] as? String == "image", imageAt == nil {
                    imageAt = now()
                    engine = (line["seconds"] as? NSNumber)?.doubleValue
                    steps = (line["steps"] as? NSNumber)?.intValue
                    path = line["path"] as? String
                    waited = line["waited_for_machine"] as? Bool == true
                }
            }
            let (peak, disk) = sampler.stop()
            let swaps = Probes.swapouts() &- swap0
            guard let imageAt, last?["ok"] as? Bool == true else {
                throw Failure(code: last?["error"] as? String ?? "render",
                              message: last?["message"] as? String ?? "the render did not end")
            }
            // The app's queue waits for another program's render: that wait is not this render's time.
            guard !waited else {
                throw Failure(code: "render_already_running", message: "another program rendered on this Mac during the series: its times mean nothing")
            }
            guard let path, let md5 = Probes.pixelDigest(png: URL(fileURLWithPath: path)) else {
                throw Failure(code: "write", message: "no PNG to read the pixels from (\(path ?? "no path"))")
            }
            if o.out == nil { try? FileManager.default.removeItem(atPath: path) }
            let row = Row(n: n, role: role, model: model, stack: stack, size: o.size, steps: steps, seed: seed,
                          prompt: prompt, wallSeconds: imageAt - t0,
                          engineSeconds: engine, startFootprint: before?.footprint ?? 0, peakSampled: peak,
                          swapouts: swaps, diskRead: disk, md5: md5, neuralEngine: state.neuralEngine, budget: state.budget)
            rows.append(row)
            let power = Probes.powerSource(), thermal = Probes.thermal()
            powers.insert(power)
            append(TSV.line(row, context, power: power, thermal: thermal))
            log(String(format: "measure: %@ %.1f s (engine %@ s)  peak %.2f GiB  swapouts %d  disk read %.1f GB  %@  [%@, %@]",
                       role.rawValue.padding(toLength: 13, withPad: " ", startingAt: 0), row.wallSeconds,
                       engine.map { String(format: "%.1f", $0) } ?? "-", Double(peak) / 1_073_741_824, swaps,
                       Double(disk) / 1e9, String(md5.prefix(10)), power, thermal))
            emit(["type": "render", "n": n, "role": role.rawValue, "seconds": row.wallSeconds, "engine_seconds": engine as Any,
                  "peak_gib": Double(peak) / 1_073_741_824, "swapouts": swaps, "disk_read_bytes": disk, "md5": md5])
        }

        let s = Summary(rows, power: powers, gpuAlone: gpuAlone)
        func f(_ x: Double?, _ digits: Int = 1) -> String { x.map { String(format: "%.\(digits)f", $0) } ?? "-" }
        log("")
        log("summary  \(model) (\(stack)) \(o.size)  \(s.renders) renders   Neural Engine \(TSV.switchText(s.neuralEngine))   B \(gib(s.budget)) GiB")
        log("  median \(f(s.median)) s   fastest \(f(s.fastest)) s   slowest \(f(s.slowest)) s   (the load render: \(f(s.load)) s)")
        log("  witness \(f(s.witnessHead)) s -> \(f(s.witnessTail)) s   drift \(s.drift.map { String(format: "%+.1f %%", $0 * 100) } ?? "-")")
        log(String(format: "  peak %.2f GiB   swapouts %d   disk read %.1f GB   pixels %@", Double(s.peak) / 1_073_741_824, s.swapouts,
                   Double(s.diskRead) / 1e9, s.bitsStable ? "stable (\(s.distinctPictures) distinct)" : "NOT STABLE"))
        for note in s.notes { log("  ! " + note) }

        var summary: [String: Any] = ["renders": s.renders, "peak_gib": Double(s.peak) / 1_073_741_824, "swapouts": s.swapouts,
                                      "disk_read_bytes": s.diskRead, "bits_stable": s.bitsStable, "distinct_pictures": s.distinctPictures,
                                      "notes": s.notes, "neural_engine": s.neuralEngine.map { $0 as Any } ?? NSNull(),
                                      "budget_bytes": s.budget.map { $0 as Any } ?? NSNull()]
        for (k, v) in [("median_seconds", s.median), ("fastest_seconds", s.fastest), ("slowest_seconds", s.slowest),
                       ("load_seconds", s.load), ("witness_head_seconds", s.witnessHead),
                       ("witness_tail_seconds", s.witnessTail), ("witness_drift", s.drift)] { if let v { summary[k] = v } }
        return ["ok": true, "summary": summary]
    }
}
