// `trace`: what the last render's engine stages recorded under Debug Live, as JSON.

import Foundation
import SiliconedKit

extension RemoteControl {
    /// The calls' buckets: their length, then each one's start and rates (a bucket where no call ran is absent).
    static func computeJSON(_ s: Engine.MachineSeries) -> [String: Any] {
        ["step": Response.number(s.step, 4),
         "buckets": s.compute.map { b -> [String: Any] in
             ["at": Response.number(Double(b.index) * s.step, 4), "ane_tflops": Response.number(b.ane / s.step / 1e12, 3),
              "gpu_tflops": Response.number(b.gpu / s.step / 1e12, 3)]
         }]
    }

    static func traceJSON(_ h: Engine.Held, alone: [String: Double]?, witness: Engine.Witness? = nil) -> [String: Any] {
        var o: [String: Any] = ["stage": stageName(h.stage), "compiled_s": Response.number(h.compilation, 3)]
        o["memory"] = ["budget_bytes": h.budget, "process_bytes": h.process, "held_bytes": h.held, "counted_bytes": h.counted,
                       "neural_engine_bytes": h.neuralMemory ?? NSNull()] as [String: Any]
        o["work"] = h.work.map { w -> [String: Any] in
            ["tflops": Response.number(w.tflops, 3), "seconds": Response.number(w.seconds, 4),
             "end": w.end.map { Response.number($0, 4) } ?? NSNull(), "ane_fraction": Response.number(w.aneFraction, 3)]
        }
        o["floor"] = alone.flatMap { Engine.Floor(h, alone: $0, witness: witness) }.map(floorJSON) ?? NSNull()
        o["operations"] = h.operations.map { $0.map(operationJSON) } ?? NSNull()
        if !h.cycles.isEmpty {
            o["cycles"] = h.cycles.enumerated().map { n, c -> [String: Any] in
                var e: [String: Any] = ["index": n + 1, "ane_rows": c.rows, "rows": c.shareable, "seconds": Response.number(c.seconds, 4),
                                        "end": c.end.map { Response.number($0, 4) } ?? NSNull(), "tflops": Response.number(c.tflops, 3),
                                        "ane_tflops": c.neuralEngine.map { Response.number($0, 3) } ?? NSNull(),
                                        "gpu_tflops": c.gpu.map { Response.number($0, 3) } ?? NSNull()]
                e["occupancy"] = c.occupancy.map(occupancyJSON) ?? NSNull()
                return e
            }
        }
        if !h.traces.isEmpty {
            o["engine_stages"] = h.traces.map { t -> [String: Any] in
                func pieces(_ p: [Engine.StageTrace.Piece]) -> [[String: Any]] {
                    p.map { ["name": $0.name, "seconds": Response.number($0.seconds, 4)] }
                }
                return ["name": t.name, "opened": t.opened.map { Response.number($0, 4) } ?? NSNull(),
                        "closed": t.closed.map { Response.number($0, 4) } ?? NSNull(),
                        "opening": pieces(t.opening), "closing": pieces(t.closing), "runs": t.runs.map(occupancyJSON)]
            }
        }
        return o
    }

    /// A stage's floor: its seconds, each unit's operations alone and what of them the arithmetic added, the ratio, what
    /// the Mac's slowdown added, where the rest went, the operations not timed.
    static func floorJSON(_ f: Engine.Floor) -> [String: Any] {
        func unit(_ u: Engine.Floor.Unit) -> [String: Any] {
            ["floor": Response.number(u.floor, 4), "busy": u.busy.map { Response.number($0, 4) } ?? NSNull(),
             "added": ["rotation": Response.number(u.rotation, 4), "low_rank": Response.number(u.lowRank, 4)]]
        }
        return ["complete": f.untimed.isEmpty, "untimed": f.untimed, "seconds": Response.number(f.seconds, 4),
                "ratio": f.ratio.map { Response.number($0, 3) } ?? NSNull(),
                "gpu": f.gpu.map(unit) ?? NSNull(), "ane": f.neuralEngine.map(unit) ?? NSNull(),
                "mac": f.mac.map { Response.number($0, 4) } ?? NSNull(),
                "gap": f.gap.map { ["disk": Response.number($0.disk, 4), "waits": Response.number($0.waits, 4),
                                    "around": Response.number($0.around, 4)] as [String: Any] } ?? NSNull(),
                "two_units": f.shared.map(sharedJSON)]
    }

    /// A block's floor on both units: the share that could end first, the one the engine ended at, the least each takes.
    private static func sharedJSON(_ s: Engine.Floor.Shared) -> [String: Any] {
        func share(_ x: Engine.Floor.Shared.Share?) -> Any {
            x.map { ["ane_rows": $0.rows, "floor": Response.number($0.floor, 4)] as [String: Any] } ?? NSNull()
        }
        return ["complete": s.untimed.isEmpty, "untimed": s.untimed, "seconds": Response.number(s.seconds, 4), "unit": s.unit,
                "ane_rows": s.rows, "best": share(s.best), "kept": share(s.kept),
                "ratio": s.best.flatMap { s.seconds > 0 ? Response.number($0.floor / s.seconds, 3) : nil } ?? NSNull()]
    }

    /// An operation as `trace` and `ceilings` name it: its key, its unit, its FLOP once, its runs in the render, what the
    /// arithmetic added it for.
    static func operationJSON(_ e: Engine.Executed) -> [String: Any] {
        var o: [String: Any] = ["operation": e.operation.key, "unit": e.operation.neural ? "ane" : "gpu", "flop": e.operation.flops, "runs": e.runs]
        if let added = e.added { o["added"] = added }
        return o
    }

    /// An occupancy: its seconds, each unit's busy seconds, where each stood idle, what the ANE waited for its copies,
    /// each step's calls on each unit.
    static func occupancyJSON(_ x: Engine.Occupancy) -> [String: Any] {
        func idle(_ i: Engine.Occupancy.Idle) -> [String: Any] {
            ["across_alone": Response.number(i.acrossAlone, 4), "at_groups": Response.number(i.atGroups, 4),
             "between": Response.number(i.between, 4), "inside": i.inside.map { Response.number($0, 4) } ?? NSNull(), "outside": Response.number(i.outside, 4)]
        }
        return ["seconds": Response.number(x.seconds, 4), "ane_busy": Response.number(x.ane, 4), "gpu_busy": Response.number(x.gpu, 4),
                "ane_idle": idle(x.aneIdle), "gpu_idle": idle(x.gpuIdle), "ane_waited_copies": Response.number(x.copyWait, 4),
                "gpu_waited_disk": x.ringWait.map { Response.number($0, 4) } ?? NSNull(), "unread": x.unread,
                "steps": x.steps.map { s -> [String: Any] in
                    ["unit": s.unit, "name": s.name, "calls": s.calls, "rows": s.rows,
                     "seconds": Response.number(s.seconds, 5), "tflops": Response.number(s.tflops, 3)]
                }]
    }
}

/// **What `trace`, `ceilings` and `witness` answer of a render of this Mac's**, whoever asks: its terminal, or a Mac that follows it.
@MainActor enum RenderTimings {
    /// **`trace`: the render under way's, or the last one's**, stage by stage: what each engine stage's calls executed
    /// over their spans (`Engine.Held.work`, in every render), what it held against what its plan counted, and under Debug Live (`AppState.debugLive`, `set
    /// debug-live`) each DiT step's units — busy, idle and where, step by step (`Engine.Occupancy`) —, the runs of calls
    /// outside the steps (the text encoder's layers, the decoder's bands), each engine stage's opening and close piece by
    /// piece. Seconds on the render's clock (`MachineSeries`, from its start). Beside them, in every render, what the calls
    /// executed in time (`MachineSeries.compute`): each bucket's start and each unit's TFLOP/s over it. And each stage's
    /// seconds against its operations' alone (`Engine.Floor`), as `ceilings` timed them on the Mac that
    /// rendered. The Mac's own slowdown is told apart from the engine's once `witness` was asked.
    static func trace(_ m: Measures, _ app: AppState) -> [String: Any] {
        let alone = CoreAI.ceilings(app.library)
        return ["ok": true, "debug_live": app.debugLive, "stages": m.held.map { RemoteControl.traceJSON($0, alone: alone, witness: m.witness?.witness) },
                "witness": m.witness.map(RemoteControl.witnessJSON) ?? NSNull(), "compute": RemoteControl.computeJSON(m.series)]
    }
}
