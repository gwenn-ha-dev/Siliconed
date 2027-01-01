import Foundation
import SiliCore

extension Engine {
    /// **A stage's seconds against the least its operations take alone on this Mac** (`SiliCore.Ceiling`): its floor is
    /// each product, attention and convolution its calls executed, times the seconds one takes alone; what is light —
    /// norms, positions, activations, copies — counts for nothing in it and so shows in the gap. A stage under its floor
    /// is a fault of the measure, told as it comes. An operation this Mac has not timed is named, and nothing is told
    /// against the floor: never an estimate.
    package struct Floor: Sendable, Equatable {
        /// **What a unit's operations take alone**, what of it the arithmetic asked for past the model (`Aicode.Added`);
        /// the seconds it computed, under the debug live switch only.
        package struct Unit: Sendable, Equatable {
            package var floor = 0.0, rotation = 0.0, lowRank = 0.0
            package var busy: Double?
        }

        /// **Where the seconds past the GPU's floor went**, their sum the gap: the GPU idle while its calls waited for
        /// weights the disk had not given; idle for anything else; its calls past their operations' floor — an operation
        /// slower than alone, or the light ones around it: the calls' times do not tell which. What the Mac's own
        /// slowdown took (`mac`) is out of the calls' part, and sums with the three.
        package struct Gap: Sendable, Equatable {
            package let disk, waits, around: Double
        }

        /// **A block's floor with both units at work** (`SiliCore.Stages.Split`), its operations timed beside the other
        /// unit's: the share that could end first and the least it takes, beside the share the engine ended at and the least
        /// that one takes. The first against the block's seconds tells what is left to win; the second against the first,
        /// what the share itself costs. No share is left out for the memory it takes.
        package struct Shared: Sendable, Equatable {
            package struct Share: Sendable, Equatable { package let rows: Int, floor: Double }
            /// The block's, from its first call to its last done; the rows of the share's unit, those it ended at.
            package let seconds: Double
            package let unit, rows: Int
            /// `nil` where an operation is not timed; `kept`, too, where the block ended at no share of the curve.
            package let best, kept: Share?
            /// The operations not timed on this Mac, by their key.
            package let untimed: [String]

            init?(_ w: Work, alone: [String: Double]) {
                guard let s = w.split else { return nil }
                (seconds, unit, rows) = (w.seconds, s.unit, s.rows)
                untimed = s.operations.map(\.key).filter { alone[$0] == nil }.sorted()
                best = s.best(alone: alone).map { Share(rows: $0.rows, floor: $0.seconds) }
                kept = best == nil ? nil : s.seconds(units: s.rows / s.unit, alone: alone).map { [rows] in Share(rows: rows, floor: $0) }
            }
        }

        /// From each engine stage's first call to its last done (`Held.work`).
        package let seconds: Double
        /// `nil` where an operation is not timed; the Neural Engine's, too, where it ran none.
        package let gpu, neuralEngine: Unit?
        /// Under the debug live switch only, every call's end read.
        package let gap: Gap?
        /// **What the Mac's slowdown added to the GPU's floor** (`Witness`): the floor times what the witness took past its
        /// kept seconds. Of the products, attentions and convolutions alone — the witness is one of them —: what slowed the
        /// light operations stays in `Gap.around`. Under 0, the Mac ran faster than when its operations were timed. `nil`
        /// without a witness read against the seconds this floor stands on.
        package let mac: Double?
        /// The operations not timed on this Mac, by their key.
        package let untimed: [String]
        /// Its blocks' floors on both units, under the debug live switch only: one a block the Neural Engine may share.
        package let shared: [Shared]

        /// The GPU's floor over the stage's seconds.
        package var ratio: Double? { gpu.flatMap { seconds > 0 ? $0.floor / seconds : nil } }

        /// `alone`: the seconds of an operation alone, by its key (`ThisMac.operations`). `nil` for a stage that told no
        /// operations. `witness`: the render's, once timed again.
        package init?(_ h: Held, alone: [String: Double], witness: Witness? = nil) {
            guard let operations = h.operations, !operations.isEmpty else { return nil }
            let untimed = Set(operations.map(\.operation.key)).filter { alone[$0] == nil }.sorted()
            let runs = h.cycles.compactMap(\.occupancy) + h.traces.flatMap(\.runs)
            let read = !runs.isEmpty && runs.allSatisfy { $0.unread == 0 && $0.ringWait != nil }
            func unit(neural: Bool) -> Unit? {
                let mine = operations.filter { $0.operation.neural == neural }
                guard untimed.isEmpty, !neural || !mine.isEmpty else { return nil }
                var u = Unit()
                for e in mine {
                    let s = Double(e.runs) * alone[e.operation.key]!
                    u.floor += s
                    switch e.operation.added {
                    case .rotation: u.rotation += s
                    case .lowRank: u.lowRank += s
                    case nil: break
                    }
                }
                if read { u.busy = runs.reduce(0) { $0 + (neural ? $1.ane : $1.gpu) } }
                return u
            }
            let gpu = unit(neural: false), seconds = h.work.reduce(0) { $0 + $1.seconds }
            // Kept under another power source, or timed anew since: a slowdown from other seconds than the floor's.
            let slowdown = witness.flatMap { alone[$0.operation.key] == $0.kept ? $0.slowdown : nil }
            let mac = gpu.flatMap { u in slowdown.map { u.floor * ($0 - 1) } }
            gap = gpu.flatMap { u in
                u.busy.map { busy in
                    let disk = runs.reduce(0) { $0 + ($1.ringWait ?? 0) }
                    return Gap(disk: disk, waits: seconds - busy - disk, around: busy - u.floor - (mac ?? 0))
                }
            }
            (self.seconds, self.gpu, self.neuralEngine, self.mac, self.untimed) = (seconds, gpu, unit(neural: true), mac, untimed)
            shared = h.work.compactMap { Shared($0, alone: alone) }
        }
    }

    /// **What a render's floors need timed**: the operations its calls executed, whoever asked for them, their runs summed;
    /// then those of the shares its blocks did not run at, no run (`Floor.Shared`).
    package static func asked(_ held: [Held]) -> [Executed] {
        let ran = held.flatMap { $0.operations ?? [] }.map { Executed($0.operation.alone, runs: $0.runs) }
        return Executed.summed(ran + held.flatMap(\.work).compactMap(\.split).flatMap(\.operations).map { Executed($0, runs: 0) })
    }

    /// **One operation of a render timed again after it, against the seconds this Mac keeps of it**: the same function,
    /// the same way, so what differs is the Mac — its heat, its frequency, its power — and not the engine. It reads the Mac
    /// as it is after the render, not over it.
    package struct Witness: Sendable, Equatable {
        package let operation: Ceiling.Operation
        /// Its seconds as kept, then now.
        package let kept, seconds: Double
        package init(operation: Ceiling.Operation, kept: Double, seconds: Double) {
            (self.operation, self.kept, self.seconds) = (operation, kept, seconds)
        }

        /// Over 1, the Mac is slower than when the operation was timed.
        package var slowdown: Double { seconds / kept }

        /// **The operation a render is judged on**: the GPU's that weighs the most in its floor, of those timed. `nil`: none is.
        package static func choice(_ held: [Held], alone: [String: Double]) -> Ceiling.Operation? {
            Executed.summed(held.flatMap { $0.operations ?? [] }.map { Executed($0.operation.alone, runs: $0.runs) })
                .filter { !$0.operation.neural }
                .map { ($0.operation, Double($0.runs) * (alone[$0.operation.key] ?? 0)) }
                .filter { $0.1 > 0 }.max { $0.1 < $1.1 }?.0
        }
    }
}
