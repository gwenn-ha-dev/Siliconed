// What `add` and `grid` check alike, on this Mac and on another.

import AppKit
import Foundation
import Measurement
import Observation
import Siliconed
import SilicontrolHelp

extension RemoteControl {
    /// The flags of one command that the other does not take.
    func checkUsage(_ d: AddOrder, grid: Bool) throws {
        if !grid, d.x != nil || d.y != nil || !d.sheet {
            throw Refusal("usage", String(localized: "--x, --y and --no-sheet belong to “silicontrol grid”"), help: "silicontrol help grid")
        }
        if grid, d.x == nil {
            throw Refusal("usage", String(localized: "a grid needs --x (and optionally --y)"), help: "silicontrol help grid")
        }
        if grid, d.batchGiven {
            throw Refusal("usage", String(localized: "a grid’s cell is one image: --batch does not apply"),
                          help: String(localized: "--x seeds=N gives N seeds — silicontrol help grid"))
        }
    }

    /// `--solver` other than Euler: the rack's, so More Solvers on, and a model whose family walks the others
    /// (`AppState.solverFamilies`). `name`: the model's, as the refusal says it.
    func checkSolver(_ solver: Solver, family: Family?, name: String) throws {
        guard solver != .euler else { return }
        guard app.developerMode else {
            throw Refusal("solver", String(localized: "--solver \(solver.rawValue) is offered only when More Solvers is on"),
                          help: String(localized: "turn on More Solvers in Settings (⌘,)"))
        }
        guard family.map(AppState.solverFamilies.contains) == true else {
            throw Refusal("solver", String(localized: "\(name) doesn’t offer the \(solver.rawValue) solver"), help: solverHint)
        }
    }

    /// A solver axis is the rack's Solver swept, so as `--solver` — but with a model axis, a cell of a model walking
    /// Euler alone renders Euler, as in the app.
    func checkSolverAxis(_ g: RenderGrid, family: Family?, name: String) throws {
        guard g.cells.contains(where: { ($0.solver ?? .euler) != .euler }) else { return }
        guard app.developerMode else {
            throw Refusal("solver", String(localized: "a solver axis is offered only when More Solvers is on"),
                          help: String(localized: "turn on More Solvers in Settings (⌘,)"))
        }
        guard g.cells.contains(where: { $0.model != nil }) || family.map(AppState.solverFamilies.contains) == true else {
            throw Refusal("solver", String(localized: "\(name) walks Euler only"), help: solverHint)
        }
    }

    /// The models a solver other than Euler is offered on, as `--model` takes them: read from the families' traits.
    private var solverHint: String {
        let ids = Family.allCases.filter(AppState.solverFamilies.contains).map { ModelCard.of($0).id }.joined(separator: "|")
        return String(localized: "Euler only, or --model \(ids)")
    }

    /// A video's codec: only on a model that makes videos — the rack offers it there alone.
    func checkVideoFormat(_ format: Movie.Format, video: Bool, name: String) throws {
        guard format != .hevc, !video else { return }
        throw Refusal("video_format", String(localized: "\(name) doesn’t make videos"), help: String(localized: "leave out --video-format"))
    }

    /// **`--workaround`, where its button is offered** (`AppState.offersWorkaround`): a family that declares one, a render
    /// that reads no picture — an edit already reads its own. Refused, never ignored. The subjects a text cites are judged
    /// with the text (`refuseCitedWorkaround`).
    func checkWorkaround(_ d: AddOrder, family: Family?, name: String) throws {
        guard d.workaround else { return }
        guard let w = family?.traits.workaround else {
            throw Refusal("workaround", String(localized: "\(name) offers no workaround"), help: String(localized: "leave out --workaround"))
        }
        guard d.references.isEmpty, d.image == nil, d.lastImage == nil else {
            throw Refusal("workaround", String(localized: "the workaround renders without images: \(String(localized: w.note))"),
                          help: String(localized: "leave out --workaround, or the images"))
        }
    }

    /// A text that cites a named subject reads its picture: no workaround beside it.
    func refuseCitedWorkaround(_ d: AddOrder, cites: Bool) throws {
        guard d.workaround, cites else { return }
        throw Refusal("workaround", String(localized: "the workaround renders without images, and the text cites a named subject"),
                      help: String(localized: "leave out --workaround, or the subject"))
    }

    /// The stack as the rack allows it: the window's rule for each strength (`LoRAStrength`), no limit in number — memmax
    /// holds the stack, the render refused before it starts beyond. A strength is finite once parsed (`AddOrder`).
    func checkLoRAs(_ d: AddOrder) throws {
        guard d.loras.allSatisfy({ LoRAStrength.accepts($0.strength, negative: app.negativeLoRAStrengths) }) else {
            throw Refusal("lora", String(localized: "negative LoRA strengths are off"),
                          help: String(localized: "turn on Settings › Advanced › Negative LoRA Strengths (⌘,)"))
        }
    }

    /// A step count with no schedule among `scheduled`, refused with the counts there are.
    func checkSteps(_ n: Int, scheduled: [Int], defaultSteps: Int?) throws {
        guard !scheduled.contains(n) else { return }
        let accepted = scheduled.map(String.init).formatted(.list(type: .or))
        throw Refusal("steps", String(localized: "This model has no schedule for \(String(n)) steps: \(accepted)."),
                      help: defaultSteps.map { String(localized: "--steps \(String($0)) (the model’s \"default_steps\")") })
    }
}
