import CryptoKit
import Foundation
import Siliconed
import SiliCore
import Synchronization

// **The memory of a render, stage by stage** — `siliconed check <model> memory [--size 1024]`.
//
// A render is a few of the engine's stages: the text, [the image,] the DiT, the decoder, one beside the one before it
// where B holds both (`SiliCore.Stage.beside`), after it otherwise. The engine plans each under B before it allocates (P = the floor + the arena, `SiliCore.Stage.plan`) and reads Core AI's
// share while it runs, keeping weights in memory while B holds them with a margin beside (`Stage.signal`); this stage
// renders one picture and reads what the process really held while each lived (`StageWatch`).
//
//     a stage      the footprint at its most           what the stage kept in flight left the margin it counts
//                  ≤ B − the margin (64 MiB)
//     the render   the footprint at its most ≤ B       the budget, on this Mac
//     the swap     no page swapped out                 a render under B that swaps is not under B
//
// No golden: the stage is judged against the plan's own word. `--reference <image>`: an edit of that picture instead, at
// the format the app derives from it (`DenoisingModule.editFormat`, capped to `editingSurface`, `--size` unused), its
// encoder's stage among the others.

enum MemoryStages {
    static let all: [Stage] = ModelCard.allCards.map(stage) + Family.allCases.filter { $0.traits.writer != nil }.map(writer)

    /// **The prompt of the memory, preparation and import checks of `card`**: the short one, or for a model that
    /// refuses a short prompt (`Family.Traits.shortPrompt`) the same scene written out, past its floor — the short one
    /// made these checks fail on it before any computation.
    static func prompt(_ card: ModelCard) -> String { card.family.traits.shortPrompt == nil ? short : detailed }
    static let short = "a lighthouse on a cliff at dusk, waves breaking on the rocks below, a warm light in its window"
    static let detailed = """
        A tall white lighthouse stands on the edge of a steep granite cliff at dusk, its red lantern room catching the \
        last orange light of the setting sun. Below the cliff, heavy dark-green waves break against jagged black rocks, \
        throwing white spray and foam high into the cold air. A single small window halfway up the tower glows with a \
        warm yellow light, as if a keeper were still at work inside. The sky fades from deep amber near the horizon to \
        violet and then to a dark blue overhead, where the first faint stars appear between thin, wind-torn clouds. \
        Tufts of pale grass and low heather cover the clifftop, bent by the wind, and a narrow gravel path winds from \
        the lighthouse door toward the bottom left corner of the frame. A few seabirds glide along the cliff face. The \
        scene is photographed with a wide-angle lens from slightly below, sharp from the rocks to the lantern, with \
        natural contrast, fine detail in the stone and the water, and a quiet, solitary mood.
        """

    /// **The size a render of `card` is checked at** (here and `prepared`): its first format, the size it renders.
    static func sizes(_ card: ModelCard) -> [String] { [Stage.rendered(card.id)] }

    static func stage(_ card: ModelCard) -> Stage {
        Stage(
            model: card.id, name: "memory",
            proves: "one render's memory, stage by stage (text, DiT, decoder): the footprint at its most while each lived against B less the margin its stage keeps, the process's footprint against B, no page swapped out",
            sizes: sizes(card), options: ["--reference"], oracle: nil, weights: ["text encoder", "DiT", "VAE"],
            rule: "each stage's footprint stays under B less 64 MiB; the process's under B (¾ · RAM − 2 GiB); no swap-out"
        ) { invocation in
            let report = Report(title: "\(card.id) memory \(invocation.extras["--reference"] == nil ? invocation.size : "edit")")
            let model = try Model.named(card.id, in: Library.processWide)
            let asked = ProcessInfo.processInfo.environment["SILICONED_MEMORY_PROMPT"]
            var request = Request(asked ?? prompt(card), width: invocation.width, height: invocation.height)
            if let path = invocation.extras["--reference"] {
                let reference = try ImageRGB(contentsOf: URL(fileURLWithPath: path))
                let d = model.chain.denoising
                guard d.maxReferences > 0 else { throw Skip("\(card.id) reads no reference") }
                let f = d.editFormat(referenceWidth: reference.width, referenceHeight: reference.height)
                let (w, h) = Format.cappedForEditing(width: f.width, height: f.height, surface: d.editingSurface)
                (request.width, request.height, request.references) = (w, h, [reference])
                print("edit of \(reference.width)×\(reference.height) at \(w)×\(h)")
            }
            let watch = StageWatch()
            let ledger = lettingGo()
            // Each stage's opening said piece by piece: the stage it waited beside or for, the wait for the footprint.
            Stages.tracing = true
            defer { ledger.cancel(); Stages.tracing = false }
            let render: Engine.Render
            do { render = try await Engine().render(request, model: model) } catch { watch.stop(); throw error }
            watch.stop()
            // The picture's digest: two renders of one plan give the same one.
            let md5 = render.image.pixels.withUnsafeBytes { Insecure.MD5.hash(data: $0) }.map { String(format: "%02x", $0) }.joined()
            print("image md5 \(md5.prefix(12))")
            let t = render.timings
            print(String(format: "timings: text %.1f s, denoising %.1f s, decoding %.1f s, total %.1f s; ANE %.0f %%",
                         t.text, t.denoising, t.decoding, t.total, 100 * (render.footprints.neuralEngine ?? 0)))
            // What Core AI specialized for the render, stage by stage: the first render of a plan's functions pays it.
            print("compiled: " + render.footprints.stages.map { "\($0.stage.rawValue) \(String(format: "%.1f", $0.compilation)) s" }.joined(separator: ", "))
            flight(watch.heard)
            judge(watch.heard, report)
            return report
        }
    }

    /// **The prompt writer's memory**, the same judgment on one writing: a rewrite, or with `--describe <image>` a
    /// description, under the product's own limits (the caches are planned for the longest answer).
    static func writer(_ family: Family) -> Stage {
        Stage(
            model: family.rawValue, name: "writer-memory",
            proves: "one writing's memory (a rewrite; with --describe <image>, a description): the footprint at its most while each of its stages lived against B less the margin, the process's footprint against B, no page swapped out",
            options: ["--describe"], oracle: nil, weights: ["text encoder"],
            rule: "each stage's footprint stays under B less 64 MiB; the process's under B (¾ · RAM − 2 GiB); no swap-out"
        ) { invocation in
            let report = Report(title: "\(family.rawValue) writer-memory")
            guard let writer = PromptWriter(library: Library.processWide) else { throw Skip("no writer installed") }
            let request: PromptWriter.Request
            if let path = invocation.extras["--describe"] {
                let image = try PromptWriterImage.rgb8(from: Data(contentsOf: URL(fileURLWithPath: path)))
                request = .describe(image: image, instruction: PromptWriterInstructions.instruction(for: family, .describe), ask: "")
            } else {
                request = .rewrite(text: short, instruction: PromptWriterInstructions.instruction(for: family, .rewrite))
            }
            let watch = StageWatch()
            var tokens = 0
            do {
                for try await event in writer.write(request) { if case .finished(_, let n) = event { tokens = n } }
            } catch { watch.stop(); throw error }
            watch.stop()
            print("wrote \(tokens) tokens")
            judge(watch.heard, report)
            return report
        }
    }

    static func gib(_ bytes: Int) -> Double { Double(bytes) / Double(1 << 30) }

    /// **What the process holds as each stage opens and closes, and as a closed stage's memory leaves**: the footprint,
    /// the graphics ledger within it, the arenas alive, the heaps of arenas let go that something still holds — where a
    /// stage's floor holds what the stages before it left (a reading short by what leaves while it runs); each opening's
    /// pieces (`Stages.tracing`): the stage it went beside or waited for, its wait for the footprint.
    static func lettingGo() -> Stages.Observation {
        let start = DispatchTime.now().uptimeNanoseconds
        @Sendable func line(_ what: String) {
            print(String(format: "%6.2f s  %@: footprint %.2f GiB, graphics %.2f, arenas alive %.2f, heaps let go still held %.2f",
                         Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9, what, gib(SiliCore.Memory.footprint()),
                         gib(SiliCore.Memory.graphics()), gib(SiliCore.Arena.alive), gib(SiliCore.Arena.lingering)))
        }
        return Stages.observe { event in
            switch event {
            case .opened(let plan):
                line("opened \(plan.declaration.name)")
            case .traced(.opening(let stage, _, let pieces)):
                print("        \(stage) opened through " + pieces.map { String(format: "%@ %.3f s", $0.name, $0.seconds) }.joined(separator: ", "))
            case .closed(let plan, _, _):
                line("closed \(plan.declaration.name)")
                for wait in [0.5, 2.0, 5.0] {
                    Task.detached {
                        try? await Task.sleep(for: .seconds(wait))
                        line("  \(wait) s past the close of \(plan.declaration.name)")
                    }
                }
            default:
                break
            }
        }
    }

    /// **The ANE in flight, cycle by cycle**, for each engine stage whose block could share its rows: the ANE's rows of
    /// each cycle and its seconds, what its start loaded (a share moved, taller calls).
    static func flight(_ heard: [StageWatch.Entry]) {
        for e in heard {
            guard let first = e.cycles.first, first.shareable > 0 else { continue }
            let cycles = e.cycles.map { c in
                String(format: "%d %.2f s", c.rows, c.seconds)
                    + (c.moved.map { String(format: " (moved, %.2f s)", $0) } ?? "")
                    + (c.climbed.map { String(format: " (climbed, %.2f s)", $0) } ?? "")
                    + (c.calls.map { String(format: " [ANE %.2f, GPU beside %.2f, alone %.2f]", $0.ane, $0.beside, $0.alone) } ?? "")
            }
            print("flight \(e.name): the ANE's rows of \(first.shareable) by \(first.unit), each cycle: " + cycles.joined(separator: ", "))
            // Each cycle's calls step by step: a call's fixed cost and its rate, read apart on a line through the steps.
            for (n, c) in e.cycles.enumerated() {
                guard let steps = c.calls?.steps, !steps.isEmpty else { continue }
                print("calls \(e.name) cycle \(n + 1) at \(c.rows) rows: " + steps.map {
                    String(format: "%@ %@ %d calls %d rows %.5f s %.4g FLOP", $0.unit, $0.name, $0.calls, $0.rows, $0.seconds, Double($0.flops))
                }.joined(separator: "; "))
            }
        }
    }

    /// What an engine stage is held to: its B less the margin its stage keeps (`Stage.margin`). P, the socle it allocated,
    /// is said beside: what it kept in flight past P is the stage's to decide under B (`Stage.signal`).
    static func bar(_ e: StageWatch.Entry) -> (bytes: Int, unit: String) { (e.budget - SiliCore.Stage.margin, "GiB, B − 64 MiB") }

    /// Each engine stage's footprint at its most against its B less the margin, to the MiB, what its plan counted
    /// said beside; then the process against B and the swap. Nothing heard: the stage opened no engine stage, and says so.
    static func judge(_ heard: [StageWatch.Entry], _ report: Report) {
        guard !heard.isEmpty else { return report.add(Judge.holds("an engine stage", false, note: "the render opened none")) }
        for e in heard {
            let note = String(format: "%+d MiB; P %.2f GiB over a floor of %.2f; %@; %.1f s",
                              (e.peak - bar(e).bytes) / (1 << 20), gib(e.p), gib(e.floor),
                              e.ring > 0 ? "a ring of \(e.ring), \(e.kept) groups kept" : "every group kept",
                              e.seconds)
            report.add(Judge.bound(e.name, gib(e.peak), gib(bar(e).bytes), unit: bar(e).unit, note: note))
        }
        report.add(Judge.bound("the process", gib(heard.map(\.peak).max() ?? 0), gib(MemoryBudget.machineCeiling()), unit: "GiB, B"))
        report.add(swap(heard))
    }

    /// No page swapped out while the stages lived (the Mac's counter: nothing else computes under the token).
    static func swap(_ heard: [StageWatch.Entry]) -> Measure {
        Judge.bound("swap", Double(heard.reduce(0) { $0 + $1.swapouts }), 0, unit: "pages swapped out")
    }

    /// **The memory rule on any stage's engine stages** (`Stage.execute`): each holds no more than its B less the margin,
    /// whatever the control proves — a stage past it is found by the first control that opens it, not by the one written
    /// to look. Two lines: the engine stage nearest its bar (`bar`) or furthest past it, and the swap. Nothing where the control
    /// opened no engine stage.
    static func rule(_ heard: [StageWatch.Entry]) -> [Measure] {
        guard let worst = heard.max(by: { $0.peak - bar($0).bytes < $1.peak - bar($1).bytes }) else { return [] }
        let note = String(format: "%@, %+d MiB; %d engine stage%@", worst.name, (worst.peak - bar(worst).bytes) / (1 << 20),
                          heard.count, heard.count == 1 ? "" : "s")
        return [Judge.bound("memory", gib(worst.peak), gib(bar(worst).bytes), unit: bar(worst).unit, note: note), swap(heard)]
    }
}
