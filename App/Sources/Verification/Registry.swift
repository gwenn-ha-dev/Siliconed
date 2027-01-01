import Foundation
import SiliconedKit
import SiliCore

// **The registry: every stage that is verified, in one list.** `silicheck list` prints it, the
// help is read from it, the verification guide's table is its Markdown, and the maintainer's closing run
// walks it. A stage that is not here is not verified.
//
//     silicheck list [--markdown]
//     silicheck <model> <stage> [options]      one stage (Invocation.swift: the options)

package enum Registry {
    /// In the order a reader meets them: each model from its text to its image.
    package static let stages: [CheckedStage] = GraphStages.all(.zImage) + GraphStages.all(.anima) + GraphStages.all(.krea2) + GraphStages.all(.mossImage) + GraphStages.all(.qwenImage21) + GraphStages.all(.ideogram46) + GraphStages.all(.flux2Klein4B) + GraphStages.all(.flux2Klein9B) + GraphStages.all(.h3Image) + GraphStages.all(.h3) + RestorerStages.all + BandStages.all + MemoryStages.all + PreparedStages.all + ImportStages.all
}

/// `silicheck …`: the dispatch. Returns the process's exit code. `stages`: the registry, or the
/// registry and a maintainer's own stages beside it.
package enum CheckCommand {
    /// **`silicheck` itself**: what computes is under B (`MemoryBudget`, `SILICONED_MEMORY_BUDGET_GB`): past it, the process
    /// stops — P is written before the start: a stop past B is a fault to find, not a cut to retry.
    package static func main(_ arguments: [String]) async -> Int32 {
        if let asset = Functions.askedApart(arguments) { return await Functions.answerApart(asset) }
        Functions.executable = Bundle.main.executableURL
        _ = MemoryBudget.machineCeiling()
        CoreAI.place(.processWide)
        // Core AI's first call, paid before any stage reads its floor.
        if let first = arguments.first, !["list", "help", "--help", "-h"].contains(first) { await CoreAI.witness() }
        return await run(arguments)
    }

    package static func run(_ arguments: [String], stages all: [CheckedStage] = Registry.stages) async -> Int32 {
        guard let first = arguments.first else { print(usage); return 64 }
        switch first {
        case "help", "--help", "-h":
            print(usage)
            return 0
        case "list":
            print(arguments.dropFirst().first == "--markdown" ? markdown(all) : table(all))
            return 0
        case "write":
            return await WriterRuns.run(Array(arguments.dropFirst()))
        default:
            let stages = all.filter { $0.model == first }
            guard !stages.isEmpty else {
                return unknown("model '\(first)'", among: all.reduce(into: []) { if !$0.contains($1.model) { $0.append($1.model) } })
            }
            guard let name = arguments.dropFirst().first, !name.hasPrefix("--") else {
                return await inTurn(everyStage(stages, Array(arguments.dropFirst())))
            }
            guard let stage = stages.first(where: { $0.name == name }) else {
                return unknown("stage '\(name)' of \(first)", among: stages.map(\.name))
            }
            return await stage.execute(Array(arguments.dropFirst(2))).exitCode
        }
    }

    static let usage = """
        silicheck list [--markdown]              every verified stage: what it proves, its rule, its oracle
        silicheck <model> [--size S] [--goldens DIR]   every stage, at every size the model's oracle `all` writes
        silicheck <model> <stage> [--size 512|1024|WxH] [--goldens DIR] …
        silicheck write REQUESTS.jsonl OUT.jsonl [--presence P] [--tokens N]   the writer on requests of one's own, unjudged
        A stage without --size is checked at its first size, the one its model renders: 1024² (H3-Image 2048², H3 768×512).
        Exit codes: 0 passed · 1 failed · 2 skipped (an input is missing, said) · 64 usage.
        """

    /// `check <model>`: each stage at each of its sizes (or at `--size` alone, where the stage has it) and
    /// in each of its variants — what the oracle's `all` writes.
    static func everyStage(_ stages: [CheckedStage], _ arguments: [String]) -> [(String, CheckedStage, [String])] {
        let size = arguments.firstIndex(of: "--size").flatMap { arguments.indices.contains($0 + 1) ? arguments[$0 + 1] : nil }
        return stages.flatMap { stage in
            (size.map { stage.sizes.contains($0) ? [$0] : [] } ?? stage.sizes).flatMap { s in
                stage.variants.map { variant in
                    let sized = size == nil && stage.sizes.count > 1 ? ["--size", s] : []
                    let title = ["\(stage.model) \(stage.name)"] + (stage.sizes.count > 1 ? [s] : []) + variant
                    return (title.joined(separator: " "), stage, sized + variant + arguments)
                }
            }
        }
    }

    /// Runs one after the other. A failure outranks a skip that comes after it: 64, then 1, then 2, then 0.
    private static func inTurn(_ runs: [(title: String, stage: CheckedStage, arguments: [String])]) async -> Int32 {
        var codes: Set<Int32> = []
        for run in runs {
            print("\n── \(run.title)")
            codes.insert(await run.stage.execute(run.arguments).exitCode)
        }
        return [64, 1, 2].first(where: codes.contains) ?? 0
    }

    private static func unknown(_ what: String, among: [String]) -> Int32 {
        FileHandle.standardError.write("✗ unknown \(what): \(among.joined(separator: " · "))\n".data(using: .utf8)!)
        return 64
    }

    /// The registry for a terminal: one stage per block.
    static func table(_ stages: [CheckedStage]) -> String {
        stages.map { s in
            """
            \(s.model) \(s.name)  [\(s.sizes.joined(separator: " · "))]
                \(s.proves)
                rule: \(s.rule)
                oracle: \(s.oracle ?? "none — judged against its definition")
                weights: \(s.weights.isEmpty ? "none" : s.weights.joined(separator: ", "))
            """
        }.joined(separator: "\n")
    }

    /// The registry as the verification guide's table.
    static func markdown(_ stages: [CheckedStage]) -> String {
        var lines = ["| Stage | Proves | Rule | Oracle | Weights |", "|---|---|---|---|---|"]
        for s in stages {
            // A `|` inside a cell (`max |Δ|`) would end it.
            let cell = { (text: String) in text.replacingOccurrences(of: "|", with: "\\|") }
            lines.append("| `\(s.model) \(s.name)` | \(cell(s.proves)) | \(cell(s.rule)) | "
                         + (s.oracle.map { "`\($0)`" } ?? "—") + " | "
                         + (s.weights.isEmpty ? "—" : s.weights.joined(separator: ", ")) + " |")
        }
        return lines.joined(separator: "\n")
    }
}
