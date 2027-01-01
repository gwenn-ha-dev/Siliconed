import Foundation
import SiliCore

/// **A program of planes drawn from its graph** (`GraphBands`): a VAE's decoder or encoder as the reader traced it, cut by
/// the engine into layers of bands and run as a stage of bands (`BandStage`), every weight a resident of the arena. The
/// family gives the program's name, its sizes and the stage's arithmetic; the plane it writes and the plane it reads back
/// are f32 `[C, rows, columns]`.
///
/// **The arithmetic** is the file's (`emission(for:)`), read in its header, never the family's: a VAE in fp32 is emitted in
/// f32, as it is; one in fp16 in f16 under the guard; one in bf16, in fp8 or in codes, its values unfolded
/// (`SafeTensors.vae`), in bf16 without a guard or in f16 under it, the one this Mac computes faster (`format(path:)`,
/// `BandStage.Formats`): the M5 Pro decodes in bf16 in 0.80 to 0.87 of f16's time, the peak 0.4 to 0.9 GiB lower, each
/// picture as near its reference as the pipeline's own bf16.
///
/// **The bands** (`Bands.height`): a layer's band is the tallest power of two whose output holds at most `positions`
/// positions. 2¹⁴ first: Flux's decoder at 1024² was both faster and lighter there than at any taller band (measured
/// on the M1 Pro, by hand: at 2¹⁴ a decoding of 4.71 – 4.81 s, its peak 3485 MiB; at 2¹⁷ the peak 10 040 MiB and
/// the M1 Pro swaps); the shorter ones make room under a small B.
package struct GraphPlanes: Sendable {
    /// The program's graph (`PublishedGraph`), and its assets' prefix.
    package let program: String
    package let name: String

    package static let candidates = [1 << 14, 1 << 13, 1 << 12, 1 << 11]

    /// The sizes its two formats are timed at (`formats`); nil, never timed: f16 under the guard.
    package let timed: [String: Int]?

    package init(program: String, name: String, timed: [String: Int]? = nil) { (self.program, self.name, self.timed) = (program, name, timed) }

    /// **The arithmetic a file of `format` is computed in**, `chosen` the GPU's where it has two (`format(path:)`): the
    /// file's, bf16 without a guard, or f16 under it, the base path of a format never measured.
    package static func emission(for format: WeightFormat?, in chosen: Block.Format? = nil) -> Aicode.Flow.Emission {
        if format == .fp32 { return .plain(.f32) }
        return chosen == .file && twoWays(format) ? .plain(.bf16) : .guarded(neural: false)
    }

    /// Whether a file of `format` may be computed in bf16: not fp32, computed as it is, nor fp16, whose values bf16 would round.
    private static func twoWays(_ format: WeightFormat?) -> Bool { format != nil && format != .fp32 && format != .fp16 }

    /// **The format the file at `path` is computed in on this Mac**: a control's word (`CoreAI.format`), else its ratio's;
    /// nil, never measured, or no choice.
    package func format(path: String) throws -> Block.Format? {
        guard Self.twoWays(WeightFormat.read(at: path)) else { return nil }
        if let said = CoreAI.format { return said }
        guard timed != nil else { return nil }
        let file = try SafeTensors.vae(path, renaming: PublishedGraph.otherNames(program))
        let key = try Self.keys.value([program, path] + file.identity) { try twoFormats(file, path: path).key }
        return ThisMac.current.ratio(key).map { .chosen(ratio: $0) }
    }
    private static let keys = Kept<String>(most: 8)

    /// **Its two formats to measure** (`BandStage.Formats`), where the file at `path` has two and this Mac has not chosen.
    package func unmeasured(path: String) throws -> BandStage.Formats? {
        guard timed != nil, Self.twoWays(WeightFormat.read(at: path)), try format(path: path) == nil else { return nil }
        return try twoFormats(try SafeTensors.vae(path, renaming: PublishedGraph.otherNames(program)), path: path)
    }

    private func twoFormats(_ file: SafeTensors, path: String) throws -> BandStage.Formats {
        func candidates(_ f: Block.Format) throws -> BandStage.Candidates {
            try built(file, f.emission, path: path, sizes: timed!, budget: MemoryBudget.machineCeiling(), positions: Self.candidates[0]).bands
        }
        return BandStage.Formats(name, file: try candidates(.file), f16: try candidates(.f16))
    }

    /// **The format measured where this Mac has none**: a render waits for it, once a Mac. What cannot be timed — a small
    /// memmax — is computed under the guard, not refused.
    package func measure(path: String) async throws { _ = try? await unmeasured(path: path)?.measured() }

    /// **A pass's candidates under `budget`, built once** (`BandStage.candidates`): the program's plan at each band
    /// (`positions`: that one alone), their functions built and named — what `admit` judges and `open` opens.
    package struct Candidates: @unchecked Sendable {
        /// The weights' file, and the sizes the program was planned at.
        package let path: String
        package let sizes: [String: Int]
        let plans: [GraphBands.Plan]
        let positions: [Int]
        fileprivate(set) var bands: BandStage.Candidates
    }

    /// The candidates at `sizes` (the graph's, its domain's), the weights at `path`: the last ones kept (`Kept`), without
    /// their file; `chosen`: the format just measured, else this Mac's (`format(path:)`). Judged on the floor of each render (`admit`, `open`), never kept judged.
    package func candidates(path: String, sizes: [String: Int], budget: Int, positions: Int? = nil, in chosen: Block.Format? = nil) throws -> Candidates {
        let file = try SafeTensors.vae(path, renaming: PublishedGraph.otherNames(program)), emission = Self.emission(for: WeightFormat.read(at: path), in: try chosen ?? format(path: path))
        let key = [program, name, "\(emission)", path, "\(sizes.sorted { $0.key < $1.key })", "\(budget)", positions.map(String.init) ?? "every"] + file.identity
        var c = try Self.kept.value(key) {
            var c = try built(file, emission, path: path, sizes: sizes, budget: budget, positions: positions)
            c.bands = c.bands.on([])
            return c
        }
        c.bands = c.bands.on([file])
        return c
    }
    private static let kept = Kept<Candidates>(most: 2)

    private func built(_ file: SafeTensors, _ emission: Aicode.Flow.Emission, path: String, sizes: [String: Int], budget: Int, positions: Int?) throws -> Candidates {
        let cut = try GraphBands(try PublishedGraph.named(program), sizes: sizes)
        let positions = positions.map { [$0] } ?? Self.candidates
        let plans = positions.map { cut.plan(positions: $0, emission: emission) }
        let label = sizes.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: ", ")
        let bands = try BandStage.candidates("\(name) \(label)", prefix: name, candidates: positions, files: [file], residents: plans[0].residents,
                                             budget: budget) { plans[positions.firstIndex(of: $0)!].bands }
        return Candidates(path: path, sizes: sizes, plans: plans, positions: positions, bands: bands)
    }

    /// Whether `open` would hold, nothing allocated (`BandStage.admit`).
    package func admit(_ c: Candidates) throws { _ = try BandStage.admit(c.bands) }

    /// What `open` would specialize, nothing allocated (`BandStage.prepare`).
    package func prepare(_ c: Candidates) throws -> [Preparation] { try BandStage.prepare(c.bands) }

    /// **The pass of `c`**: the first candidate whose P holds opened (`BandStage.open`); `narrowed`, B took a band
    /// shorter than the preferred.
    package func open(_ c: Candidates) async throws -> (pass: Pass, narrowed: Bool) {
        let stage = try await BandStage.open(c.bands)
        return (Pass(c.plans[stage.candidate], c.positions[stage.candidate], c.sizes, stage), stage.narrowed)
    }

    /// **A pass, its arena filled and its functions loaded**: opened once, run for each input of a batch.
    package final class Pass: @unchecked Sendable {
        package let plan: GraphBands.Plan
        /// The most positions a band's output holds.
        package let positions: Int
        /// The sizes the program was planned at.
        package let sizes: [String: Int]
        let bands: BandStage
        package var stage: SiliCore.Stage { bands.stage }
        /// What Core AI was estimated to hold beside the stage's P when it was chosen (`BandStage.estimate`).
        package var estimate: SiliCore.Stage.Estimate { bands.estimate }

        init(_ plan: GraphBands.Plan, _ positions: Int, _ sizes: [String: Int], _ bands: BandStage) {
            (self.plan, self.positions, self.sizes, self.bands) = (plan, positions, sizes, bands)
        }

        /// The program's input plane (`[C, rows, columns]` f32) to its output plane, the same.
        package func run(_ input: [Float]) async throws -> [Float] {
            bands.write(plan.input, input)
            _ = try await bands.run()
            return bands.values(plan.output)
        }
    }
}
