import Foundation
import Metal

extension Block {
    /// **The GPU's format of a block's Flow forms, for as long as the block is open**: the file's — the Standard's bf16,
    /// the Compact's codes int8 × int8 under bf16 activations (`w8a8`) —, with no guard; or f16 under the guard. The ANE
    /// computes f16 under the guard whatever the GPU's format: one decision, taken when the block is planned and kept while
    /// it is open, only the ANE's share moving in flight.
    ///
    /// Chosen by this Mac's numbers, not by its chip: the GPU's rate in f16 under the guard against its rate in the file's
    /// format (`ThisMac.formats`), f16 where it is faster, by the block's form — the guard's price is the block's (its norms,
    /// its stream's updates, its activations), so that two models on one Mac may compute in two formats. Measured on two Macs: the M5 Pro computes bf16 at f16's rate, and
    /// the guard costs ≈ 14 % of a transformer's block (29.1 ms in bf16 against 35.8 under the guard); the M1 Pro computes
    /// bf16 at 2.2 TFLOP/s against 4.0 in f16 (29/11/2026). A precision is never traded: both formats hold the reference's.
    public enum Format: String, Sendable, Codable, CustomStringConvertible {
        case file, f16

        /// **The format of a block on weights of the file's `codes` (the Compact's) or not**, by `ratio`, the GPU's rate
        /// in f16 under the guard over its rate in the file's format: f16 where it is above 1, the file's elsewhere — and
        /// where no ratio was measured, the file's: the base path, f16 a gain this Mac has to show.
        public static func chosen(ratio: Double?) -> Format { (ratio ?? 0) > 1 ? .f16 : .file }

        /// **The format this Mac's ratio says for the block `d` declares**, its weights in `files` (`ThisMac.formats`, by
        /// `key`); the file's for a block of steps written by hand, outside the vocabulary: the engine emits no other.
        public static func chosen(_ d: Declaration, files: [SafeTensors], measured: ThisMac = .current) throws -> Format {
            guard d.forms.contains(where: \.flows) else { return .file }
            return chosen(ratio: measured.formats?[try key(d, files: files)])
        }

        /// **The key a block's ratio is measured and kept under** (`ThisMac.formats`): its Flow forms' row-wise steps as
        /// each format emits them, at 64 rows — one for a model and its variant (its codes) whatever the size, the steps
        /// across rows (the attention's, sized by the keys) left out; a low-rank path is the steps' too. Both formats':
        /// a ratio measured under the guard says nothing of a guard written otherwise.
        public static func key(_ d: Declaration, files: [SafeTensors]) throws -> String {
            var bytes = Data()
            for format in [Format.file, .f16] {
                var e = d
                e.emission = format.emission
                for f in try flowing(e, files: files).used where f.flows {
                    for s in f.steps where s.unit == .either { bytes += try f.module(s.name, Build(rows: 64)).trimmed().bytecode() }
                }
            }
            guard !bytes.isEmpty else { throw Failure("\(d.name): no row-wise Flow step to key its format by") }
            return "format " + digest(bytes)
        }

        /// **A block's ratio to measure, then its preparation in the format it gives** (`Preparation.format`): the block
        /// declared in each format, and the share it opens at in it. Measured where its key has no ratio on this Mac, once.
        public struct Measurement: Sendable {
            public struct Candidate: Sendable {
                let declaration: Declaration
                let share: Share
                public init(_ declaration: Declaration, share: Share) { (self.declaration, self.share) = (declaration, share) }
            }
            let file, f16: Candidate
            let files: [SafeTensors]
            let budget: Int
            public init(file: Candidate, f16: Candidate, files: [SafeTensors], budget: Int) {
                (self.file, self.f16, self.files, self.budget) = (file, f16, files, budget)
            }

            public var name: String { "the format of \(file.declaration.name)" }
            /// The ratio this Mac keeps under the block's key (`ThisMac.formats`); nil, never measured here.
            public var ratio: Double? { (try? Format.key(file.declaration, files: files)).flatMap { ThisMac.current.formats?[$0] } }

            /// **The ratio measured and kept, where this Mac has none under the block's key; then what `open` would
            /// specialize in the format it gives** (`Block.prepare`) — the other format's functions never prepared.
            public func run() async throws -> [Preparation] {
                let key = try Format.key(file.declaration, files: files)
                if ThisMac.current.formats?[key] == nil {
                    guard let device = MTLCreateSystemDefaultDevice() else { throw Failure("no Metal device") }
                    let ratio = try await Format.warmCycle(device, file.declaration, files: files, budget: budget)
                        / Format.warmCycle(device, f16.declaration, files: files, budget: budget)
                    try ThisMac.update { $0.formats = ($0.formats ?? [:]).merging([key: ratio]) { $1 } }
                }
                let c = Format.chosen(ratio: ThisMac.current.formats?[key]) == .f16 ? f16 : file
                return try Block.prepare(c.declaration, files: files, budget: budget, share: c.share)
            }
        }

        /// **A block's warm cycle on the GPU alone, in seconds**: opened as its client opens it, its cycle's groups run over
        /// the passes their forms serve, its edges not called — the values in the arena whatever they are: the GPU's time
        /// does not depend on them —, the fastest of its warm cycles, two at least (`Block.warmSeconds`: not its first, nor
        /// one that climbed to a taller call): five cycles or six in all (a transformer of 28 layers at 4096 rows on the
        /// M5 Pro, its codes: 0.64 s a cycle in the file's format, 0.80 under the guard, 01/12/2026). What the block keeps
        /// on this Mac is its own, under its own keys.
        static func warmCycle(_ device: MTLDevice, _ d: Declaration, files: [SafeTensors], budget: Int) async throws -> Double {
            guard !d.cycle.isEmpty else { throw Failure("\(d.name): no cycle to time") }
            let block = try await Block.open(device, d, files: files, budget: budget, share: .gpu)
            do {
                for _ in 0..<6 where block.warmSeconds.count < 2 {
                    for g in d.cycle {
                        let form = block.forms[block.groups[g]!.form]!
                        for p in d.passes where p.serves(form) { try await block.run(g, p.name) }
                    }
                }
            } catch {
                await block.close()
                throw error
            }
            await block.close()
            guard let fastest = block.warmSeconds.min() else { throw Failure("\(d.name): no warm cycle in six") }
            return fastest
        }

        /// How the GPU's functions of the Flow forms are written in it (`Declaration.emission`).
        public var emission: Aicode.Flow.Emission { self == .file ? .plain(.bf16) : .guarded(neural: false) }

        public var description: String { self == .file ? "the file's format" : "f16 under the guard" }
    }
}
