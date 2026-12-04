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

        /// **The format of the block `file` and `f16` declare in each format, its weights in `files`**: the one this Mac's
        /// ratio says (`ThisMac.formats`, by `key`), the ratio measured first where this Mac has none — two blocks' cycles
        /// timed on the GPU alone under `budget` (`cycleSeconds`), once a Mac, then kept —; the file's for a block of steps
        /// written by hand, outside the vocabulary: the engine emits no other. A run asks it before it opens, so that it
        /// never opens in the file's format for want of a ratio and computes the next one in f16, its functions compiled
        /// and its weights read again (03/12/2026, the M1 Pro: a transformer on its codes, its first run in the file's
        /// format, the next in f16, compiling at the third). `mac`: what this Mac kept, read for the ratio.
        public static func measured(file: Declaration, f16: Declaration, files: [SafeTensors], budget: Int,
                                    mac: ThisMac = .current) async throws -> Format {
            guard file.forms.contains(where: \.flows) else { return .file }
            let key = try key(file, files: files)
            if let ratio = mac.formats?[key] { return chosen(ratio: ratio) }
            guard let device = MTLCreateSystemDefaultDevice() else { throw Failure("no Metal device") }
            let start = DispatchTime.now().uptimeNanoseconds
            Stages.tell(.measuring(stage: file.name))
            defer { Stages.tell(.measured(stage: file.name, seconds: Functions.seconds(since: start))) }
            let ratio = try await cycleSeconds(device, file, files: files, budget: budget)
                / cycleSeconds(device, f16, files: files, budget: budget)
            try ThisMac.update { $0.formats = ($0.formats ?? [:]).merging([key: ratio]) { $1 } }
            return chosen(ratio: ratio)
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
            /// specialize in the format it gives** (`Format.measured`, `Block.prepare`) — the other format's functions
            /// never prepared.
            public func run() async throws -> [Preparation] {
                let format = try await Format.measured(file: file.declaration, f16: f16.declaration, files: files, budget: budget)
                let c = format == .f16 ? f16 : file
                return try Block.prepare(c.declaration, files: files, budget: budget, share: c.share)
            }
        }

        /// **A block's cycle on the GPU alone, in seconds, from one group of each form its cycle uses**: a form's groups
        /// compute the same functions over the same passes (the ratio's key is the form's steps), so one of them gives
        /// every one's time, and the cycle is each form's time by its groups in the cycle. Opened with its `once` groups and,
        /// of its cycle, those alone, and run in the loop's order — the `once` groups first, once, untimed; then
        /// those of the cycle over and over —, so that the ring reads what the loop asks in turn and every value a step
        /// writes keeps its writer; each group once a turn, as a loop runs it (each run is a use of the ring's order), over
        /// the pass of most rows its form serves; its edges not called, the values in the arena whatever they are: the GPU's
        /// time does not depend on them. A group's time: from its first call to its last one's end; the fastest of three
        /// warm (not its first turn, which compiles and reads; not one over which the calls climbed to another height,
        /// `climb`). Not the whole cycle: every group over every pass, three to six cycles a format, was
        /// minutes of a preparation on the M1 Pro, where a transformer of 6 billion weights on its codes runs its client's
        /// cycle in 19.3 s on the GPU alone in the file's format (02/12/2026), each group over one pass of three.
        static func cycleSeconds(_ device: MTLDevice, _ d: Declaration, files: [SafeTensors], budget: Int) async throws -> Double {
            guard !d.cycle.isEmpty else { throw Failure("\(d.name): no cycle to time") }
            let formOf = Dictionary(uniqueKeysWithValues: d.groups.map { ($0.name, $0.form) })
            var picked: [String] = [], groupsOf: [String: Int] = [:]
            for g in d.cycle {
                let f = formOf[g]!
                if groupsOf[f] == nil { picked.append(g) }
                groupsOf[f, default: 0] += 1
            }
            var one = d
            one.groups = d.groups.filter { d.once.contains($0.name) || picked.contains($0.name) }
            (one.cycle, one.slot) = (picked, nil)
            let block = try await Block.open(device, one, files: files, budget: budget, share: .gpu)
            func pass(_ g: String) throws -> String {
                let form = block.forms[block.groups[g]!.form]!
                guard let p = one.passes.filter({ $0.serves(form) }).max(by: { $0.rows.count < $1.rows.count }) else {
                    throw Failure("\(d.name): no pass serves \(g)'s form")
                }
                return p.name
            }
            var warm: [String: [Double]] = [:]
            do {
                for g in one.once { try await block.run(g, try pass(g)) }
                for turn in 0..<8 where picked.contains(where: { warm[$0, default: []].count < 3 }) {
                    for g in picked {
                        let (p, height) = (try pass(g), block.height)
                        let start = DispatchTime.now().uptimeNanoseconds
                        try await block.run(g, p)
                        await block.settled()
                        if turn > 0 && block.height == height { warm[g, default: []].append(Functions.seconds(since: start)) }
                    }
                }
            } catch {
                await block.close()
                throw error
            }
            await block.close()
            return try picked.reduce(0) { sum, g in
                guard let fastest = warm[g]?.min() else { throw Failure("\(d.name): \(g) never ran warm in eight turns") }
                return sum + fastest * Double(groupsOf[formOf[g]!]!)
            }
        }

        /// How the GPU's functions of the Flow forms are written in it (`Declaration.emission`).
        public var emission: Aicode.Flow.Emission { self == .file ? .plain(.bf16) : .guarded(neural: false) }

        public var description: String { self == .file ? "the file's format" : "f16 under the guard" }
    }
}
