import Foundation
import Metal

extension Block {
    /// **The GPU's format of a block's Flow forms, for as long as the block is open**: the file's — bf16,
    /// or int8 codes, int8 × int8 under bf16 activations (`w8a8`) —, with no guard; or f16 under the guard. The ANE
    /// computes f16 under the guard whatever the GPU's format: one decision, taken when the block is planned and kept while
    /// it is open, only the ANE's share moving in flight.
    ///
    /// Chosen by this Mac's numbers, not by its chip: the GPU's rate in f16 under the guard against its rate in the file's
    /// format (`ThisMac.formats`), f16 where it is faster, by the block's form — the guard's price is the block's (its norms,
    /// its stream's updates, its activations), so that two models on one Mac may compute in two formats. Measured on two Macs: the M5 Pro computes bf16 at f16's rate, and
    /// the guard costs ≈ 14 % of a transformer's block (29.1 ms in bf16 against 35.8 under the guard); the M1 Pro computes
    /// bf16 at 2.2 TFLOP/s against 4.0 in f16. A precision is never traded: both formats hold the reference's.
    public enum Format: String, Sendable, Codable, CustomStringConvertible {
        case file, f16

        /// **The format of a block on weights of the file's `codes` or not**, by `ratio`, the GPU's rate
        /// in f16 under the guard over its rate in the file's format: f16 where it is above 1, the file's elsewhere — and
        /// where no ratio was measured, the file's: the base path, f16 a gain this Mac has to show.
        ///
        /// `neural`: a block of floats the ANE computes beside, f16 at a tie too, within what sets two timings of one format apart
        /// (`spread`): the ratio is the GPU's alone, and beside the ANE a GPU in bf16 loses what the ANE brings where one in f16 keeps
        /// it. A transformer of 13 billion weights on the M5 Pro, its ratio read 0.997 then 1.063: 5.8 s a step in bf16 at best, the ANE
        /// at none, 4.84 in f16 beside it. Codes keep their format there: the ANE gains beside it.
        public static func chosen(ratio: Double?, neural: Bool = false) -> Format {
            guard let ratio else { return .file }
            return ratio > (neural ? 1 - spread : 1) ? .f16 : .file
        }

        /// **The format of the block `file` and `f16` declare in each format, its weights in `files`**: the one this Mac's
        /// ratio says (`ThisMac.formats`, by `key`), the ratio measured first where this Mac has none — two blocks' cycles
        /// timed on the GPU alone under `budget` (`cycleSeconds`), once a Mac, then kept. A run asks it before it opens, so that it
        /// never opens in the file's format for want of a ratio and computes the next one in f16, its functions compiled
        /// and its weights read again (the M1 Pro: a transformer on its codes, its first run in the file's
        /// format, the next in f16, compiling at the third). `mac`: what this Mac kept, read for the ratio.
        public static func measured(file: Declaration, f16: Declaration, files: [SafeTensors], budget: Int,
                                    neural: Bool = false, mac: ThisMac = .current) async throws -> Format {
            let key = try key(file, files: files)
            if let ratio = mac.ratio(key) { return chosen(ratio: ratio, neural: neural) }
            guard let device = MTLCreateSystemDefaultDevice() else { throw Failure("no Metal device") }
            let start = DispatchTime.now().uptimeNanoseconds
            Stages.tell(.measuring(stage: file.name))
            defer { Stages.tell(.measured(stage: file.name, seconds: Functions.seconds(since: start))) }
            let ratio = try await ratio { try await cycleSeconds(device, $0 == .file ? file : f16, files: files, budget: budget) }
            // Not written — a full disk —, it is measured again: no reason to refuse the run.
            try? ThisMac.update { $0.keep(ratio: ratio, under: key) }
            return chosen(ratio: ratio, neural: neural)
        }

        /// **The ratio from `cycle`, a format's cycle timed**: each format in turn, over again where its two fastest are
        /// further apart than `spread`, `most` times at most; its fastest kept. A cycle is timed once, a second or so apart
        /// from the other format's: what else the Mac did meanwhile fell on one of the two, and the ratio was kept for good
        /// (one Mac, one system, one block's form in two libraries: 0.35 and 0.95; 2.52 before an update, 1.01 after).
        /// What runs beside only slows a cycle: the fastest is the format's.
        static func ratio(_ cycle: (Format) async throws -> Double) async throws -> Double { try await ratio(.file, over: .f16, cycle) }

        /// The same of any two ways of one computation: `a`'s time over `b`'s.
        static func ratio<Way: Hashable>(_ a: Way, over b: Way, _ time: (Way) async throws -> Double) async throws -> Double {
            var times: [Way: [Double]] = [:]
            for _ in 0..<most {
                for w in [a, b] where !settled(times[w, default: []]) { times[w, default: []].append(try await time(w)) }
            }
            return times[a]!.min()! / times[b]!.min()!
        }
        static let spread = 0.03, most = 5
        static func settled(_ times: [Double]) -> Bool {
            let t = times.sorted()
            return t.count > 1 && t[1] <= t[0] * (1 + spread)
        }

        /// **The key a block's ratio is measured and kept under** (`ThisMac.formats`): its forms' row-wise steps as
        /// each format emits them, at 64 rows — one for a model's float file and its codes whatever the size, the steps
        /// across rows (the attention's, sized by the keys) left out; a low-rank path is the steps' too. Both formats':
        /// a ratio measured under the guard says nothing of a guard written otherwise.
        /// Kept (`Kept`): both formats' steps written again to name a ratio already measured were most of what a run did
        /// before its first call.
        public static func key(_ d: Declaration, files: [SafeTensors]) throws -> String {
            try keys.value(d.identity.map { $0 + files.flatMap(\.identity) }) { try written(d, files: files) }
        }
        private static let keys = Kept<String>(most: 16)

        private static func written(_ d: Declaration, files: [SafeTensors]) throws -> String {
            var bytes = Data()
            for format in [Format.file, .f16] {
                var e = d
                e.emission = format.emission
                for f in try flowing(e, files: files).used {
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
            let budget: Int, neural: Bool
            /// `neural`: `Format.chosen`.
            public init(file: Candidate, f16: Candidate, files: [SafeTensors], budget: Int, neural: Bool = false) {
                (self.file, self.f16, self.files, self.budget, self.neural) = (file, f16, files, budget, neural)
            }

            public var name: String { "the format of \(file.declaration.name)" }
            /// The ratio this Mac keeps under the block's key (`ThisMac.formats`); nil, never measured here.
            public var ratio: Double? { (try? Format.key(file.declaration, files: files)).flatMap { ThisMac.current.ratio($0) } }

            /// The format `ratio` gives it.
            public func chosen(_ ratio: Double) -> Format { .chosen(ratio: ratio, neural: neural) }

            /// **The ratio measured and kept, where this Mac has none under the block's key; then what `open` would
            /// specialize in the format it gives** (`Format.measured`, `Block.prepare`) — the other format's functions
            /// never prepared.
            public func run() async throws -> [Preparation] {
                let format = try await Format.measured(file: file.declaration, f16: f16.declaration, files: files, budget: budget, neural: neural)
                let c = format == .f16 ? f16 : file
                return try Block.prepare(c.declaration, files: files, budget: budget, share: c.share)
            }
        }

        /// **A block's cycle on the GPU alone, in seconds, from one group of each form its cycle uses**: a form's groups
        /// compute the same functions over the same passes (the ratio's key is the form's steps), so one of them gives
        /// every one's time, and the cycle is each form's time by its groups in the cycle. Opened with its `once` groups not of
        /// its cycle and, of its cycle, those alone, and run in the loop's order — those `once` groups first, once,
        /// untimed; then those of the cycle over and over —, so that the ring reads what the loop asks in turn and every
        /// value a step writes keeps its writer; each group once a turn, as a loop runs it (each run is a use of the ring's
        /// order), over the pass of most rows its form serves; its edges not called, the values in the arena whatever they
        /// are: the GPU's time does not depend on them. A group's time: from its first call to its last one's end; the fastest of three
        /// warm (not its first turn, which compiles and reads; not one over which the calls climbed to another height,
        /// `climb`). Not the whole cycle: every group over every pass, three to six cycles a format, was
        /// minutes of a preparation on the M1 Pro, where a transformer of 6 billion weights on its codes runs its client's
        /// cycle in 19.3 s on the GPU alone in the file's format, each group over one pass of three. `groups`: how many of each
        /// form instead of one, in turn — a bench's, which reads other weights at each run.
        static func cycleSeconds(_ device: MTLDevice, _ d: Declaration, files: [SafeTensors], budget: Int, groups most: Int = 1) async throws -> Double {
            guard !d.cycle.isEmpty else { throw Failure("\(d.name): no cycle to time") }
            let formOf = Dictionary(uniqueKeysWithValues: d.groups.map { ($0.name, $0.forms.joined(separator: "+")) })
            var picked: [String] = [], groupsOf: [String: Int] = [:]
            for g in d.cycle {
                let f = formOf[g]!
                if groupsOf[f, default: 0] < most { picked.append(g) }
                groupsOf[f, default: 0] += 1
            }
            // A group the cycle also runs (a prefix's layer, whose keys the cycle reads) is timed in the cycle alone: what its
            // run once kept is values in the arena like any other.
            let before = d.once.filter { !d.cycle.contains($0) }
            var one = d
            // A part of the block: what is kept of the whole is not its own, nor what it reads the whole's.
            (one.identity, one.keepsReadings) = (nil, false)
            one.groups = d.groups.filter { before.contains($0.name) || picked.contains($0.name) }
            (one.once, one.cycle, one.slot) = (before, picked, nil)
            let block = try await Block.open(device, one, files: files, budget: budget, share: .gpu)
            func pass(_ g: String) throws -> String {
                let forms = block.groups[g]!.forms.map { block.forms[$0]! }
                guard let p = one.passes.filter({ p in forms.contains { p.serves($0) } }).max(by: { $0.rows.count < $1.rows.count }) else {
                    throw Failure("\(d.name): no pass serves \(g)'s form")
                }
                return p.name
            }
            var warm: [String: [Double]] = [:]
            do {
                for g in before {
                    try Task.checkCancellation()
                    try await block.run(g, try pass(g))
                }
                for turn in 0..<8 where picked.contains(where: { warm[$0, default: []].count < 3 }) {
                    for g in picked {
                        // A preparation gives way to a call between two groups (`Preparation.stoppable`).
                        try Task.checkCancellation()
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
                let f = formOf[g]!
                return sum + fastest * Double(groupsOf[f]!) / Double(min(groupsOf[f]!, most))
            }
        }

        /// How the GPU's functions of the Flow forms are written in it (`Declaration.emission`).
        public var emission: Aicode.Flow.Emission { self == .file ? .plain(.bf16) : .guarded(neural: false) }

        public var description: String { self == .file ? "the file's format" : "f16 under the guard" }
    }
}
