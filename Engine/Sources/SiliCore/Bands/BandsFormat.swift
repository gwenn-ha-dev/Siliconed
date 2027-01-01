import Foundation

extension BandStage {
    /// **A program of bands in the GPU's two formats, to measure** (`Block.Format`): the same program at one size, planned
    /// in the file's bf16 without a guard and in f16 under it. The one this Mac computes faster is the program's, at any
    /// size, kept as a block's is (`ThisMac.formats`): the ratio moves little with the size — on the M5 Pro a network of
    /// 1152 to 144 channels took in bf16 0.867 of its time in f16 on one plane and 0.876 on one of four times its positions — so that a small one says it
    /// for all, in a second or two once a Mac.
    public struct Formats: Sendable {
        public let name: String
        let file, f16: Candidates

        /// `file`, `f16`: each format's candidates at the size measured, one band's positions each — two heights would be
        /// compared otherwise.
        public init(_ name: String, file: Candidates, f16: Candidates) {
            precondition(file.plans.count == 1 && f16.plans.count == 1, "\(name): formats compared at several bands")
            (self.name, self.file, self.f16) = (name, file, f16)
        }

        /// What the ratio is kept under: both formats' functions, by their bytes, whatever the program is called.
        public var key: String {
            let names = [file, f16].map { c in Set(c.modules.keys.map { $0.split(separator: "-").last! }).sorted().joined(separator: " ") }
            return "format " + Block.digest(Data(names.joined(separator: "\n").utf8))
        }

        /// **The program's format on this Mac**: by its ratio, measured first where this Mac has none, then kept.
        public func measured() async throws -> Block.Format {
            if let ratio = ThisMac.current.ratio(key) { return .chosen(ratio: ratio) }
            let start = DispatchTime.now().uptimeNanoseconds
            Stages.tell(.measuring(stage: name))
            defer { Stages.tell(.measured(stage: name, seconds: Functions.seconds(since: start))) }
            let ratio = try await Block.Format.ratio { try await Self.seconds($0 == .file ? file : f16) }
            // Not written — a full disk —, it is measured again: no reason to refuse the run.
            try? ThisMac.update { $0.keep(ratio: ratio, under: key) }
            return .chosen(ratio: ratio)
        }

        /// The fastest of three runs, a first one before them that compiles; the planes whatever the arena holds: the GPU's
        /// time does not depend on them.
        private static func seconds(_ c: Candidates) async throws -> Double {
            let stage = try await BandStage.open(c)
            var times: [Double] = []
            do {
                for _ in 0..<4 {
                    try Task.checkCancellation()
                    let start = DispatchTime.now().uptimeNanoseconds
                    try await stage.run()
                    times.append(Functions.seconds(since: start))
                }
            } catch {
                _ = await stage.stage.close()
                throw error
            }
            _ = await stage.stage.close()
            return times.dropFirst().min()!
        }
    }
}
