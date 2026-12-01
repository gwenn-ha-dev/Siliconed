import Foundation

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
        /// the file's format emits them, at 64 rows — one for a model and its variant (its codes) whatever the size, the
        /// steps across rows (the attention's, sized by the keys) left out; a low-rank path is the steps' too.
        public static func key(_ d: Declaration, files: [SafeTensors]) throws -> String {
            var plain = d
            plain.emission = Format.file.emission
            let told = try flowing(plain, files: files)
            var bytes = Data()
            for f in told.used where f.flows {
                for s in f.steps where s.unit == .either { bytes += try f.module(s.name, Build(rows: 64)).trimmed().bytecode() }
            }
            guard !bytes.isEmpty else { throw Failure("\(d.name): no row-wise Flow step to key its format by") }
            return "format " + digest(bytes)
        }

        /// How the GPU's functions of the Flow forms are written in it (`Declaration.emission`).
        public var emission: Aicode.Flow.Emission { self == .file ? .plain(.bf16) : .guarded(neural: false) }

        public var description: String { self == .file ? "the file's format" : "f16 under the guard" }
    }
}
