import Foundation

extension Block {
    /// **The GPU's format of a block's Flow forms, for as long as the block is open**: the file's — the Standard's bf16,
    /// the Compact's codes int8 × int8 under bf16 activations (`w8a8`) —, with no guard; or f16 under the guard. The ANE
    /// computes f16 under the guard whatever the GPU's format: one decision, taken when the block is planned and kept while
    /// it is open, only the ANE's share moving in flight.
    ///
    /// Chosen by this Mac's numbers, not by its chip: the GPU's rate in f16 under the guard against its rate in the file's
    /// format (`ThisMac.formats`), f16 where it is faster. Measured on two Macs: the M5 Pro computes bf16 at f16's rate, and
    /// the guard costs ≈ 14 % of a transformer's block (29.1 ms in bf16 against 35.8 under the guard); the M1 Pro computes
    /// bf16 at 2.2 TFLOP/s against 4.0 in f16 (29/11/2026). A precision is never traded: both formats hold the reference's.
    public enum Format: String, Sendable, Codable, CustomStringConvertible {
        case file, f16

        /// **The format of a block on weights of the file's `codes` (the Compact's) or not**, by `ratio`, the GPU's rate
        /// in f16 under the guard over its rate in the file's format: f16 where it is above 1, the file's elsewhere — and
        /// where no ratio was measured, the file's: the base path, f16 a gain this Mac has to show.
        public static func chosen(ratio: Double?) -> Format { (ratio ?? 0) > 1 ? .f16 : .file }

        /// The format this Mac's ratio says for weights of the file's `codes` or not (`ThisMac.formats`).
        public static func chosen(codes: Bool) -> Format { chosen(ratio: ThisMac.current.formats?[key(codes: codes)]) }

        /// The key of a ratio in `ThisMac.formats`: the file's format it is measured against.
        public static func key(codes: Bool) -> String { codes ? "codes" : "bf16" }

        /// How the GPU's functions of the Flow forms are written in it (`Declaration.emission`).
        public var emission: Aicode.Flow.Emission { self == .file ? .plain(.bf16) : .guarded(neural: false) }

        public var description: String { self == .file ? "the file's format" : "f16 under the guard" }
    }
}
