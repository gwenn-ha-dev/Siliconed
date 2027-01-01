import CoreAI
import Foundation
import Metal
import SiliCore

/// **What a DiT computes in**, the same rule for every family, whose block is written in Flow: the GPU's format the
/// engine fixes for the render — the file's (bf16, or codes int8 × int8 under bf16 activations,
/// no guard) or f16 under the guard (`shared`, the weights `SharedWeights` says) —, and beside the ANE or not
/// (`Block.Share`, the Neural Engine switch), the ANE under the guard on its rows in either (`Block.Declaration.beside`).
package enum Arithmetic: Equatable, Sendable, CustomStringConvertible {
    case file(codes: Bool, Block.Share)
    case shared(SharedWeights, Block.Share)

    /// The ANE's share under the switch: none (the GPU alone); the rows a control says (`CoreAI.neuralEngineRows`);
    /// found in flight.
    static func share(neuralEngine: Bool) -> Block.Share {
        !neuralEngine ? .gpu : CoreAI.neuralEngineRows.map { .told($0) } ?? .inFlight
    }

    /// **What a DiT computes in**: `format`, the one the engine fixes for the render, whatever the switch; the switch gives
    /// the ANE its share in either (in the file's format, beside the GPU: `Block.Declaration.beside`).
    package static func planned(codes: Bool, neuralEngine: Bool, format: Block.Format) -> Arithmetic {
        switch format {
        case .file: return .file(codes: codes, share(neuralEngine: neuralEngine))
        case .f16: return .shared(codes ? .codes : .half, share(neuralEngine: neuralEngine))
        }
    }

    /// **The arithmetic a render of a map takes**: `planned` in the format a control says (`CoreAI.format`), else the one
    /// this Mac's ratio says for its block's form — measured first under `budget` where this Mac has none
    /// (`Block.Format.measured`): a render waits for its format, it never opens in one it would leave at the next.
    static func taken(file: SafeTensors, codes marker: String, budget: Int, _ declaration: (Arithmetic) throws -> Block.Declaration) async throws -> Arithmetic {
        let (codes, neuralEngine) = (Self.codes(file, marker: marker), CoreAI.neuralEngineInForce)
        if let format = CoreAI.format { return planned(codes: codes, neuralEngine: neuralEngine, format: format) }
        func declared(_ format: Block.Format) throws -> Block.Declaration { try declaration(planned(codes: codes, neuralEngine: neuralEngine, format: format)) }
        let format = try await Block.Format.measured(file: try declared(.file), f16: try declared(.f16), files: [file], budget: budget, neural: neuralEngine && !codes)
        return planned(codes: codes, neuralEngine: neuralEngine, format: format)
    }

    /// **A DiT's two formats, to measure** (`Block.Format.Measurement`): its block declared in each, beside the ANE as
    /// the switch says.
    private static func measurement(file: SafeTensors, codes: Bool, neuralEngine: Bool, budget: Int,
                                    _ declaration: (Arithmetic) throws -> Block.Declaration) throws -> Block.Format.Measurement {
        func candidate(_ format: Block.Format) throws -> Block.Format.Measurement.Candidate {
            let a = planned(codes: codes, neuralEngine: neuralEngine, format: format)
            return .init(try declaration(a), share: a.share)
        }
        return .init(file: try candidate(.file), f16: try candidate(.f16), files: [file], budget: budget, neural: neuralEngine && !codes)
    }

    /// **Whether a DiT's file holds int8 codes**: its product `marker` (a key of the file, `.weight` included)
    /// stored I8.
    package static func codes(_ file: SafeTensors, marker: String) -> Bool { file.tensors[marker]?.dtype == "I8" }

    /// **A render's DiT, judged**: its arithmetic (`taken`, its format measured first where this Mac has none), then the block of that
    /// `declaration` judged under `budget` on the floor the process comes back to, `pending` on it (`Block.admit`), nothing
    /// allocated nor read: refused with its figure (`OverBudget`) before any computation of the render. What it judged —
    /// its functions built and named — is what `block` opens. `marker`: the product whose element says the codes
    /// (`codes`). `pending`: what the render's loop will hold beside it (`RenderLoop.held`).
    package static func admit(file: SafeTensors, codes marker: String, budget: Int, pending: Int = 0,
                              _ declaration: (Arithmetic) throws -> Block.Declaration) async throws -> Admitted {
        let arithmetic = try await taken(file: file, codes: marker, budget: budget, declaration)
        let block = try Block.admit(try declaration(arithmetic), files: [file], budget: budget, share: arithmetic.share,
                                    floor: Stage.restingFloor() + pending)
        return Admitted(block: block, arithmetic: arithmetic)
    }

    /// A DiT judged (`admit`): its block's opening and its arithmetic.
    package struct Admitted: Sendable {
        let block: Block.Admitted
        package let arithmetic: Arithmetic
    }

    /// **A render's DiT, opened** from what `admit` judged, on the share its arithmetic says (`Block.open`): its plan
    /// judged again on the floor now, `pending` on it. The format stays the one `admit` took for the render; only the
    /// ANE's share moves in flight.
    package static func block(_ admitted: Admitted, pending: Int = 0) async throws -> (block: Block, arithmetic: Arithmetic) {
        guard let device = MTLCreateSystemDefaultDevice() else { throw ProgramError("no Metal device") }
        return (try await Block.open(device, admitted.block, pending: pending), admitted.arithmetic)
    }

    /// **What `block` would specialize** (`Block.prepare`): the same arithmetic and declaration, nothing allocated. Where
    /// no control says the format and this Mac has no ratio for its block's form: its format measured first, then its
    /// preparation in that format only (`Block.Format.Measurement`); a format known, its pieces at once, counted from the
    /// start.
    package static func prepare(file: SafeTensors, codes marker: String, budget: Int,
                                _ declaration: (Arithmetic) throws -> Block.Declaration) throws -> [Preparation] {
        let (codes, neuralEngine) = (Self.codes(file, marker: marker), CoreAI.neuralEngineInForce)
        let format: Block.Format
        if let f = CoreAI.format {
            format = f
        } else {
            let m = try measurement(file: file, codes: codes, neuralEngine: neuralEngine, budget: budget, declaration)
            guard let ratio = m.ratio else { return [.format(m)] }
            format = .chosen(ratio: ratio, neural: neuralEngine && !codes)
        }
        let arithmetic = planned(codes: codes, neuralEngine: neuralEngine, format: format)
        return try Block.prepare(try declaration(arithmetic), files: [file], budget: budget, share: arithmetic.share)
    }

    /// f16 under the guard, or the file's format (bf16, or codes under bf16).
    package var shared: Bool { if case .shared = self { true } else { false } }
    package var share: Block.Share {
        switch self {
        case .file(_, let s), .shared(_, let s): s
        }
    }
    /// The residual stream's element, and the low-rank factors': f16 under the guard, bf16 in the file's format.
    package var element: NDArray.ScalarType { shared ? .float16 : .bfloat16 }
    /// The GPU's format of the blocks' Flow steps: f16 under the guard, or the file's.
    package var format: Block.Format { shared ? .f16 : .file }

    package var description: String {
        let (name, s) = switch self {
        case .file(let codes, let s): (codes ? "codes in the file's format" : "float", s)
        case .shared(let w, let s): (w == .codes ? "codes" : "float in f16", s)
        }
        return name + (s == .gpu ? "" : s == .inFlight ? ", the ANE in flight" : ", the ANE told")
    }
}
