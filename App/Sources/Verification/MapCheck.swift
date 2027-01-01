import Foundation
import SiliconedKit
import SiliCore

// **Which file a check judges, and whether it is the one the golden was made for.** The float stack's goldens come
// from the reference's bf16 weights; a file of other weights (int8 codes) rounds differently by construction, and
// judged against that golden it fails for what it is, not for a fault. So every stage names its file in its first line
// and a file of another stack than its golden's is skipped, with what to do.
//
//     map ~/Library/Application Support/Siliconed/store/anima-turbo-v1.1.safetensors · 3.9 GB · bfloat16 (bf16 weights)

extension WeightFormat {
    /// The stack whose references judge a file in this format; `nil`, none does: neither stack is written in it.
    package var stack: Stack? {
        switch self {
        case .bf16, .fp16, .fp32: .float
        case .int8: .int8
        case .fp8, .int4, .q8, .q6, .q5, .q4, .q3, .q2, .nvfp4: nil
        }
    }
}

/// What the header says of a map.
package struct MapSummary: Sendable {
    package let path: String
    package let bytes: Int
    /// Tensor count by dtype.
    package let dtypes: [String: Int]
    /// The weights' format, as the library and a render read it; `nil`, a file of no matrix.
    package let format: WeightFormat?
    package var stack: Stack? { format?.stack }

    package init(path: String, bytes: Int, dtypes: [String: Int], format: WeightFormat?) {
        (self.path, self.bytes, self.dtypes, self.format) = (path, bytes, dtypes, format)
    }

    /// Reads the table alone: a publisher's file or shards — its weights counted by type, what is not a weight (`U8`: a
    /// quantization's note) left out.
    package init(path: String) throws {
        var counts: [String: Int] = [:]
        let names = ["BF16": "bfloat16", "F16": "float16", "F32": "float32", "I8": "int8"]
        let files = MapWeights.files(path).filter { !$0.hasSuffix(".index.json") }
        for file in files {
            guard FileManager.default.fileExists(atPath: file) else { throw MissingFile(file, .published) }
            guard let header = SafeTensors.header(file) else { throw SafeTensors.Unreadable.header(file, "none the format allows") }
            for (key, value) in header where key != "__metadata__" {
                if let dtype = (value as? [String: Any])?["dtype"] as? String, let name = names[dtype] { counts[name, default: 0] += 1 }
            }
        }
        self.init(path: path, bytes: MapWeights.files(path).reduce(0) { $0 + (Library.fileSize($1) ?? 0) }, dtypes: counts,
                  format: WeightFormat.read(at: path))
    }

    /// The line a check prints before it judges: path, size, the weights' types.
    package var line: String {
        let types = dtypes.sorted { $0.value != $1.value ? $0.value > $1.value : $0.key < $1.key }
            .map { dtypes.count == 1 ? $0.key : "\($0.key) ×\($0.value)" }.joined(separator: ", ")
        return "map \(Library.withoutHome(path)) · " + String(format: "%.1f GB", Double(bytes) / 1e9)
            + " · \(types.isEmpty ? "no tensor table" : types) (\(format?.label ?? "no") weights)"
    }

    /// Why this map cannot be judged against a golden made for `golden`; `nil` when it can. The one
    /// place that decides it — a golden of another stack (an int8 stack's) passes its own here.
    package func mismatch(golden: Stack) -> String? {
        guard stack != golden else { return nil }
        guard let stack else { return "this map holds \(format?.label ?? "no") weights: no stack is judged in them, no golden is written for them" }
        return "this map holds \(format?.label ?? "no") weights, the golden was made for the \(golden.rawValue) stack's — "
            + "its error against the reference would be the quantization's, not a fault; "
            + "judge it with the \(stack.rawValue) stack's (--stack \(stack.rawValue))"
    }
}

package enum MapCheck {
    /// Prints the map's line and refuses it (`Skip`) when it is not the golden's stack. A file no stack is written in (a
    /// GGUF, an int4) is judged only on references written for that very file (`own`): the caller named both.
    @discardableResult
    package static func use(_ path: String, golden: Stack, own: Bool = false) throws -> String {
        let summary = try MapSummary(path: path)
        print(summary.line)
        if own, summary.stack == nil, summary.format != nil { return path }
        if let why = summary.mismatch(golden: golden) { throw Skip(why) }
        return path
    }
}
