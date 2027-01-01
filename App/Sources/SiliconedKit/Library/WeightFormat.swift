import Foundation
import SiliCore

/// **How a module's weights are stored on this Mac**, read from what is installed — the dtypes of the file's matrices, weighted by
/// their values — and never deduced from a file's name. It is the **storage**: what the products compute in is the
/// family's graph.
///
/// A file keeps a few tensors in another form (norms, embeddings, a modulation in bf16): the format is the one that holds most of the
/// values of the matrices, and the label is its exact name (`int8`, `bf16`…), the same in every language.
package enum WeightFormat: String, Codable, Sendable, CaseIterable {
    case int8, bf16, fp16, fp32
    /// 8-bit floats, a scale a matrix: computed in int8, or in bf16 beside layers in floats (`SafeTensors.requantized`); a VAE's in bf16.
    case fp8
    /// 4-bit codes, two a byte (`CodeNotes`), a scale a row, or a scale a group on a row's (`asym_w4a8_int8`): the format of a file as soon as one of its modules is
    /// in it. A code of 4 bits at its row's scale is an int8 code at that scale: products compute int4 as int8
    /// (`SafeTensors.coded`), a VAE unfolds both (`SafeTensors.vae`).
    case int4
    /// A GGUF's blocks, by their bits (`Q5_K`, `Q5_0`: q5): computed in bf16, in int8 at 4 bits or less
    /// (`SafeTensors.requantized`).
    case q8, q6, q5, q4, q3, q2
    /// 4-bit floats, a scale for 16 of them (the engine's `NVFP4`): computed in int8, or in bf16 beside layers in floats
    /// (`SafeTensors.requantized`).
    case nvfp4

    /// The bits of a GGUF's values; nil for another format.
    package var bits: Int? {
        switch self {
        case .q8: 8
        case .q6: 6
        case .q5: 5
        case .q4: 4
        case .q3: 3
        case .q2: 2
        default: nil
        }
    }

    /// The format of ggml's type `dtype` (`Q4_K`, `IQ4_XS`); nil for another.
    static func blocks(_ dtype: String) -> WeightFormat? {
        GGUF.Blocks(rawValue: dtype) == nil ? nil : WeightFormat(rawValue: dtype.drop { $0 == "I" }.prefix(2).lowercased())
    }

    /// The exact name, verbatim.
    package var label: String { rawValue }

    // ── reading ──

    /// **The format of safetensors headers** (`F32`, `F16`, `BF16`, `F8_E4M3`, `I8`), a file's or its shards' together. `nil` for
    /// headers with no matrix.
    package static func read(safetensorsHeaders headers: [[String: Any]]) -> WeightFormat? {
        if headers.map(CodeNotes.init(header:)).contains(where: { !$0.halved.isEmpty || !$0.grouped.isEmpty }) { return .int4 }
        var values: [WeightFormat: Int] = [:]
        let formats: [String: WeightFormat] = ["BF16": .bf16, "F16": .fp16, "F32": .fp32, "F8_E4M3": .fp8, "I8": .int8]
        for header in headers {
            for (name, raw) in header where name != "__metadata__" {
                guard let entry = raw as? [String: Any], let shape = entry["shape"] as? [Int], shape.count >= 2,
                      let dtype = entry["dtype"] as? String, var count = SafeTensors.byteCount(shape, width: 1) else { continue }
                let four = NVFP4.holds(name, dtype, beside: { (header[$0] as? [String: Any])?["dtype"] as? String })
                guard let format = four ? .nvfp4 : formats[dtype] ?? blocks(dtype) else { continue }
                if four { count = count.multipliedReportingOverflow(by: 2).overflow ? .max : 2 * count }
                // A header's shapes are only what it says: two of them can pass every integer.
                let (sum, over) = values[format, default: 0].addingReportingOverflow(count)
                values[format] = over ? .max : sum
            }
        }
        // The class holding most of the values wins; ties go to the smaller form, so that the result does not depend on the dictionary's order.
        return values.max { ($0.value, $1.key.rawValue) < ($1.value, $0.key.rawValue) }?.key
    }

    /// The format of a published file on disk — a safetensors, or the shards behind an index (`MapWeights.files`) — by its
    /// headers (8 bytes of length, then JSON) and its notes on its codes (`CodeNotes`); `nil` when unreadable.
    package static func read(at path: String) -> WeightFormat? { formats.value(path) { parsed(path) } }
    private static let formats = ReadOnce<WeightFormat?>()

    private static func parsed(_ path: String) -> WeightFormat? {
        let files = MapWeights.files(path).filter { !$0.hasSuffix(".index.json") }, headers = files.compactMap(SafeTensors.header)
        guard !headers.isEmpty else { return nil }
        let notes = CodeNotes(files)
        return notes.halved.isEmpty && notes.grouped.isEmpty ? read(safetensorsHeaders: headers) : .int4
    }
}

/// **The storage of each module of a model**: the DiT, the text encoder, and the VAE — whose file also holds the image encoder.
package struct WeightFormats: Codable, Sendable, Equatable {
    package var dit: WeightFormat?
    package var text: WeightFormat?
    package var vae: WeightFormat?
    package init(dit: WeightFormat? = nil, text: WeightFormat? = nil, vae: WeightFormat? = nil) {
        self.dit = dit; self.text = text; self.vae = vae
    }

    /// **The formats read, as a preparation knows them** (`RenderOrder.preparationKey`, `CoreAI.markPrepared`): each
    /// module's format.
    package var version: String { [dit, text, vae].map { $0?.label ?? "none" }.joined(separator: "/") }

    /// Read from what `library` has installed for `card`: its DiT, its encoder, its VAE.
    package static func read(card: ModelCard, in library: Library) -> WeightFormats { read(library.places(card), in: library) }

    /// Of the files at `places`.
    package static func read(_ places: [Component: String], in library: Library) -> WeightFormats {
        func read(_ c: Component) -> WeightFormat? { places[c].flatMap { WeightFormat.read(at: $0.hasPrefix("/") ? $0 : library.map($0)) } }
        return WeightFormats(dit: read(.dit), text: read(.text), vae: read(.vae))
    }
}
