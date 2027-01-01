import Foundation
import SiliCore

/// **A tokenizer as the template reads it**: a text's identifiers, never cut.
package protocol TextTokenizer {
    func identifiers(_ text: String) -> [Int]
}

extension Tokenizer: TextTokenizer {
    package func identifiers(_ text: String) -> [Int] { encode(text) }
}

extension UnigramTokenizer: TextTokenizer {
    package func identifiers(_ text: String) -> [Int] { encode(text, maxLength: .max) }
}

/// **A tokenizer that cuts as `tokenizers` does under `truncation=True`** (the special tokens kept): what a corpus written
/// under a cut is replayed with (`ModelManifest.TextCheck.corpus`); the render never cuts.
package protocol CuttingTokenizer: TextTokenizer {
    func identifiers(_ text: String, cut: Int) -> [Int]
}

extension UnigramTokenizer: CuttingTokenizer {
    package func identifiers(_ text: String, cut: Int) -> [Int] { encode(text, maxLength: cut) }
}
