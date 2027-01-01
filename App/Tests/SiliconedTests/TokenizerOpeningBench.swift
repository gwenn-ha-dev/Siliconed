import Foundation
import SiliconedKit
import Testing

// What the queue's door costs the window's thread (`AppState.admit`, on the main actor): `tokenizer.json` is read again for
// each request, never kept. In release, under the machine's token:
//
//     SILICORE_BENCH=1 SILICONED_TOKENIZERS=<folder>[+<folder>…][,…] swift test -c release --filter benchTheTokenizersOpening
//
// A case, between commas: the folders one request opens in turn, a folder it opens twice named twice.
struct TokenizerOpeningBench {
    @MainActor
    @Test(.enabled(if: ProcessInfo.processInfo.environment["SILICORE_BENCH"] != nil))
    func benchTheTokenizersOpening() throws {
        let cases = try #require(ProcessInfo.processInfo.environment["SILICONED_TOKENIZERS"]).split(separator: ",")
        for folders in cases.map({ $0.split(separator: "+").map(String.init) }) {
            // The first brings the files into the cache, and is not counted.
            var milliseconds: [Double] = []
            for draw in 0...10 {
                let time = try ContinuousClock().measure { for folder in folders { _ = try GraphText.opened(folder) } }
                if draw > 0 { milliseconds.append(time / .milliseconds(1)) }
            }
            milliseconds.sort()
            let median = (milliseconds[4] + milliseconds[5]) / 2
            print(String(format: "BENCH tokenizer %@: median %.1f ms, %.1f to %.1f", folders.joined(separator: " + "),
                         median, milliseconds[0], milliseconds[9]))
        }
    }
}
