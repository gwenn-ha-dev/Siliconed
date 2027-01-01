// **An image's file name, bounded.** A name is at most 255 bytes on APFS and HFS+; a stack of long LoRAs passed it, and
// the save failed (issue 27). The name is a label for the Finder: the PNG's metadata keeps the whole stack (`lora`).
//
//     fits             krea2-lora-a@1.30-lora-b@0.55-1024x1024-4125581106
//     too long         krea2-lora-a@1.30-lora-b@0.55-lora+5-3fa2c1-1024x1024-4125581106
//                                                    └ the LoRAs left out: their count, a hash of them with their strengths
//     first too long   krea2-lora-a_very_long_na-lora+7-9b04e2-1024x1024-4125581106      (cut on a character)
//
// The LoRAs are kept whole, in the stack's order, while they fit; the model and the tail (steps, edit, size, seed,
// variations) are always written. The hash keeps two different stacks under two different names: a series varying a
// LoRA the name leaves out still names each image apart.

import CryptoKit
import Foundation

public enum FileName {
    /// The stem's most bytes: room left under 255 for `-<n>` (a name taken) and the longest extension.
    public static let stemBytes = 200

    /// `model`, the LoRAs' pieces (`lora-<name>[@<strength>]`) and the tail, joined by `-`, in at most `stemBytes` bytes of UTF-8.
    public static func stem(model: String, loras: [String], tail: [String]) -> String {
        let full = ([model] + loras + tail).joined(separator: "-")
        guard full.utf8.count > stemBytes else { return full }
        // As many whole LoRAs as fit, the most first.
        for kept in stride(from: loras.count - 1, through: 1, by: -1) {
            let name = ([model] + loras[..<kept] + [summary(loras[kept...], shown: 0)] + tail).joined(separator: "-")
            if name.utf8.count <= stemBytes { return name }
        }
        // Not even the first whole: it is cut, the rest summed up.
        if let first = loras.first {
            let rest = summary(loras[...], shown: 1)
            let room = stemBytes - ([model, rest] + tail).joined(separator: "-").utf8.count - 1
            if room > "lora-".utf8.count {
                return ([model, prefix(first, bytes: room), rest] + tail).joined(separator: "-")
            }
        }
        // The model and the tail alone too long: the name cut, its hash after.
        let hash = digest(full)
        return prefix(full, bytes: stemBytes - hash.utf8.count - 1) + "-" + hash
    }

    /// `lora+<n>-<hash>`: the LoRAs not written whole (`shown` of them partly written), and a hash of them all.
    private static func summary(_ left: ArraySlice<String>, shown: Int) -> String {
        let hash = digest(left.joined(separator: "-"))
        let out = left.count - shown
        return out > 0 ? "lora+\(out)-\(hash)" : hash
    }

    /// Six hex digits of the text's sha256: one name in sixteen million shared by two different stacks.
    private static func digest(_ text: String) -> String {
        SHA256.hash(data: Data(text.utf8)).prefix(3).map { String(format: "%02x", $0) }.joined()
    }

    /// The text's longest prefix of whole characters in at most `bytes` bytes of UTF-8.
    private static func prefix(_ text: String, bytes: Int) -> String {
        var used = 0
        var end = text.startIndex
        for i in text.indices {
            let n = text[i].utf8.count
            guard used + n <= bytes else { break }
            used += n
            end = text.index(after: i)
        }
        return String(text[..<end])
    }
}
