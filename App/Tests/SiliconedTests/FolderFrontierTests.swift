import Foundation
import XCTest

/// **What renders does not know who asks**: no file of the library's `Model`, `Text`, `Networks` or `Render` names a type
/// that `Interface` (what a window or a command says and shows) or `Remote` (another Mac) declares. Those two read the
/// others; the reverse would make a render depend on how it was asked for.
final class FolderFrontierTests: XCTestCase {
    private static let library = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .appendingPathComponent("../../Sources/SiliconedKit").standardizedFileURL

    /// A string's words are no type's name (« this Mac »).
    private static let literal = #""(?:[^"\\]|\\.)*""#

    /// The files' lines without their comments and strings.
    private func code(under folder: String) throws -> [(name: String, lines: [String])] {
        let root = Self.library.appendingPathComponent(folder)
        let all = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil)?.compactMap { $0 as? URL } ?? []
        let files = all.filter { $0.pathExtension == "swift" }
        XCTAssertFalse(files.isEmpty, folder)
        return try files.map { file in
            (file.lastPathComponent, try String(contentsOf: file, encoding: .utf8).split(separator: "\n", omittingEmptySubsequences: false)
                .map { line in String(line.range(of: "//").map { line[..<$0.lowerBound] } ?? line[...])
                    .replacingOccurrences(of: Self.literal, with: "", options: .regularExpression) })
        }
    }

    func testWhatRendersNamesNothingOfTheInterfaceNorOfAnotherMac() throws {
        // The types declared at the top level; a nested one is named through its owner.
        let declaration = try NSRegularExpression(pattern: #"^(?:(?:public|package|final|private|fileprivate|indirect|@\w+)\s+)*(?:struct|enum|class|actor|protocol|typealias)\s+(\w+)"#)
        var types: Set<String> = []
        for folder in ["Interface", "Remote"] {
            for line in try code(under: folder).flatMap(\.lines) {
                if let m = declaration.firstMatch(in: line, range: NSRange(line.startIndex..., in: line)) {
                    types.insert((line as NSString).substring(with: m.range(at: 1)))
                }
            }
        }
        XCTAssertGreaterThan(types.count, 30)
        let word = try NSRegularExpression(pattern: #"\b[A-Z]\w*"#)
        var hits: [String] = []
        for folder in ["Model", "Text", "Networks", "Render"] {
            for (name, lines) in try code(under: folder) {
                for (i, line) in lines.enumerated() {
                    for m in word.matches(in: line, range: NSRange(line.startIndex..., in: line)) {
                        let said = (line as NSString).substring(with: m.range)
                        if types.contains(said) { hits.append("\(folder)/\(name):\(i + 1): \(said)") }
                    }
                }
            }
        }
        XCTAssertTrue(hits.isEmpty, hits.joined(separator: "\n"))
    }
}
