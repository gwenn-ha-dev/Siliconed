import Foundation
import XCTest
@testable import SiliconedKit

/// **A family lives in its manifest, or its folder**: the interface and the rest of the library read its traits and never
/// name it. A new family is its manifest (and its folder while some of it is code), its case in `Family` and its stages in
/// `Verification` — nothing else.
final class FamilyFrontierTests: XCTestCase {
    private static let sources = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .appendingPathComponent("../../Sources").standardizedFileURL

    private func swiftFiles(under folder: String) -> [URL] {
        let root = Self.sources.appendingPathComponent(folder)
        let all = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil)?.compactMap { $0 as? URL } ?? []
        return all.filter { $0.pathExtension == "swift" }
    }

    /// **The lines of a source without their `//` comments**: one inside a string (`https://…`) is the string's, and what
    /// follows it on the line is code. Raw strings, those of several lines and interpolations are followed.
    static func code(_ text: String) -> [String] {
        enum Place { case string(hashes: Int, long: Bool), interpolation(depth: Int) }
        let c = Array(text.utf8), quote = UInt8(ascii: "\""), hash = UInt8(ascii: "#"), slash = UInt8(ascii: "/"), end = UInt8(ascii: "\n")
        func hashes(at i: Int) -> Int { c[i...].prefix { $0 == hash }.count }
        func long(at i: Int) -> Bool { i + 2 < c.count && c[i + 1] == quote && c[i + 2] == quote }
        var out: [UInt8] = [], places: [Place] = [], i = 0
        func take(_ n: Int) { let to = min(i + n, c.count); out += c[i..<to]; i = to }
        while i < c.count {
            if case .string(let n, let isLong)? = places.last {
                if c[i] == quote, !isLong || long(at: i), hashes(at: min(i + (isLong ? 3 : 1), c.count)) >= n {
                    places.removeLast()
                    take((isLong ? 3 : 1) + n)
                } else if c[i] == UInt8(ascii: "\\"), hashes(at: i + 1) >= n {
                    let next = i + 1 + n
                    if next < c.count, c[next] == UInt8(ascii: "(") { places.append(.interpolation(depth: 0)) }
                    take(2 + n)
                } else {
                    if c[i] == end, !isLong { places.removeLast() } // Not a string after all: the next line starts afresh.
                    take(1)
                }
                continue
            }
            let n = hashes(at: i)
            if i + n < c.count, c[i + n] == quote {
                let isLong = long(at: i + n)
                places.append(.string(hashes: n, long: isLong))
                take(n + (isLong ? 3 : 1))
            } else if c[i] == slash, i + 1 < c.count, c[i + 1] == slash {
                while i < c.count, c[i] != end { i += 1 }
            } else {
                if case .interpolation(let depth)? = places.last {
                    if c[i] == UInt8(ascii: "(") { places[places.count - 1] = .interpolation(depth: depth + 1) }
                    if c[i] == UInt8(ascii: ")") {
                        if depth == 0 { places.removeLast() } else { places[places.count - 1] = .interpolation(depth: depth - 1) }
                    }
                }
                take(max(1, n))
            }
        }
        return String(decoding: out, as: UTF8.self).components(separatedBy: "\n")
    }

    /// A comment is cut where it starts, never inside a string.
    func testACommentIsCutOutsideStringsOnly() {
        let source = [#"let a = "https://x", b = .anima // .krea2"#, #"f("\(g("http://y")) //", .zImage) // no"#, ##"let r = #"\"//"#; h() // no"##,
                      #"let s = """"#, "https://z // kept", #"""" // no"#, "// all of it", #"let e = "\"//" // no"#].joined(separator: "\n")
        XCTAssertEqual(Self.code(source), [#"let a = "https://x", b = .anima "#, #"f("\(g("http://y")) //", .zImage) "#, ##"let r = #"\"//"#; h() "##,
                                           #"let s = """"#, "https://z // kept", #"""" "#, "", #"let e = "\"//" "#])
    }

    /// **What lies outside the families' folders**: the interface, the library but the families' folders and the file
    /// that declares their cases, and the command lines' modules (`silicontrol`, its help, `measure`) — the help's pages
    /// alone exempt, a manual that names the models (what it says of them is held against their traits,
    /// `HelpTraitsTests`).
    private func outside() -> [URL] {
        let folders = Set(Family.allCases.map { "\($0)".prefix(1).uppercased() + "\($0)".dropFirst() })
        let library = swiftFiles(under: "SiliconedKit").filter { file in
            file.lastPathComponent != "Family.swift" && folders.isDisjoint(with: file.pathComponents)
        }
        let pages: Set = ["HelpContract.swift", "HelpRender.swift", "HelpLibrary.swift", "HelpWriter.swift", "HelpLab.swift", "HelpSettings.swift"]
        let tools = ["Silicontrol", "SilicontrolHelp", "Measurement"].flatMap(swiftFiles)
            .filter { !pages.contains($0.lastPathComponent) }
        return library + tools
    }

    /// The code of the interface and of the library outside the families' folders names no family: neither a case of
    /// `Family`, nor a type of a family's folder, nor its identifier in a string. Comments may: they tell what was
    /// measured, on which model.
    func testNothingOutsideAFamilysFolderNamesIt() throws {
        let cases = Family.allCases.map { "\($0)" }                       // zImage, anima, …
        let ids = Family.allCases.map { NSRegularExpression.escapedPattern(for: $0.rawValue) }
        let types = cases.map { $0.prefix(1).uppercased() + $0.dropFirst() }   // ZImage…, Anima…
        let pattern = #"\.("# + cases.joined(separator: "|") + #")\b|\b("# + types.joined(separator: "|") + #")[A-Z]\w*|"("#
            + ids.joined(separator: "|") + #")""#
        let regex = try NSRegularExpression(pattern: pattern)
        let files = swiftFiles(under: "SiliconedApp") + outside()
        XCTAssertGreaterThan(files.count, 100)
        var hits: [String] = []
        for file in files {
            let text = try String(contentsOf: file, encoding: .utf8)
            for (i, code) in Self.code(text).enumerated() {
                if let m = regex.firstMatch(in: code, range: NSRange(code.startIndex..., in: code)) {
                    hits.append("\(file.lastPathComponent):\(i + 1): \((code as NSString).substring(with: m.range))")
                }
            }
        }
        XCTAssertTrue(hits.isEmpty, hits.joined(separator: "\n"))
    }

    /// **No family has a folder in the library**: each is drawn from its manifest alone.
    func testEachFamilyIsItsManifestAlone() {
        let folders = Set(Family.allCases.map { "\($0)".prefix(1).uppercased() + "\($0)".dropFirst() })
        let own = swiftFiles(under: "SiliconedKit").filter { !folders.isDisjoint(with: $0.pathComponents) }
        XCTAssertTrue(own.isEmpty, own.map(\.lastPathComponent).joined(separator: "\n"))
    }

    /// **Nor its words**: no string of the interface or of the command lines' modules writes a family's name, its model's
    /// or its license's, and none of the library outside the families' folders writes its license's — what is said of a family, it declares
    /// (`FamilyPresentation`, `FamilyTraits`), and the interface reads it there. Compared without case: « Qwen-Image-2.1 » in a
    /// sentence is the identifier as much as a name.
    func testNoStringOutsideAFamilysFolderSaysItsNameOrLicense() throws {
        let licenses = Set(ModelCard.allCards.map { $0.license.text.lowercased() })
        let names = Set(ModelCard.allCards.flatMap { m in [m.family.rawValue, m.id, m.family.name, m.name].map { $0.lowercased() } })
        let literal = try NSRegularExpression(pattern: #""(?:[^"\\]|\\.)*""#)
        let all = outside()
        let inLibrary = { (file: URL) in file.path.hasPrefix(Self.sources.appendingPathComponent("SiliconedKit").path + "/") }
        let tools = all.filter { !inLibrary($0) }, library = all.filter(inLibrary)
        var hits: [String] = []
        for (files, words) in [(swiftFiles(under: "SiliconedApp") + tools, licenses.union(names)), (library, licenses)] {
            for file in files {
                let text = try String(contentsOf: file, encoding: .utf8)
                for (i, code) in Self.code(text).enumerated() {
                    for m in literal.matches(in: code, range: NSRange(code.startIndex..., in: code)) {
                        let string = (code as NSString).substring(with: m.range).lowercased()
                        if let word = words.first(where: { string.contains($0) }) {
                            hits.append("\(file.lastPathComponent):\(i + 1): \(word) in \(string)")
                        }
                    }
                }
            }
        }
        XCTAssertTrue(hits.isEmpty, hits.joined(separator: "\n"))
    }

    /// **A stack is installed and judged, never rendered**: nothing that opens or runs a render names one — it reads one file a
    /// component, whichever they are (`Library.weights`).
    func testNoRenderNamesAStack() throws {
        let regex = try NSRegularExpression(pattern: #"\bStack\b|\bstacks?\(|\.stacks\b|\bplaces\(\."#)
        let files = ["Render", "Networks", "Text", "Worker"].flatMap { swiftFiles(under: "SiliconedKit/" + $0) }
            + swiftFiles(under: "SiliconedKit/Model").filter { ["Model.swift", "Chain.swift"].contains($0.lastPathComponent) }
        XCTAssertGreaterThan(files.count, 30)
        var hits: [String] = []
        for file in files {
            for (i, code) in try Self.code(String(contentsOf: file, encoding: .utf8)).enumerated() {
                if regex.firstMatch(in: code, range: NSRange(code.startIndex..., in: code)) != nil { hits.append("\(file.lastPathComponent):\(i + 1)") }
            }
        }
        XCTAssertTrue(hits.isEmpty, hits.joined(separator: "\n"))
    }

    /// No family has a folder: each is drawn from its manifest alone, and says of itself what the interface shows: a sentence, a symbol, and nothing about a stack it does not publish.
    func testEachFamilyDeclaresWhatTheInterfaceSays() {
        for family in Family.allCases {
            let folder = "\(family)".prefix(1).uppercased() + "\(family)".dropFirst()
            XCTAssertTrue(swiftFiles(under: "SiliconedKit/\(folder)").isEmpty, folder)
        }
        for model in ModelCard.allCards {
            let said = model.traits.presentation
            XCTAssertFalse(String(localized: said.blurb).isEmpty, model.id)
            XCTAssertFalse(said.symbol.isEmpty, model.id)
            for stack in Set(said.summaries.keys).union(said.details.keys).union(said.sources.keys) {
                XCTAssertTrue(model.stacks.contains(stack), "\(model.id) says something of \(stack), which it does not publish")
            }
        }
        XCTAssertEqual(Family.default, Family.allCases.first)
        XCTAssertEqual(Infotext.civitaiModelVersion(model: Family.default.rawValue), Family.default.traits.civitaiModelVersion)
        XCTAssertNil(Infotext.civitaiModelVersion(model: "no-such-model"))
        // A new model says its Civitai page, or is named here as having none.
        XCTAssertEqual(ModelCard.allCards.filter { $0.traits.civitaiModelVersion == nil }.map(\.id).sorted(), ["ideogram-4.6", "kromoss"])
    }
}
