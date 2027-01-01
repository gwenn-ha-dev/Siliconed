import Testing
@testable import SiliconedKit

struct PromptChangeTests {
    private func change(_ a: String, _ b: String) -> [String]? { PromptChange(a, b).map { [$0.from, $0.to] } }

    @Test func onlyTheWordsThatChangeAreSaid() {
        #expect(change("a woman in black neoprene, a yellow board", "a woman in a yellow raincoat, a yellow board") == ["black neoprene", "a yellow raincoat"])
        #expect(change("a quay", "a quay") == nil)
        #expect(change("a quay", "a dune") == ["quay", "dune"])
    }

    @Test func whatIsAddedOrTakenOutHasNoOtherSide() {
        #expect(change("a quay", "a quay, at night") == ["", "at night"])
        #expect(change("a red, red fox", "a red fox") == ["red", ""])
        #expect(change("", "a dune") == ["", "a dune"])
    }

    @Test func aWordIsWhole() {
        #expect(change("une femme rit", "une femme riait") == ["rit", "riait"])
        #expect(change("l’été à la mer", "l’étang à la mer")?[1].contains("étang") == true)
        // No spaces between the words of Japanese.
        let japanese = change("赤い傘の女性", "青い傘の女性")
        #expect(japanese?[0].hasPrefix("赤") == true && japanese?[1].hasPrefix("青") == true && japanese?[0].contains("女性") == false)
    }

    @Test func punctuationAloneIsSaidAsItIs() {
        #expect(change("a quay", "a quay,") == ["", ","])
    }

    @Test func theNewWordsAreFoundInTheText() {
        func new(_ a: String, _ b: String) -> String? { PromptChange.range(in: b, since: a).map { String(b[$0]) } }
        #expect(new("a woman in black, a board", "a woman in a yellow raincoat, a board") == "a yellow raincoat")
        #expect(new("a quay", "a quay") == nil && new("a red fox", "a fox") == nil)
        #expect(new("a quay", "a quay at night")?.contains("at night") == true)
        #expect(new("", "a dune") == "a dune")
    }
}
