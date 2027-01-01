import XCTest
@testable import SiliconedKit

/// **An image's file name stays under the file system's 255 bytes** (issue 27): eight long LoRAs made a name of 282
/// bytes, and the save failed.
final class FileNameTests: XCTestCase {
    private let tail = ["1024x1024", "4125581106"]
    /// The issue's stack.
    private let stack = ["maddie_krea2_v1-000036@1.30", "Detailer-KREA2-4x@0.55", "SchmusRealism_SkinSlider@0.65",
                         "lightshadowart_krea2@0.80", "breast_size_v2_krea2_x8@0.20", "TeeKays_Clothed_Kr2@0.34",
                         "wetness_krea2_loraholic@1.50", "BgDetail_001-075@0.40"].map { "lora-" + $0 }

    func testAShortNameIsUnchanged() {
        XCTAssertEqual(FileName.stem(model: "krea2", loras: ["lora-a@0.50"], tail: tail), "krea2-lora-a@0.50-1024x1024-4125581106")
    }

    func testALongStackKeepsWholeLoRAsThenSumsUpTheRest() {
        let name = FileName.stem(model: "krea2", loras: stack, tail: tail)
        XCTAssertLessThanOrEqual(name.utf8.count, FileName.stemBytes)
        XCTAssertTrue(name.hasPrefix("krea2-" + stack[0] + "-" + stack[1] + "-"), name)
        XCTAssertTrue(name.hasSuffix("-1024x1024-4125581106"), name)
        let kept = stack.filter { name.contains($0) }.count
        XCTAssertTrue(name.contains("-lora+\(stack.count - kept)-"), name)
        XCTAssertEqual(kept, stack.prefix(kept).filter { name.contains($0) }.count, "the LoRAs kept are the stack's first")
    }

    func testTwoStacksDifferingInALoRALeftOutHaveTwoNames() {
        var other = stack
        other[stack.count - 1] = "lora-BgDetail_001-075@0.45"
        XCTAssertNotEqual(FileName.stem(model: "krea2", loras: stack, tail: tail), FileName.stem(model: "krea2", loras: other, tail: tail))
    }

    func testAFirstLoRATooLongIsCutOnACharacter() {
        let long = "lora-" + String(repeating: "é", count: 150) + "@0.80"
        let name = FileName.stem(model: "krea2", loras: [long, "lora-b"], tail: tail)
        XCTAssertLessThanOrEqual(name.utf8.count, FileName.stemBytes)
        XCTAssertTrue(name.hasPrefix("krea2-lora-éé"), name)
        XCTAssertTrue(name.contains("-lora+1-"), name)
        XCTAssertTrue(name.hasSuffix("-1024x1024-4125581106"), name)
        XCTAssertNotEqual(name, FileName.stem(model: "krea2", loras: [long, "lora-c"], tail: tail))
    }

    func testATailTooLongIsCutWithItsHash() {
        let variations = (0..<40).map { "v\(1_000_000 + $0)x50" }
        let name = FileName.stem(model: "krea2", loras: [], tail: tail + variations)
        XCTAssertLessThanOrEqual(name.utf8.count, FileName.stemBytes)
        XCTAssertTrue(name.hasPrefix("krea2-1024x1024-4125581106-"), name)
    }
}
