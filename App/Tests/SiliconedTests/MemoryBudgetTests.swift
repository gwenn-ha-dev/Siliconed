import XCTest
@testable import SiliconedKit

/// **What B may be set to, and its default**, on Macs given by their RAM and what Metal says their GPU works on at most.
final class MemoryBudgetTests: XCTestCase {
    private let gib = 1 << 30

    private func check(ram: Double, gpu: Double, from: Int = 4, to: Int, standard: Int, line: UInt = #line) {
        let memory = Int(ram * Double(gib)), most = Int(gpu * Double(gib))
        XCTAssertEqual(MemoryBudget.range(memory: memory, gpu: most), from * gib...to * gib, line: line)
        XCTAssertEqual(MemoryBudget.standard(memory: memory, gpu: most), standard * gib, line: line)
    }

    func testTheRangeStopsAtTheRAMOrTheGPU() {
        check(ram: 8, gpu: 5.33, to: 4, standard: 4)
        // What Metal says on an M1 Pro, and on an M5 Pro.
        check(ram: 16, gpu: 11.84, to: 11, standard: 10)
        check(ram: 64, gpu: 51.84, to: 51, standard: 46)
        check(ram: 64, gpu: 63, to: 60, standard: 46)
        // The default follows the GPU below it.
        check(ram: 64, gpu: 40, to: 40, standard: 40)
    }

    /// Metal below the floor leaves one value, the floor: never an empty range.
    func testAGPUBelowTheFloorLeavesTheFloor() {
        for ram in [8.0, 16, 64] { check(ram: ram, gpu: 3, to: 4, standard: 4) }
    }

    /// A setting kept from before, above what this Mac now allows, comes down to it.
    func testAStoredSettingComesDownToTheRange() {
        let before = MemoryBudget.chosen
        defer { MemoryBudget.chosen = before }
        MemoryBudget.chosen = .max
        XCTAssertEqual(MemoryBudget.chosen, MemoryBudget.range.upperBound)
        XCTAssertTrue(MemoryBudget.range.contains(MemoryBudget.standard))
    }
}
