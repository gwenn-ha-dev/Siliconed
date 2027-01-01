@testable import SiliCore
import Testing

/// **A block's ratio is not one passage's** (`Block.Format.ratio`), on cycles given by hand.
@Suite struct FormatRatios {
    static func ratio(_ file: [Double], _ f16: [Double]) async throws -> (ratio: Double, timed: [Int]) {
        var left = [Block.Format.file: file, .f16: f16], timed = [Block.Format.file: 0, .f16: 0]
        let r = try await Block.Format.ratio { f in
            timed[f]! += 1
            return left[f]!.removeFirst()
        }
        return (r, [timed[.file]!, timed[.f16]!])
    }

    /// Two passages that agree are enough; the format slowed once is timed until two agree, the other left alone; one that
    /// never agrees ends all the same, at its fastest.
    @Test func aSlowedCycleIsTimedAgain() async throws {
        let quiet = try await Self.ratio([1.01, 1], [2, 2.02])
        #expect(quiet.ratio == 0.5 && quiet.timed == [2, 2])
        let slowed = try await Self.ratio([1, 1.01], [2.7, 1.05, 1.06])
        #expect(slowed.ratio == 1 / 1.05 && slowed.timed == [2, 3])
        let never = try await Self.ratio([5, 4, 3, 2, 1], [1, 1])
        #expect(never.ratio == 1 && never.timed == [5, 2])
    }
}
