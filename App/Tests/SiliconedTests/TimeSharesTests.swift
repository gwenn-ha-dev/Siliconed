import SiliconedKit
import Testing

@Suite struct TimeSharesTests {
    /// A finished render: the engine's counts, whatever the total says.
    @Test func finishedKeepsItsCounts() {
        #expect(TimeShares.lengths([(2, false), (10, false), (nil, false)], elapsed: 20) == [2, 10, 0])
    }

    /// Under way, the denoising shows before its first step, and grows past the steps counted so far.
    @Test func theRunningStageHasWhatTheOthersLeft() {
        #expect(TimeShares.lengths([(2, false), (nil, true), (nil, false)], elapsed: 5) == [2, 3, 0])
        #expect(TimeShares.lengths([(2, false), (1, true)], elapsed: 6) == [2, 4])
        // A count larger than what the clock leaves (a batch's earlier images) is kept.
        #expect(TimeShares.lengths([(2, false), (8, true)], elapsed: 5) == [2, 8])
    }
}
