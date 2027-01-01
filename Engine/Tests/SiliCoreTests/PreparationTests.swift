import CoreAI
import Foundation
import Synchronization
import Testing
@testable import SiliCore

/// **A preparation's pieces in the order they run** (`Preparation.ordered`): a format measured first, then the ANE's
/// specializations, the longest to compile, then the GPU's and the readings together; each kind in the order given.
@Suite struct PreparationOrder {
    @Test func aFormatThenTheANEThenTheRestInTheirOrder() {
        func specialization(_ name: String, _ unit: ComputeUnitKind?) -> Preparation {
            .specialization(Functions.Specialization(URL(fileURLWithPath: "/functions/\(name)"), unit: unit, budget: 0))
        }
        let declaration = Block.Declaration("a block", rows: 16)
        let format = Preparation.format(Block.Format.Measurement(
            file: .init(declaration, share: .gpu), f16: .init(declaration, share: .gpu), files: [], budget: 0))
        func reading(_ name: String) -> Preparation {
            .reading(BandStage.Candidates(name: name, files: [], plans: [], socles: [], named: [], modules: [:]))
        }
        let pieces = [specialization("g1", .gpu), reading("r1"), specialization("n1", .neuralEngine), format,
                      specialization("g2", nil), specialization("n2", .neuralEngine), reading("r2")]
        #expect(Preparation.ordered(pieces).map(\.name) == ["the format of a block", "n1", "n2", "g1", "r1", "g2", "r2"])
    }
}

/// **A preparation's front** (`Preparation.run(front:)`): what runs beside what, how many at once, and what a stop leaves.
@Suite struct PreparationFronts {
    static func specialization(_ name: String, _ unit: ComputeUnitKind?) -> Preparation {
        .specialization(Functions.Specialization(URL(fileURLWithPath: "/functions/\(name)"), unit: unit, budget: 0))
    }
    static let reading = Preparation.reading(BandStage.Candidates(name: "r", files: [], plans: [], socles: [], named: [], modules: [:]))

    @Test func theSpecializationsThatLeadAreOneFront() {
        let g = Self.specialization("g", .gpu), n = Self.specialization("n", .neuralEngine)
        #expect(Preparation.front([]) == 0)
        #expect(Preparation.front([n, g, g, Self.reading, g]) == 3)
        #expect(Preparation.front([Self.reading, g]) == 1)
    }

    @Test func theANEAtItsWidthTheGPUAbreast() async {
        let pieces = (0..<3).map { Self.specialization("n\($0)", .neuralEngine) } + (0..<12).map { Self.specialization("g\($0)", .gpu) }
        struct Seen { var now = [0, 0], most = [0, 0], both = false }
        let seen = Mutex(Seen()), began = Mutex(0)
        let gave = await Preparation.run(front: pieces, neural: 2, while: { true }, began: { _ in began.withLock { $0 += 1 } }) { p in
            let k = p.unit == .neuralEngine ? 0 : 1
            seen.withLock { $0.now[k] += 1; $0.most[k] = max($0.most[k], $0.now[k]); $0.both = $0.both || $0.now.min()! > 0 }
            try await Task.sleep(for: .milliseconds(20))
            seen.withLock { $0.now[k] -= 1 }
            if p.name == "g3" { throw Failure("no") }
            return []
        }
        #expect(gave.count == pieces.count && began.withLock { $0 } == pieces.count)
        #expect(gave.filter { if case .failure = $0.value { true } else { false } }.map(\.key) == [6])
        let s = seen.withLock { $0 }
        #expect(s.most[0] == 2 && s.most[1] == Preparation.abreast && s.both)
    }

    @Test func aStopLeavesWhatDidNotBegin() async {
        let pieces = (0..<12).map { Self.specialization("g\($0)", .gpu) }, ran = Mutex(0)
        let gave = await Preparation.run(front: pieces, neural: 1, while: { ran.withLock { $0 } == 0 }, began: { _ in }) { _ in
            try await Task.sleep(for: .milliseconds(20))
            ran.withLock { $0 += 1 }
            return []
        }
        #expect((1...Preparation.abreast).contains(gave.count))
    }
    @Test func aPieceStoppedInItsProcessIsNotRan() async {
        let gave = await Preparation.run(front: [Self.specialization("n", .neuralEngine), Self.specialization("g", .gpu)], neural: 1,
                                         while: { true }, began: { _ in }) { $0.unit == .neuralEngine ? nil : [] }
        #expect(Array(gave.keys) == [1])
    }

    /// **A piece that computes gives way to a call that comes meanwhile**, and is left to run again; one that ends, or fails with
    /// nothing asking for its place, says so.
    @Test func aPieceThatComputesGivesWay() async throws {
        let going = Mutex(true)
        let stopped = try await Preparation.stoppable(while: { going.withLock { $0 } }) {
            going.withLock { $0 = false }
            for _ in 0..<1000 {
                try Task.checkCancellation()
                try? await Task.sleep(for: .milliseconds(20))
            }
            return 1
        }
        // Nil only if it was cancelled before its thousand turns; no clock, which a loaded machine fails (the CI, 10 s).
        #expect(stopped == nil)
        #expect(try await Preparation.stoppable(while: { true }) { 2 } == 2)
        await #expect(throws: Failure.self) { try await Preparation.stoppable(while: { true }) { throw Failure("no") } as Int? }
    }

    /// The processes asked for at once: what B leaves room for; and the launch an executable answers.
    @Test func theANEsProcessesFitUnderB() {
        let tool = URL(fileURLWithPath: "/tool")
        #expect(Functions.apartWidth(room: 1 << 40, executable: nil) == 1)
        #expect(Functions.apartWidth(room: 1 << 40, executable: tool) == 8)
        #expect(Functions.apartWidth(room: 3 * Functions.apartBytes, executable: tool) == 3)
        #expect(Functions.apartWidth(room: -1, executable: tool) == 1)
        #expect(Functions.askedApart(["tool", Functions.apartWord, "/a.aimodel"])?.path == "/a.aimodel")
        #expect(Functions.askedApart(["tool", "check"]) == nil)
    }

    @Test func aProcessEndsOrIsStopped() async {
        let sh = URL(fileURLWithPath: "/bin/sh")
        #expect(await Functions.launched(sh, ["-c", "exit 3"], while: { true }) == 3)
        #expect(await Functions.launched(URL(fileURLWithPath: "/no/such"), [], while: { true }) == nil)
        let t = ContinuousClock.now
        #expect(await Functions.launched(URL(fileURLWithPath: "/bin/sleep"), ["20"], while: { false }) != 0)
        #expect(ContinuousClock.now - t < .seconds(10))
    }
}
