import Foundation
@testable import SiliCore
import Testing

/// **What this Mac observed** (`Observations`): appended, bounded, nothing lost between processes.
@Suite struct ObservationsTests {
    static func file() -> URL {
        scratch.appendingPathComponent("observations-\(UUID().uuidString)/mac.sqlite")
    }
    static let here = Observations.Context(system: "Mac1,1 macOS 27.0", power: "ac", engine: "e1")

    @Test func aKeyIsAFingerprintOfWhatIsComputed() {
        #expect(Observations.key(of: ["matmul", "4x8"]) == Observations.key(of: ["matmul", "4x8"]))
        #expect(Observations.key(of: ["matmul", "4x8"]) != Observations.key(of: ["matmul", "48x"]))
        #expect(Observations.key(of: ["ab", "c"]) != Observations.key(of: ["a", "bc"]))
    }

    /// Noting touches no file; the observed and the predicted are kept side by side, and survive a reopening.
    @Test func anObservationIsHeldThenPostedWithItsPrediction() throws {
        let url = Self.file()
        let o = try Observations(at: url)
        o.note("k", kind: "time", observed: 2, predicted: 1.5, context: Self.here)
        #expect(o.recent("k", context: Self.here).map(\.observed) == [2])
        let before = try Observations(at: url)
        #expect(before.recent("k", context: Self.here).isEmpty, "pending rows are in memory only")
        try o.flush()
        let after = try Observations(at: url)
        let r = try #require(after.recent("k", context: Self.here).first)
        #expect(r.observed == 2 && r.predicted == 1.5 && r.kind == "time")
        o.note("k", kind: "time", observed: 3, context: Self.here)
        try o.flush()
        #expect(o.recent("k", context: Self.here).last?.predicted == nil)
    }

    /// A measure holds for its context only.
    @Test func aContextIsItsOwn() throws {
        let o = try Observations(at: Self.file())
        var other = Self.here
        other.power = "battery"
        o.note("k", kind: "t", observed: 1, context: Self.here)
        o.note("k", kind: "t", observed: 9, context: other)
        try o.flush()
        #expect(o.recent("k", context: Self.here).map(\.observed) == [1])
        #expect(o.recent("k", context: other).map(\.observed) == [9])
    }

    /// The 32 latest per key and context stay, on disk too, and the order is kept.
    @Test func onlyTheLatestOfAKeyStay() throws {
        let url = Self.file()
        let o = try Observations(at: url)
        for i in 0..<100 { o.note("k", kind: "t", observed: Double(i), context: Self.here) }
        o.note("j", kind: "t", observed: 7, context: Self.here)
        try o.flush()
        let reopened = try Observations(at: url)
        #expect(reopened.recent("k", context: Self.here).map(\.observed) == (68..<100).map(Double.init))
        #expect(reopened.recent("j", context: Self.here).map(\.observed) == [7])
        for i in 100..<110 { o.note("k", kind: "t", observed: Double(i), context: Self.here) }
        try o.flush()
        #expect(try Observations(at: url).recent("k", context: Self.here).map(\.observed) == (78..<110).map(Double.init))
    }

    /// Past the byte limit the keys observed longest ago go whole; the latest stay.
    @Test func pastTheLimitTheOldestKeysGo() throws {
        let url = Self.file()
        let limit = 256 << 10
        let o = try Observations(at: url, byteLimit: limit)
        let pad = String(repeating: "x", count: 200)
        for k in 0..<2000 {
            o.note("key\(k)-\(pad)", kind: "t", observed: Double(k), context: Self.here)
            if k % 100 == 99 { try o.flush() }
        }
        let size = (try FileManager.default.attributesOfItem(atPath: url.path)[.size] as! Int)
        #expect(size <= limit + (1 << 20), "the main file is bounded (the WAL aside): \(size)")
        let reopened = try Observations(at: url, byteLimit: limit)
        #expect(reopened.keys.count < 2000 && !reopened.keys.isEmpty)
        #expect(reopened.keys.contains("key1999-\(pad)"), "the latest key stays")
        #expect(!reopened.keys.contains("key0-\(pad)"), "the oldest key went")
    }

    /// Two processes (two handles of one file) writing at once lose nothing, and each reads the other's rows.
    @Test func twoWritersLoseNothing() async throws {
        let url = Self.file()
        let a = try Observations(at: url), b = try Observations(at: url)
        await withTaskGroup(of: Void.self) { group in
            for (o, name) in [(a, "a"), (b, "b")] {
                group.addTask {
                    for i in 0..<15 {
                        o.note("shared", kind: name, observed: Double(i), context: Self.here)
                        try? o.flush()
                    }
                }
            }
        }
        try a.flush(); try b.flush()
        for o in [a, b] {
            let rows = o.recent("shared", context: Self.here)
            #expect(rows.count == 30, "15 from each, none lost")
        }
        let disk = try Observations(at: url).recent("shared", context: Self.here)
        #expect(disk.filter { $0.kind == "a" }.count == 15 && disk.filter { $0.kind == "b" }.count == 15)
    }

    @Test func theCurrentContextNamesTheSystemAndTheBuild() {
        let c = Observations.Context.current
        #expect(c.system == ThisMac.system && c.engine == ThisMac.engine && ["ac", "battery", "none"].contains(c.power))
    }
}
