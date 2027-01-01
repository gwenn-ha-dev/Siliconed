import Foundation
import Testing
@testable import SiliCore

@Suite struct KeptTests {
    /// **The last asked are kept, no more than `most`**: a key asked again is not made again, the one asked least recently
    /// goes first, a nil key is never kept, a value that no longer holds is made again.
    @Test func theLastAskedAreKept() {
        let kept = Kept<Int>(most: 2)
        var made = 0
        func ask(_ key: String?, holds: Bool = true) -> Int { kept.value(key.map { [$0] }, holds: { _ in holds }) { made += 1; return made } }
        let first: [Int] = [ask("a"), ask("b"), ask("a")]
        #expect(first == [1, 2, 1])
        #expect(ask("c") == 3)
        #expect(ask("a") == 1, "asked after b, kept")
        #expect(ask("b") == 4, "the least recent, gone")
        let unkept: [Int] = [ask(nil), ask(nil)]
        #expect(unkept == [5, 6])
        #expect(ask("b", holds: false) == 7)
        #expect(ask("b") == 7, "made again, kept in its place")
    }

    /// **A file is known by what is open**: the same bytes opened twice are one identity, another file under the same name
    /// another, another prefix another.
    @Test func aFileReplacedIsAnother() throws {
        let path = try safetensors("kept.safetensors", [("x.a", "F32", [2], [UInt8](repeating: 0, count: 8))])
        let first = try SafeTensors(path)
        #expect(try SafeTensors(path).identity == first.identity)
        #expect(try SafeTensors(path, under: "x.").identity != first.identity)
        let bytes = try Data(contentsOf: URL(fileURLWithPath: path))
        try FileManager.default.removeItem(atPath: path)
        try bytes.write(to: URL(fileURLWithPath: path))
        #expect(try SafeTensors(path).identity != first.identity)
    }

    /// **A block judged again builds nothing again, and holds no file** (`Block.admit`): the same opening for the same
    /// identity and files, another where this Mac says another share; the file closed once its client lets it go; the
    /// memory judged each time.
    @Test func aBlockJudgedAgainIsNotBuiltAgain() throws {
        var d = ToldBySteps.declaration(.plain(.bf16), rows: 4096)
        d.identity = ["aBlockJudgedAgainIsNotBuiltAgain"]
        weak var gone: SafeTensors?
        var mac = ThisMac(), builds = 0
        let steps = d.forms[0].steps, counted = Counter()
        d.forms[0].steps[0] = .init("pre") { f in counted.add(); try steps[0].body(f) }
        func admit(_ file: SafeTensors, floor: Int = 0) throws -> Block.Admitted {
            try Block.admit(d, files: [file], budget: 1 << 34, share: .inFlight, floor: floor, measured: mac)
        }
        let path = try {
            let file = try ToldBySteps.file(codes: false)
            gone = file
            let first = try admit(file)
            builds = counted.count
            #expect(builds > 0)
            let again = try admit(SafeTensors(file.path))
            #expect(counted.count == builds, "nothing written again")
            #expect(again.opening.units == first.opening.units && again.opening.socles.count == first.opening.socles.count)
            #expect(throws: OverBudget.self) { try admit(file, floor: 1 << 34) }
            #expect(counted.count == builds)
            // An ANE as fast as the GPU opens at half, one far slower at a unit.
            mac.keep(curve: curve(first.opening.unit, unit: first.opening.unit, ratio: first.opening.units == 1 ? 1 : 0.01), under: first.opening.key)
            #expect(try admit(file).opening.units != first.opening.units, "this Mac's share moved")
            #expect(counted.count > builds)
            return file.path
        }()
        #expect(gone == nil, "\(path) held open by what is kept")
    }

    /// The key of a format is written once for one identity (`Block.Format.key`).
    @Test func aFormatsKeyIsWrittenOnce() throws {
        var d = ToldBySteps.declaration(.plain(.bf16))
        let file = try ToldBySteps.file(codes: false), written = try Block.Format.key(d, files: [file])
        d.identity = ["aFormatsKeyIsWrittenOnce"]
        #expect(try Block.Format.key(d, files: [file]) == written)
        d.forms = []
        #expect(try Block.Format.key(d, files: [file]) == written, "read, not written")
        d.identity = nil
        #expect(throws: Failure.self) { try Block.Format.key(d, files: [file]) }
    }

    private final class Counter: @unchecked Sendable {
        private(set) var count = 0
        func add() { count += 1 }
    }
}
