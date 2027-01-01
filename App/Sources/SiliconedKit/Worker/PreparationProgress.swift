/// **How far a burst of preparations is, in time**: the work done over the work done and the work left, in seconds. A
/// count of functions said nothing true: the ANE compiles one in seconds, the GPU in tens of milliseconds, and most of a
/// key may lie in Core AI's cache already.
///
/// - **Done**: what each piece ended took, and what those under way have taken so far. A piece found in the cache took
///   nothing, and leaves what was left: it moves the light by what it saves, no more.
/// - **Left**: what a piece of its kind takes on this Mac (`expected`, learned from each one compiled), for each that
///   waits; for one under way, what it has not taken yet — past its expectation, a tenth of what it took.
/// - **It never goes back** while the work is the same; work added (`add`) counts from where it truly is.
package struct PreparationProgress: Sendable {
    package enum Kind: Hashable, Sendable {
        case neuralEngine, gpu
        /// A format measured, which gives its block's functions to compile.
        case format
        /// A stage of bands' reading.
        case reading
    }

    /// Under this, a piece was in Core AI's cache: a lookup is 0.3 ms, an ANE function loaded 3 ms, the quickest compilation 24 (the
    /// M5 Pro).
    package static let compiles = 0.01
    /// The seconds a piece takes, before this Mac compiled one of its kind.
    package private(set) var expected: [Kind: Double] = [.neuralEngine: 4, .gpu: 0.05, .format: 5, .reading: 1]

    /// **What a format measured gives to run after it**, before one was and as the last ones did: a model whose formats
    /// wait has most of its work unlisted, and counted without it the first model stood for half of six.
    private var given: [Kind: Double] = [.neuralEngine: 1.5, .gpu: 60]

    private var waiting: [Kind: Int] = [:], running: [(kind: Kind, since: Double)] = []
    private var spent = 0.0, furthest = 0.0

    package init() {}

    /// Work added: the fraction may go back once.
    package mutating func add() { furthest = 0 }

    /// The pieces not begun, all of them.
    package mutating func waits(_ kinds: [Kind]) { waiting = kinds.reduce(into: [:]) { $0[$1, default: 0] += 1 } }

    package mutating func began(_ kind: Kind, at now: Double) {
        waiting[kind] = max(0, waiting[kind, default: 0] - 1)
        running.append((kind, now))
    }

    /// A piece ended in `seconds`, `giving` what is to run after it; `nil`, stopped: it waits again.
    package mutating func ended(_ kind: Kind, in seconds: Double?, giving more: [Kind] = []) {
        if let i = running.firstIndex(where: { $0.kind == kind }) { running.remove(at: i) }
        guard let seconds else { return waiting[kind, default: 0] += 1 }
        spent += seconds
        for k in more { waiting[k, default: 0] += 1 }
        if kind == .format {
            for k in Set(given.keys).union(more) { given[k] = (given[k, default: 0] + Double(more.count { $0 == k })) / 2 }
        }
        if seconds >= Self.compiles { expected[kind] = (expected[kind, default: seconds] + seconds) / 2 }
    }

    /// The burst over: the next counts from nothing, what this Mac takes kept.
    package mutating func over() { (waiting, running, spent, furthest) = ([:], [], 0, 0) }

    package mutating func fraction(at now: Double) -> Double {
        let gives = given.reduce(0) { $0 + $1.value * expected[$1.key, default: 0] }
        let formats = waiting[.format, default: 0] + running.count { $0.kind == .format }
        var done = spent, left = waiting.reduce(Double(formats) * gives) { $0 + Double($1.value) * expected[$1.key, default: 0] }
        for r in running {
            let took = max(0, now - r.since)
            done += took
            left += max(expected[r.kind, default: 0] - took, took / 10)
        }
        if done + left > 0 { furthest = max(furthest, done / (done + left)) }
        return furthest
    }
}
