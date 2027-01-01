import Foundation

/// **Where an enlargement is**, from its tiles as they begin (`Restoration.enlarged`): its part done, and what is left at the
/// pace of its last tile — none told before a tile of the DiT ended, the first ones holding a compilation.
package struct RestorationProgress: Sendable {
    /// A tile's seconds in each phase, on an M1 Pro (int8): only their ratios are used.
    private static let seconds: [Restoration.Phase: Double] = [.encoding: 4.2, .restoring: 8.7, .decoding: 3.1]
    private static let order: [Restoration.Phase] = [.encoding, .restoring, .decoding]

    package private(set) var phase = Restoration.Phase.encoding
    /// The tile under way, from 1, and how many there are.
    package private(set) var tile = 0, tiles = 0
    package private(set) var fraction = 0.0
    package private(set) var remaining: Double?
    private var began: Date?

    package init() {}

    package mutating func begins(_ phase: Restoration.Phase, _ i: Int, of n: Int, at now: Date) {
        let cost = { Self.seconds[$0]! }
        let whole = Double(n) * Self.order.reduce(0) { $0 + cost($1) }
        let before = Self.order.prefix { $0 != phase }.reduce(0) { $0 + cost($1) } * Double(n)
        fraction = (before + Double(i) * cost(phase)) / whole
        if phase == self.phase, i > 0, let began, phase != .encoding {
            let last = now.timeIntervalSince(began)
            remaining = last * Double(n - i) + (phase == .restoring ? last * Double(n) * cost(.decoding) / cost(.restoring) : 0)
        }
        (self.phase, tile, tiles, began) = (phase, i + 1, n, now)
    }
}
