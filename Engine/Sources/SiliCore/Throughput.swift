import Foundation

extension Stages {
    /// **What the calls executed in time**, by unit, in buckets of `step` from `origin` (`DispatchTime` nanoseconds,
    /// the client's clock): each call's FLOP (`Aicode.Module.flops`), told at its end, spread over the buckets its span
    /// covers in proportion to the time it spent in each — a GPU call from its encoding or the end of the call before
    /// it on its stream, the later, to its end as its wait reads it (`SerialStream.done`); an ANE call from its start
    /// to its return. No wait of its own: the ends are those the calls' waits read anyway.
    ///
    /// A call ends after the buckets it began in may have been handed over (`drain`): its FLOP land there all the same,
    /// in a later drain — buckets are sums, a client adds what comes for an index it holds already.
    public final class Throughput: @unchecked Sendable {
        /// One bucket's FLOP by unit: `index` counts `step`s from the origin.
        public struct Bucket: Sendable, Equatable {
            public let index: Int
            public let ane, gpu: Double
            public init(index: Int, ane: Double, gpu: Double) { (self.index, self.ane, self.gpu) = (index, ane, gpu) }
        }

        public let origin: UInt64
        /// A bucket's length, nanoseconds.
        public let step: UInt64
        private let lock = NSLock()
        private var pending: [Int: (ane: Double, gpu: Double)] = [:]

        public init(origin: UInt64, step: Double = 0.02) {
            self.origin = origin
            self.step = UInt64(step * 1e9)
        }

        /// `flops` executed on one unit over `from ..< to`; what lies before the origin is not counted.
        func add(_ flops: Int, neural: Bool, from: UInt64, to: UInt64) {
            guard flops > 0, to > origin else { return }
            let a = max(from, origin) - origin, b = to - origin, whole = Double(to - min(from, to))
            lock.withLock {
                func put(_ i: Int, _ f: Double) {
                    var p = pending[i] ?? (0, 0)
                    if neural { p.ane += f } else { p.gpu += f }
                    pending[i] = p
                }
                // A call of no length (two readings in one tick) lands whole in its bucket.
                guard b > a, whole > 0 else { return put(Int(b / step), Double(flops)) }
                for i in Int(a / step)...Int((b - 1) / step) {
                    let lo = max(a, UInt64(i) * step), hi = min(b, UInt64(i + 1) * step)
                    put(i, Double(flops) * Double(hi - lo) / whole)
                }
            }
        }

        /// What the calls executed since the last drain, by bucket in order; empty when nothing.
        public func drain() -> [Bucket] {
            lock.withLock {
                defer { pending = [:] }
                return pending.sorted { $0.key < $1.key }.map { Bucket(index: $0.key, ane: $0.value.ane, gpu: $0.value.gpu) }
            }
        }
    }

    /// **`throughput` counts every call from now** until the observation is cancelled (or let go).
    public static func record(_ throughput: Throughput) -> Observation {
        lock.withLock {
            next += 1
            throughputs.append((next, throughput))
            return Observation(next)
        }
    }

    /// A call's FLOP on one unit over its span, told to each throughput recording (`record`).
    static func executed(_ flops: Int, neural: Bool, from: UInt64, to: UInt64) {
        guard flops > 0 else { return }
        for (_, t) in lock.withLock({ throughputs }) { t.add(flops, neural: neural, from: from, to: to) }
    }
}
