import Foundation

/// The cutter of a flat program into layers (`GraphBands`).
struct BandCutter {
    typealias Op = GraphBands.Op
    let ops: [Op]
    let input: String, output: String
    let what: String
    var layers: [GraphBands.Layer] = []
    var planes: [String: [Int]]
    var statistics: [String: Int] = [:]
    /// Each value's last reader, by its index; the output read past the last.
    var last: [String: Int] = [:]
    var shapes: [String: [Int]]

    init(_ ops: [Op], input: String, inputShape: [Int], output: String, what: String) {
        (self.ops, self.input, self.output, self.what) = (ops, input, output, what)
        planes = [input: inputShape]
        shapes = [input: inputShape]
        for (i, op) in ops.enumerated() {
            shapes[op.value] = op.shape
            for a in op.args { last[a] = i }
        }
        last[output] = ops.count
    }

    func refuse(_ why: String) -> Failure { Failure("\(what): \(why)") }

    /// A plane's shape: `[1, C, rows, columns]`, its rows the third axis.
    static func plane(_ s: [Int]) -> Bool { s.count == 4 && s[0] == 1 }
    func isPlane(_ op: Op) -> Bool { Self.plane(op.shape) && op.rows == [2] }

    mutating func cut() throws {
        guard Self.plane(planes[input]!) else { throw refuse("an input \(planes[input]!), not a plane") }
        var current: [Op] = [], whole = false
        // The values the layer computes: whether a window was read for it (`consumed`).
        var computed: [String: Bool] = [:]
        func close(at i: Int, moving run: [Int] = []) throws {
            guard !current.isEmpty else { return }
            let moved = run.map { current[$0] }, staying = current.indices.filter { !run.contains($0) }.map { current[$0] }
            try layer(staying, whole: whole, upTo: i, keeping: Set(moved.flatMap(\.args)).subtracting(moved.map(\.value)))
            (current, computed) = (moved, Dictionary(uniqueKeysWithValues: moved.map { ($0.value, false) }))
        }
        for (i, op) in ops.enumerated() {
            let inside = op.args.filter { computed[$0] != nil }
            if whole {
                // Open while a value it gives that is read further is no plane; closed where bands would cut.
                let live = computed.keys.filter { (last[$0] ?? -1) >= i }
                let back = live.allSatisfy { Self.plane(shapes[$0]!) }
                let cuts = (op.kind.local || Self.isNorm(op)) && !inside.isEmpty
                if back && isPlane(op) && cuts {
                    try close(at: i)
                    whole = false
                } else {
                    current.append(op)
                    computed[op.value] = true
                    continue
                }
            }
            if !isPlane(op) || op.args.contains(where: { !Self.plane(shapes[$0] ?? []) }) {
                try close(at: i)
                whole = true
                current.append(op)
                computed[op.value] = true
                continue
            }
            let consumed = inside.contains { computed[$0] == true }
            if Self.isNorm(op) && !inside.isEmpty {
                try close(at: i)
            } else if op.kind.local && consumed {
                try close(at: i, moving: Self.run(current, into: op))
            }
            let after = op.args.contains { computed[$0] == true }
            current.append(op)
            switch op.kind {
            case .convolution(let k, _, _) where k > 1: computed[op.value] = true
            default: computed[op.value] = after
            }
        }
        try close(at: ops.count)
        guard planes[output] != nil else { throw refuse("its output \(output) no plane") }
    }

    static func isNorm(_ op: Op) -> Bool { if case .groupNorm = op.kind { true } else { false } }

    /// **The run of a row alone of one plane in `ops` that leads to `window`** (above), by its indices in order: each
    /// operation of it reads one value and computes from each row alone, and nothing in `ops` outside the run reads it.
    static func run(_ ops: [Op], into window: Op) -> [Int] {
        var moving = Set<Int>(), wanted = Set(window.args)
        for j in ops.indices.reversed() {
            let o = ops[j]
            guard wanted.contains(o.value), o.args.count == 1 else { continue }
            switch o.kind {
            case .normalized, .gained, .scaled, .silu, .clamped: break
            default: continue
            }
            guard ops.indices.filter({ $0 > j && ops[$0].args.contains(o.value) }).allSatisfy(moving.contains) else { continue }
            moving.insert(j)
            wanted.insert(o.args[0])
        }
        return moving.sorted()
    }

    /// **A layer of `ops`** closed before operation `i`: what it writes, what it reads and how.
    mutating func layer(_ ops: [Op], whole: Bool, upTo i: Int, keeping: Set<String> = []) throws {
        let made = Set(ops.map(\.value))
        let writes = ops.map(\.value).filter { (last[$0] ?? -1) >= i || keeping.contains($0) }
        for w in writes {
            guard Self.plane(shapes[w]!) else { throw refuse("\(w) \(shapes[w]!) read past its layer, not a plane") }
            planes[w] = shapes[w]!
        }
        guard let first = writes.first else { throw refuse("a layer that writes nothing: \(ops.map(\.value))") }
        var order: [String] = []
        for op in ops { for a in op.args where !made.contains(a) && !order.contains(a) { order.append(a) } }
        for a in order where planes[a] == nil { throw refuse("\(a), read by a layer, no plane") }
        guard !whole else {
            layers.append(GraphBands.Layer(ops: ops, reads: order.map { GraphBands.Read(plane: $0, before: false, after: false, per: 1, over: 1, statistics: false) },
                                           writes: writes, whole: true))
            return
        }
        // The rows each value is needed at, each side of its band, back from the writes.
        var need: [String: (Int, Int)] = [:]
        for w in writes { need[w] = (0, 0) }
        var normed = Set<String>()
        for op in ops.reversed() {
            let r = need[op.value] ?? (0, 0)
            let into: (Int, Int)
            switch op.kind {
            case .convolution(let k, 1, let p):
                guard k == 2 * p[0] + 1 else { throw refuse("\(op.value): a \(k)×\(k) padded by \(p[0]) rows") }
                into = (r.0 + p[0], r.1 + p[0])
            case .convolution(let k, let s, let p):
                guard p[0] == 0 else { throw refuse("\(op.value): a convolution at stride \(s) padded by its rows") }
                into = (s * r.0, s * r.1 + k - s)
            case .nearest(let k): into = ((r.0 + k - 1) / k, (r.1 + k - 1) / k)
            case .moved(let m): into = ((r.0 * m.from[0] + m.to[0] - 1) / m.to[0], (r.1 * m.from[0] + m.to[0] - 1) / m.to[0])
            case .padded(let p, _):
                // Its rows past the plane are a window's, zeroed by its mask: none before it, or the band moves.
                guard p[0] == 0 else { throw refuse("\(op.value): rows padded before the plane") }
                into = r
            case .groupNorm:
                normed.insert(op.args[0])
                into = r
            default: into = r
            }
            for a in op.args {
                let n = need[a] ?? (0, 0)
                need[a] = (max(n.0, into.0), max(n.1, into.1))
            }
        }
        let rows = shapes[first]![2]
        var reads: [GraphBands.Read] = []
        for a in order {
            let n = need[a] ?? (0, 0), s = shapes[a]!
            guard n.0 <= 1, n.1 <= 1 else { throw refuse("\(a): \(n) rows each side of a band, one at most") }
            let (per, over) = s[2] >= rows ? (s[2] / rows, 1) : (1, rows / s[2])
            guard per * rows == s[2] * over else { throw refuse("\(a): \(s[2]) rows against an output of \(rows)") }
            if normed.contains(a) {
                guard let g = ops.first(where: { Self.isNorm($0) && $0.args[0] == a }), case .groupNorm(let groups, _) = g.kind else { preconditionFailure() }
                if let known = statistics[a], known != groups { throw refuse("\(a) normed in \(known) and \(groups) groups") }
                guard a != input else { throw refuse("the input \(a) normed by bands: nothing writes its statistics") }
                statistics[a] = groups
            }
            reads.append(GraphBands.Read(plane: a, before: n.0 > 0, after: n.1 > 0, per: per, over: over, statistics: normed.contains(a)))
        }
        layers.append(GraphBands.Layer(ops: ops, reads: reads, writes: writes, whole: false))
    }
}
