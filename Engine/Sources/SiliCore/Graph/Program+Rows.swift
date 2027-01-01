import Foundation

extension NeutralGraph.Program {
    /// The values a node reads, resolved.
    func reads(_ n: NeutralGraph.Node) -> [String] { n.operands.map(resolved) }

    /// **The program's inputs `v` depends on**, back through every operation outside the classes and the calls; an
    /// operation that reads of its operand its type alone (`new_zeros`: a value of zeros in the operand's element) reads
    /// none of its values.
    func inputs(of v: String) throws -> Set<String> {
        let made = self.made
        var seen = Set<String>(), found = Set<String>(), stack = [resolved(v)]
        while let x = stack.popLast() {
            guard seen.insert(x).inserted else { continue }
            if inputs.contains(x) { found.insert(x) }
            if let n = made[x], !Self.typeOnly.contains(n.op) { stack += reads(n) }
        }
        return found
    }

    /// The operations that read their operand's type and shape alone, never its values.
    static let typeOnly: Set<String> = ["new_zeros.default", "new_ones.default", "new_empty.default", "new_full.default",
                                        "zeros_like.default", "ones_like.default", "empty_like.default", "full_like.default"]

    /// A call's rows: its result's, or where it gives several (a layer's keys and values beside its stream), its first
    /// result's of rows.
    func rows(ofCall call: NeutralGraph.Node) throws -> Int? {
        if let r = try rows(call.name) { return r }
        for case .tensor(let t)? in call.results {
            let s = try t.shape(sizes)
            if s.count == 4, s[0] == 1, t.rows == [1] { return s[1] }
            if s.count == 3, s[0] == 1 { return s[1] }
            if s.count == 2 { return s[0] }
        }
        return nil
    }

    /// A call's stream: its first argument of as many rows as its result.
    func stream(of call: NeutralGraph.Node) throws -> String? {
        let r = try rows(ofCall: call)
        return try reads(call).first { try rows($0) == r }
    }

    /// **The call a value is a result of**, and that result's rank among the call's: a call's one result is the call
    /// itself (`alias`), one of several a selection of it (`getitem`); nil, a value no call gives.
    func result(_ v: String) -> (call: String, rank: Int)? {
        let x = resolved(v)
        if layout.contains(where: { $0.name == x && $0.op == "call" }) { return (x, 0) }
        guard let n = made[x], n.op == "getitem", let c = n.args.first?.named.map(resolved),
              layout.contains(where: { $0.name == c && $0.op == "call" }), case .int(let k)? = n.args.dropFirst().first else { return nil }
        return (c, k)
    }

    /// **What the CPU computes `v` from**, its operations and their constants, its operands' names put aside: two values of
    /// one expression are the same table.
    func expression(of v: String) -> String {
        let cpu = Dictionary(self.cpu.map { ($0.name, $0) }) { a, _ in a }
        var memo: [String: String] = [:]
        func walk(_ x: String) -> String {
            let x = resolved(x)
            if let m = memo[x] { return m }
            guard let n = cpu[x] else { memo[x] = x; return x }
            func arg(_ a: NeutralGraph.Argument) -> String {
                switch a {
                case .value(let y): walk(y)
                case .list(let ys): "[" + ys.map(arg).joined(separator: ",") + "]"
                default: "\(a)"
                }
            }
            let e = "\(n.op)(" + n.args.map(arg).joined(separator: ",") + ";" + n.kwargs.keys.sorted().map { "\($0)=\(arg(n.kwargs[$0]!))" }.joined(separator: ",") + ")"
            memo[x] = e
            return e
        }
        return walk(v)
    }

    /// **The runs of calls**: each call after the one before whose result it reads as its stream, in the layout's order.
    func runs() throws -> [[NeutralGraph.Node]] {
        var all: [[NeutralGraph.Node]] = []
        for n in layout where n.op == "call" {
            if let last = all.last?.last, let s = try stream(of: n), result(s)?.call == last.name { all[all.count - 1].append(n) } else { all.append([n]) }
        }
        return all
    }

    /// The sizes `v`'s rows are an expression of.
    func sizes(ofRows v: String) throws -> Set<String> {
        guard let t = types[v] else { return [] }
        let axis = t.shape.count == 2 ? 0 : t.shape.count == 3 ? 1 : nil
        guard let axis, case .size(let e) = t.shape[axis] else { return [] }
        return e.names
    }

    /// **The parts of a concatenation of the layout**, each value and its rows, in order; nil, `v` none.
    func concatenation(_ v: String) throws -> [(value: String, rows: Range<Int>)]? {
        guard let n = made[resolved(v)], n.op == "cat.default", case .list(let parts)? = n.args.first else { return nil }
        var all: [(value: String, rows: Range<Int>)] = [], at = 0
        for p in parts {
            guard let x = p.named.map(resolved), let r = try rows(x) else { return nil }
            all.append((x, at..<at + r))
            at += r
        }
        return all
    }

    /// The call a part of the layout's concatenation gives: back through the selections of a batch of one and stacks of
    /// one part.
    func origin(_ v: String) -> String? {
        let made = self.made
        var x = resolved(v)
        while let n = made[x] {
            switch n.op {
            case "call": return n.name
            case "select.int", "stack.default":
                guard let a = n.args.first else { return nil }
                if case .list(let xs) = a { guard xs.count == 1, let y = xs[0].named else { return nil }; x = resolved(y) }
                else { guard let y = a.named else { return nil }; x = resolved(y) }
            default: return nil
            }
        }
        return nil
    }

    /// **A run of calls' place in the block**: the whole concatenation the layout makes where its stream is that (its
    /// groups the concatenation's parts), or its part of one (one group); a stream of no concatenation, its rows from 0.
    func place(of run: [NeutralGraph.Node]) throws -> (rows: Range<Int>, groups: [(value: String, rows: Range<Int>)]) {
        guard let first = run.first, let last = run.last, let s = try stream(of: first), let r = try rows(s) else {
            throw Failure("a run of calls without a stream")
        }
        let parts = try layoutParts(of: first.name)
        if let end = parts.last?.rows.upperBound, end == r { return (0..<r, parts) }
        for n in layout where n.op == "cat.default" {
            guard let all = try concatenation(n.name) else { continue }
            if let p = all.first(where: { origin($0.value) == last.name }) { return (p.rows, [p]) }
        }
        return (0..<r, [(s, 0..<r)])
    }

    /// **The parts of the concatenation a call's stream is made of**, back through the calls before it (each call's
    /// stream) and stacks of one part; none where the stream is no concatenation of the layout's (`groups(of:)`).
    func layoutParts(of v: String) throws -> [(value: String, rows: Range<Int>)] {
        try layoutConcatenation(of: v).flatMap { try concatenation($0) } ?? []
    }
}
