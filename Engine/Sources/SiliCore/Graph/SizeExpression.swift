import Foundation

/// **An expression of a task's sizes** (`NeutralGraph`): a dimension, an argument or a condition that depends on them,
/// written as a string in the language the graph's writer speaks — a subset of Python's syntax, every operation with
/// Python's meaning: integers, the names of the sizes, `+ - *`, `//` (the floor of a division) and `%` (its remainder,
/// of the divisor's sign), `**` by a natural number, `max(...)`, `min(...)`, the comparisons `== != < <= > >=` (chained
/// as Python chains them), `and`, `or`, `not`, `True`, `False`, parentheses; a float, for an argument computed in floats,
/// with `/`, `float(...)` and `sqrt(...)`. Parsed once, evaluated at each task's sizes; anything else refused by name.
public struct SizeExpression: Sendable, Equatable, CustomStringConvertible {
    /// A value of the language: Python's int, float or bool (a bool reads as 0 or 1 in arithmetic, as in Python).
    public enum Value: Sendable, Equatable {
        case int(Int), float(Double), bool(Bool)

        public var int: Int? {
            switch self {
            case .int(let i): i
            case .bool(let b): b ? 1 : 0
            case .float: nil
            }
        }
        public var double: Double {
            switch self {
            case .int(let i): Double(i)
            case .float(let d): d
            case .bool(let b): b ? 1 : 0
            }
        }
        public var truth: Bool {
            switch self {
            case .int(let i): i != 0
            case .float(let d): d != 0
            case .bool(let b): b
            }
        }
    }

    public struct Unreadable: Error, CustomStringConvertible {
        public let description: String
    }

    indirect enum Node: Sendable, Equatable {
        case value(Value)
        case name(String)
        case negate(Node), not(Node)
        case binary(String, Node, Node)
        case compare([String], [Node])
        case call(String, [Node])
    }

    public let source: String
    let node: Node

    public var description: String { source }

    public init(_ source: String) throws(Unreadable) {
        self.source = source
        var p = Parser(source)
        node = try p.whole()
    }

    /// The names of sizes it reads.
    public var names: Set<String> {
        func walk(_ n: Node) -> Set<String> {
            switch n {
            case .value: []
            case .name(let s): [s]
            case .negate(let a), .not(let a): walk(a)
            case .binary(_, let a, let b): walk(a).union(walk(b))
            case .compare(_, let xs), .call(_, let xs): xs.reduce(into: Set<String>()) { $0.formUnion(walk($1)) }
            }
        }
        return walk(node)
    }

    /// **Its value at `sizes`**; a name it reads that `sizes` lacks, a division by zero, a negative power: refused.
    public func value(_ sizes: [String: Int]) throws(Unreadable) -> Value { try Self.evaluate(node, sizes, source) }

    /// Its value at `sizes` as an integer (a dimension): refused where it is a float.
    public func int(_ sizes: [String: Int]) throws(Unreadable) -> Int {
        guard let i = try value(sizes).int else { throw Unreadable(description: "\(source): a float where an integer is read") }
        return i
    }

    /// Its truth at `sizes` (a condition).
    public func holds(_ sizes: [String: Int]) throws(Unreadable) -> Bool { try value(sizes).truth }

    // MARK: - Evaluating

    static func evaluate(_ n: Node, _ sizes: [String: Int], _ source: String) throws(Unreadable) -> Value {
        func fail(_ why: String) -> Unreadable { Unreadable(description: "\(source): \(why)") }
        switch n {
        case .value(let v): return v
        case .name(let s):
            guard let v = sizes[s] else { throw fail("no size \(s)") }
            return .int(v)
        case .negate(let a):
            switch try evaluate(a, sizes, source) {
            case .float(let d): return .float(-d)
            case let v: return .int(-v.int!)
            }
        case .not(let a): return .bool(!(try evaluate(a, sizes, source).truth))
        case .binary(let op, let a, let b):
            // Python's `and` and `or` give an operand, evaluated as needed.
            if op == "and" || op == "or" {
                let x = try evaluate(a, sizes, source)
                return (op == "and") == x.truth ? try evaluate(b, sizes, source) : x
            }
            return try arithmetic(op, try evaluate(a, sizes, source), try evaluate(b, sizes, source), fail)
        case .compare(let ops, let xs):
            var left = try evaluate(xs[0], sizes, source)
            for (i, op) in ops.enumerated() {
                let right = try evaluate(xs[i + 1], sizes, source)
                guard compare(op, left, right) else { return .bool(false) }
                left = right
            }
            return .bool(true)
        case .call(let f, let xs):
            let vs = try xs.map { (x) throws(Unreadable) in try evaluate(x, sizes, source) }
            switch f {
            case "max", "min":
                guard !vs.isEmpty else { throw fail("\(f) of nothing") }
                return vs.dropFirst().reduce(vs[0]) { best, v in compare(f == "max" ? ">" : "<", v, best) ? v : best }
            case "float":
                guard vs.count == 1 else { throw fail("float of \(vs.count) values") }
                return .float(vs[0].double)
            case "sqrt":
                guard vs.count == 1 else { throw fail("sqrt of \(vs.count) values") }
                return .float(vs[0].double.squareRoot())
            default: throw fail("no function \(f)")
            }
        }
    }

    static func compare(_ op: String, _ a: Value, _ b: Value) -> Bool {
        if let x = a.int, let y = b.int {
            switch op {
            case "==": return x == y
            case "!=": return x != y
            case "<": return x < y
            case "<=": return x <= y
            case ">": return x > y
            default: return x >= y
            }
        }
        let (x, y) = (a.double, b.double)
        switch op {
        case "==": return x == y
        case "!=": return x != y
        case "<": return x < y
        case "<=": return x <= y
        case ">": return x > y
        default: return x >= y
        }
    }

    static func arithmetic(_ op: String, _ a: Value, _ b: Value, _ fail: (String) -> Unreadable) throws(Unreadable) -> Value {
        if let x = a.int, let y = b.int, op != "/" {
            switch op {
            case "+": return .int(x + y)
            case "-": return .int(x - y)
            case "*": return .int(x * y)
            case "//", "%":
                guard y != 0 else { throw fail("a division by zero") }
                // Python's: the quotient's floor, the remainder of the divisor's sign.
                var q = x / y
                if (x % y != 0) && ((x < 0) != (y < 0)) { q -= 1 }
                return .int(op == "//" ? q : x - q * y)
            case "**":
                guard y >= 0 else { throw fail("a negative power") }
                return .int((0..<y).reduce(1) { r, _ in r * x })
            default: throw fail("no operator \(op)")
            }
        }
        let (x, y) = (a.double, b.double)
        switch op {
        case "+": return .float(x + y)
        case "-": return .float(x - y)
        case "*": return .float(x * y)
        case "/":
            guard y != 0 else { throw fail("a division by zero") }
            return .float(x / y)
        case "//", "%":
            guard y != 0 else { throw fail("a division by zero") }
            let q = (x / y).rounded(.down)
            return .float(op == "//" ? q : x - q * y)
        case "**": return .float(Foundation.pow(x, y))
        default: throw fail("no operator \(op)")
        }
    }

    // MARK: - Parsing

    /// Precedence climbing over Python's levels: `or` < `and` < `not` < comparisons < `+ -` < `* / // %` < unary `-` <
    /// `**` (right-associative, binding tighter than a unary minus on its left) < atoms.
    struct Parser {
        let source: String
        var pieces: [String] = []
        var at = 0

        init(_ source: String) { self.source = source }

        func fail(_ why: String) -> Unreadable { Unreadable(description: "\(source): \(why)") }

        mutating func whole() throws(Unreadable) -> Node {
            pieces = try Self.pieces(source, fail)
            let n = try or()
            guard at == pieces.count else { throw fail("unexpected \(pieces[at])") }
            return n
        }

        static func pieces(_ s: String, _ fail: (String) -> Unreadable) throws(Unreadable) -> [String] {
            var out: [String] = [], cs = Array(s), i = 0
            while i < cs.count {
                let c = cs[i]
                if c == " " { i += 1; continue }
                if c.isNumber || (c == "." && i + 1 < cs.count && cs[i + 1].isNumber) {
                    var j = i
                    while j < cs.count, cs[j].isNumber || cs[j] == "." || cs[j] == "e" || cs[j] == "E"
                            || ((cs[j] == "-" || cs[j] == "+") && (cs[j - 1] == "e" || cs[j - 1] == "E")) { j += 1 }
                    out.append(String(cs[i..<j])); i = j; continue
                }
                if c.isLetter || c == "_" {
                    var j = i
                    while j < cs.count, cs[j].isLetter || cs[j].isNumber || cs[j] == "_" { j += 1 }
                    out.append(String(cs[i..<j])); i = j; continue
                }
                let two = i + 1 < cs.count ? String(cs[i...i + 1]) : ""
                if ["//", "**", "==", "!=", "<=", ">="].contains(two) { out.append(two); i += 2; continue }
                guard "+-*/%()<>,".contains(c) else { throw fail("no piece \(c)") }
                out.append(String(c)); i += 1
            }
            return out
        }

        var next: String? { at < pieces.count ? pieces[at] : nil }
        mutating func take(_ t: String) -> Bool {
            guard next == t else { return false }
            at += 1
            return true
        }

        mutating func or() throws(Unreadable) -> Node {
            var n = try and()
            while take("or") { n = .binary("or", n, try and()) }
            return n
        }
        mutating func and() throws(Unreadable) -> Node {
            var n = try not()
            while take("and") { n = .binary("and", n, try not()) }
            return n
        }
        mutating func not() throws(Unreadable) -> Node { take("not") ? .not(try not()) : try comparison() }
        mutating func comparison() throws(Unreadable) -> Node {
            let first = try sum()
            var ops: [String] = [], xs = [first]
            while let t = next, ["==", "!=", "<", "<=", ">", ">="].contains(t) {
                at += 1
                ops.append(t); xs.append(try sum())
            }
            return ops.isEmpty ? first : .compare(ops, xs)
        }
        mutating func sum() throws(Unreadable) -> Node {
            var n = try product()
            while let t = next, t == "+" || t == "-" { at += 1; n = .binary(t, n, try product()) }
            return n
        }
        mutating func product() throws(Unreadable) -> Node {
            var n = try unary()
            while let t = next, ["*", "/", "//", "%"].contains(t) { at += 1; n = .binary(t, n, try unary()) }
            return n
        }
        mutating func unary() throws(Unreadable) -> Node {
            if take("-") { return .negate(try unary()) }
            if take("+") { return try unary() }
            return try power()
        }
        mutating func power() throws(Unreadable) -> Node {
            let base = try atom()
            return take("**") ? .binary("**", base, try unary()) : base
        }
        mutating func atom() throws(Unreadable) -> Node {
            guard let t = next else { throw fail("an expression ends early") }
            at += 1
            if t == "(" {
                let n = try or()
                guard take(")") else { throw fail("an unclosed parenthesis") }
                return n
            }
            if t == "True" || t == "False" { return .value(.bool(t == "True")) }
            if let i = Int(t) { return .value(.int(i)) }
            if t.first!.isNumber || t.first == "." {
                guard let d = Double(t) else { throw fail("no number \(t)") }
                return .value(.float(d))
            }
            guard t.first!.isLetter || t.first == "_" else { throw fail("unexpected \(t)") }
            guard take("(") else { return .name(t) }
            var args: [Node] = []
            if !take(")") {
                repeat { args.append(try or()) } while take(",")
                guard take(")") else { throw fail("an unclosed call of \(t)") }
            }
            return .call(t, args)
        }
    }
}
